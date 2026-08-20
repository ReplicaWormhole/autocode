"""Read-only integrity audit for one task's durable evidence chain."""

from __future__ import annotations

import json
from dataclasses import dataclass

from .artifacts import ArtifactStore
from .canonical import canonicalize_task
from .ledger import EvidenceLedger
from .models import ComputationTaskSpec, ExplorationProposalResponse, parse_task_spec

PROMOTABLE_TIERS = {"exact-replayable", "independently-reproduced", "formalized"}
SEMANTIC_VERIFIER_REVISIONS = {
    "sum_numbers_json_v1": "sum-numbers-semantic-v1",
    "toy_binary_self_dual_code_v1": "toy-binary-self-dual-semantic-v1",
    "binary_linear_code_generator_v1": "binary-linear-code-semantic-v1",
    "n24_cyclic_degree11_weight7_packed_first_v1": (
        "n24-cyclic-degree11-weight7-packed-first-semantic-v1"
    ),
    "n24_cyclic_degree11_weight7_nonce_order_v1": (
        "n24-cyclic-degree11-weight7-nonce-order-semantic-v1"
    ),
    "n16_block_circulant_nonce_order_v1": (
        "n16-block-circulant-nonce-order-semantic-v1"
    ),
    "n16_fourblock_circulant_nonce_order_v1": (
        "n16-fourblock-circulant-nonce-order-semantic-v1"
    ),
    "n24_single_circulant_nonce_order_v1": (
        "n24-single-circulant-nonce-order-semantic-v1"
    ),
    "n24_threeblock_circulant_nonce_order_v1": (
        "n24-threeblock-circulant-nonce-order-semantic-v1"
    ),
}

@dataclass(frozen=True, slots=True)
class _NonceProfile:
    protocol: str
    family: str
    candidate_count: int
    pass_result_fields: frozenset[str]
    tuple_result_field: str | None = None
    tuple_result_length: int | None = None


_NONCE_PROFILES = {
    "n24_cyclic_degree11_weight7_nonce_order_v1": _NonceProfile(
        protocol="dcss-n24-nonce-order-v1",
        family="n24_cyclic_degree11_endpoint_one_weight7_packed_order_v1",
        candidate_count=252,
        pass_result_fields=frozenset(
            {"first_accepted_polynomial", "first_accepted_position"}
        ),
    ),
    "n16_block_circulant_nonce_order_v1": _NonceProfile(
        protocol="dcss-n16-block-circulant-nonce-order-v1",
        family="n16_block_circulant_4x4_pairs_v1",
        candidate_count=256,
        pass_result_fields=frozenset({"first_accepted_pair", "first_accepted_position"}),
    ),
    "n16_fourblock_circulant_nonce_order_v1": _NonceProfile(
        protocol="dcss-n16-fourblock-circulant-nonce-order-v1",
        family="n16_fourblock_circulant_4x4_v1",
        candidate_count=65_536,
        pass_result_fields=frozenset({"first_accepted_tuple", "first_accepted_position"}),
        tuple_result_field="first_accepted_tuple",
        tuple_result_length=4,
    ),
    "n24_single_circulant_nonce_order_v1": _NonceProfile(
        protocol="dcss-n24-single-circulant-nonce-order-v1",
        family="n24_single_12x12_circulant_G_I_A_v1",
        candidate_count=4_096,
        pass_result_fields=frozenset({"first_accepted_seed", "first_accepted_position"}),
    ),
    "n24_threeblock_circulant_nonce_order_v1": _NonceProfile(
        protocol="dcss-n24-threeblock-circulant-nonce-order-v1",
        family="n24_threeblock_circulant_3x3_4x4_v1",
        candidate_count=4_096,
        pass_result_fields=frozenset({"first_accepted_triple", "first_accepted_position"}),
        tuple_result_field="first_accepted_triple",
        tuple_result_length=3,
    ),
}
_NONCE_CHALLENGE_KEYS = {
    "candidate_count",
    "family",
    "frontier_digest",
    "nonce_hex",
    "protocol",
    "source_digest",
    "task_id",
}


@dataclass(frozen=True, slots=True)
class ProvenanceAudit:
    task_id: str
    valid: bool
    issues: tuple[str, ...]
    run_count: int
    verification_count: int
    claim_count: int
    admission_count: int


@dataclass(frozen=True, slots=True)
class LedgerAudit:
    valid: bool
    task_count: int
    invalid_task_ids: tuple[str, ...]


def audit_task(ledger: EvidenceLedger, artifacts: ArtifactStore, task_id: str) -> ProvenanceAudit:
    """Fail closed on any broken task identity, artifact, or promotion dependency."""
    records = ledger.provenance_records(task_id)
    issues: list[str] = []
    task = records["task"]
    assert isinstance(task, dict)
    spec = None
    try:
        spec = parse_task_spec(str(task["canonical_json"]))
        if canonicalize_task(spec).task_id != task_id:
            issues.append("task ID does not match canonical task bytes")
    except Exception as error:
        issues.append(f"invalid canonical task: {type(error).__name__}")
    runs = records["runs"]
    verifications = records["verifications"]
    claims = records["claims"]
    admissions = records["admissions"]
    escalations = records["escalations"]
    assert (
        isinstance(runs, list)
        and isinstance(verifications, list)
        and isinstance(claims, list)
        and isinstance(admissions, list)
        and isinstance(escalations, list)
    )

    run_ids = {str(run["run_id"]) for run in runs}
    verification_by_id = {str(item["verification_id"]): item for item in verifications}
    manifest_details_by_run: dict[str, object] = {}
    for run in runs:
        manifest = _verify_json_artifact(
            artifacts, str(run["manifest_digest"]), task_id, "manifest", issues
        )
        if isinstance(manifest, dict):
            manifest_details_by_run[str(run["run_id"])] = manifest.get("details_digest")
    for verification in verifications:
        if str(verification["run_id"]) not in run_ids:
            issues.append("verification references a run outside the task")
        elif manifest_details_by_run.get(str(verification["run_id"])) != verification["details_digest"]:
            issues.append("verification details do not match its run manifest")
        details = _verify_json_artifact(
            artifacts, str(verification["details_digest"]), task_id, "verification details", issues
        )
        if isinstance(spec, ComputationTaskSpec) and isinstance(details, dict):
            if "source_digest" in details or "raw_output_digest" in details:
                model_call = details.get("model_call")
                required = {
                    "requested_profile",
                    "requested_model",
                    "returned_model",
                    "returned_provider",
                    "reasoning_enabled",
                }
                if not isinstance(model_call, dict) or set(model_call) != required:
                    issues.append("computation details lack complete model-call provenance")
            if "semantic_verifier" in details:
                expected_revision = SEMANTIC_VERIFIER_REVISIONS.get(spec.verification_profile)
                if expected_revision is None or verification["verifier_revision"] != expected_revision:
                    issues.append("semantic verification revision does not match task profile")
            nonce_profile = _NONCE_PROFILES.get(spec.verification_profile)
            if nonce_profile is not None:
                _audit_nonce_order_receipt(
                    artifacts, task_id, spec, nonce_profile, verification, details, issues
                )
    for claim in claims:
        verification = verification_by_id.get(str(claim["verification_id"]))
        if verification is None:
            issues.append("claim references a verification outside the task")
        elif verification["outcome"] != "PASSED" or verification["tier"] not in PROMOTABLE_TIERS:
            issues.append("claim is not supported by a promotable passing verification")
    applicable_admissions = []
    for admission in admissions:
        try:
            task_ids = json.loads(str(admission["task_ids_json"]))
            if not isinstance(task_ids, list):
                raise ValueError("task IDs are not a JSON list")
        except (json.JSONDecodeError, ValueError) as error:
            issues.append(f"invalid scheduler admission: {type(error).__name__}")
            continue
        if task_id in task_ids:
            applicable_admissions.append(admission)
    for admission in applicable_admissions:
        _audit_admission(artifacts, task_id, admission, issues)
    for escalation in escalations:
        _audit_escalation(artifacts, task_id, escalation, issues)
    scheduler_managed = bool(applicable_admissions or escalations)
    decided_verifications = {
        str(escalation["verification_id"])
        for escalation in escalations
        if str(escalation["original_task_id"]) == task_id
    }
    if scheduler_managed:
        for verification in verifications:
            if str(verification["verification_id"]) not in decided_verifications:
                issues.append("scheduler-managed completed task lacks an escalation decision")
    return ProvenanceAudit(
        task_id,
        not issues,
        tuple(issues),
        len(runs),
        len(verifications),
        len(claims),
        len(applicable_admissions),
    )


def audit_ledger(ledger: EvidenceLedger, artifacts: ArtifactStore) -> LedgerAudit:
    """Audit every persisted task without mutating the ledger or artifact store."""
    tasks = ledger.list_tasks()
    invalid_task_ids = tuple(
        task_id
        for row in tasks
        for task_id in [str(row["task_id"])]
        if not audit_task(ledger, artifacts, task_id).valid
    )
    return LedgerAudit(not invalid_task_ids, len(tasks), invalid_task_ids)


def _verify_json_artifact(
    artifacts: ArtifactStore, digest: str, task_id: str, label: str, issues: list[str]
) -> dict[str, object] | None:
    try:
        value = json.loads(artifacts.read_bytes(digest))
        if not isinstance(value, dict) or value.get("task_id") != task_id:
            issues.append(f"{label} does not bind to this task")
            return None
        return value
    except Exception as error:
        issues.append(f"invalid {label} artifact: {type(error).__name__}")
        return None


def _audit_nonce_order_receipt(
    artifacts: ArtifactStore,
    task_id: str,
    spec: ComputationTaskSpec,
    profile: _NonceProfile,
    verification: dict[str, object],
    details: dict[str, object],
    issues: list[str],
) -> None:
    """Check the post-generation nonce artifact and every receipt binding.

    This is intentionally profile-gated: old semantic receipts predate a
    challenge artifact and must remain auditable under their own contracts.
    """
    challenge_digest = details.get("challenge_digest")
    challenge_protocol = details.get("challenge_protocol")
    source_digest = details.get("source_digest")
    frontier_digest = details.get("frontier_digest")
    receipt = details.get("semantic_verifier")
    if (
        not isinstance(challenge_digest, str)
        or not isinstance(challenge_protocol, str)
        or not isinstance(source_digest, str)
    ):
        issues.append("nonce computation details lack complete challenge provenance")
        return
    if challenge_protocol != profile.protocol:
        issues.append("nonce computation details use an unknown challenge protocol")
    if frontier_digest is not None and frontier_digest != spec.frontier_digest:
        issues.append("nonce computation details frontier does not match task")
    if not _is_sha256_digest(challenge_digest) or not _is_sha256_digest(source_digest):
        issues.append("nonce computation details contain an invalid digest")
        return
    try:
        artifacts.read_bytes(source_digest)
        artifacts.read_bytes(spec.frontier_digest)
    except Exception as error:
        issues.append(f"invalid nonce computation reference: {type(error).__name__}")
        return
    challenge = _read_canonical_nonce_challenge(artifacts, challenge_digest, profile, issues)
    if challenge is None:
        return
    if challenge["task_id"] != task_id:
        issues.append("nonce challenge does not bind to this task")
    if challenge["frontier_digest"] != spec.frontier_digest:
        issues.append("nonce challenge frontier does not match task")
    if challenge["source_digest"] != source_digest:
        issues.append("nonce challenge source does not match computation details")
    if challenge["protocol"] != challenge_protocol:
        issues.append("nonce challenge protocol does not match computation details")
    exit_code = details.get("exit_code")
    if type(exit_code) is not int:
        issues.append("nonce computation details lack an integer Docker exit code")
        return
    if exit_code != 0:
        _audit_nonce_execution_failure(verification, details, issues)
        return
    output = _audit_nonce_output_receipt(
        artifacts,
        task_id,
        profile,
        details,
        issues,
        strict_shape=verification["outcome"] == "PASSED",
    )
    if not isinstance(frontier_digest, str):
        issues.append("successful nonce computation details lack a frontier digest")
        return
    if not isinstance(receipt, dict):
        issues.append("nonce computation details lack semantic verifier receipt")
        return
    required_receipt = {
        "challenge_digest",
        "candidate_count",
        "protocol",
        "source_digest",
        "verification_profile",
    }
    if not required_receipt.issubset(receipt):
        issues.append("nonce semantic verifier receipt lacks challenge provenance")
        return
    if receipt["verification_profile"] != spec.verification_profile:
        issues.append("nonce semantic verifier receipt has wrong verification profile")
    if receipt["challenge_digest"] != challenge_digest:
        issues.append("nonce semantic verifier receipt challenge does not match computation details")
    if receipt["protocol"] != challenge_protocol:
        issues.append("nonce semantic verifier receipt protocol does not match computation details")
    if receipt["source_digest"] != source_digest:
        issues.append("nonce semantic verifier receipt source does not match computation details")
    if receipt["candidate_count"] != challenge["candidate_count"]:
        issues.append("nonce semantic verifier receipt candidate count does not match challenge")
    if verification["outcome"] == "PASSED" and output is not None:
        for key in ("challenge_digest", "candidate_count", "source_digest"):
            if output[key] != receipt[key]:
                issues.append(f"nonce result output {key} does not match semantic receipt")
    if verification["outcome"] == "FAILED":
        if verification["tier"] != "verification-failed":
            issues.append("zero-exit nonce semantic failure has the wrong verification tier")
        if not isinstance(receipt.get("reason"), str):
            issues.append("nonce semantic failure receipt lacks a reason")
        return
    if verification["outcome"] != "PASSED":
        issues.append("zero-exit nonce semantic receipt has an unknown verification outcome")
        return
    if verification["tier"] != "exact-replayable":
        issues.append("zero-exit nonce semantic pass has the wrong verification tier")
    if not profile.pass_result_fields.issubset(receipt):
        issues.append("nonce semantic pass receipt lacks selected-result provenance")
    elif output is not None and any(
        output[field] != receipt[field] for field in profile.pass_result_fields
    ):
        issues.append("nonce result output selected result does not match semantic receipt")


def _audit_nonce_execution_failure(
    verification: dict[str, object], details: dict[str, object], issues: list[str]
) -> None:
    """Allow a fully bound Docker failure as provenance, never as semantic evidence."""
    if verification["outcome"] != "FAILED" or verification["tier"] != "execution-failed":
        issues.append("nonzero nonce execution is not recorded as an execution failure")
    if details.get("failure_class") != "program_exit_nonzero":
        issues.append("nonzero nonce execution lacks its failure classification")
    if "semantic_verifier" in details:
        issues.append("nonzero nonce execution must not carry a semantic verifier receipt")
    for label in ("stdout_digest", "stderr_digest"):
        if not _is_sha256_digest(details.get(label)):
            issues.append(f"nonzero nonce execution lacks a valid {label}")


def _audit_nonce_output_receipt(
    artifacts: ArtifactStore,
    task_id: str,
    profile: _NonceProfile,
    details: dict[str, object],
    issues: list[str],
    *,
    strict_shape: bool,
) -> dict[str, object] | None:
    """Require an immutable single-result output receipt after any zero-exit run."""
    output_files = details.get("output_files")
    if not isinstance(output_files, dict) or set(output_files) != {"result.json"}:
        issues.append("zero-exit nonce computation lacks an exact result output receipt")
        return None
    output_digest = output_files["result.json"]
    if not _is_sha256_digest(output_digest):
        issues.append("zero-exit nonce result output has an invalid digest")
        return None
    try:
        raw_output = artifacts.read_bytes(output_digest)
    except Exception as error:
        issues.append(f"invalid nonce result output artifact: {type(error).__name__}")
        return None
    if not strict_shape:
        return None
    try:
        output = json.loads(raw_output)
    except Exception as error:
        issues.append(f"invalid nonce result output artifact: {type(error).__name__}")
        return None
    if not isinstance(output, dict):
        issues.append("nonce result output is not a JSON object")
        return None
    expected_fields = {
        "challenge_digest",
        "candidate_count",
        "generator_rows",
        "source_digest",
        *profile.pass_result_fields,
    }
    if set(output) != expected_fields:
        issues.append("nonce result output has an invalid profile shape")
        return None
    if profile.tuple_result_field is not None:
        candidate_tuple = output[profile.tuple_result_field]
        if (
            not isinstance(candidate_tuple, list)
            or len(candidate_tuple) != profile.tuple_result_length
            or any(type(value) is not int or not 0 <= value < 16 for value in candidate_tuple)
        ):
            issues.append("nonce result output has an invalid selected tuple")
            return None
    return output


def _read_canonical_nonce_challenge(
    artifacts: ArtifactStore, digest: str, profile: _NonceProfile, issues: list[str]
) -> dict[str, object] | None:
    """Read, re-hash, and exact-parse the immutable nonce challenge bytes."""
    try:
        raw = artifacts.read_bytes(digest)
        challenge = json.loads(raw)
    except Exception as error:
        issues.append(f"invalid nonce challenge artifact: {type(error).__name__}")
        return None
    if not isinstance(challenge, dict) or set(challenge) != _NONCE_CHALLENGE_KEYS:
        issues.append("nonce challenge has an invalid canonical shape")
        return None
    if _canonical_json_bytes(challenge) != raw:
        issues.append("nonce challenge is not canonical JSON")
        return None
    if (
        type(challenge["candidate_count"]) is not int
        or challenge["candidate_count"] != profile.candidate_count
        or challenge["family"] != profile.family
        or challenge["protocol"] != profile.protocol
        or not all(
            isinstance(challenge[key], str)
            for key in ("frontier_digest", "nonce_hex", "source_digest", "task_id")
        )
        or not _is_sha256_digest(challenge["frontier_digest"])
        or not _is_sha256_digest(challenge["source_digest"])
        or not _is_sha256_digest(challenge["task_id"])
        or not _is_sha256_digest(challenge["nonce_hex"])
    ):
        issues.append("nonce challenge has invalid protocol values")
        return None
    return challenge


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _is_sha256_digest(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _audit_admission(
    artifacts: ArtifactStore, task_id: str, admission: dict[str, object], issues: list[str]
) -> None:
    """Validate the Sol-response → critic-accept → scheduler-admission chain."""
    try:
        # These reads verify content hashes even when their contents are not JSON.
        artifacts.read_bytes(str(admission["frontier_digest"]))
        artifacts.read_bytes(str(admission["raw_output_digest"]))
        response_bytes = artifacts.read_bytes(str(admission["response_digest"]))
        proposal = ExplorationProposalResponse.model_validate_json(response_bytes)
        if proposal.frontier_digest != admission["frontier_digest"]:
            issues.append("proposal response frontier does not match its receipt")
        if task_id not in {canonicalize_task(item).task_id for item in proposal.tasks}:
            issues.append("scheduler admitted a task absent from the proposal response")
        review = json.loads(artifacts.read_bytes(str(admission["review_digest"])))
        if not isinstance(review, dict) or review.get("decision") != "ACCEPT":
            issues.append("scheduler admission lacks an ACCEPT review artifact")
        if admission["decision"] != "ACCEPT":
            issues.append("scheduler admission references a non-ACCEPT review row")
    except Exception as error:
        issues.append(f"invalid scheduler provenance: {type(error).__name__}")


def _audit_escalation(
    artifacts: ArtifactStore, task_id: str, escalation: dict[str, object], issues: list[str]
) -> None:
    """Verify the scheduler-only retry receipt without treating it as a claim."""
    try:
        details = json.loads(artifacts.read_bytes(str(escalation["details_digest"])))
        if (
            not isinstance(details, dict)
            or details.get("task_id") != escalation["original_task_id"]
        ):
            issues.append("escalation details do not bind to the original task")
        if escalation["decision"] == "ESCALATE" and not escalation["successor_task_id"]:
            issues.append("escalation decision lacks a successor task")
        if escalation["decision"] == "NO_ESCALATION" and escalation["successor_task_id"]:
            issues.append("non-escalation unexpectedly names a successor task")
    except Exception as error:
        issues.append(f"invalid escalation provenance: {type(error).__name__}")
