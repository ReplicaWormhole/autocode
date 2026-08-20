from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from distributed_search.artifacts import ArtifactStore
from distributed_search.autonomous import AutonomousScheduler
from distributed_search.canonical import canonicalize_task
from distributed_search.computation_worker import LocalComputationWorker
from distributed_search.docker_executor import DockerRunResult
from distributed_search.ledger import EvidenceLedger, PromotionError
from distributed_search.models import (
    ComputationProgramResponse,
    ComputationTaskSpec,
    ExplorationProposalResponse,
    TaskPackageReview,
)
from distributed_search.proposer import ProposalReceipt
from distributed_search.provenance_audit import audit_ledger, audit_task


def computation_task(frontier_digest: str) -> ComputationTaskSpec:
    return ComputationTaskSpec(
        task_template_id="docker_python_computation_v1",
        objective="Compute a fixture sum.",
        frontier_digest=frontier_digest,
        expected_output_files=("result.json",),
        model_profile="qwen-cheap-coder-v1",
        rationale="Audit fixture.",
    )


class SumAgent:
    def generate(self, task: ComputationTaskSpec, frontier: bytes) -> ComputationProgramResponse:
        assert frontier == b'{"numbers":[2,3,5]}'
        return ComputationProgramResponse(
            python_source="pass",
            expected_output_files=list(task.expected_output_files),
            limitations=["fixture only"],
        )


class SumSandbox:
    def run(self, _spec, output_directory: Path) -> DockerRunResult:
        (output_directory / "result.json").write_text('{"sum":10}', encoding="utf-8")
        return DockerRunResult(0, "", "", output_directory)


def _verified_task(tmp_path):
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    artifacts = ArtifactStore(tmp_path / "artifacts")
    task = computation_task(artifacts.put_bytes(b'{"numbers":[2,3,5]}')).model_copy(
        update={"verification_profile": "sum_numbers_json_v1"}
    )
    task_id = ledger.submit_task(canonicalize_task(task))
    outcome = LocalComputationWorker(
        ledger, artifacts, SumAgent(), "audit-worker", SumSandbox()
    ).run_next()
    assert outcome is not None
    ledger.promote(outcome.verification_id, "The pinned fixture sum is 10.")
    return ledger, artifacts, task_id


def _nonce_auditable_task(
    tmp_path,
    *,
    profile: str = "n24_cyclic_degree11_weight7_nonce_order_v1",
    exit_code: int = 0,
    include_semantic_receipt: bool = True,
    outcome: str = "PASSED",
    tier: str = "exact-replayable",
    semantic_failure: bool = False,
    malformed_output: bool = False,
    output_selected_override: dict[str, object] | None = None,
):
    """Build a minimal immutable nonce receipt without trusting a worker path."""
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    artifacts = ArtifactStore(tmp_path / "artifacts")
    profiles = {
        "n24_cyclic_degree11_weight7_nonce_order_v1": {
            "candidate_count": 252,
            "family": "n24_cyclic_degree11_endpoint_one_weight7_packed_order_v1",
            "frontier": {
                "doubly_even": True,
                "family": "n24_cyclic_degree11_endpoint_one_weight7_packed_order_v1",
                "k": 12,
                "minimum_distance": 8,
                "n": 24,
                "self_dual": True,
            },
            "protocol": "dcss-n24-nonce-order-v1",
            "revision": "n24-cyclic-degree11-weight7-nonce-order-semantic-v1",
            "selected": {"first_accepted_polynomial": 2787},
        },
        "n16_block_circulant_nonce_order_v1": {
            "candidate_count": 256,
            "family": "n16_block_circulant_4x4_pairs_v1",
            "frontier": {
                "doubly_even": True,
                "family": "n16_block_circulant_4x4_pairs_v1",
                "k": 8,
                "minimum_distance": 4,
                "n": 16,
                "self_dual": True,
            },
            "protocol": "dcss-n16-block-circulant-nonce-order-v1",
            "revision": "n16-block-circulant-nonce-order-semantic-v1",
            "selected": {"first_accepted_pair": [0, 7]},
        },
        "n16_fourblock_circulant_nonce_order_v1": {
            "candidate_count": 65_536,
            "family": "n16_fourblock_circulant_4x4_v1",
            "frontier": {
                "doubly_even": True,
                "family": "n16_fourblock_circulant_4x4_v1",
                "k": 8,
                "minimum_distance": 4,
                "n": 16,
                "self_dual": True,
            },
            "protocol": "dcss-n16-fourblock-circulant-nonce-order-v1",
            "revision": "n16-fourblock-circulant-nonce-order-semantic-v1",
            "selected": {"first_accepted_tuple": [0, 7, 0, 7]},
        },
        "n24_single_circulant_nonce_order_v1": {
            "candidate_count": 4096,
            "family": "n24_single_12x12_circulant_G_I_A_v1",
            "frontier": {
                "doubly_even": True,
                "family": "n24_single_12x12_circulant_G_I_A_v1",
                "k": 12,
                "minimum_distance": 8,
                "n": 24,
                "self_dual": True,
            },
            "protocol": "dcss-n24-single-circulant-nonce-order-v1",
            "revision": "n24-single-circulant-nonce-order-semantic-v1",
            "selected": {"first_accepted_seed": 445},
        },
        "n24_threeblock_circulant_nonce_order_v1": {
            "candidate_count": 4096,
            "family": "n24_threeblock_circulant_3x3_4x4_v1",
            "frontier": {
                "doubly_even": True,
                "family": "n24_threeblock_circulant_3x3_4x4_v1",
                "k": 12,
                "minimum_distance": 8,
                "n": 24,
                "self_dual": True,
            },
            "protocol": "dcss-n24-threeblock-circulant-nonce-order-v1",
            "revision": "n24-threeblock-circulant-nonce-order-semantic-v1",
            "selected": {"first_accepted_triple": [3, 3, 13]},
        },
    }
    contract = profiles[profile]
    frontier_digest = artifacts.put_bytes(
        json.dumps(contract["frontier"], separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    task = computation_task(frontier_digest).model_copy(
        update={
            "verification_profile": profile,
            "model_profile": "codex-sol-computation-v1",
        }
    )
    task_id = ledger.submit_task(canonicalize_task(task))
    source_digest = artifacts.put_bytes(b"# source sealed before challenge\npass\n")
    challenge = {
        "candidate_count": contract["candidate_count"],
        "family": contract["family"],
        "frontier_digest": frontier_digest,
        "nonce_hex": "01" * 32,
        "protocol": contract["protocol"],
        "source_digest": source_digest,
        "task_id": task_id,
    }
    challenge_digest = artifacts.put_bytes(
        json.dumps(challenge, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    semantic_verifier = {
        "candidate_count": contract["candidate_count"],
        "challenge_digest": challenge_digest,
        "first_accepted_position": 0,
        "protocol": contract["protocol"],
        "source_digest": source_digest,
        "verification_profile": profile,
    }
    semantic_verifier.update(contract["selected"])
    if semantic_failure:
        semantic_verifier["reason"] = "not_first_nonce_order_result"
    details: dict[str, object] = {
        "challenge_digest": challenge_digest,
        "challenge_protocol": contract["protocol"],
        "frontier_digest": frontier_digest,
        "model_call": {
            "requested_profile": "codex-sol-computation-v1",
            "requested_model": "fixture",
            "returned_model": "fixture",
            "returned_provider": "test-double",
            "reasoning_enabled": False,
        },
        "schema_version": 1,
        "source_digest": source_digest,
        "task_id": task_id,
        "exit_code": exit_code,
    }
    if include_semantic_receipt:
        details["semantic_verifier"] = semantic_verifier
    if exit_code != 0:
        details.update(
            {
                "failure_class": "program_exit_nonzero",
                "stdout_digest": artifacts.put_bytes(b""),
                "stderr_digest": artifacts.put_bytes(b"KeyError: 'nonce'\n"),
            }
        )
        details.pop("frontier_digest")
    else:
        details["output_files"] = {
            "result.json": artifacts.put_bytes(
                b"not-json"
                if malformed_output
                else json.dumps(
                    {
                        "challenge_digest": challenge_digest,
                        "candidate_count": contract["candidate_count"],
                        **(output_selected_override or contract["selected"]),
                        "first_accepted_position": 0,
                        "generator_rows": [],
                        "source_digest": source_digest,
                    },
                    separators=(",", ":"),
                    sort_keys=True,
                ).encode("utf-8")
            )
        }
    details_digest = artifacts.put_bytes(
        json.dumps(details, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    manifest_digest = artifacts.put_bytes(
        json.dumps(
            {
                "details_digest": details_digest,
                "executor_revision": "docker-python-computation-v1",
                "schema_version": 1,
                "task_id": task_id,
            },
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    )
    lease = ledger.lease_next("nonce-audit-fixture", 60, now=1.0)
    assert lease is not None
    run = ledger.submit_run(lease, manifest_digest, now=1.0)
    verification_id = ledger.record_verification(
        run,
        contract["revision"],
        outcome,
        tier,
        details_digest,
    )
    return ledger, artifacts, task_id, challenge_digest, verification_id


def test_audit_accepts_a_complete_promotable_evidence_chain(tmp_path) -> None:
    ledger, artifacts, task_id = _verified_task(tmp_path)
    report = audit_task(ledger, artifacts, task_id)
    assert report.valid
    assert report.run_count == report.verification_count == report.claim_count == 1
    records = ledger.provenance_records(task_id)
    verifications = records["verifications"]
    assert isinstance(verifications, list)
    assert verifications[0]["verifier_revision"] == "sum-numbers-semantic-v1"


def test_audit_rejects_a_semantic_receipt_with_a_mismatched_revision(tmp_path) -> None:
    ledger, artifacts, task_id = _verified_task(tmp_path)
    with ledger._connection() as connection:
        connection.execute("UPDATE verifications SET verifier_revision = 'wrong-revision'")
    report = audit_task(ledger, artifacts, task_id)
    assert not report.valid
    assert "semantic verification revision does not match task profile" in report.issues


def test_audit_fails_closed_on_tampered_manifest_bytes(tmp_path) -> None:
    ledger, artifacts, task_id = _verified_task(tmp_path)
    records = ledger.provenance_records(task_id)
    runs = records["runs"]
    assert isinstance(runs, list)
    run = runs[0]
    assert isinstance(run, dict)
    digest = run["manifest_digest"]
    path = artifacts.root / "sha256" / digest[:2] / digest
    path.write_bytes(b'{"tampered":true}')
    report = audit_task(ledger, artifacts, task_id)
    assert not report.valid
    assert any("manifest" in issue for issue in report.issues)


def test_audit_accepts_a_canonical_nonce_challenge_receipt(tmp_path) -> None:
    ledger, artifacts, task_id, _challenge_digest, _verification_id = _nonce_auditable_task(tmp_path)
    report = audit_task(ledger, artifacts, task_id)
    assert report.valid


def test_audit_accepts_a_canonical_n16_nonce_challenge_receipt(tmp_path) -> None:
    ledger, artifacts, task_id, _challenge_digest, _verification_id = _nonce_auditable_task(
        tmp_path, profile="n16_block_circulant_nonce_order_v1"
    )
    report = audit_task(ledger, artifacts, task_id)
    assert report.valid


def test_audit_accepts_a_canonical_n16_fourblock_nonce_challenge_receipt(tmp_path) -> None:
    ledger, artifacts, task_id, _challenge_digest, _verification_id = _nonce_auditable_task(
        tmp_path, profile="n16_fourblock_circulant_nonce_order_v1"
    )
    report = audit_task(ledger, artifacts, task_id)
    assert report.valid


def test_audit_accepts_a_canonical_n24_single_circulant_nonce_challenge_receipt(
    tmp_path,
) -> None:
    ledger, artifacts, task_id, _challenge_digest, _verification_id = _nonce_auditable_task(
        tmp_path, profile="n24_single_circulant_nonce_order_v1"
    )
    report = audit_task(ledger, artifacts, task_id)
    assert report.valid


def test_audit_accepts_a_canonical_n24_threeblock_nonce_challenge_receipt(
    tmp_path,
) -> None:
    ledger, artifacts, task_id, _challenge_digest, _verification_id = _nonce_auditable_task(
        tmp_path, profile="n24_threeblock_circulant_nonce_order_v1"
    )
    report = audit_task(ledger, artifacts, task_id)
    assert report.valid


def test_audit_fails_closed_when_n24_threeblock_nonce_tuple_is_not_bound(tmp_path) -> None:
    ledger, artifacts, task_id, _challenge_digest, _verification_id = _nonce_auditable_task(
        tmp_path,
        profile="n24_threeblock_circulant_nonce_order_v1",
        output_selected_override={"first_accepted_triple": [3, 3, 14]},
    )
    report = audit_task(ledger, artifacts, task_id)
    assert not report.valid
    assert "nonce result output selected result does not match semantic receipt" in report.issues


def test_audit_fails_closed_when_n24_threeblock_nonce_tuple_shape_is_invalid(tmp_path) -> None:
    ledger, artifacts, task_id, _challenge_digest, _verification_id = _nonce_auditable_task(
        tmp_path,
        profile="n24_threeblock_circulant_nonce_order_v1",
        output_selected_override={"first_accepted_triple": [3, 3, 13, 0]},
    )
    report = audit_task(ledger, artifacts, task_id)
    assert not report.valid
    assert "nonce result output has an invalid selected tuple" in report.issues


def test_audit_fails_closed_when_n24_single_circulant_seed_is_not_bound(tmp_path) -> None:
    ledger, artifacts, task_id, _challenge_digest, _verification_id = _nonce_auditable_task(
        tmp_path,
        profile="n24_single_circulant_nonce_order_v1",
        output_selected_override={"first_accepted_seed": 1903},
    )
    report = audit_task(ledger, artifacts, task_id)
    assert not report.valid
    assert "nonce result output selected result does not match semantic receipt" in report.issues


def test_audit_fails_closed_when_n16_fourblock_nonce_tuple_is_not_bound(tmp_path) -> None:
    ledger, artifacts, task_id, _challenge_digest, _verification_id = _nonce_auditable_task(
        tmp_path,
        profile="n16_fourblock_circulant_nonce_order_v1",
        output_selected_override={"first_accepted_tuple": [0, 7, 7, 0]},
    )
    report = audit_task(ledger, artifacts, task_id)
    assert not report.valid
    assert "nonce result output selected result does not match semantic receipt" in report.issues


def test_audit_fails_closed_when_n16_fourblock_nonce_tuple_shape_is_invalid(tmp_path) -> None:
    ledger, artifacts, task_id, _challenge_digest, _verification_id = _nonce_auditable_task(
        tmp_path,
        profile="n16_fourblock_circulant_nonce_order_v1",
        output_selected_override={"first_accepted_tuple": [0, 7, 0]},
    )
    report = audit_task(ledger, artifacts, task_id)
    assert not report.valid
    assert "nonce result output has an invalid selected tuple" in report.issues


def test_audit_fails_closed_when_n16_nonce_result_output_is_tampered(tmp_path) -> None:
    ledger, artifacts, task_id, _challenge_digest, _verification_id = _nonce_auditable_task(
        tmp_path, profile="n16_block_circulant_nonce_order_v1"
    )
    records = ledger.provenance_records(task_id)
    verifications = records["verifications"]
    assert isinstance(verifications, list)
    details = json.loads(artifacts.read_bytes(str(verifications[0]["details_digest"])))
    output_files = details["output_files"]
    assert isinstance(output_files, dict)
    output_digest = output_files["result.json"]
    path = artifacts.root / "sha256" / output_digest[:2] / output_digest
    path.write_bytes(b'{"tampered":true}')
    report = audit_task(ledger, artifacts, task_id)
    assert not report.valid
    assert any("nonce result output artifact" in issue for issue in report.issues)


def test_audit_fails_closed_when_nonce_challenge_bytes_are_tampered(tmp_path) -> None:
    ledger, artifacts, task_id, challenge_digest, _verification_id = _nonce_auditable_task(tmp_path)
    path = artifacts.root / "sha256" / challenge_digest[:2] / challenge_digest
    path.write_bytes(b'{"tampered":true}')
    report = audit_task(ledger, artifacts, task_id)
    assert not report.valid
    assert any("nonce challenge artifact" in issue for issue in report.issues)


def test_audit_accepts_a_fully_bound_nonce_execution_failure_without_semantics(tmp_path) -> None:
    ledger, artifacts, task_id, _challenge_digest, verification_id = _nonce_auditable_task(
        tmp_path,
        exit_code=1,
        include_semantic_receipt=False,
        outcome="FAILED",
        tier="execution-failed",
    )
    report = audit_task(ledger, artifacts, task_id)
    assert report.valid
    with pytest.raises(PromotionError):
        ledger.promote(verification_id, "This must never be promotable.")


def test_audit_fails_closed_when_nonce_execution_failure_is_missing_challenge(tmp_path) -> None:
    ledger, artifacts, task_id, challenge_digest, _verification_id = _nonce_auditable_task(
        tmp_path,
        exit_code=1,
        include_semantic_receipt=False,
        outcome="FAILED",
        tier="execution-failed",
    )
    (artifacts.root / "sha256" / challenge_digest[:2] / challenge_digest).unlink()
    report = audit_task(ledger, artifacts, task_id)
    assert not report.valid
    assert any("nonce challenge artifact" in issue for issue in report.issues)


def test_audit_rejects_nonzero_nonce_execution_marked_promotable(tmp_path) -> None:
    ledger, artifacts, task_id, _challenge_digest, _verification_id = _nonce_auditable_task(
        tmp_path,
        exit_code=1,
        include_semantic_receipt=False,
        outcome="PASSED",
        tier="exact-replayable",
    )
    report = audit_task(ledger, artifacts, task_id)
    assert not report.valid
    assert "nonzero nonce execution is not recorded as an execution failure" in report.issues


def test_audit_requires_semantic_receipt_after_zero_exit(tmp_path) -> None:
    ledger, artifacts, task_id, _challenge_digest, _verification_id = _nonce_auditable_task(
        tmp_path, include_semantic_receipt=False
    )
    report = audit_task(ledger, artifacts, task_id)
    assert not report.valid
    assert "nonce computation details lack semantic verifier receipt" in report.issues


def test_audit_accepts_a_challenge_bound_zero_exit_semantic_failure(tmp_path) -> None:
    ledger, artifacts, task_id, _challenge_digest, verification_id = _nonce_auditable_task(
        tmp_path,
        outcome="FAILED",
        tier="verification-failed",
        semantic_failure=True,
    )
    report = audit_task(ledger, artifacts, task_id)
    assert report.valid
    with pytest.raises(PromotionError):
        ledger.promote(verification_id, "A semantic failure must never be promotable.")


def test_audit_accepts_a_challenge_bound_n16_zero_exit_semantic_failure(tmp_path) -> None:
    ledger, artifacts, task_id, _challenge_digest, verification_id = _nonce_auditable_task(
        tmp_path,
        profile="n16_block_circulant_nonce_order_v1",
        outcome="FAILED",
        tier="verification-failed",
        semantic_failure=True,
        malformed_output=True,
    )
    report = audit_task(ledger, artifacts, task_id)
    assert report.valid
    with pytest.raises(PromotionError):
        ledger.promote(verification_id, "A semantic failure must never be promotable.")


def test_audit_accepts_a_challenge_bound_n16_fourblock_zero_exit_semantic_failure(
    tmp_path,
) -> None:
    ledger, artifacts, task_id, _challenge_digest, verification_id = _nonce_auditable_task(
        tmp_path,
        profile="n16_fourblock_circulant_nonce_order_v1",
        outcome="FAILED",
        tier="verification-failed",
        semantic_failure=True,
        malformed_output=True,
    )
    report = audit_task(ledger, artifacts, task_id)
    assert report.valid
    with pytest.raises(PromotionError):
        ledger.promote(verification_id, "A semantic failure must never be promotable.")


def test_audit_accepts_a_challenge_bound_n24_single_circulant_zero_exit_semantic_failure(
    tmp_path,
) -> None:
    ledger, artifacts, task_id, _challenge_digest, verification_id = _nonce_auditable_task(
        tmp_path,
        profile="n24_single_circulant_nonce_order_v1",
        outcome="FAILED",
        tier="verification-failed",
        semantic_failure=True,
        malformed_output=True,
    )
    report = audit_task(ledger, artifacts, task_id)
    assert report.valid
    with pytest.raises(PromotionError):
        ledger.promote(verification_id, "A semantic failure must never be promotable.")


def test_audit_accepts_a_challenge_bound_n24_threeblock_zero_exit_semantic_failure(
    tmp_path,
) -> None:
    ledger, artifacts, task_id, _challenge_digest, verification_id = _nonce_auditable_task(
        tmp_path,
        profile="n24_threeblock_circulant_nonce_order_v1",
        outcome="FAILED",
        tier="verification-failed",
        semantic_failure=True,
        malformed_output=True,
    )
    report = audit_task(ledger, artifacts, task_id)
    assert report.valid
    with pytest.raises(PromotionError):
        ledger.promote(verification_id, "A semantic failure must never be promotable.")


def test_audit_rejects_a_zero_exit_semantic_failure_without_reason(tmp_path) -> None:
    ledger, artifacts, task_id, _challenge_digest, _verification_id = _nonce_auditable_task(
        tmp_path,
        outcome="FAILED",
        tier="verification-failed",
    )
    report = audit_task(ledger, artifacts, task_id)
    assert not report.valid
    assert "nonce semantic failure receipt lacks a reason" in report.issues


class AcceptingProposer:
    def propose_exploration(self, _frontier, frontier_digest, _critique=None):
        response = ExplorationProposalResponse.model_validate(
            {
                "schema_version": 1,
                "frontier_digest": frontier_digest,
                "tasks": [
                    {
                        "schema_version": 1,
                        "task_template_id": "exploration_synthesis_v1",
                        "objective": "Record bounded observations only.",
                        "frontier_digest": frontier_digest,
                        "model_profile": "qwen-cheap-coder-v1",
                        "rationale": "audit the scheduler provenance chain",
                    }
                ],
            }
        )
        return ProposalReceipt(response, ("codex",), response.model_dump_json(), "")


class AcceptingCritic:
    settings = SimpleNamespace(model="qwen/qwen3-8b")

    def review(self, _frontier, _package):
        return TaskPackageReview(decision="ACCEPT", reasons=["bounded"], revision_requests=[])


def test_audit_rechecks_an_accepted_scheduler_chain(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    artifacts = ArtifactStore(tmp_path / "artifacts")
    outcome = AutonomousScheduler(
        ledger, artifacts, AcceptingProposer(), AcceptingCritic()
    ).run_round({"frontier": "fixture"}, b'{"frontier":"fixture"}')
    task_id = outcome.task_ids[0]
    report = audit_task(ledger, artifacts, task_id)
    assert report.valid
    assert report.admission_count == 1


def test_ledger_audit_covers_each_persisted_task(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    artifacts = ArtifactStore(tmp_path / "artifacts")
    first = ledger.submit_task(canonicalize_task(computation_task("a" * 64)))
    second = ledger.submit_task(canonicalize_task(computation_task("b" * 64)))
    report = audit_ledger(ledger, artifacts)
    assert report.valid
    assert report.task_count == 2
    assert report.invalid_task_ids == ()
    assert {row["task_id"] for row in ledger.list_tasks()} == {first, second}
