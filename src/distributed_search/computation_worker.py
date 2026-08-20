"""Fail-closed worker for bounded model-generated Docker computations."""

from __future__ import annotations

import json
import secrets
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .artifacts import ArtifactStore
from .computation_agent import ComputationAgentError
from .computation_verifier import verify_computation
from .docker_executor import DockerRunSpec, DockerSandbox
from .ledger import EvidenceLedger, Lease
from .models import (
    ComputationGeneration,
    ComputationProgramResponse,
    ComputationTaskSpec,
    ModelCallProvenance,
)

EXECUTOR_REVISION = "docker-python-computation-v1"
VERIFIER_REVISION = "docker-output-manifest-v1"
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
    "n16_block_circulant_nonce_order_v1": "n16-block-circulant-nonce-order-semantic-v1",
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

NONCE_CHALLENGE_CONTRACTS: dict[str, tuple[str, str, int]] = {
    "n24_cyclic_degree11_weight7_nonce_order_v1": (
        "dcss-n24-nonce-order-v1",
        "n24_cyclic_degree11_endpoint_one_weight7_packed_order_v1",
        252,
    ),
    "n16_block_circulant_nonce_order_v1": (
        "dcss-n16-block-circulant-nonce-order-v1",
        "n16_block_circulant_4x4_pairs_v1",
        256,
    ),
    "n16_fourblock_circulant_nonce_order_v1": (
        "dcss-n16-fourblock-circulant-nonce-order-v1",
        "n16_fourblock_circulant_4x4_v1",
        65_536,
    ),
    "n24_single_circulant_nonce_order_v1": (
        "dcss-n24-single-circulant-nonce-order-v1",
        "n24_single_12x12_circulant_G_I_A_v1",
        4_096,
    ),
    "n24_threeblock_circulant_nonce_order_v1": (
        "dcss-n24-threeblock-circulant-nonce-order-v1",
        "n24_threeblock_circulant_3x3_4x4_v1",
        4_096,
    ),
}


@dataclass(frozen=True, slots=True)
class ComputationWorkerOutcome:
    task_id: str
    run_id: str
    verification_id: str


class LocalComputationWorker:
    """Generate source, execute it once, and record only verified file receipts.

    A successful container run is deliberately still *inconclusive*: the output
    shape is checked, but the scientific assertion has not been independently
    verified and therefore cannot support a ledger claim.
    """

    def __init__(
        self,
        ledger: EvidenceLedger,
        artifacts: ArtifactStore,
        agent: Any,
        worker_id: str,
        sandbox: Any | None = None,
        model_profiles: set[str] | None = None,
        nonce_bytes_factory: Any | None = None,
    ) -> None:
        self.ledger, self.artifacts, self.agent, self.worker_id = (
            ledger,
            artifacts,
            agent,
            worker_id,
        )
        self.sandbox = sandbox or DockerSandbox()
        self.model_profiles = model_profiles
        self.nonce_bytes_factory = nonce_bytes_factory or secrets.token_bytes

    def run_next(self, now: float | None = None) -> ComputationWorkerOutcome | None:
        # Covers source generation (120 s), execution (300 s), and bounded
        # process setup, so an active task cannot be re-leased mid-run.
        lease = self.ledger.lease_next(
            self.worker_id,
            480,
            now=now,
            task_template_ids={"docker_python_computation_v1"},
            model_profiles=self.model_profiles,
        )
        if lease is None:
            return None
        task = self.ledger.task_spec(lease.task_id)
        if not isinstance(task, ComputationTaskSpec):
            raise RuntimeError("computation worker received an unsupported task template")
        response: ComputationProgramResponse | None = None
        model_call: ModelCallProvenance | None = None
        try:
            frontier = self.artifacts.read_bytes(task.frontier_digest)
            generation = self.agent.generate(task, frontier)
            response, model_call = _generation_parts(generation, task, self.agent)
            if tuple(response.expected_output_files) != task.expected_output_files:
                raise ValueError("generator output manifest differs from task contract")
            return self._execute(lease, task, frontier, response, model_call, now)
        except Exception as error:
            failure_details: dict[str, object] = {"error_kind": _safe_error_kind(error)}
            if response is not None:
                failure_details["source_digest"] = self.artifacts.put_bytes(
                    response.python_source.encode("utf-8")
                )
            if model_call is not None:
                failure_details["model_call"] = model_call.model_dump(mode="json")
            if isinstance(error, ComputationAgentError) and error.raw_output is not None:
                failure_details["raw_output_digest"] = self.artifacts.put_bytes(
                    error.raw_output.encode("utf-8")
                )
            if isinstance(error, ComputationAgentError) and error.model_call is not None:
                failure_details["model_call"] = error.model_call.model_dump(mode="json")
            return self._record(
                lease,
                failure_details,
                "INCONCLUSIVE",
                now,
            )

    def _execute(
        self,
        lease: Lease,
        task: ComputationTaskSpec,
        frontier: bytes,
        response: ComputationProgramResponse,
        model_call: ModelCallProvenance,
        now: float | None,
    ) -> ComputationWorkerOutcome:
        source_digest = self.artifacts.put_bytes(response.python_source.encode("utf-8"))
        challenge_bytes: bytes | None = None
        challenge_digest: str | None = None
        if task.verification_profile in NONCE_CHALLENGE_CONTRACTS:
            challenge_bytes = _canonical_json(
                _nonce_challenge(
                    task_id=lease.task_id,
                    frontier_digest=task.frontier_digest,
                    source_digest=source_digest,
                    nonce_bytes=self.nonce_bytes_factory(32),
                    verification_profile=task.verification_profile,
                )
            )
            challenge_digest = self.artifacts.put_bytes(challenge_bytes)
        with (
            tempfile.TemporaryDirectory(prefix="dcss-input-") as input_temp,
            tempfile.TemporaryDirectory(prefix="dcss-output-") as output_temp,
        ):
            input_directory, output_directory = Path(input_temp), Path(output_temp)
            (input_directory / "frontier.json").write_bytes(frontier)
            if challenge_bytes is not None:
                (input_directory / "challenge.json").write_bytes(challenge_bytes)
            result = self.sandbox.run(
                DockerRunSpec(
                    program=response.python_source,
                    input_directory=input_directory,
                    wall_time_seconds=task.max_wall_time_seconds,
                    memory_mebibytes=task.max_memory_mebibytes,
                    cpu_cores=task.max_cpu_cores,
                ),
                output_directory,
            )
            stdout_digest = self.artifacts.put_bytes(result.stdout.encode("utf-8"))
            stderr_digest = self.artifacts.put_bytes(result.stderr.encode("utf-8"))
            if result.exit_code != 0:
                return self._record(
                    lease,
                    {
                        "source_digest": source_digest,
                        **_challenge_details(challenge_digest, task.verification_profile),
                        "model_call": model_call.model_dump(mode="json"),
                        "failure_class": "program_exit_nonzero",
                        "exit_code": result.exit_code,
                        "stdout_digest": stdout_digest,
                        "stderr_digest": stderr_digest,
                    },
                    "FAILED",
                    now,
                )
            output_files = _store_declared_outputs(
                self.artifacts, output_directory, task.expected_output_files
            )
            output_bytes = {
                name: self.artifacts.read_bytes(digest) for name, digest in output_files.items()
            }
            verification = (
                verify_computation(
                    task,
                    frontier,
                    output_bytes,
                    challenge_bytes=challenge_bytes,
                    source_digest=source_digest,
                )
                if challenge_bytes is not None
                else verify_computation(task, frontier, output_bytes)
            )
        return self._record(
            lease,
            {
                "source_digest": source_digest,
                "frontier_digest": task.frontier_digest,
                **_challenge_details(challenge_digest, task.verification_profile),
                "image": DockerRunSpec("", Path(".")).image,
                "exit_code": 0,
                "stdout_digest": stdout_digest,
                "stderr_digest": stderr_digest,
                "output_files": output_files,
                "generator_limitations": response.limitations,
                "model_call": model_call.model_dump(mode="json"),
                "semantic_verifier": verification.details,
            },
            verification.outcome,
            now,
            verification.tier,
            SEMANTIC_VERIFIER_REVISIONS.get(task.verification_profile, VERIFIER_REVISION),
        )

    def _record(
        self,
        lease: Lease,
        details: dict[str, object],
        outcome: str,
        now: float | None,
        tier: str | None = None,
        verifier_revision: str = VERIFIER_REVISION,
    ) -> ComputationWorkerOutcome:
        details = {"schema_version": 1, "task_id": lease.task_id, **details}
        details_digest = self.artifacts.put_bytes(_canonical_json(details))
        manifest_digest = self.artifacts.put_bytes(
            _canonical_json(
                {
                    "schema_version": 1,
                    "task_id": lease.task_id,
                    "executor_revision": EXECUTOR_REVISION,
                    "details_digest": details_digest,
                }
            )
        )
        run = self.ledger.submit_run(lease, manifest_digest, now=now)
        verification_id = self.ledger.record_verification(
            run,
            verifier_revision,
            outcome,
            tier or ("exploratory" if outcome == "INCONCLUSIVE" else "execution-failed"),
            details_digest,
        )
        return ComputationWorkerOutcome(lease.task_id, run.run_id, verification_id)


def _store_declared_outputs(
    artifacts: ArtifactStore, output_directory: Path, expected: tuple[str, ...]
) -> dict[str, str]:
    """Require exactly the declared flat regular-file manifest, then hash its bytes."""
    actual = sorted(output_directory.iterdir(), key=lambda path: path.name)
    if [path.name for path in actual] != sorted(expected):
        raise ValueError("output files do not exactly match the task manifest")
    if any(not path.is_file() or path.is_symlink() for path in actual):
        raise ValueError("output manifest contains a non-regular file")
    return {path.name: artifacts.put_bytes(path.read_bytes()) for path in actual}


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _nonce_challenge(
    *,
    task_id: str,
    frontier_digest: str,
    source_digest: str,
    nonce_bytes: bytes,
    verification_profile: str,
) -> dict[str, object]:
    """Construct the exact, post-source-sealing runtime challenge."""
    if not isinstance(nonce_bytes, bytes) or len(nonce_bytes) != 32:
        raise ValueError("nonce factory must return exactly 32 bytes")
    try:
        protocol, family, candidate_count = NONCE_CHALLENGE_CONTRACTS[verification_profile]
    except KeyError as error:
        raise ValueError("unsupported nonce challenge profile") from error
    return {
        "candidate_count": candidate_count,
        "family": family,
        "frontier_digest": frontier_digest,
        "nonce_hex": nonce_bytes.hex(),
        "protocol": protocol,
        "source_digest": source_digest,
        "task_id": task_id,
    }


def _challenge_details(challenge_digest: str | None, verification_profile: str) -> dict[str, object]:
    if challenge_digest is None:
        return {}
    protocol, _, _ = NONCE_CHALLENGE_CONTRACTS[verification_profile]
    return {
        "challenge_digest": challenge_digest,
        "challenge_protocol": protocol,
    }


def _safe_error_kind(error: Exception) -> str:
    """Keep useful local failure provenance without storing provider error text or secrets."""
    if isinstance(error, ComputationAgentError):
        return error.error_kind
    if "exceeded its wall-time budget" in str(error):
        return "generation_timeout"
    return type(error).__name__


def _generation_parts(
    generation: object, task: ComputationTaskSpec, agent: object
) -> tuple[ComputationProgramResponse, ModelCallProvenance]:
    """Maintain test-double compatibility while requiring provenance in production."""
    if isinstance(generation, ComputationGeneration):
        return generation.program, generation.model_call
    if not isinstance(generation, ComputationProgramResponse):
        raise TypeError("generator returned an unsupported result")
    requested = str(getattr(getattr(agent, "settings", None), "model", "test-double"))
    return generation, ModelCallProvenance(
        requested_profile=task.model_profile,
        requested_model=requested,
        returned_model=requested,
        returned_provider="test-double",
        reasoning_enabled=False,
    )
