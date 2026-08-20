"""Single-machine bounded worker for the only allowed toy task template."""

from __future__ import annotations

import json
from dataclasses import dataclass

from .artifacts import ArtifactStore
from .ledger import EvidenceLedger, Lease, RunRecord
from .models import TaskSpec
from .toy_code import ToySearchResult, execute_toy_search, verify_toy_result

EXECUTOR_REVISION = "toy-binary-code-v1"
VERIFIER_REVISION = "toy-binary-code-verifier-v1"


@dataclass(frozen=True, slots=True)
class WorkerOutcome:
    task_id: str
    run_id: str
    verification_id: str
    verifier_passed: bool


class LocalToyWorker:
    """Run only the allowlisted toy task and record all derived artifacts."""

    def __init__(self, ledger: EvidenceLedger, artifacts: ArtifactStore, worker_id: str) -> None:
        self.ledger = ledger
        self.artifacts = artifacts
        self.worker_id = worker_id

    def run_next(self, now: float | None = None) -> WorkerOutcome | None:
        """Lease, execute, submit, independently verify, and record one toy task."""
        lease = self.ledger.lease_next(
            self.worker_id,
            duration_seconds=60,
            now=now,
            task_template_ids={"toy_binary_self_dual_code_search"},
        )
        if lease is None:
            return None
        spec = self.ledger.task_spec(lease.task_id)
        if not isinstance(spec, TaskSpec):
            raise RuntimeError("toy worker received an unsupported task template")
        result = execute_toy_search(lease.task_id, spec)
        candidate_digest = self.artifacts.put_bytes(_result_json(result))
        manifest_digest = self.artifacts.put_bytes(
            _canonical_json(
                {
                    "schema_version": 1,
                    "task_id": lease.task_id,
                    "executor_revision": EXECUTOR_REVISION,
                    "candidate_digest": candidate_digest,
                }
            )
        )
        run = self.ledger.submit_run(lease, manifest_digest, now=now)
        return self._verify_and_record(lease, run, result, candidate_digest)

    def _verify_and_record(
        self,
        lease: Lease,
        run: RunRecord,
        result: ToySearchResult,
        candidate_digest: str,
    ) -> WorkerOutcome:
        spec = self.ledger.task_spec(lease.task_id)
        if not isinstance(spec, TaskSpec):
            raise RuntimeError("toy verifier received an unsupported task template")
        passed, message = verify_toy_result(lease.task_id, spec, result)
        details_digest = self.artifacts.put_bytes(
            _canonical_json(
                {
                    "schema_version": 1,
                    "task_id": lease.task_id,
                    "candidate_digest": candidate_digest,
                    "verifier_revision": VERIFIER_REVISION,
                    "passed": passed,
                    "message": message,
                }
            )
        )
        verification_id = self.ledger.record_verification(
            run,
            VERIFIER_REVISION,
            "PASSED" if passed else "FAILED",
            "exact-replayable",
            details_digest,
        )
        return WorkerOutcome(lease.task_id, run.run_id, verification_id, passed)


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _result_json(result: ToySearchResult) -> bytes:
    candidate = None if result.candidate is None else result.candidate.model_dump(mode="json")
    return _canonical_json(
        {
            "schema_version": 1,
            "searched_start": result.searched_start,
            "searched_stop": result.searched_stop,
            "candidate": candidate,
        }
    )
