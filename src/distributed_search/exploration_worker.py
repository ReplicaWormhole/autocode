"""Single-machine worker that records an LLM investigation as exploratory evidence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .artifacts import ArtifactStore
from .ledger import EvidenceLedger, Lease
from .models import ExplorationEvidenceBundle, ExplorationTaskSpec

EXECUTOR_REVISION = "openrouter-exploration-v1"
VERIFIER_REVISION = "exploration-evidence-shape-v1"


@dataclass(frozen=True, slots=True)
class ExplorationWorkerOutcome:
    task_id: str
    run_id: str
    verification_id: str


class LocalExplorationWorker:
    """Lease only exploration tasks; it never creates a claim or a verified result."""

    def __init__(
        self,
        ledger: EvidenceLedger,
        artifacts: ArtifactStore,
        agent: Any,
        worker_id: str,
    ) -> None:
        self.ledger = ledger
        self.artifacts = artifacts
        self.agent = agent
        self.worker_id = worker_id

    def run_next(self, now: float | None = None) -> ExplorationWorkerOutcome | None:
        lease = self.ledger.lease_next(
            self.worker_id,
            duration_seconds=60,
            now=now,
            task_template_ids={"exploration_synthesis_v1"},
        )
        if lease is None:
            return None
        task = self.ledger.task_spec(lease.task_id)
        if not isinstance(task, ExplorationTaskSpec):
            raise RuntimeError("exploration worker received an unsupported task template")
        try:
            frontier_bytes = self.artifacts.read_bytes(task.frontier_digest)
            response = self.agent.investigate(task, frontier_bytes)
        except Exception as error:
            return self._record_inconclusive_error(lease, type(error).__name__)
        bundle = ExplorationEvidenceBundle(
            task_id=lease.task_id,
            provider="openrouter",
            model=self.agent.settings.model,
            frontier_digest=task.frontier_digest,
            response=response,
        )
        bundle_digest = self.artifacts.put_bytes(bundle.model_dump_json().encode("utf-8"))
        manifest_digest = self.artifacts.put_bytes(
            _canonical_json(
                {
                    "schema_version": 1,
                    "task_id": lease.task_id,
                    "executor_revision": EXECUTOR_REVISION,
                    "frontier_digest": task.frontier_digest,
                    "evidence_bundle_digest": bundle_digest,
                }
            )
        )
        run = self.ledger.submit_run(lease, manifest_digest, now=now)
        verification_id = self.ledger.record_verification(
            run,
            VERIFIER_REVISION,
            "INCONCLUSIVE",
            "exploratory",
            bundle_digest,
        )
        return ExplorationWorkerOutcome(lease.task_id, run.run_id, verification_id)

    def _record_inconclusive_error(self, lease: Lease, error_kind: str) -> ExplorationWorkerOutcome:
        """Consume a failed attempt so a provider error never strands an active lease."""
        error_digest = self.artifacts.put_bytes(
            _canonical_json({"task_id": lease.task_id, "error_kind": error_kind})
        )
        manifest_digest = self.artifacts.put_bytes(
            _canonical_json(
                {
                    "task_id": lease.task_id,
                    "executor_revision": EXECUTOR_REVISION,
                    "error_digest": error_digest,
                }
            )
        )
        run = self.ledger.submit_run(lease, manifest_digest)
        verification_id = self.ledger.record_verification(
            run, VERIFIER_REVISION, "INCONCLUSIVE", "exploratory", error_digest
        )
        return ExplorationWorkerOutcome(lease.task_id, run.run_id, verification_id)


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")
