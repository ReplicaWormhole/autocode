"""Bounded Sol-propose / adversary-review / scheduler-admit loop."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .artifacts import ArtifactStore
from .canonical import canonicalize_task
from .ledger import EvidenceLedger
from .models import ComputationTaskSpec, ExplorationProposalResponse
from .proposer import ProposerError

POLICY_REVISION = "autonomous-low-risk-v1"
ESCALATION_POLICY_REVISION = "single-generation-retry-v1"


@dataclass(frozen=True, slots=True)
class AutonomousRoundOutcome:
    decision: str
    proposal_id: str
    review_id: str | None
    admission_id: str | None
    task_ids: tuple[str, ...]


class AutonomousScheduler:
    """The only component allowed to turn an accepted package into queued tasks."""

    def __init__(
        self,
        ledger: EvidenceLedger,
        artifacts: ArtifactStore,
        proposer: Any,
        critic: Any,
        max_revisions: int = 2,
    ) -> None:
        self.ledger, self.artifacts, self.proposer, self.critic = (
            ledger,
            artifacts,
            proposer,
            critic,
        )
        self.max_revisions = max_revisions

    def run_round(self, frontier: object, frontier_bytes: bytes) -> AutonomousRoundOutcome:
        frontier_digest = self.artifacts.put_bytes(frontier_bytes)
        critique: str | None = None
        for review_round in range(self.max_revisions + 1):
            try:
                receipt = self.proposer.propose_exploration(frontier, frontier_digest, critique)
            except ProposerError as error:
                raw_digest = self.artifacts.put_bytes(error.raw_output.encode())
                error_digest = self.artifacts.put_bytes(
                    json.dumps(
                        {"error_kind": "proposer_rejected_output"},
                        separators=(",", ":"),
                        sort_keys=True,
                    ).encode()
                )
                proposal_id = self.ledger.record_proposal(
                    "codex-exec-sol",
                    frontier_digest,
                    list(error.command),
                    raw_digest,
                    error_digest,
                )
                return AutonomousRoundOutcome("REJECT", proposal_id, None, None, ())
            raw_digest = self.artifacts.put_bytes(receipt.raw_output.encode())
            response_digest = self.artifacts.put_bytes(receipt.response.model_dump_json().encode())
            proposal_id = self.ledger.record_proposal(
                "codex-exec-sol",
                frontier_digest,
                list(receipt.command),
                raw_digest,
                response_digest,
            )
            reviewer = (
                f"openrouter:{getattr(getattr(self.critic, 'settings', None), 'model', 'unknown')}"
            )
            try:
                review = self.critic.review(frontier, receipt.response)
            except Exception as error:
                error_digest = self.artifacts.put_bytes(
                    json.dumps(
                        {"error_kind": f"critic_{type(error).__name__}"},
                        separators=(",", ":"),
                        sort_keys=True,
                    ).encode()
                )
                review_id = self.ledger.record_package_review(
                    proposal_id, review_round, reviewer, "REJECT", error_digest
                )
                return AutonomousRoundOutcome("REJECT", proposal_id, review_id, None, ())
            review_digest = self.artifacts.put_bytes(review.model_dump_json().encode())
            review_id = self.ledger.record_package_review(
                proposal_id,
                review_round,
                reviewer,
                review.decision,
                review_digest,
            )
            if review.decision == "ACCEPT" and _policy_allows(receipt.response):
                task_ids = [
                    self.ledger.submit_task(canonicalize_task(task))
                    for task in receipt.response.tasks
                ]
                admission_id = self.ledger.admit_package(
                    proposal_id, review_id, POLICY_REVISION, task_ids
                )
                return AutonomousRoundOutcome(
                    "ACCEPT", proposal_id, review_id, admission_id, tuple(task_ids)
                )
            if review.decision != "REVISE" or review_round == self.max_revisions:
                return AutonomousRoundOutcome("REJECT", proposal_id, review_id, None, ())
            critique = json.dumps(review.model_dump(), sort_keys=True)
        raise AssertionError("bounded review loop must return")

    def run_cycle(
        self, frontier: object, frontier_bytes: bytes, worker: Any, rounds: int = 2
    ) -> list[AutonomousRoundOutcome]:
        """Boundedly dispatch accepted packages and feed their durable outcomes into the next round."""
        if not 1 <= rounds <= 5:
            raise ValueError("autonomous cycles must be between 1 and 5 rounds")
        outcomes: list[AutonomousRoundOutcome] = []
        current_frontier, current_bytes = frontier, frontier_bytes
        for _ in range(rounds):
            outcome = self.run_round(current_frontier, current_bytes)
            outcomes.append(outcome)
            if outcome.decision != "ACCEPT":
                break
            for _task_id in outcome.task_ids:
                worker_outcome = worker.run_next()
                if worker_outcome is None:
                    raise RuntimeError("admitted exploration task was not available to a worker")
                successor_task_id = self.maybe_escalate(worker_outcome)
                if successor_task_id is not None:
                    successor_outcome = worker.run_next()
                    if successor_outcome is None:
                        raise RuntimeError(
                            "scheduler-admitted escalation task was not available to a worker"
                        )
                    self.maybe_escalate(successor_outcome)
            records = self.ledger.frontier_records(list(outcome.task_ids))
            current_frontier = {
                "schema_version": 1,
                "previous_frontier": current_frontier,
                "admission_id": outcome.admission_id,
                "task_outcomes": records,
            }
            current_bytes = json.dumps(
                current_frontier, separators=(",", ":"), sort_keys=True
            ).encode()
        return outcomes

    def maybe_escalate(self, worker_outcome: Any) -> str | None:
        """Apply the fixed one-retry policy from durable worker evidence only.

        Models do not request retries.  Semantic failures, generic exploratory
        work, infrastructure failures, and an already-escalated attempt all end
        here with a durable ``NO_ESCALATION`` receipt.
        """
        verification_id = getattr(worker_outcome, "verification_id", None)
        task_id = getattr(worker_outcome, "task_id", None)
        if not isinstance(verification_id, str) or not isinstance(task_id, str):
            return None
        record = self.ledger.verification_record(verification_id)
        task = self.ledger.task_spec(task_id)
        details = json.loads(self.artifacts.read_bytes(str(record["details_digest"])))
        error_kind = details.get("error_kind") if isinstance(details, dict) else None
        failure_class = details.get("failure_class") if isinstance(details, dict) else None
        retryable_generation_failure = (
            error_kind
            in {
                "generation_invalid_json_contract",
                "ValueError",
            }
            or failure_class == "program_exit_nonzero"
        )
        eligible = (
            isinstance(task, ComputationTaskSpec)
            and task.model_profile != "qwen-coder-escalated-v1"
            and record["outcome"] in {"FAILED", "INCONCLUSIVE"}
            and retryable_generation_failure
        )
        decision_details = {
            "schema_version": 1,
            "task_id": task_id,
            "verification_id": verification_id,
            "policy_revision": ESCALATION_POLICY_REVISION,
            "outcome": record["outcome"],
            "error_kind": error_kind,
            "failure_class": failure_class,
        }
        if eligible:
            successor = task.model_copy(update={"model_profile": "qwen-coder-escalated-v1"})
            successor_task_id = self.ledger.submit_task(canonicalize_task(successor))
            decision_details["successor_task_id"] = successor_task_id
            digest = self.artifacts.put_bytes(json.dumps(decision_details, sort_keys=True).encode())
            self.ledger.record_escalation_decision(
                task_id,
                verification_id,
                ESCALATION_POLICY_REVISION,
                "ESCALATE",
                digest,
                successor_task_id,
            )
            return successor_task_id
        digest = self.artifacts.put_bytes(json.dumps(decision_details, sort_keys=True).encode())
        self.ledger.record_escalation_decision(
            task_id,
            verification_id,
            ESCALATION_POLICY_REVISION,
            "NO_ESCALATION",
            digest,
        )
        return None


def _policy_allows(package: ExplorationProposalResponse) -> bool:
    tasks = package.tasks
    ids = {canonicalize_task(task).task_id for task in tasks}
    cost = sum(
        task.max_generation_cost_usd if isinstance(task, ComputationTaskSpec) else task.max_cost_usd
        for task in tasks
    )
    no_direct_escalations = all(
        not isinstance(task, ComputationTaskSpec) or task.model_profile != "qwen-coder-escalated-v1"
        for task in tasks
    )
    return len(ids) == len(tasks) and cost <= 0.15 and no_direct_escalations
