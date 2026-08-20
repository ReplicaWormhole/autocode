from __future__ import annotations

from types import SimpleNamespace
from typing import Literal

from distributed_search.artifacts import ArtifactStore
from distributed_search.autonomous import AutonomousScheduler
from distributed_search.canonical import canonicalize_task
from distributed_search.ledger import EvidenceLedger
from distributed_search.models import (
    ComputationTaskSpec,
    ExplorationProposalResponse,
    TaskPackageReview,
)
from distributed_search.proposer import ProposalReceipt, ProposerError


def package(frontier_digest: str) -> ExplorationProposalResponse:
    return ExplorationProposalResponse.model_validate(
        {
            "schema_version": 1,
            "frontier_digest": frontier_digest,
            "tasks": [
                {
                    "schema_version": 1,
                    "task_template_id": "exploration_synthesis_v1",
                    "objective": "Identify one bounded reproducible next experiment.",
                    "frontier_digest": frontier_digest,
                    "model_profile": "qwen-cheap-coder-v1",
                    "rationale": "Useful low-risk follow-up.",
                }
            ],
        }
    )


class FakeProposer:
    def __init__(self) -> None:
        self.calls: list[str | None] = []

    def propose_exploration(self, _frontier, digest, critique=None):
        self.calls.append(critique)
        response = package(digest)
        return ProposalReceipt(
            response, ("codex", "exec", "--sandbox", "read-only"), response.model_dump_json(), ""
        )


class FakeCritic:
    settings = SimpleNamespace(model="qwen/qwen3-8b")

    def __init__(self, decisions: list[Literal["ACCEPT", "REVISE", "REJECT"]]) -> None:
        self.decisions = iter(decisions)

    def review(self, _frontier, _package):
        decision = next(self.decisions)
        return TaskPackageReview(
            decision=decision,
            reasons=["bounded package reviewed"],
            revision_requests=["make the objective more concrete"] if decision == "REVISE" else [],
        )


class FakeWorker:
    def __init__(self, ledger: EvidenceLedger) -> None:
        self.ledger = ledger

    def run_next(self):
        lease = self.ledger.lease_next(
            "fake-worker", 10, task_template_ids={"exploration_synthesis_v1"}
        )
        if lease is None:
            return None
        run = self.ledger.submit_run(lease, "a" * 64)
        self.ledger.record_verification(run, "fake-v1", "INCONCLUSIVE", "exploratory", "b" * 64)
        return object()


def test_accepted_package_is_automatically_admitted_with_provenance(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    scheduler = AutonomousScheduler(
        ledger, ArtifactStore(tmp_path / "artifacts"), FakeProposer(), FakeCritic(["ACCEPT"])
    )
    outcome = scheduler.run_round({"frontier": "test"}, b'{"frontier":"test"}')
    assert outcome.decision == "ACCEPT"
    assert outcome.admission_id is not None
    assert len(outcome.task_ids) == 1
    assert ledger.task_state(outcome.task_ids[0]) == "QUEUED"
    with ledger._connection() as connection:
        assert connection.execute("SELECT COUNT(*) FROM package_reviews").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM package_admissions").fetchone()[0] == 1


def test_revise_loop_is_bounded_and_rejects_after_limit(tmp_path) -> None:
    proposer = FakeProposer()
    scheduler = AutonomousScheduler(
        EvidenceLedger(tmp_path / "ledger.sqlite"),
        ArtifactStore(tmp_path / "artifacts"),
        proposer,
        FakeCritic(["REVISE", "REVISE", "REVISE"]),
        max_revisions=2,
    )
    outcome = scheduler.run_round({"frontier": "test"}, b'{"frontier":"test"}')
    assert outcome.decision == "REJECT"
    assert len(proposer.calls) == 3
    assert proposer.calls[0] is None
    assert proposer.calls[1] is not None
    with scheduler.ledger._connection() as connection:
        assert connection.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0


def test_cycle_reduces_worker_outcomes_into_the_next_sol_frontier(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    proposer = FakeProposer()
    scheduler = AutonomousScheduler(
        ledger, ArtifactStore(tmp_path / "artifacts"), proposer, FakeCritic(["ACCEPT", "REJECT"])
    )
    outcomes = scheduler.run_cycle(
        {"frontier": "test"}, b'{"frontier":"test"}', FakeWorker(ledger), rounds=2
    )
    assert [outcome.decision for outcome in outcomes] == ["ACCEPT", "REJECT"]
    assert len(proposer.calls) == 2


class InvalidOutputProposer:
    def propose_exploration(self, _frontier, _digest, _critique=None):
        raise ProposerError("invalid schema", '{"invalid":true}', ("codex", "exec"))


def test_invalid_sol_output_is_recorded_as_a_fail_closed_rejected_round(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    scheduler = AutonomousScheduler(
        ledger,
        ArtifactStore(tmp_path / "artifacts"),
        InvalidOutputProposer(),
        FakeCritic(["ACCEPT"]),
    )
    outcome = scheduler.run_round({"frontier": "test"}, b'{"frontier":"test"}')
    assert outcome.decision == "REJECT"
    assert outcome.review_id is None
    with ledger._connection() as connection:
        assert connection.execute("SELECT COUNT(*) FROM proposals").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0


class FailingCritic:
    settings = SimpleNamespace(model="qwen/qwen3-8b")

    def review(self, _frontier, _package):
        raise RuntimeError("provider unavailable")


def test_critic_failure_is_recorded_as_a_fail_closed_rejection(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    scheduler = AutonomousScheduler(
        ledger, ArtifactStore(tmp_path / "artifacts"), FakeProposer(), FailingCritic()
    )
    outcome = scheduler.run_round({"frontier": "test"}, b'{"frontier":"test"}')
    assert outcome.decision == "REJECT"
    assert outcome.review_id is not None
    with ledger._connection() as connection:
        review = connection.execute("SELECT decision FROM package_reviews").fetchone()
        assert review["decision"] == "REJECT"
        assert connection.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0


def test_scheduler_alone_escalates_one_generation_contract_failure(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    artifacts = ArtifactStore(tmp_path / "artifacts")
    frontier_digest = artifacts.put_bytes(b'{"fixture":true}')
    task = ComputationTaskSpec(
        task_template_id="docker_python_computation_v1",
        objective="Emit one bounded JSON fixture.",
        frontier_digest=frontier_digest,
        expected_output_files=("result.json",),
        model_profile="qwen-coder-next-v1",
        rationale="Exercise scheduler-owned escalation.",
    )
    task_id = ledger.submit_task(canonicalize_task(task))
    lease = ledger.lease_next("fake", 10, task_template_ids={task.task_template_id})
    assert lease is not None
    run = ledger.submit_run(lease, artifacts.put_bytes(b'{"task_id":"' + task_id.encode() + b'"}'))
    details_digest = artifacts.put_bytes(
        ('{"task_id":"' + task_id + '","error_kind":"generation_invalid_json_contract"}').encode()
    )
    verification_id = ledger.record_verification(
        run, "fake-v1", "INCONCLUSIVE", "exploratory", details_digest
    )
    scheduler = AutonomousScheduler(ledger, artifacts, FakeProposer(), FakeCritic(["ACCEPT"]))
    successor_task_id = scheduler.maybe_escalate(
        SimpleNamespace(task_id=task_id, verification_id=verification_id)
    )
    assert successor_task_id is not None
    successor = ledger.task_spec(successor_task_id)
    assert isinstance(successor, ComputationTaskSpec)
    assert successor.model_profile == "qwen-coder-escalated-v1"
    with ledger._connection() as connection:
        decision = connection.execute(
            "SELECT decision, successor_task_id FROM escalation_decisions"
        ).fetchone()
    assert decision["decision"] == "ESCALATE"
    assert decision["successor_task_id"] == successor_task_id
    successor_lease = ledger.lease_next(
        "fake-escalated", 10, task_template_ids={"docker_python_computation_v1"}
    )
    assert successor_lease is not None
    successor_run = ledger.submit_run(
        successor_lease, artifacts.put_bytes(b'{"task_id":"' + successor_task_id.encode() + b'"}')
    )
    successor_details = artifacts.put_bytes(
        ('{"task_id":"' + successor_task_id + '","failure_class":"program_exit_nonzero"}').encode()
    )
    successor_verification = ledger.record_verification(
        successor_run, "fake-v1", "FAILED", "execution-failed", successor_details
    )
    assert (
        scheduler.maybe_escalate(
            SimpleNamespace(task_id=successor_task_id, verification_id=successor_verification)
        )
        is None
    )
    with ledger._connection() as connection:
        decisions = connection.execute(
            "SELECT decision FROM escalation_decisions ORDER BY created_at"
        ).fetchall()
    assert [row["decision"] for row in decisions] == ["ESCALATE", "NO_ESCALATION"]


def test_scheduler_rejects_direct_escalated_model_profile_from_sol(tmp_path) -> None:
    class EscalationProposer(FakeProposer):
        def propose_exploration(self, _frontier, digest, critique=None):
            response = package(digest).model_copy(
                update={
                    "tasks": [
                        ComputationTaskSpec(
                            task_template_id="docker_python_computation_v1",
                            objective="Attempt a bounded fixture.",
                            frontier_digest=digest,
                            expected_output_files=("result.json",),
                            model_profile="qwen-coder-escalated-v1",
                            rationale="This must not gain direct retry authority.",
                        )
                    ]
                }
            )
            return ProposalReceipt(response, ("codex",), response.model_dump_json(), "")

    scheduler = AutonomousScheduler(
        EvidenceLedger(tmp_path / "ledger.sqlite"),
        ArtifactStore(tmp_path / "artifacts"),
        EscalationProposer(),
        FakeCritic(["ACCEPT"]),
    )
    outcome = scheduler.run_round({"frontier": "test"}, b'{"frontier":"test"}')
    assert outcome.decision == "REJECT"
    assert outcome.task_ids == ()
