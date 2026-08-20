from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from distributed_search.artifacts import ArtifactStore
from distributed_search.canonical import canonicalize_task
from distributed_search.exploration_agent import (
    ExplorationAgentError,
    OpenRouterExplorationAgent,
    OpenRouterSettings,
)
from distributed_search.exploration_worker import LocalExplorationWorker
from distributed_search.ledger import EvidenceLedger
from distributed_search.models import (
    ExplorationAgentResponse,
    ExplorationTaskSpec,
    parse_task_spec,
)


def exploration_task() -> ExplorationTaskSpec:
    return ExplorationTaskSpec(
        task_template_id="exploration_synthesis_v1",
        objective="Identify bounded follow-up experiments without making a mathematical claim.",
        frontier_digest="a" * 64,
        model_profile="qwen-cheap-coder-v1",
        rationale="test the evidence-only investigation path",
    )


class FakeExplorationAgent:
    settings = SimpleNamespace(model="qwen/qwen3-8b")

    def investigate(
        self, task: ExplorationTaskSpec, frontier_bytes: bytes
    ) -> ExplorationAgentResponse:
        assert task.objective.startswith("Identify")
        assert frontier_bytes == b'{"bounded":true}'
        return ExplorationAgentResponse(
            observations=["The supplied frontier identifier is pinned."],
            hypotheses=["A small enumeration may discriminate the alternatives."],
            next_steps=["Run a deterministic bounded enumeration."],
            limitations=["No frontier contents or commands were available to this agent."],
        )


class FailingExplorationAgent:
    settings = SimpleNamespace(model="qwen/qwen3-8b")

    def investigate(
        self, _task: ExplorationTaskSpec, _frontier_bytes: bytes
    ) -> ExplorationAgentResponse:
        raise RuntimeError("provider failed")


def test_settings_read_known_variables_without_accepting_non_openrouter_endpoint(tmp_path) -> None:
    path = tmp_path / ".env"
    path.write_text(
        "ARC_MODEL_BASE_URL=https://openrouter.ai/api/v1\n"
        "ARC_MODEL_NAME=qwen/qwen3-8b\nARC_MODEL_API_KEY=not-a-real-key\n",
        encoding="utf-8",
    )
    settings = OpenRouterSettings.from_environment(path)
    assert settings.model == "qwen/qwen3-8b"
    path.write_text(
        "ARC_MODEL_BASE_URL=https://not-openrouter.invalid/v1\n"
        "ARC_MODEL_NAME=qwen/qwen3-8b\nARC_MODEL_API_KEY=not-a-real-key\n",
        encoding="utf-8",
    )
    with pytest.raises(ExplorationAgentError, match="OpenRouter"):
        OpenRouterSettings.from_environment(path)


def test_exploration_task_has_a_stable_identity_and_rejects_duplicate_outputs() -> None:
    task = exploration_task()
    assert parse_task_spec(canonicalize_task(task).canonical_json) == task
    duplicate_payload = task.model_dump()
    duplicate_payload["allowed_outputs"] = ("observations", "observations")
    with pytest.raises(ValidationError, match="duplicates"):
        ExplorationTaskSpec(**duplicate_payload)


def test_exploration_worker_records_evidence_but_cannot_create_a_claim(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    artifacts = ArtifactStore(tmp_path / "artifacts")
    frontier_digest = artifacts.put_bytes(b'{"bounded":true}')
    task = exploration_task().model_copy(update={"frontier_digest": frontier_digest})
    task_id = ledger.submit_task(canonicalize_task(task))
    worker = LocalExplorationWorker(
        ledger,
        artifacts,
        FakeExplorationAgent(),  # type: ignore[arg-type]
        "fake-exploration-worker",
    )
    outcome = worker.run_next(now=100.0)
    assert outcome is not None
    assert outcome.task_id == task_id
    assert ledger.task_state(task_id) == "INCONCLUSIVE"
    with ledger._connection() as connection:
        claims = connection.execute("SELECT COUNT(*) AS count FROM claims").fetchone()["count"]
        verifier = connection.execute(
            "SELECT outcome, tier FROM verifications WHERE verification_id = ?",
            (outcome.verification_id,),
        ).fetchone()
    assert claims == 0
    assert verifier["outcome"] == "INCONCLUSIVE"
    assert verifier["tier"] == "exploratory"


def test_toy_and_exploration_workers_do_not_lease_each_others_tasks(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    exploration_id = ledger.submit_task(canonicalize_task(exploration_task()))
    lease = ledger.lease_next(
        "toy-worker", 10, now=100.0, task_template_ids={"toy_binary_self_dual_code_search"}
    )
    assert lease is None
    assert ledger.task_state(exploration_id) == "QUEUED"


def test_provider_failure_is_recorded_as_inconclusive_not_left_leased(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    artifacts = ArtifactStore(tmp_path / "artifacts")
    task = exploration_task().model_copy(
        update={"frontier_digest": artifacts.put_bytes(b'{"bounded":true}')}
    )
    task_id = ledger.submit_task(canonicalize_task(task))
    outcome = LocalExplorationWorker(
        ledger, artifacts, FailingExplorationAgent(), "failing-worker"
    ).run_next()
    assert outcome is not None
    assert ledger.task_state(task_id) == "INCONCLUSIVE"


def test_agent_rejects_a_task_whose_cost_cap_cannot_cover_its_declared_output() -> None:
    agent = OpenRouterExplorationAgent(
        OpenRouterSettings("https://openrouter.ai/api/v1", "qwen/qwen3-8b", "not-a-real-key")
    )
    task = exploration_task().model_copy(update={"max_cost_usd": 0.000001})
    with pytest.raises(ExplorationAgentError, match="cost cap"):
        agent.investigate(task, b'{"bounded":true}')
