from __future__ import annotations

from argparse import Namespace

from distributed_search.cli import _prepare_exploration
from distributed_search.models import ExplorationTaskSpec


def test_prepare_exploration_stores_frontier_and_writes_unsubmitted_task(tmp_path) -> None:
    frontier = tmp_path / "frontier.json"
    frontier.write_text('{"question":"bounded test"}', encoding="utf-8")
    output = tmp_path / "task.json"
    _prepare_exploration(
        Namespace(
            frontier=frontier,
            artifacts=tmp_path / "artifacts",
            objective="Find a bounded follow-up without claiming a theorem.",
            rationale="test task preparation",
            output=output,
        )
    )
    task = ExplorationTaskSpec.model_validate_json(output.read_text(encoding="utf-8"))
    assert task.frontier_digest != ""
    assert not (tmp_path / "ledger.sqlite").exists()
