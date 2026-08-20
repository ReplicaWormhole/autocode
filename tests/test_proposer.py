from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from distributed_search.proposer import CodexShadowProposer, ProposerError, _codex_strict_schema


def valid_response() -> str:
    return json.dumps(
        {
            "schema_version": 1,
            "tasks": [
                {
                    "schema_version": 1,
                    "task_template_id": "toy_binary_self_dual_code_search",
                    "constraints": {"n": 4, "k": 2, "minimum_distance": 2},
                    "candidate_start": 0,
                    "candidate_stop": 64,
                    "max_wall_time_seconds": 10,
                    "rationale": "first bounded toy interval",
                }
            ],
        }
    )


def test_shadow_proposer_uses_read_only_schema_constrained_codex(monkeypatch) -> None:
    def fake_run(command, **_kwargs):
        output_path = command[command.index("--output-last-message") + 1]
        with open(output_path, "w", encoding="utf-8") as output:
            output.write(valid_response())
        return SimpleNamespace(returncode=0, stdout="", stderr="progress")

    monkeypatch.setattr("distributed_search.proposer.subprocess.run", fake_run)
    receipt = CodexShadowProposer(executable="fake-codex").propose({"open_intervals": [[0, 256]]})
    assert receipt.response.tasks[0].candidate_stop == 64
    assert "read-only" in receipt.command
    assert "--output-schema" in receipt.command


def test_shadow_proposer_rejects_non_schema_output(monkeypatch) -> None:
    monkeypatch.setattr(
        "distributed_search.proposer.subprocess.run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0, stdout='{"not":"a proposal"}', stderr=""
        ),
    )
    with pytest.raises(ProposerError, match="did not satisfy"):
        CodexShadowProposer(executable="fake-codex").propose({})


def test_codex_schema_requires_every_property_recursively() -> None:
    schema = _codex_strict_schema(
        {
            "type": "object",
            "properties": {
                "a": {"type": "string", "default": "x"},
                "b": {"type": "object", "properties": {"c": {"type": "integer"}}},
            },
        }
    )
    assert schema == {
        "type": "object",
        "properties": {
            "a": {"type": "string"},
            "b": {
                "type": "object",
                "properties": {"c": {"type": "integer"}},
                "required": ["c"],
                "additionalProperties": False,
            },
        },
        "required": ["a", "b"],
        "additionalProperties": False,
    }
