from __future__ import annotations

import json

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from distributed_search.canonical import canonicalize_task
from distributed_search.models import TaskSpec


@st.composite
def task_specs(draw: st.DrawFn) -> TaskSpec:
    start = draw(st.integers(min_value=0, max_value=255))
    stop = draw(st.integers(min_value=start + 1, max_value=256))
    return TaskSpec(
        task_template_id="toy_binary_self_dual_code_search",
        candidate_start=start,
        candidate_stop=stop,
        max_wall_time_seconds=draw(st.integers(min_value=1, max_value=60)),
        rationale=draw(st.text(min_size=1, max_size=40)),
    )


@given(task_specs())
def test_canonicalization_is_idempotent(spec: TaskSpec) -> None:
    first = canonicalize_task(spec)
    reparsed = TaskSpec.model_validate_json(first.canonical_json)
    second = canonicalize_task(reparsed)
    assert second == first


@given(task_specs())
def test_json_field_order_does_not_change_task_identity(spec: TaskSpec) -> None:
    payload = spec.model_dump(mode="json")
    reverse_order_json = json.dumps(dict(reversed(list(payload.items()))))
    reordered = canonicalize_task(TaskSpec.model_validate_json(reverse_order_json))
    assert reordered.task_id == canonicalize_task(spec).task_id


def test_semantically_changed_interval_changes_task_identity() -> None:
    first = TaskSpec(
        task_template_id="toy_binary_self_dual_code_search",
        candidate_start=0,
        candidate_stop=20,
        rationale="bounded test",
    )
    second = TaskSpec(
        task_template_id="toy_binary_self_dual_code_search",
        candidate_start=1,
        candidate_stop=20,
        rationale="bounded test",
    )
    assert canonicalize_task(first).task_id != canonicalize_task(second).task_id


def test_invalid_interval_is_rejected() -> None:
    with pytest.raises(ValidationError, match="candidate_start must be less"):
        TaskSpec(
            task_template_id="toy_binary_self_dual_code_search",
            candidate_start=4,
            candidate_stop=4,
            rationale="bad interval",
        )


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError, match="extra_forbidden"):
        TaskSpec.model_validate(
            {
                "task_template_id": "toy_binary_self_dual_code_search",
                "candidate_start": 0,
                "candidate_stop": 10,
                "rationale": "bad extra",
                "unbounded_shell_command": "rm -rf /",
            }
        )
