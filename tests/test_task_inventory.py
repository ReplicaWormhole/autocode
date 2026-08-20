from __future__ import annotations

from distributed_search.canonical import canonicalize_task
from distributed_search.ledger import EvidenceLedger
from distributed_search.models import TaskSpec


def test_task_inventory_is_ordered_and_does_not_expose_canonical_contents(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    first = ledger.submit_task(
        canonicalize_task(
            TaskSpec(
                task_template_id="toy_binary_self_dual_code_search",
                candidate_start=0,
                candidate_stop=1,
                rationale="first",
            )
        )
    )
    second = ledger.submit_task(
        canonicalize_task(
            TaskSpec(
                task_template_id="toy_binary_self_dual_code_search",
                candidate_start=1,
                candidate_stop=2,
                rationale="second",
            )
        )
    )
    rows = ledger.list_tasks()
    assert {row["task_id"] for row in rows} == {first, second}
    assert rows == sorted(rows, key=lambda row: (row["created_at"], row["task_id"]))
    assert all(set(row) == {"task_id", "task_template_id", "state", "created_at"} for row in rows)
