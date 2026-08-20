from __future__ import annotations

import pytest

from distributed_search.protocol_model import check_protocol_safety


def test_bounded_protocol_model_exhaustively_preserves_lease_and_promotion_safety() -> None:
    report = check_protocol_safety(3)
    assert report.valid
    assert report.reachable_states > 1
    assert report.transitions_checked >= report.reachable_states


def test_protocol_model_rejects_unbounded_task_cardinality() -> None:
    with pytest.raises(ValueError, match="one to three"):
        check_protocol_safety(4)
