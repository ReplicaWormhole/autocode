from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given
from hypothesis import strategies as st

from distributed_search.canonical import canonicalize_task
from distributed_search.ledger import EvidenceLedger, LeaseError, PromotionError
from distributed_search.models import TaskSpec
from distributed_search.reference import ReferenceTaskLedger


def task(start: int = 0, stop: int = 256) -> TaskSpec:
    return TaskSpec(
        task_template_id="toy_binary_self_dual_code_search",
        candidate_start=start,
        candidate_stop=stop,
        rationale="ledger test",
    )


def test_submission_is_idempotent_and_one_lease_is_issued(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    canonical = canonicalize_task(task())
    assert ledger.submit_task(canonical) == canonical.task_id
    assert ledger.submit_task(canonical) == canonical.task_id
    first = ledger.lease_next("worker-a", 10, now=100.0)
    assert first is not None
    assert ledger.lease_next("worker-b", 10, now=100.0) is None
    assert ledger.task_state(canonical.task_id) == "LEASED"


def test_stale_lease_cannot_submit_run(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    task_id = ledger.submit_task(canonicalize_task(task()))
    lease = ledger.lease_next("worker-a", 1, now=100.0)
    assert lease is not None
    ledger.recover_expired_leases(now=101.0)
    with pytest.raises(LeaseError):
        ledger.submit_run(lease, "a" * 64, now=101.0)
    assert ledger.task_state(task_id) == "QUEUED"


def test_worker_termination_is_recovered_as_a_new_traceable_lease(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    task_id = ledger.submit_task(canonicalize_task(task()))
    interrupted = ledger.lease_next("worker-a", 1, now=100.0)
    assert interrupted is not None
    assert ledger.recover_expired_leases(now=101.0) == 1
    retried = ledger.lease_next("worker-b", 10, now=101.0)
    assert retried is not None
    assert retried.task_id == task_id
    assert retried.token != interrupted.token


def test_inconclusive_verification_cannot_be_promoted(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    ledger.submit_task(canonicalize_task(task()))
    lease = ledger.lease_next("worker-a", 10, now=100.0)
    assert lease is not None
    run = ledger.submit_run(lease, "a" * 64, now=101.0)
    timeout = ledger.record_verification(
        run, "timed-out-verifier", "INCONCLUSIVE", "exploratory", "b" * 64
    )
    with pytest.raises(PromotionError):
        ledger.promote(timeout, "a timeout is not a claim")


def test_promotion_requires_exact_replayable_passing_verification(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    task_id = ledger.submit_task(canonicalize_task(task()))
    lease = ledger.lease_next("worker-a", 10, now=100.0)
    assert lease is not None
    run = ledger.submit_run(lease, "a" * 64, now=101.0)
    weak = ledger.record_verification(run, "v1", "PASSED", "witnessed", "b" * 64)
    with pytest.raises(PromotionError):
        ledger.promote(weak, "too weak")
    assert ledger.task_state(task_id) == "VERIFIED"


def test_shadow_proposal_receipt_never_creates_a_task(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    proposal_id = ledger.record_proposal(
        "codex-exec",
        "a" * 64,
        ["codex", "exec", "--sandbox", "read-only"],
        "b" * 64,
        "c" * 64,
    )
    assert len(proposal_id) == 32
    with ledger._connection() as connection:  # audit the no-side-effect contract
        task_count = connection.execute("SELECT COUNT(*) AS count FROM tasks").fetchone()["count"]
        proposal_count = connection.execute("SELECT COUNT(*) AS count FROM proposals").fetchone()[
            "count"
        ]
    assert task_count == 0
    assert proposal_count == 1


@given(st.lists(st.integers(min_value=1, max_value=20), min_size=1, max_size=20))
def test_sqlite_lease_transitions_match_the_pure_reference_model(durations: list[int]) -> None:
    with TemporaryDirectory() as temporary_directory:
        ledger = EvidenceLedger(Path(temporary_directory) / "ledger.sqlite")
        reference = ReferenceTaskLedger()
        first_id = canonicalize_task(task(0, 128)).task_id
        second_id = canonicalize_task(task(128, 256)).task_id
        for task_id, canonical in (
            (first_id, canonicalize_task(task(0, 128))),
            (second_id, canonicalize_task(task(128, 256))),
        ):
            reference.submit(task_id)
            ledger.submit_task(canonical)
        now = 0.0
        for duration in durations:
            reference_lease = reference.lease_next("worker", duration, now)
            sqlite_lease = ledger.lease_next("worker", duration, now=now)
            assert (reference_lease is None) == (sqlite_lease is None)
            if reference_lease is not None and sqlite_lease is not None:
                assert reference_lease.task_id == sqlite_lease.task_id
            now += duration
            assert ledger.recover_expired_leases(now=now) == reference.recover_expired(now)
            for task_id in (first_id, second_id):
                assert ledger.task_state(task_id) == reference.state(task_id)
            with ledger._connection() as connection:  # independent durable invariant query
                active_count = connection.execute(
                    "SELECT COUNT(*) AS count FROM leases WHERE status = 'ACTIVE'"
                ).fetchone()["count"]
            assert active_count == reference.active_lease_count


@given(st.lists(st.integers(min_value=1, max_value=20), min_size=1, max_size=20))
def test_lease_recovery_never_creates_two_active_leases(durations: list[int]) -> None:
    with TemporaryDirectory() as temporary_directory:
        ledger = EvidenceLedger(Path(temporary_directory) / "ledger.sqlite")
        ledger.submit_task(canonicalize_task(task()))
        now = 0.0
        for duration in durations:
            ledger.lease_next("worker", duration, now=now)
            now += duration
            ledger.recover_expired_leases(now=now)
        with ledger._connection() as connection:  # white-box invariant audit
            active = connection.execute(
                "SELECT COUNT(*) AS count FROM leases WHERE status = 'ACTIVE'"
            ).fetchone()
        assert active["count"] <= 1
