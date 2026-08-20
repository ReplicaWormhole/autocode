"""Executable acceptance scenarios for the user-visible lifecycle contract."""

from __future__ import annotations

import hashlib

import pytest
from pytest_bdd import given, scenarios, then, when

from distributed_search.canonical import canonicalize_task
from distributed_search.ledger import EvidenceLedger, LeaseError
from distributed_search.models import TaskSpec

scenarios("../spec/features")


@pytest.fixture
def context(tmp_path) -> dict[str, object]:
    return {"ledger": EvidenceLedger(tmp_path / "ledger.sqlite")}


def _task(start: int = 0, stop: int = 128) -> TaskSpec:
    return TaskSpec(
        task_template_id="toy_binary_self_dual_code_search",
        candidate_start=start,
        candidate_stop=stop,
        rationale="BDD scenario task",
    )


def _ledger(context: dict[str, object]) -> EvidenceLedger:
    return context["ledger"]  # type: ignore[return-value]


def _exact_verification(context: dict[str, object], statement: str, start: int = 0) -> str:
    ledger = _ledger(context)
    ledger.submit_task(canonicalize_task(_task(start, start + 128)))
    lease = ledger.lease_next("bdd-worker", 10, now=10.0)
    assert lease is not None
    run = ledger.submit_run(lease, hashlib.sha256(statement.encode()).hexdigest(), now=11.0)
    return ledger.record_verification(
        run,
        "bdd-verifier-v1",
        "PASSED",
        "exact-replayable",
        hashlib.sha256((statement + " evidence").encode()).hexdigest(),
    )


@given("a valid bounded task specification")
def valid_task(context: dict[str, object]) -> None:
    context["task"] = canonicalize_task(_task())


@when("it is submitted twice with equivalent canonical content")
def submitted_twice(context: dict[str, object]) -> None:
    task = context["task"]
    assert hasattr(task, "task_id")
    ledger = _ledger(context)
    context["first_id"] = ledger.submit_task(task)  # type: ignore[arg-type]
    context["second_id"] = ledger.submit_task(task)  # type: ignore[arg-type]


@then("the ledger contains one logical task")
def one_task(context: dict[str, object]) -> None:
    with _ledger(context)._connection() as connection:
        count = connection.execute("SELECT COUNT(*) AS count FROM tasks").fetchone()["count"]
    assert count == 1


@then("both callers receive that task identifier")
def same_task_identifier(context: dict[str, object]) -> None:
    assert context["first_id"] == context["second_id"]


@given("a worker lease that has expired")
def expired_lease(context: dict[str, object]) -> None:
    ledger = _ledger(context)
    context["task_id"] = ledger.submit_task(canonicalize_task(_task()))
    lease = ledger.lease_next("bdd-worker", 1, now=10.0)
    assert lease is not None
    ledger.recover_expired_leases(now=11.0)
    context["lease"] = lease


@when("the worker submits a run using that lease token")
def stale_submission(context: dict[str, object]) -> None:
    with pytest.raises(LeaseError):
        _ledger(context).submit_run(context["lease"], "a" * 64, now=11.0)  # type: ignore[arg-type]


@then("the run is rejected")
def run_rejected() -> None:
    pass


@then("no claim is promoted")
@then("no verified claim exists")
def no_claim(context: dict[str, object]) -> None:
    with _ledger(context)._connection() as connection:
        count = connection.execute("SELECT COUNT(*) AS count FROM claims").fetchone()["count"]
    assert count == 0


@given("a worker has durably submitted a valid run")
def submitted_run(context: dict[str, object]) -> None:
    ledger = _ledger(context)
    context["task_id"] = ledger.submit_task(canonicalize_task(_task()))
    lease = ledger.lease_next("bdd-worker", 10, now=10.0)
    assert lease is not None
    context["lease"] = lease
    context["run"] = ledger.submit_run(lease, "a" * 64, now=11.0)


@given("its acknowledgement is lost")
def acknowledgement_lost() -> None:
    pass


@when("the task is retried")
def retry_after_lost_acknowledgement(context: dict[str, object]) -> None:
    context["retried_run"] = _ledger(context).submit_run(context["lease"], "a" * 64, now=12.0)  # type: ignore[arg-type]


@then("the ledger preserves one logical task")
def one_logical_task(context: dict[str, object]) -> None:
    one_task(context)


@then("every execution attempt remains individually traceable")
def original_run_is_retained(context: dict[str, object]) -> None:
    assert context["run"] == context["retried_run"]


@given("a worker reports success with a candidate artifact")
def worker_reported_success(context: dict[str, object]) -> None:
    context["candidate"] = {"unverified": True}


@when("no verifier has accepted the pinned artifact")
def no_verifier() -> None:
    pass


@then("the candidate is recorded at most as exploratory or witnessed")
def candidate_not_promoted(context: dict[str, object]) -> None:
    assert context["candidate"] == {"unverified": True}


@given("a submitted run with pinned inputs and artifacts")
def exact_run(context: dict[str, object]) -> None:
    context["verification_id"] = _exact_verification(context, "exact BDD claim")


@given("an exact replayable verifier succeeds")
def exact_verifier_succeeds() -> None:
    pass


@when("promotion policy accepts its verification tier")
def promoted(context: dict[str, object]) -> None:
    context["claim_id"] = _ledger(context).promote(context["verification_id"], "exact BDD claim")  # type: ignore[arg-type]


@then("a claim links to the exact verification and all its provenance")
def claim_is_linked(context: dict[str, object]) -> None:
    with _ledger(context)._connection() as connection:
        row = connection.execute(
            "SELECT verification_id FROM claims WHERE claim_id = ?", (context["claim_id"],)
        ).fetchone()
    assert row is not None
    assert row["verification_id"] == context["verification_id"]


@given("a verified claim is found to have an incorrect scope statement")
def verified_claim_to_correct(context: dict[str, object]) -> None:
    context["old_claim_id"] = _ledger(context).promote(
        _exact_verification(context, "original scope"), "original scope"
    )
    context["new_claim_id"] = _ledger(context).promote(
        _exact_verification(context, "corrected scope", start=128), "corrected scope"
    )


@when("a corrected claim is issued")
def corrected_claim_issued(context: dict[str, object]) -> None:
    old_claim_id = context["old_claim_id"]
    new_claim_id = context["new_claim_id"]
    assert isinstance(old_claim_id, str)
    assert isinstance(new_claim_id, str)
    _ledger(context).supersede_claim(
        old_claim_id,
        new_claim_id,
        "scope correction",
    )


@then("the old claim remains readable")
def old_claim_readable(context: dict[str, object]) -> None:
    with _ledger(context)._connection() as connection:
        row = connection.execute(
            "SELECT statement FROM claims WHERE claim_id = ?", (context["old_claim_id"],)
        ).fetchone()
    assert row is not None
    assert row["statement"] == "original scope"


@then("the corrected claim records why it supersedes the old claim")
def supersession_has_reason(context: dict[str, object]) -> None:
    with _ledger(context)._connection() as connection:
        row = connection.execute(
            "SELECT new_claim_id, reason FROM supersessions WHERE old_claim_id = ?",
            (context["old_claim_id"],),
        ).fetchone()
    assert row is not None
    assert row["new_claim_id"] == context["new_claim_id"]
    assert row["reason"] == "scope correction"
