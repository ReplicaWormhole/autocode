from __future__ import annotations

from distributed_search.artifacts import ArtifactStore
from distributed_search.canonical import canonicalize_task
from distributed_search.ledger import EvidenceLedger
from distributed_search.models import TaskSpec
from distributed_search.toy_code import ToySearchResult, execute_toy_search, verify_toy_result
from distributed_search.worker import LocalToyWorker


def full_toy_task() -> TaskSpec:
    return TaskSpec(
        task_template_id="toy_binary_self_dual_code_search",
        candidate_start=0,
        candidate_stop=256,
        rationale="find the known toy code",
    )


def test_toy_worker_executes_and_verifies_one_bounded_task(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    artifacts = ArtifactStore(tmp_path / "artifacts")
    canonical = canonicalize_task(full_toy_task())
    ledger.submit_task(canonical)
    outcome = LocalToyWorker(ledger, artifacts, "local-test-worker").run_next(now=100.0)
    assert outcome is not None
    assert outcome.verifier_passed
    assert ledger.task_state(canonical.task_id) == "VERIFIED"
    audit = ledger.export_task(canonical.task_id)
    canonical_spec = audit["canonical_spec"]
    runs = audit["runs"]
    assert isinstance(canonical_spec, dict)
    assert isinstance(runs, list)
    assert canonical_spec["task_template_id"] == "toy_binary_self_dual_code_search"
    assert len(runs) == 1


def test_toy_verifier_rejects_worker_result_from_another_interval() -> None:
    spec = full_toy_task()
    good = execute_toy_search("f" * 64, spec)
    tampered = ToySearchResult(1, 256, good.candidate)
    passed, _ = verify_toy_result("f" * 64, spec, tampered)
    assert not passed


def test_worker_has_no_task_after_consuming_the_only_toy_task(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    artifacts = ArtifactStore(tmp_path / "artifacts")
    ledger.submit_task(canonicalize_task(full_toy_task()))
    worker = LocalToyWorker(ledger, artifacts, "local-test-worker")
    assert worker.run_next(now=100.0) is not None
    assert worker.run_next(now=101.0) is None
