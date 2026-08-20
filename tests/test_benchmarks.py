from __future__ import annotations

from distributed_search.benchmarks import (
    TOY_BENCHMARKS,
    run_binary_code_benchmarks,
    run_toy_benchmarks,
)


def test_toy_release_benchmarks_cover_candidate_and_no_candidate_intervals() -> None:
    outcomes = run_toy_benchmarks()
    assert len(outcomes) == len(TOY_BENCHMARKS)
    assert all(outcome.passed for outcome in outcomes)
    by_name = {outcome.name: outcome for outcome in outcomes}
    assert by_name["empty-before-first-candidate"].observed_rows is None
    assert by_name["first-candidate-only"].observed_rows == (3, 12)


def test_e8_benchmark_has_positive_and_negative_semantic_controls() -> None:
    outcomes = {outcome.name: outcome for outcome in run_binary_code_benchmarks()}
    assert outcomes["extended-hamming-e8"].passed
    assert outcomes["e8-near-miss"].passed
