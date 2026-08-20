"""Deterministic release benchmarks for the initial binary-code search domain."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from .computation_verifier import verify_computation
from .models import ComputationTaskSpec, TaskSpec
from .toy_code import execute_toy_search, verify_toy_result


@dataclass(frozen=True, slots=True)
class ToyBenchmarkCase:
    name: str
    candidate_start: int
    candidate_stop: int
    expected_rows: tuple[int, int] | None


@dataclass(frozen=True, slots=True)
class ToyBenchmarkOutcome:
    name: str
    passed: bool
    observed_rows: tuple[int, int] | None
    verifier_message: str


TOY_BENCHMARKS = (
    ToyBenchmarkCase("empty-before-first-candidate", 0, 60, None),
    ToyBenchmarkCase("first-candidate-only", 60, 61, (3, 12)),
    ToyBenchmarkCase("full-search", 0, 256, (3, 12)),
)


def run_toy_benchmarks() -> tuple[ToyBenchmarkOutcome, ...]:
    """Run known candidate/no-candidate intervals through executor and verifier."""
    outcomes: list[ToyBenchmarkOutcome] = []
    for case in TOY_BENCHMARKS:
        spec = TaskSpec(
            task_template_id="toy_binary_self_dual_code_search",
            candidate_start=case.candidate_start,
            candidate_stop=case.candidate_stop,
            rationale=f"release benchmark: {case.name}",
        )
        task_id = hashlib.sha256(case.name.encode("utf-8")).hexdigest()
        result = execute_toy_search(task_id, spec)
        observed = None if result.candidate is None else result.candidate.generator_rows
        replayed, message = verify_toy_result(task_id, spec, result)
        outcomes.append(
            ToyBenchmarkOutcome(
                case.name,
                replayed and observed == case.expected_rows,
                observed,
                message,
            )
        )
    return tuple(outcomes)


def run_binary_code_benchmarks() -> tuple[ToyBenchmarkOutcome, ...]:
    """Run an E8 Type-II positive control and a near-miss negative control."""
    task = ComputationTaskSpec(
        task_template_id="docker_python_computation_v1",
        objective="release benchmark",
        frontier_digest="0" * 64,
        expected_output_files=("result.json",),
        verification_profile="binary_linear_code_generator_v1",
        model_profile="qwen-cheap-coder-v1",
        rationale="independent E8 verifier release benchmark",
    )
    frontier = b'{"n":8,"k":4,"minimum_distance":4,"self_dual":true,"doubly_even":true}'
    cases = (
        ("extended-hamming-e8", b'{"generator_rows":[240,204,170,255]}', "PASSED"),
        ("e8-near-miss", b'{"generator_rows":[240,204,170,254]}', "FAILED"),
    )
    outcomes: list[ToyBenchmarkOutcome] = []
    for name, result, expected_outcome in cases:
        verification = verify_computation(task, frontier, {"result.json": result})
        outcomes.append(
            ToyBenchmarkOutcome(
                name,
                verification.outcome == expected_outcome,
                None,
                str(verification.details.get("reason", verification.outcome)),
            )
        )
    return tuple(outcomes)
