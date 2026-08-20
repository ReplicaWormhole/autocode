"""Finite, exact toy binary-code search used to validate the worker pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from .models import CandidateArtifact, TaskSpec


def binary_dot(left: int, right: int) -> int:
    """Return the standard binary inner product of two four-bit vectors."""
    return (left & right).bit_count() % 2


def is_valid_generator_pair(rows: tuple[int, int]) -> bool:
    """Check a binary self-dual [4, 2, 2] generator pair exactly.

    For two rows, linear independence is exactly that both rows are nonzero and
    distinct.  Self-orthogonality plus dimension two in length four then gives
    self-duality.  The four generated words make the minimum-distance check
    exhaustive.
    """
    first, second = rows
    if first == 0 or second == 0 or first == second:
        return False
    if binary_dot(first, first) or binary_dot(second, second) or binary_dot(first, second):
        return False
    codewords = (0, first, second, first ^ second)
    return min(word.bit_count() for word in codewords if word != 0) >= 2


def candidate_from_index(index: int) -> tuple[int, int]:
    """Decode one of the 256 ordered two-row four-bit matrices."""
    if not 0 <= index < 256:
        raise ValueError("toy candidate index must be in [0, 256)")
    return index // 16, index % 16


@dataclass(frozen=True, slots=True)
class ToySearchResult:
    searched_start: int
    searched_stop: int
    candidate: CandidateArtifact | None


def execute_toy_search(task_id: str, spec: TaskSpec) -> ToySearchResult:
    """Exhaustively search the task's declared interval in deterministic order."""
    if spec.task_template_id != "toy_binary_self_dual_code_search":
        raise ValueError("the toy executor rejects non-toy task templates")
    for index in range(spec.candidate_start, spec.candidate_stop):
        rows = candidate_from_index(index)
        if is_valid_generator_pair(rows):
            return ToySearchResult(
                searched_start=spec.candidate_start,
                searched_stop=spec.candidate_stop,
                candidate=CandidateArtifact(task_id=task_id, generator_rows=rows),
            )
    return ToySearchResult(spec.candidate_start, spec.candidate_stop, None)


def verify_toy_result(task_id: str, spec: TaskSpec, result: ToySearchResult) -> tuple[bool, str]:
    """Independently re-enumerate the bounded region and validate the artifact."""
    if result.searched_start != spec.candidate_start or result.searched_stop != spec.candidate_stop:
        return False, "reported search interval differs from task specification"
    independently_found = execute_toy_search(task_id, spec).candidate
    if result.candidate != independently_found:
        return False, "worker result differs from independent exhaustive enumeration"
    if result.candidate is not None and not is_valid_generator_pair(
        result.candidate.generator_rows
    ):
        return False, "candidate fails binary-code verifier"
    return True, "independent exhaustive verifier reproduced the bounded result"
