"""Bounded exhaustive model check for the lease/run/verification protocol.

This checks the abstract transition system, not SQLite, artifact storage, Docker,
or wall-clock implementation. Those remain covered by integration/property tests.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

TaskState = Literal["QUEUED", "LEASED", "SUBMITTED", "VERIFIED", "FAILED", "INCONCLUSIVE"]


@dataclass(frozen=True, slots=True)
class ProtocolState:
    tasks: tuple[TaskState, ...]
    active_leases: tuple[int, ...]
    run_counts: tuple[int, ...]
    claims: tuple[bool, ...]


@dataclass(frozen=True, slots=True)
class ProtocolCheck:
    task_count: int
    reachable_states: int
    transitions_checked: int
    valid: bool
    violations: tuple[str, ...]


def check_protocol_safety(task_count: int = 2) -> ProtocolCheck:
    """Exhaustively explore all valid transitions for a small fixed task count."""
    if not 1 <= task_count <= 3:
        raise ValueError("model checker supports one to three tasks")
    initial = ProtocolState(
        tasks=("QUEUED",) * task_count,
        active_leases=(0,) * task_count,
        run_counts=(0,) * task_count,
        claims=(False,) * task_count,
    )
    queue = deque([initial])
    seen = {initial}
    violations: set[str] = set()
    transitions_checked = 0
    while queue:
        state = queue.popleft()
        violations.update(_invariant_violations(state))
        for successor in _successors(state):
            transitions_checked += 1
            violations.update(_invariant_violations(successor))
            if successor not in seen:
                seen.add(successor)
                queue.append(successor)
    return ProtocolCheck(
        task_count,
        len(seen),
        transitions_checked,
        not violations,
        tuple(sorted(violations)),
    )


def _successors(state: ProtocolState) -> tuple[ProtocolState, ...]:
    """The specification's allowed transitions; rejected operations have no successor."""
    next_states: list[ProtocolState] = []
    for index, task_state in enumerate(state.tasks):
        if task_state == "QUEUED":
            next_states.append(_replace(state, index, task="LEASED", leases=1))
        elif task_state == "LEASED":
            next_states.append(_replace(state, index, task="QUEUED", leases=0))
            next_states.append(_replace(state, index, task="SUBMITTED", leases=0, runs=1))
        elif task_state == "SUBMITTED":
            next_states.extend(
                (
                    _replace(state, index, task="VERIFIED"),
                    _replace(state, index, task="FAILED"),
                    _replace(state, index, task="INCONCLUSIVE"),
                )
            )
        elif task_state == "VERIFIED" and not state.claims[index]:
            next_states.append(_replace(state, index, claim=True))
    return tuple(next_states)


def _replace(
    state: ProtocolState,
    index: int,
    *,
    task: TaskState | None = None,
    leases: int | None = None,
    runs: int | None = None,
    claim: bool | None = None,
) -> ProtocolState:
    tasks, active_leases, run_counts, claims = (
        list(state.tasks),
        list(state.active_leases),
        list(state.run_counts),
        list(state.claims),
    )
    if task is not None:
        tasks[index] = task
    if leases is not None:
        active_leases[index] = leases
    if runs is not None:
        run_counts[index] = runs
    if claim is not None:
        claims[index] = claim
    return ProtocolState(tuple(tasks), tuple(active_leases), tuple(run_counts), tuple(claims))


def _invariant_violations(state: ProtocolState) -> tuple[str, ...]:
    violations: list[str] = []
    for task, leases, runs, claim in zip(
        state.tasks, state.active_leases, state.run_counts, state.claims, strict=True
    ):
        if leases not in {0, 1}:
            violations.append("a task has more than one active lease")
        if (task == "LEASED") != (leases == 1):
            violations.append("task lease state disagrees with active lease count")
        if task in {"SUBMITTED", "VERIFIED", "FAILED", "INCONCLUSIVE"} and runs != 1:
            violations.append("terminal/submitted task does not have exactly one run")
        if task in {"QUEUED", "LEASED"} and runs != 0:
            violations.append("unsubmitted task has a run")
        if claim and task != "VERIFIED":
            violations.append("claim exists without a passing exact verification")
    return tuple(violations)
