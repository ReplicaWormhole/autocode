"""Pure in-memory reference model for task/lease safety properties.

This model deliberately has no SQLite, filesystem, wall clock, worker process,
or artifact behavior.  It is the executable contract against which the durable
ledger's submit/lease/expiry state transitions are compared.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ReferenceLease:
    task_id: str
    token: str
    worker_id: str
    expires_at: float


class ReferenceTaskLedger:
    """Small deterministic model with the no-two-active-leases invariant."""

    def __init__(self) -> None:
        self._states: dict[str, str] = {}
        self._created_order: list[str] = []
        self._active_leases: dict[str, ReferenceLease] = {}
        self._counter = 0

    def submit(self, task_id: str) -> None:
        """Idempotently add a queued logical task."""
        if task_id not in self._states:
            self._states[task_id] = "QUEUED"
            self._created_order.append(task_id)

    def recover_expired(self, now: float) -> int:
        """Return every expired leased task to the queue."""
        expired_ids = [
            task_id for task_id, lease in self._active_leases.items() if lease.expires_at <= now
        ]
        for task_id in expired_ids:
            del self._active_leases[task_id]
            self._states[task_id] = "QUEUED"
        return len(expired_ids)

    def lease_next(
        self, worker_id: str, duration_seconds: int, now: float
    ) -> ReferenceLease | None:
        """Select the earliest queued task after safely expiring old leases."""
        self.recover_expired(now)
        next_task = next(
            (task_id for task_id in self._created_order if self._states[task_id] == "QUEUED"), None
        )
        if next_task is None:
            return None
        self._counter += 1
        lease = ReferenceLease(
            next_task,
            f"reference-lease-{self._counter}",
            worker_id,
            now + duration_seconds,
        )
        self._active_leases[next_task] = lease
        self._states[next_task] = "LEASED"
        return lease

    def state(self, task_id: str) -> str:
        return self._states[task_id]

    @property
    def active_lease_count(self) -> int:
        return len(self._active_leases)
