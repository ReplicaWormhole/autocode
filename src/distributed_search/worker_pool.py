"""Local router for workers that own disjoint task templates."""

from __future__ import annotations

from typing import Any


class LocalWorkerPool:
    """Try each isolated worker once; no worker receives another's lease."""

    def __init__(self, *workers: Any) -> None:
        self.workers = workers

    def run_next(self) -> Any | None:
        for worker in self.workers:
            outcome = worker.run_next()
            if outcome is not None:
                return outcome
        return None
