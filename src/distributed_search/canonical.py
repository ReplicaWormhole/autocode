"""Canonical task serialization and stable identities."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from .models import SupportedTaskSpec


@dataclass(frozen=True, slots=True)
class CanonicalTask:
    """A validated task with immutable canonical bytes and SHA-256 identity."""

    spec: SupportedTaskSpec
    canonical_json: str
    task_id: str


def canonicalize_task(spec: SupportedTaskSpec) -> CanonicalTask:
    """Return the deterministic canonical representation of ``spec``.

    Preconditions: ``spec`` is a validated ``TaskSpec``.  Postconditions: equal
    specifications produce equal canonical JSON and IDs; the returned digest is
    exactly SHA-256 over UTF-8 canonical JSON.
    """
    canonical_json = json.dumps(
        spec.model_dump(mode="json"),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    task_id = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    return CanonicalTask(spec=spec, canonical_json=canonical_json, task_id=task_id)
