"""Immutable, content-addressed local artifact storage."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path


class ArtifactIntegrityError(ValueError):
    """Raised when bytes do not match their asserted content digest."""


class ArtifactStore:
    """Store bytes once under SHA-256 without overwriting existing artifacts."""

    def __init__(self, root: Path) -> None:
        self.root = root

    @staticmethod
    def digest(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def put_bytes(self, data: bytes, asserted_digest: str | None = None) -> str:
        """Atomically persist ``data`` and return its SHA-256 digest.

        Postcondition: the returned path contains exactly ``data`` unless an
        existing path with the same digest already contains the same bytes.
        """
        digest = self.digest(data)
        if asserted_digest is not None and asserted_digest != digest:
            raise ArtifactIntegrityError("asserted digest does not match artifact bytes")
        destination = self.root / "sha256" / digest[:2] / digest
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if destination.read_bytes() != data:
                raise ArtifactIntegrityError("existing artifact bytes disagree with its digest")
            return digest
        descriptor, temporary_name = tempfile.mkstemp(prefix=f".{digest}.", dir=destination.parent)
        try:
            with os.fdopen(descriptor, "wb") as temporary:
                temporary.write(data)
                temporary.flush()
                os.fsync(temporary.fileno())
            try:
                os.link(temporary_name, destination)
            except FileExistsError:
                if destination.read_bytes() != data:
                    raise ArtifactIntegrityError("racing artifact writer produced mismatched bytes")
            finally:
                Path(temporary_name).unlink(missing_ok=True)
        except BaseException:
            Path(temporary_name).unlink(missing_ok=True)
            raise
        return digest

    def read_bytes(self, digest: str) -> bytes:
        """Read and re-hash an artifact, failing closed on corruption."""
        path = self.root / "sha256" / digest[:2] / digest
        data = path.read_bytes()
        if self.digest(data) != digest:
            raise ArtifactIntegrityError("stored artifact does not match requested digest")
        return data
