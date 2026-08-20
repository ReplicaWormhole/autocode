from __future__ import annotations

import pytest

from distributed_search.artifacts import ArtifactIntegrityError, ArtifactStore


def test_artifact_store_is_content_addressed_and_rejects_wrong_asserted_digest(tmp_path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    digest = store.put_bytes(b"immutable bytes")
    assert store.put_bytes(b"immutable bytes") == digest
    assert store.read_bytes(digest) == b"immutable bytes"
    with pytest.raises(ArtifactIntegrityError, match="asserted digest"):
        store.put_bytes(b"immutable bytes", asserted_digest="0" * 64)


def test_artifact_store_fails_closed_when_stored_bytes_are_tampered(tmp_path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    digest = store.put_bytes(b"original")
    artifact_path = tmp_path / "artifacts" / "sha256" / digest[:2] / digest
    artifact_path.write_bytes(b"tampered")
    with pytest.raises(ArtifactIntegrityError, match="does not match"):
        store.read_bytes(digest)
