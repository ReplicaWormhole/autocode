from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from distributed_search.artifacts import ArtifactStore
from distributed_search.canonical import canonicalize_task
from distributed_search.computation_agent import ComputationAgentError
from distributed_search.computation_worker import LocalComputationWorker, _nonce_challenge
from distributed_search.docker_executor import DockerRunResult
from distributed_search.ledger import EvidenceLedger
from distributed_search.models import (
    ComputationProgramResponse,
    ComputationTaskSpec,
    parse_task_spec,
)


def computation_task(frontier_digest: str = "a" * 64) -> ComputationTaskSpec:
    return ComputationTaskSpec(
        task_template_id="docker_python_computation_v1",
        objective="Count a bounded fixture and emit its result as JSON.",
        frontier_digest=frontier_digest,
        expected_output_files=("result.json",),
        model_profile="qwen-cheap-coder-v1",
        rationale="Exercise the fail-closed local computation path.",
    )


class FakeComputationAgent:
    settings = SimpleNamespace(model="qwen/qwen3-8b")

    def generate(self, task: ComputationTaskSpec, frontier: bytes) -> ComputationProgramResponse:
        assert frontier == b'{"fixture":true}'
        return ComputationProgramResponse(
            python_source="from pathlib import Path\nPath('/output/result.json').write_text('{\"value\": 7}')",
            expected_output_files=list(task.expected_output_files),
            limitations=["Fixture execution only; no scientific conclusion."],
        )


class FakeSandbox:
    def run(self, _spec, output_directory: Path) -> DockerRunResult:
        (output_directory / "result.json").write_text('{"value":7}', encoding="utf-8")
        return DockerRunResult(0, "completed", "", output_directory)


class SumAgent:
    def generate(self, task: ComputationTaskSpec, frontier: bytes) -> ComputationProgramResponse:
        assert frontier == b'{"numbers":[2,3,5]}'
        return ComputationProgramResponse(
            python_source="pass",
            expected_output_files=list(task.expected_output_files),
            limitations=["fixture only"],
        )


class SumSandbox:
    def run(self, _spec, output_directory: Path) -> DockerRunResult:
        (output_directory / "result.json").write_text('{"sum":10}', encoding="utf-8")
        return DockerRunResult(0, "", "", output_directory)


N24_PACKED_FIRST_FRONTIER = (
    b'{"doubly_even":true,"family":"n24_cyclic_degree11_endpoint_one_weight7_packed_order_v1",'
    b'"k":12,"minimum_distance":8,"n":24,"self_dual":true}'
)
N24_PACKED_FIRST_ROWS = [
    8391395,
    8394182,
    8399756,
    8410904,
    8433200,
    8477792,
    8566976,
    8745344,
    9102080,
    9815552,
    11242496,
    14096384,
]
N16_NONCE_FRONTIER = (
    b'{"doubly_even":true,"family":"n16_block_circulant_4x4_pairs_v1",'
    b'"k":8,"minimum_distance":4,"n":16,"self_dual":true}'
)
N16_FOURBLOCK_NONCE_FRONTIER = (
    b'{"doubly_even":true,"family":"n16_fourblock_circulant_4x4_v1",'
    b'"k":8,"minimum_distance":4,"n":16,"self_dual":true}'
)
N24_SINGLE_CIRCULANT_NONCE_FRONTIER = (
    b'{"doubly_even":true,"family":"n24_single_12x12_circulant_G_I_A_v1",'
    b'"k":12,"minimum_distance":8,"n":24,"self_dual":true}'
)


class N24PackedFirstAgent:
    def generate(self, task: ComputationTaskSpec, frontier: bytes) -> ComputationProgramResponse:
        assert frontier == N24_PACKED_FIRST_FRONTIER
        return ComputationProgramResponse(
            python_source="pass",
            expected_output_files=list(task.expected_output_files),
            limitations=["fixture only"],
        )


class N24PackedFirstSandbox:
    def __init__(self, rows: list[int]) -> None:
        self.rows = rows

    def run(self, _spec, output_directory: Path) -> DockerRunResult:
        (output_directory / "result.json").write_text(
            '{"generator_rows":' + str(self.rows).replace(" ", "") + "}", encoding="utf-8"
        )
        return DockerRunResult(0, "", "", output_directory)


class N24NonceInputSandbox:
    def __init__(self, source: str) -> None:
        self.source = source
        self.challenge: dict[str, object] | None = None

    def run(self, spec, output_directory: Path) -> DockerRunResult:
        self.challenge = json.loads((spec.input_directory / "challenge.json").read_text())
        assert self.challenge is not None
        (output_directory / "result.json").write_text(
            json.dumps(_nonce_fixture_result(self.challenge), separators=(",", ":")),
            encoding="utf-8",
        )
        return DockerRunResult(0, "", "", output_directory)


def _nonce_fixture_result(challenge: dict[str, object]) -> dict[str, object]:
    """Build the fixed-vector result independently from worker challenge injection."""
    from distributed_search.computation_verifier import (
        _n24_packed_polynomials,
        _replay_n24_packed_family,
    )

    replay = _replay_n24_packed_family()
    assert replay is not None
    accepted, _ = replay
    accepted_by_polynomial = {polynomial: rows for polynomial, _, rows in accepted}
    source_digest = str(challenge["source_digest"])
    nonce = bytes.fromhex(str(challenge["nonce_hex"]))
    order = sorted(
        range(252),
        key=lambda index: (
            hashlib.sha256(
                b"dcss-n24-nonce-order-v1\0"
                + nonce
                + bytes.fromhex(source_digest)
                + index.to_bytes(2, "big")
            ).digest(),
            index,
        ),
    )
    polynomials = _n24_packed_polynomials()
    position, index = next(
        (position, index)
        for position, index in enumerate(order)
        if polynomials[index] in accepted_by_polynomial
    )
    challenge_bytes = json.dumps(challenge, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return {
        "challenge_digest": hashlib.sha256(challenge_bytes).hexdigest(),
        "candidate_count": 252,
        "first_accepted_polynomial": polynomials[index],
        "first_accepted_position": position,
        "generator_rows": list(accepted_by_polynomial[polynomials[index]]),
        "source_digest": source_digest,
    }


class N16NonceInputSandbox:
    def __init__(self) -> None:
        self.challenge: dict[str, object] | None = None

    def run(self, spec, output_directory: Path) -> DockerRunResult:
        self.challenge = json.loads((spec.input_directory / "challenge.json").read_text())
        assert self.challenge is not None
        (output_directory / "result.json").write_text(
            json.dumps(_n16_nonce_fixture_result(self.challenge), separators=(",", ":")),
            encoding="utf-8",
        )
        return DockerRunResult(0, "", "", output_directory)


class N16FourblockNonceInputSandbox:
    def __init__(self) -> None:
        self.challenge: dict[str, object] | None = None

    def run(self, spec, output_directory: Path) -> DockerRunResult:
        self.challenge = json.loads((spec.input_directory / "challenge.json").read_text())
        assert self.challenge is not None
        (output_directory / "result.json").write_text(
            json.dumps(_n16_fourblock_nonce_fixture_result(self.challenge), separators=(",", ":")),
            encoding="utf-8",
        )
        return DockerRunResult(0, "", "", output_directory)


def _n16_rows(b: int, c: int) -> list[int]:
    rows: list[int] = []
    for block_row in range(2):
        for i in range(4):
            row = 1 << (4 * block_row + i)
            for block_column in range(2):
                value = b if block_row == block_column else c
                for j in range(4):
                    row |= ((value >> ((j - i) % 4)) & 1) << (8 + 4 * block_column + j)
            rows.append(row)
    return rows


def _n16_accepts(rows: list[int]) -> bool:
    basis: dict[int, int] = {}
    for row in rows:
        reduced = row
        while reduced:
            pivot = reduced.bit_length() - 1
            if pivot not in basis:
                basis[pivot] = reduced
                break
            reduced ^= basis[pivot]
    if len(basis) != 8 or any((left & right).bit_count() % 2 for left in rows for right in rows):
        return False
    spans = [0]
    for row in rows:
        spans += [word ^ row for word in spans]
    weights = [word.bit_count() for word in spans]
    return all(weight % 4 == 0 for weight in weights) and min(weights[1:]) >= 4


def _n16_nonce_fixture_result(challenge: dict[str, object]) -> dict[str, object]:
    """Independently replay the n=16 family to test worker injection and revision selection."""
    source_digest = str(challenge["source_digest"])
    nonce = bytes.fromhex(str(challenge["nonce_hex"]))
    order = sorted(
        range(256),
        key=lambda index: (
            hashlib.sha256(
                b"dcss-n16-block-circulant-nonce-order-v1\0"
                + nonce
                + bytes.fromhex(source_digest)
                + index.to_bytes(2, "big")
            ).digest(),
            index,
        ),
    )
    position, index = next(
        (position, index)
        for position, index in enumerate(order)
        if _n16_accepts(_n16_rows(index // 16, index % 16))
    )
    challenge_bytes = json.dumps(challenge, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return {
        "challenge_digest": hashlib.sha256(challenge_bytes).hexdigest(),
        "candidate_count": 256,
        "first_accepted_pair": [index // 16, index % 16],
        "first_accepted_position": position,
        "generator_rows": _n16_rows(index // 16, index % 16),
        "source_digest": source_digest,
    }


def _n16_fourblock_nonce_fixture_result(challenge: dict[str, object]) -> dict[str, object]:
    """Replay the separate four-block profile for challenge-injection coverage."""
    from distributed_search.computation_verifier import _replay_n16_fourblock_circulant_family

    accepted = _replay_n16_fourblock_circulant_family()
    assert accepted is not None
    accepted_by_index = dict(accepted)
    source_digest = str(challenge["source_digest"])
    nonce = bytes.fromhex(str(challenge["nonce_hex"]))
    order = sorted(
        range(65_536),
        key=lambda index: (
            hashlib.sha256(
                b"dcss-n16-fourblock-circulant-nonce-order-v1\0"
                + nonce
                + bytes.fromhex(source_digest)
                + index.to_bytes(2, "big")
            ).digest(),
            index,
        ),
    )
    position, index = next(
        (position, index) for position, index in enumerate(order) if index in accepted_by_index
    )
    challenge_bytes = json.dumps(challenge, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return {
        "challenge_digest": hashlib.sha256(challenge_bytes).hexdigest(),
        "candidate_count": 65_536,
        "first_accepted_tuple": [
            index // 4096,
            (index // 256) % 16,
            (index // 16) % 16,
            index % 16,
        ],
        "first_accepted_position": position,
        "generator_rows": list(accepted_by_index[index]),
        "source_digest": source_digest,
    }


class WrongManifestAgent(FakeComputationAgent):
    def generate(self, task: ComputationTaskSpec, frontier: bytes) -> ComputationProgramResponse:
        del task, frontier
        return ComputationProgramResponse(
            python_source="pass", expected_output_files=["other.json"], limitations=["test"]
        )


def test_computation_task_is_canonicalizable_and_dispatched(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    artifacts = ArtifactStore(tmp_path / "artifacts")
    task = computation_task(artifacts.put_bytes(b'{"fixture":true}'))
    assert parse_task_spec(canonicalize_task(task).canonical_json) == task
    task_id = ledger.submit_task(canonicalize_task(task))
    outcome = LocalComputationWorker(
        ledger, artifacts, FakeComputationAgent(), "fake-computation-worker", FakeSandbox()
    ).run_next(now=100.0)
    assert outcome is not None
    assert outcome.task_id == task_id
    assert ledger.task_state(task_id) == "INCONCLUSIVE"
    with ledger._connection() as connection:
        verification = connection.execute(
            "SELECT outcome, tier, details_digest FROM verifications WHERE verification_id = ?",
            (outcome.verification_id,),
        ).fetchone()
        claims = connection.execute("SELECT COUNT(*) FROM claims").fetchone()[0]
    assert verification["outcome"] == "INCONCLUSIVE"
    assert verification["tier"] == "exploratory"
    assert claims == 0
    details = artifacts.read_bytes(verification["details_digest"])
    assert b"result.json" in details and b"source_digest" in details
    assert b'"returned_model":"qwen/qwen3-8b"' in details
    assert b'"returned_provider":"test-double"' in details


def test_mismatched_generator_manifest_is_consumed_without_execution(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    artifacts = ArtifactStore(tmp_path / "artifacts")
    task_id = ledger.submit_task(
        canonicalize_task(computation_task(artifacts.put_bytes(b'{"fixture":true}')))
    )
    outcome = LocalComputationWorker(
        ledger, artifacts, WrongManifestAgent(), "bad-computation-worker", FakeSandbox()
    ).run_next()
    assert outcome is not None
    assert ledger.task_state(task_id) == "INCONCLUSIVE"
    with ledger._connection() as connection:
        row = connection.execute(
            "SELECT details_digest FROM verifications WHERE verification_id = ?",
            (outcome.verification_id,),
        ).fetchone()
    details = artifacts.read_bytes(row["details_digest"])
    assert b'"model_call"' in details and b'"source_digest"' in details


class TimingOutAgent:
    def generate(self, task: ComputationTaskSpec, frontier: bytes) -> ComputationProgramResponse:
        del task, frontier
        raise RuntimeError("computation source generator exceeded its wall-time budget")


def test_generation_timeout_is_safely_classified(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    artifacts = ArtifactStore(tmp_path / "artifacts")
    ledger.submit_task(
        canonicalize_task(computation_task(artifacts.put_bytes(b'{"fixture":true}')))
    )
    outcome = LocalComputationWorker(
        ledger, artifacts, TimingOutAgent(), "timeout-worker"
    ).run_next()
    assert outcome is not None
    with ledger._connection() as connection:
        row = connection.execute(
            "SELECT details_digest FROM verifications WHERE verification_id = ?",
            (outcome.verification_id,),
        ).fetchone()
    assert b"generation_timeout" in artifacts.read_bytes(row["details_digest"])


class InvalidJsonAgent:
    def generate(self, task: ComputationTaskSpec, frontier: bytes) -> ComputationProgramResponse:
        del task, frontier
        raise ComputationAgentError("generation_invalid_json_contract", '{"not":"the contract"}')


def test_invalid_generator_bytes_are_preserved_without_becoming_an_output(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    artifacts = ArtifactStore(tmp_path / "artifacts")
    ledger.submit_task(
        canonicalize_task(computation_task(artifacts.put_bytes(b'{"fixture":true}')))
    )
    outcome = LocalComputationWorker(
        ledger, artifacts, InvalidJsonAgent(), "invalid-json-worker"
    ).run_next()
    assert outcome is not None
    with ledger._connection() as connection:
        row = connection.execute(
            "SELECT details_digest FROM verifications WHERE verification_id = ?",
            (outcome.verification_id,),
        ).fetchone()
    details = artifacts.read_bytes(row["details_digest"])
    assert b"generation_invalid_json_contract" in details
    assert b"raw_output_digest" in details


def test_semantically_verified_profile_can_support_a_claim(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    artifacts = ArtifactStore(tmp_path / "artifacts")
    task = computation_task(artifacts.put_bytes(b'{"numbers":[2,3,5]}')).model_copy(
        update={"verification_profile": "sum_numbers_json_v1"}
    )
    task_id = ledger.submit_task(canonicalize_task(task))
    outcome = LocalComputationWorker(
        ledger, artifacts, SumAgent(), "sum-worker", SumSandbox()
    ).run_next()
    assert outcome is not None
    assert ledger.task_state(task_id) == "VERIFIED"
    with ledger._connection() as connection:
        revision = connection.execute(
            "SELECT verifier_revision FROM verifications WHERE verification_id = ?",
            (outcome.verification_id,),
        ).fetchone()["verifier_revision"]
    assert revision == "sum-numbers-semantic-v1"
    claim_id = ledger.promote(outcome.verification_id, "The pinned fixture sum is 10.")
    assert claim_id


def test_n24_packed_first_semantic_pass_and_failure_use_its_revision(tmp_path) -> None:
    for suffix, rows, expected_state in (
        ("pass", N24_PACKED_FIRST_ROWS, "VERIFIED"),
        ("semantic-failure", list(reversed(N24_PACKED_FIRST_ROWS)), "FAILED"),
    ):
        ledger = EvidenceLedger(tmp_path / f"{suffix}.sqlite")
        artifacts = ArtifactStore(tmp_path / f"{suffix}-artifacts")
        task = computation_task(artifacts.put_bytes(N24_PACKED_FIRST_FRONTIER)).model_copy(
            update={"verification_profile": "n24_cyclic_degree11_weight7_packed_first_v1"}
        )
        task_id = ledger.submit_task(canonicalize_task(task))
        outcome = LocalComputationWorker(
            ledger,
            artifacts,
            N24PackedFirstAgent(),
            f"n24-{suffix}-worker",
            N24PackedFirstSandbox(rows),
        ).run_next()
        assert outcome is not None
        assert ledger.task_state(task_id) == expected_state
        with ledger._connection() as connection:
            revision = connection.execute(
                "SELECT verifier_revision FROM verifications WHERE verification_id = ?",
                (outcome.verification_id,),
            ).fetchone()["verifier_revision"]
        assert revision == "n24-cyclic-degree11-weight7-packed-first-semantic-v1"


def test_n24_packed_first_presemantic_manifest_failure_keeps_generic_revision(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    artifacts = ArtifactStore(tmp_path / "artifacts")
    task = computation_task(artifacts.put_bytes(N24_PACKED_FIRST_FRONTIER)).model_copy(
        update={"verification_profile": "n24_cyclic_degree11_weight7_packed_first_v1"}
    )
    ledger.submit_task(canonicalize_task(task))
    outcome = LocalComputationWorker(
        ledger, artifacts, WrongManifestAgent(), "n24-manifest-worker", FakeSandbox()
    ).run_next()
    assert outcome is not None
    with ledger._connection() as connection:
        revision = connection.execute(
            "SELECT verifier_revision FROM verifications WHERE verification_id = ?",
            (outcome.verification_id,),
        ).fetchone()["verifier_revision"]
    assert revision == "docker-output-manifest-v1"


def test_n24_nonce_challenge_is_sealed_after_source_and_injected_into_docker(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    artifacts = ArtifactStore(tmp_path / "artifacts")
    task = computation_task(artifacts.put_bytes(N24_PACKED_FIRST_FRONTIER)).model_copy(
        update={
            "verification_profile": "n24_cyclic_degree11_weight7_nonce_order_v1",
            "model_profile": "codex-sol-computation-v1",
        }
    )
    task_id = ledger.submit_task(canonicalize_task(task))
    source = "# sealed before nonce generation\npass"

    class Agent(N24PackedFirstAgent):
        def generate(self, task: ComputationTaskSpec, frontier: bytes) -> ComputationProgramResponse:
            assert task.verification_profile == "n24_cyclic_degree11_weight7_nonce_order_v1"
            assert frontier == N24_PACKED_FIRST_FRONTIER
            return ComputationProgramResponse(
                python_source=source,
                expected_output_files=list(task.expected_output_files),
                limitations=["fixture only"],
            )

    sandbox = N24NonceInputSandbox(source)
    outcome = LocalComputationWorker(
        ledger,
        artifacts,
        Agent(),
        "n24-nonce-worker",
        sandbox,
        nonce_bytes_factory=lambda size: b"\x01" * size,
    ).run_next()
    assert outcome is not None
    assert ledger.task_state(task_id) == "VERIFIED"
    assert sandbox.challenge == {
        "candidate_count": 252,
        "family": "n24_cyclic_degree11_endpoint_one_weight7_packed_order_v1",
        "frontier_digest": task.frontier_digest,
        "nonce_hex": "01" * 32,
        "protocol": "dcss-n24-nonce-order-v1",
        "source_digest": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "task_id": task_id,
    }
    with ledger._connection() as connection:
        row = connection.execute(
            "SELECT details_digest, verifier_revision FROM verifications WHERE verification_id = ?",
            (outcome.verification_id,),
        ).fetchone()
    details = json.loads(artifacts.read_bytes(row["details_digest"]))
    assert details["challenge_digest"] == hashlib.sha256(
        json.dumps(sandbox.challenge, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()
    assert details["challenge_protocol"] == "dcss-n24-nonce-order-v1"
    assert row["verifier_revision"] == "n24-cyclic-degree11-weight7-nonce-order-semantic-v1"


def test_n16_nonce_challenge_is_sealed_after_source_and_uses_its_revision(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    artifacts = ArtifactStore(tmp_path / "artifacts")
    task = computation_task(artifacts.put_bytes(N16_NONCE_FRONTIER)).model_copy(
        update={
            "verification_profile": "n16_block_circulant_nonce_order_v1",
            "model_profile": "codex-sol-computation-v1",
        }
    )
    task_id = ledger.submit_task(canonicalize_task(task))
    source = "# sealed before nonce generation\npass"

    class Agent(N24PackedFirstAgent):
        def generate(self, task: ComputationTaskSpec, frontier: bytes) -> ComputationProgramResponse:
            assert task.verification_profile == "n16_block_circulant_nonce_order_v1"
            assert frontier == N16_NONCE_FRONTIER
            return ComputationProgramResponse(
                python_source=source,
                expected_output_files=list(task.expected_output_files),
                limitations=["fixture only"],
            )

    sandbox = N16NonceInputSandbox()
    outcome = LocalComputationWorker(
        ledger,
        artifacts,
        Agent(),
        "n16-nonce-worker",
        sandbox,
        nonce_bytes_factory=lambda size: b"\x02" * size,
    ).run_next()
    assert outcome is not None
    assert ledger.task_state(task_id) == "VERIFIED"
    assert sandbox.challenge == {
        "candidate_count": 256,
        "family": "n16_block_circulant_4x4_pairs_v1",
        "frontier_digest": task.frontier_digest,
        "nonce_hex": "02" * 32,
        "protocol": "dcss-n16-block-circulant-nonce-order-v1",
        "source_digest": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "task_id": task_id,
    }
    with ledger._connection() as connection:
        row = connection.execute(
            "SELECT details_digest, verifier_revision FROM verifications WHERE verification_id = ?",
            (outcome.verification_id,),
        ).fetchone()
    details = json.loads(artifacts.read_bytes(row["details_digest"]))
    assert details["challenge_protocol"] == "dcss-n16-block-circulant-nonce-order-v1"
    assert row["verifier_revision"] == "n16-block-circulant-nonce-order-semantic-v1"


def test_n16_fourblock_nonce_challenge_is_sealed_and_uses_its_own_revision(tmp_path) -> None:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    artifacts = ArtifactStore(tmp_path / "artifacts")
    task = computation_task(artifacts.put_bytes(N16_FOURBLOCK_NONCE_FRONTIER)).model_copy(
        update={
            "verification_profile": "n16_fourblock_circulant_nonce_order_v1",
            "model_profile": "codex-sol-computation-v1",
        }
    )
    task_id = ledger.submit_task(canonicalize_task(task))
    source = "# sealed before four-block nonce generation\npass"

    class Agent(N24PackedFirstAgent):
        def generate(self, task: ComputationTaskSpec, frontier: bytes) -> ComputationProgramResponse:
            assert task.verification_profile == "n16_fourblock_circulant_nonce_order_v1"
            assert frontier == N16_FOURBLOCK_NONCE_FRONTIER
            return ComputationProgramResponse(
                python_source=source,
                expected_output_files=list(task.expected_output_files),
                limitations=["fixture only"],
            )

    sandbox = N16FourblockNonceInputSandbox()
    outcome = LocalComputationWorker(
        ledger,
        artifacts,
        Agent(),
        "n16-fourblock-nonce-worker",
        sandbox,
        nonce_bytes_factory=lambda size: b"\x03" * size,
    ).run_next()
    assert outcome is not None
    assert ledger.task_state(task_id) == "VERIFIED"
    assert sandbox.challenge == {
        "candidate_count": 65_536,
        "family": "n16_fourblock_circulant_4x4_v1",
        "frontier_digest": task.frontier_digest,
        "nonce_hex": "03" * 32,
        "protocol": "dcss-n16-fourblock-circulant-nonce-order-v1",
        "source_digest": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "task_id": task_id,
    }
    with ledger._connection() as connection:
        row = connection.execute(
            "SELECT details_digest, verifier_revision FROM verifications WHERE verification_id = ?",
            (outcome.verification_id,),
        ).fetchone()
    details = json.loads(artifacts.read_bytes(row["details_digest"]))
    assert details["challenge_protocol"] == "dcss-n16-fourblock-circulant-nonce-order-v1"
    assert row["verifier_revision"] == "n16-fourblock-circulant-nonce-order-semantic-v1"


def test_n24_single_circulant_nonce_challenge_has_its_distinct_contract() -> None:
    challenge = _nonce_challenge(
        task_id="task-id",
        frontier_digest="a" * 64,
        source_digest="b" * 64,
        nonce_bytes=b"\x04" * 32,
        verification_profile="n24_single_circulant_nonce_order_v1",
    )
    assert challenge == {
        "candidate_count": 4_096,
        "family": "n24_single_12x12_circulant_G_I_A_v1",
        "frontier_digest": "a" * 64,
        "nonce_hex": "04" * 32,
        "protocol": "dcss-n24-single-circulant-nonce-order-v1",
        "source_digest": "b" * 64,
        "task_id": "task-id",
    }


def test_n24_threeblock_circulant_nonce_challenge_has_its_distinct_contract() -> None:
    challenge = _nonce_challenge(
        task_id="task-id",
        frontier_digest="a" * 64,
        source_digest="b" * 64,
        nonce_bytes=b"\x05" * 32,
        verification_profile="n24_threeblock_circulant_nonce_order_v1",
    )
    assert challenge == {
        "candidate_count": 4_096,
        "family": "n24_threeblock_circulant_3x3_4x4_v1",
        "frontier_digest": "a" * 64,
        "nonce_hex": "05" * 32,
        "protocol": "dcss-n24-threeblock-circulant-nonce-order-v1",
        "source_digest": "b" * 64,
        "task_id": "task-id",
    }
