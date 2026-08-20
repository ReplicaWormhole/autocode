"""End-to-end fixed-nonce controls for the explicit n=24 prompt contract."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from distributed_search.artifacts import ArtifactStore
from distributed_search.canonical import canonicalize_task
from distributed_search.computation_worker import LocalComputationWorker
from distributed_search.docker_executor import DockerRunResult
from distributed_search.ledger import EvidenceLedger
from distributed_search.models import ComputationProgramResponse, ComputationTaskSpec

FRONTIER = (
    b'{"doubly_even":true,"family":"n24_cyclic_degree11_endpoint_one_weight7_packed_order_v1",'
    b'"k":12,"minimum_distance":8,"n":24,"self_dual":true}'
)


# This is a reference implementation of the construction and predicates stated
# in the nonce prompt.  It deliberately derives the result only after reading
# the sealed runtime challenge, rather than embedding an accepted polynomial or
# generator matrix.
PROMPT_FAITHFUL_REFERENCE = r'''
import hashlib
import json
from itertools import combinations
from pathlib import Path

INPUT = Path("/input")
OUTPUT = Path("/output")
challenge_bytes = (INPUT / "challenge.json").read_bytes()
challenge = json.loads(challenge_bytes)
frontier = json.loads((INPUT / "frontier.json").read_text())
assert frontier["n"] == 24 and frontier["k"] == 12

def rows_for(g):
    rows = []
    for shift in range(12):
        row = [((g >> ((coordinate - shift) % 23)) & 1) for coordinate in range(23)]
        row.append(sum(row) % 2)
        rows.append(row)
    return rows

def rank(rows):
    pivots = {}
    for row in rows:
        value = sum(bit << index for index, bit in enumerate(row))
        while value:
            pivot = value.bit_length() - 1
            if pivot in pivots:
                value ^= pivots[pivot]
            else:
                pivots[pivot] = value
                break
    return len(pivots)

def accepted(rows):
    if rank(rows) != 12:
        return False
    if any(sum(a * b for a, b in zip(left, right)) % 2 for left in rows for right in rows):
        return False
    packed = [sum(bit << index for index, bit in enumerate(row)) for row in rows]
    spans = [0]
    for row in packed:
        spans += [word ^ row for word in spans]
    return (
        len(set(spans)) == 4096
        and all(word.bit_count() % 4 == 0 for word in spans)
        and min(word.bit_count() for word in spans if word) >= 8
    )

polynomials = sorted(
    1 | (1 << 11) | sum(1 << exponent for exponent in interior)
    for interior in combinations(range(1, 11), 5)
)
nonce = bytes.fromhex(challenge["nonce_hex"])
source_digest = challenge["source_digest"]
order = sorted(
    range(len(polynomials)),
    key=lambda index: (
        hashlib.sha256(
            b"dcss-n24-nonce-order-v1\0" + nonce + bytes.fromhex(source_digest)
            + index.to_bytes(2, "big")
        ).digest(),
        index,
    ),
)
for position, index in enumerate(order):
    rows = rows_for(polynomials[index])
    if accepted(rows):
        packed_rows = [sum(bit << coordinate for coordinate, bit in enumerate(row)) for row in rows]
        result = {
            "challenge_digest": hashlib.sha256(challenge_bytes).hexdigest(),
            "candidate_count": 252,
            "first_accepted_polynomial": polynomials[index],
            "first_accepted_position": position,
            "generator_rows": packed_rows,
            "source_digest": source_digest,
        }
        (OUTPUT / "result.json").write_text(json.dumps(result, separators=(",", ":")))
        break
else:
    raise RuntimeError("the stated bounded family contained no accepted candidate")
'''


# A deliberately LOOP-0023-style surrogate: systematic rows, 12-bit rotations,
# and distance only.  It has the nonce output envelope but not the construction
# or full predicate, so the independent verifier must reject it.
SYSTEMATIC_ROTATION_DISTANCE_ONLY = r'''
import hashlib
import json
from pathlib import Path

INPUT = Path("/input")
OUTPUT = Path("/output")
challenge_bytes = (INPUT / "challenge.json").read_bytes()
challenge = json.loads(challenge_bytes)
seed = 0b101011001101
rows = []
for shift in range(12):
    rotated = ((seed << shift) | (seed >> (12 - shift))) & ((1 << 12) - 1)
    rows.append((1 << shift) | (rotated << 12))
spans = [0]
for row in rows:
    spans += [word ^ row for word in spans]
assert min(word.bit_count() for word in spans if word) >= 4
result = {
    "challenge_digest": hashlib.sha256(challenge_bytes).hexdigest(),
    "candidate_count": 252,
    "first_accepted_polynomial": 0,
    "first_accepted_position": 0,
    "generator_rows": rows,
    "source_digest": challenge["source_digest"],
}
(OUTPUT / "result.json").write_text(json.dumps(result, separators=(",", ":")))
'''


class SourceAgent:
    settings = SimpleNamespace(model="reference-program")

    def __init__(self, source: str) -> None:
        self.source = source

    def generate(self, task: ComputationTaskSpec, frontier: bytes) -> ComputationProgramResponse:
        assert frontier == FRONTIER
        return ComputationProgramResponse(
            python_source=self.source,
            expected_output_files=list(task.expected_output_files),
            limitations=["Fixed bounded test control; no mathematical claim."],
        )


class ExecutingFakeSandbox:
    """Execute test source locally after remapping Docker's fixed mount paths."""

    def run(self, spec, output_directory: Path) -> DockerRunResult:
        rewritten = (
            spec.program.replace('"/input"', repr(str(spec.input_directory)))
            .replace('"/output"', repr(str(output_directory)))
        )
        exec(compile(rewritten, "reference_program.py", "exec"), {"__name__": "__main__"})
        return DockerRunResult(0, "reference program completed", "", output_directory)


def _nonce_task(artifacts: ArtifactStore) -> ComputationTaskSpec:
    return ComputationTaskSpec(
        task_template_id="docker_python_computation_v1",
        objective="Execute the fixed nonce-bound n=24 reference control.",
        frontier_digest=artifacts.put_bytes(FRONTIER),
        expected_output_files=("result.json",),
        verification_profile="n24_cyclic_degree11_weight7_nonce_order_v1",
        model_profile="codex-sol-computation-v1",
        rationale="Exercise the exact prompt construction through worker and verifier.",
    )


def _run_source(tmp_path: Path, source: str) -> tuple[EvidenceLedger, str]:
    ledger = EvidenceLedger(tmp_path / "ledger.sqlite")
    artifacts = ArtifactStore(tmp_path / "artifacts")
    task = _nonce_task(artifacts)
    task_id = ledger.submit_task(canonicalize_task(task))
    outcome = LocalComputationWorker(
        ledger,
        artifacts,
        SourceAgent(source),
        "nonce-prompt-execution-test",
        ExecutingFakeSandbox(),
        nonce_bytes_factory=lambda size: b"\0" * (size - 1) + b"\x01",
    ).run_next()
    assert outcome is not None
    return ledger, task_id


def test_prompt_faithful_reference_program_is_verified_and_systematic_distance_surrogate_fails(
    tmp_path: Path,
) -> None:
    passed_ledger, passed_task = _run_source(tmp_path / "prompt-faithful", PROMPT_FAITHFUL_REFERENCE)
    assert passed_ledger.task_state(passed_task) == "VERIFIED"

    failed_ledger, failed_task = _run_source(
        tmp_path / "systematic-distance-only", SYSTEMATIC_ROTATION_DISTANCE_ONLY
    )
    assert failed_ledger.task_state(failed_task) == "FAILED"
    with failed_ledger._connection() as connection:
        verification = connection.execute(
            "SELECT outcome, tier FROM verifications ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
    assert dict(verification) == {"outcome": "FAILED", "tier": "verification-failed"}
