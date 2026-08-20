from __future__ import annotations

import hashlib
import json

from distributed_search.canonical import canonicalize_task
from distributed_search.computation_verifier import verify_computation
from distributed_search.models import ComputationTaskSpec


def sum_task() -> ComputationTaskSpec:
    return ComputationTaskSpec(
        task_template_id="docker_python_computation_v1",
        objective="Compute a fixture sum.",
        frontier_digest="a" * 64,
        expected_output_files=("result.json",),
        verification_profile="sum_numbers_json_v1",
        model_profile="qwen-cheap-coder-v1",
        rationale="Exercise the independent semantic verifier.",
    )


def test_sum_verifier_independently_accepts_only_the_pinned_sum() -> None:
    passed = verify_computation(sum_task(), b'{"numbers":[2,3,5]}', {"result.json": b'{"sum":10}'})
    assert passed.outcome == "PASSED"
    assert passed.tier == "exact-replayable"
    failed = verify_computation(sum_task(), b'{"numbers":[2,3,5]}', {"result.json": b'{"sum":9}'})
    assert failed.outcome == "FAILED"
    assert failed.tier == "verification-failed"


def test_sum_verifier_rejects_boolean_and_extra_result_keys() -> None:
    verification = verify_computation(
        sum_task(), b'{"numbers":[true]}', {"result.json": b'{"sum":1,"extra":0}'}
    )
    assert verification.outcome == "FAILED"


def test_toy_code_verifier_reenumerates_instead_of_trusting_model_rows() -> None:
    task = sum_task().model_copy(update={"verification_profile": "toy_binary_self_dual_code_v1"})
    frontier = b'{"candidate_start":0,"candidate_stop":256}'
    passed = verify_computation(
        task,
        frontier,
        {"result.json": b'{"searched_start":0,"searched_stop":256,"generator_rows":[3,12]}'},
    )
    assert passed.outcome == "PASSED"
    failed = verify_computation(
        task,
        frontier,
        {"result.json": b'{"searched_start":0,"searched_stop":256,"generator_rows":[12,3]}'},
    )
    assert failed.outcome == "FAILED"


def test_binary_linear_code_profile_accepts_extended_hamming_e8_and_rejects_a_bad_row() -> None:
    task = sum_task().model_copy(update={"verification_profile": "binary_linear_code_generator_v1"})
    frontier = b'{"n":8,"k":4,"minimum_distance":4,"self_dual":true,"doubly_even":true}'
    passed = verify_computation(
        task,
        frontier,
        {"result.json": b'{"generator_rows":[240,204,170,255]}'},
    )
    assert passed.outcome == "PASSED"
    assert passed.tier == "exact-replayable"
    failed = verify_computation(
        task,
        frontier,
        {"result.json": b'{"generator_rows":[240,204,170,254]}'},
    )
    assert failed.outcome == "FAILED"


def packed_first_task() -> ComputationTaskSpec:
    return sum_task().model_copy(
        update={"verification_profile": "n24_cyclic_degree11_weight7_packed_first_v1"}
    )


PACKED_FRONTIER = (
    b'{"doubly_even":true,"family":"n24_cyclic_degree11_endpoint_one_weight7_packed_order_v1",'
    b'"k":12,"minimum_distance":8,"n":24,"self_dual":true}'
)
FIRST_ROWS = [
    8391395, 8394182, 8399756, 8410904, 8433200, 8477792,
    8566976, 8745344, 9102080, 9815552, 11242496, 14096384,
]
SECOND_ROWS = [
    8391797, 8394986, 8401364, 8414120, 8439632, 8490656,
    8592704, 8796800, 9204992, 10021376, 11654144, 14919680,
]


def nonce_order_task() -> ComputationTaskSpec:
    return sum_task().model_copy(
        update={
            "frontier_digest": hashlib.sha256(PACKED_FRONTIER).hexdigest(),
            "verification_profile": "n24_cyclic_degree11_weight7_nonce_order_v1",
        }
    )


def nonce_challenge(task: ComputationTaskSpec, nonce_hex: str, source_digest: str) -> bytes:
    return json.dumps(
        {
            "candidate_count": 252,
            "family": "n24_cyclic_degree11_endpoint_one_weight7_packed_order_v1",
            "frontier_digest": task.frontier_digest,
            "nonce_hex": nonce_hex,
            "protocol": "dcss-n24-nonce-order-v1",
            "source_digest": source_digest,
            "task_id": canonicalize_task(task).task_id,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode()


def nonce_result(
    challenge_bytes: bytes, source_digest: str, polynomial: int, position: int, rows: list[int]
) -> bytes:
    return json.dumps(
        {
            "candidate_count": 252,
            "challenge_digest": hashlib.sha256(challenge_bytes).hexdigest(),
            "first_accepted_polynomial": polynomial,
            "first_accepted_position": position,
            "generator_rows": rows,
            "source_digest": source_digest,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode()


def test_packed_first_profile_replays_the_closed_252_case_family() -> None:
    passed = verify_computation(
        packed_first_task(), PACKED_FRONTIER, {"result.json": ("{" + '"generator_rows":' + str(FIRST_ROWS) + "}").encode()}
    )
    assert passed.outcome == "PASSED"
    assert passed.tier == "exact-replayable"
    assert passed.details == {
        "verification_profile": "n24_cyclic_degree11_weight7_packed_first_v1",
        "candidate_count": 252,
        "accepted_polynomials": [2787, 3189],
        "first_accepted_index": 87,
        "first_polynomial": 2787,
        "n": 24,
        "k": 12,
        "minimum_distance": 8,
    }


def test_packed_first_profile_rejects_the_valid_second_polynomial_rows() -> None:
    failed = verify_computation(
        packed_first_task(), PACKED_FRONTIER, {"result.json": ("{" + '"generator_rows":' + str(SECOND_ROWS) + "}").encode()}
    )
    assert failed.outcome == "FAILED"
    assert failed.details["reason"] == "not_first_packed_result"


def test_packed_first_profile_rejects_schema_and_result_shape_drift() -> None:
    task = packed_first_task()
    extra_frontier = PACKED_FRONTIER[:-1] + b',"search_domain":"ambiguous"}'
    for frontier, result in (
        (extra_frontier, b'{"generator_rows":[]}'),
        (PACKED_FRONTIER, b'{"generator_rows":true}'),
        (PACKED_FRONTIER, b'{"generator_rows":[true,true,true,true,true,true,true,true,true,true,true,true]}'),
        (PACKED_FRONTIER, b'{"generator_rows":[8391395],"extra":0}'),
    ):
        assert verify_computation(task, frontier, {"result.json": result}).outcome == "FAILED"


def test_nonce_order_profile_accepts_a_fixed_source_bound_challenge_vector() -> None:
    task, source_digest = nonce_order_task(), "2" * 64
    challenge = nonce_challenge(task, "0" * 63 + "1", source_digest)
    result = nonce_result(challenge, source_digest, 2787, 40, FIRST_ROWS)
    passed = verify_computation(
        task, PACKED_FRONTIER, {"result.json": result}, challenge, source_digest
    )
    assert passed.outcome == "PASSED"
    assert passed.details == {
        "verification_profile": "n24_cyclic_degree11_weight7_nonce_order_v1",
        "candidate_count": 252,
        "challenge_digest": "887b3eafa499e3e68989a3cfd3eeb5993193ce360b4972a4fc464be217fd6150",
        "first_accepted_polynomial": 2787,
        "first_accepted_position": 40,
        "protocol": "dcss-n24-nonce-order-v1",
        "source_digest": source_digest,
    }


def test_nonce_order_profile_rejects_nonce_source_and_static_row_mismatches() -> None:
    task, source_digest = nonce_order_task(), "2" * 64
    challenge = nonce_challenge(task, "0" * 64, source_digest)
    # This nonce makes 3189 the first accepted candidate, so the old static rows fail.
    stale_rows = nonce_result(challenge, source_digest, 2787, 21, FIRST_ROWS)
    failed = verify_computation(
        task, PACKED_FRONTIER, {"result.json": stale_rows}, challenge, source_digest
    )
    assert failed.outcome == "FAILED"
    assert failed.details == {
        "verification_profile": "n24_cyclic_degree11_weight7_nonce_order_v1",
        "challenge_digest": hashlib.sha256(challenge).hexdigest(),
        "candidate_count": 252,
        "first_accepted_polynomial": 3189,
        "first_accepted_position": 21,
        "protocol": "dcss-n24-nonce-order-v1",
        "source_digest": source_digest,
        "reason": "not_first_nonce_order_result",
    }

    correct = nonce_result(challenge, source_digest, 3189, 21, SECOND_ROWS)
    assert verify_computation(
        task, PACKED_FRONTIER, {"result.json": correct}, challenge, "3" * 64
    ).outcome == "FAILED"
    altered_nonce = nonce_challenge(task, "F" * 64, source_digest)
    assert verify_computation(
        task, PACKED_FRONTIER, {"result.json": correct}, altered_nonce, source_digest
    ).outcome == "FAILED"
    assert verify_computation(task, PACKED_FRONTIER, {"result.json": correct}).outcome == "FAILED"


def test_nonce_order_profile_rejects_noncanonical_challenge_and_extra_or_missing_keys() -> None:
    task, source_digest = nonce_order_task(), "2" * 64
    challenge = nonce_challenge(task, "0" * 63 + "1", source_digest)
    result = nonce_result(challenge, source_digest, 2787, 40, FIRST_ROWS)
    extra_challenge = json.loads(challenge)
    extra_challenge["extra"] = 0
    missing_challenge = json.loads(challenge)
    del missing_challenge["task_id"]
    for malformed_challenge in (
        json.dumps(extra_challenge, separators=(",", ":"), sort_keys=True).encode(),
        json.dumps(missing_challenge, separators=(",", ":"), sort_keys=True).encode(),
        b"{ " + challenge[1:],
    ):
        assert verify_computation(
            task, PACKED_FRONTIER, {"result.json": result}, malformed_challenge, source_digest
        ).outcome == "FAILED"
    for malformed_result in (
        b'{"candidate_count":252}',
        result[:-1] + b',"extra":0}',
    ):
        failed = verify_computation(
            task, PACKED_FRONTIER, {"result.json": malformed_result}, challenge, source_digest
        )
        assert failed.outcome == "FAILED"
        assert failed.details == {
            "verification_profile": "n24_cyclic_degree11_weight7_nonce_order_v1",
            "challenge_digest": hashlib.sha256(challenge).hexdigest(),
            "candidate_count": 252,
            "protocol": "dcss-n24-nonce-order-v1",
            "source_digest": source_digest,
            "reason": "ValueError",
        }


N16_BLOCK_FRONTIER = (
    b'{"doubly_even":true,"family":"n16_block_circulant_4x4_pairs_v1",'
    b'"k":8,"minimum_distance":4,"n":16,"self_dual":true}'
)


def n16_nonce_order_task() -> ComputationTaskSpec:
    return ComputationTaskSpec(
        task_template_id="docker_python_computation_v1",
        objective="Replay the sealed n16 block-circulant nonce challenge.",
        frontier_digest=hashlib.sha256(N16_BLOCK_FRONTIER).hexdigest(),
        expected_output_files=("result.json",),
        verification_profile="n16_block_circulant_nonce_order_v1",
        model_profile="codex-sol-computation-v1",
        rationale="Exercise the independent n16 nonce-order verifier.",
    )


def n16_nonce_challenge(task: ComputationTaskSpec, nonce_hex: str, source_digest: str) -> bytes:
    return json.dumps(
        {
            "candidate_count": 256,
            "family": "n16_block_circulant_4x4_pairs_v1",
            "frontier_digest": task.frontier_digest,
            "nonce_hex": nonce_hex,
            "protocol": "dcss-n16-block-circulant-nonce-order-v1",
            "source_digest": source_digest,
            "task_id": canonicalize_task(task).task_id,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode()


def n16_nonce_result(
    challenge_bytes: bytes,
    source_digest: str,
    pair: list[int],
    position: int,
    rows: list[int],
) -> bytes:
    return json.dumps(
        {
            "candidate_count": 256,
            "challenge_digest": hashlib.sha256(challenge_bytes).hexdigest(),
            "first_accepted_pair": pair,
            "first_accepted_position": position,
            "generator_rows": rows,
            "source_digest": source_digest,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode()


def test_n16_nonce_order_profile_accepts_the_fixed_source_bound_challenge_vector() -> None:
    task, source_digest = n16_nonce_order_task(), "2" * 64
    challenge = n16_nonce_challenge(task, "0" * 63 + "1", source_digest)
    rows = [9473, 18946, 34052, 6664, 21008, 42016, 22592, 41344]
    result = n16_nonce_result(challenge, source_digest, [5, 2], 12, rows)
    passed = verify_computation(
        task, N16_BLOCK_FRONTIER, {"result.json": result}, challenge, source_digest
    )
    assert passed.outcome == "PASSED"
    assert passed.tier == "exact-replayable"
    assert passed.details == {
        "verification_profile": "n16_block_circulant_nonce_order_v1",
        "candidate_count": 256,
        "family": "n16_block_circulant_4x4_pairs_v1",
        "frontier_digest": task.frontier_digest,
        "nonce_hex": "0" * 63 + "1",
        "protocol": "dcss-n16-block-circulant-nonce-order-v1",
        "source_digest": source_digest,
        "task_id": canonicalize_task(task).task_id,
        "challenge_digest": hashlib.sha256(challenge).hexdigest(),
        "first_accepted_pair": [5, 2],
        "first_accepted_position": 12,
    }


def test_n16_nonce_order_profile_rejects_static_rows_and_mutated_challenges() -> None:
    task, source_digest = n16_nonce_order_task(), "2" * 64
    challenge = n16_nonce_challenge(task, "0" * 63 + "1", source_digest)
    stale = n16_nonce_result(
        challenge,
        source_digest,
        [0, 7],
        12,
        [28673, 57346, 53252, 45064, 1808, 3616, 3392, 2944],
    )
    failed = verify_computation(
        task, N16_BLOCK_FRONTIER, {"result.json": stale}, challenge, source_digest
    )
    assert failed.outcome == "FAILED"
    assert failed.details["reason"] == "not_first_nonce_order_result"
    assert failed.details["first_accepted_pair"] == [5, 2]
    assert failed.details["family"] == "n16_block_circulant_4x4_pairs_v1"
    assert failed.details["task_id"] == canonicalize_task(task).task_id

    correct = n16_nonce_result(
        challenge, source_digest, [5, 2], 12, [9473, 18946, 34052, 6664, 21008, 42016, 22592, 41344]
    )
    mutated = json.loads(challenge)
    mutated["nonce_hex"] = "f" * 64
    mutated_challenge = json.dumps(mutated, separators=(",", ":"), sort_keys=True).encode()
    assert verify_computation(
        task, N16_BLOCK_FRONTIER, {"result.json": correct}, mutated_challenge, source_digest
    ).outcome == "FAILED"
    assert verify_computation(
        task, N16_BLOCK_FRONTIER, {"result.json": correct}, challenge, "3" * 64
    ).outcome == "FAILED"


N16_FOURBLOCK_FRONTIER = (
    b'{"doubly_even":true,"family":"n16_fourblock_circulant_4x4_v1",'
    b'"k":8,"minimum_distance":4,"n":16,"self_dual":true}'
)


def n16_fourblock_nonce_order_task() -> ComputationTaskSpec:
    return ComputationTaskSpec(
        task_template_id="docker_python_computation_v1",
        objective="Replay the sealed n16 four-block-circulant nonce challenge.",
        frontier_digest=hashlib.sha256(N16_FOURBLOCK_FRONTIER).hexdigest(),
        expected_output_files=("result.json",),
        verification_profile="n16_fourblock_circulant_nonce_order_v1",
        model_profile="codex-sol-computation-v1",
        rationale="Exercise the independent n16 four-block nonce-order verifier.",
    )


def n16_fourblock_nonce_challenge(
    task: ComputationTaskSpec, nonce_hex: str, source_digest: str
) -> bytes:
    return json.dumps(
        {
            "candidate_count": 65536,
            "family": "n16_fourblock_circulant_4x4_v1",
            "frontier_digest": task.frontier_digest,
            "nonce_hex": nonce_hex,
            "protocol": "dcss-n16-fourblock-circulant-nonce-order-v1",
            "source_digest": source_digest,
            "task_id": canonicalize_task(task).task_id,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode()


def n16_fourblock_nonce_result(
    challenge_bytes: bytes,
    source_digest: str,
    selected: list[int],
    position: int,
    rows: list[int],
) -> bytes:
    return json.dumps(
        {
            "candidate_count": 65536,
            "challenge_digest": hashlib.sha256(challenge_bytes).hexdigest(),
            "first_accepted_tuple": selected,
            "first_accepted_position": position,
            "generator_rows": rows,
            "source_digest": source_digest,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode()


def test_n16_fourblock_nonce_profile_replays_the_full_65536_tuple_order() -> None:
    task, source_digest = n16_fourblock_nonce_order_task(), "2" * 64
    challenge = n16_fourblock_nonce_challenge(task, "0" * 63 + "1", source_digest)
    rows = [28673, 57346, 53252, 45064, 3600, 3360, 2880, 1920]
    result = n16_fourblock_nonce_result(challenge, source_digest, [0, 7, 14, 0], 1780, rows)
    passed = verify_computation(
        task, N16_FOURBLOCK_FRONTIER, {"result.json": result}, challenge, source_digest
    )
    assert passed.outcome == "PASSED"
    assert passed.tier == "exact-replayable"
    assert passed.details == {
        "verification_profile": "n16_fourblock_circulant_nonce_order_v1",
        "candidate_count": 65536,
        "family": "n16_fourblock_circulant_4x4_v1",
        "frontier_digest": task.frontier_digest,
        "nonce_hex": "0" * 63 + "1",
        "protocol": "dcss-n16-fourblock-circulant-nonce-order-v1",
        "source_digest": source_digest,
        "task_id": canonicalize_task(task).task_id,
        "challenge_digest": hashlib.sha256(challenge).hexdigest(),
        "first_accepted_tuple": [0, 7, 14, 0],
        "first_accepted_position": 1780,
    }


def test_n16_fourblock_nonce_profile_rejects_canonical_index_as_nonce_position() -> None:
    task, source_digest = n16_fourblock_nonce_order_task(), "2" * 64
    challenge = n16_fourblock_nonce_challenge(task, "0" * 63 + "1", source_digest)
    # [0, 7, 14, 0] has canonical base-16 index 2016, while its nonce-order rank is 1780.
    canonical_index_not_nonce_rank = 2016
    result = n16_fourblock_nonce_result(
        challenge,
        source_digest,
        [0, 7, 14, 0],
        canonical_index_not_nonce_rank,
        [28673, 57346, 53252, 45064, 3600, 3360, 2880, 1920],
    )

    failed = verify_computation(
        task, N16_FOURBLOCK_FRONTIER, {"result.json": result}, challenge, source_digest
    )
    assert failed.outcome == "FAILED"
    assert failed.details["reason"] == "not_first_nonce_order_result"
    assert failed.details["first_accepted_tuple"] == [0, 7, 14, 0]
    assert failed.details["first_accepted_position"] == 1780


def test_n16_fourblock_nonce_profile_reports_full_semantic_failure_facts() -> None:
    task, source_digest = n16_fourblock_nonce_order_task(), "2" * 64
    challenge = n16_fourblock_nonce_challenge(task, "0" * 63 + "1", source_digest)
    stale = n16_fourblock_nonce_result(
        challenge,
        source_digest,
        [0, 7, 7, 0],
        1780,
        [28673, 57346, 53252, 45064, 1808, 3616, 3392, 2944],
    )
    failed = verify_computation(
        task, N16_FOURBLOCK_FRONTIER, {"result.json": stale}, challenge, source_digest
    )
    assert failed.outcome == "FAILED"
    assert failed.details == {
        "verification_profile": "n16_fourblock_circulant_nonce_order_v1",
        "candidate_count": 65536,
        "family": "n16_fourblock_circulant_4x4_v1",
        "frontier_digest": task.frontier_digest,
        "nonce_hex": "0" * 63 + "1",
        "protocol": "dcss-n16-fourblock-circulant-nonce-order-v1",
        "source_digest": source_digest,
        "task_id": canonicalize_task(task).task_id,
        "challenge_digest": hashlib.sha256(challenge).hexdigest(),
        "first_accepted_tuple": [0, 7, 14, 0],
        "first_accepted_position": 1780,
        "reason": "not_first_nonce_order_result",
    }

    malformed = n16_fourblock_nonce_challenge(task, "f" * 64, source_digest)
    correct = n16_fourblock_nonce_result(
        malformed,
        source_digest,
        [0, 7, 14, 0],
        1780,
        [28673, 57346, 53252, 45064, 3600, 3360, 2880, 1920],
    )
    rejected = verify_computation(
        task, N16_FOURBLOCK_FRONTIER, {"result.json": correct}, malformed, source_digest
    )
    assert rejected.outcome == "FAILED"
    assert rejected.details == {
        "verification_profile": "n16_fourblock_circulant_nonce_order_v1",
        "candidate_count": 65536,
        "family": "n16_fourblock_circulant_4x4_v1",
        "frontier_digest": task.frontier_digest,
        "nonce_hex": "f" * 64,
        "protocol": "dcss-n16-fourblock-circulant-nonce-order-v1",
        "source_digest": source_digest,
        "task_id": canonicalize_task(task).task_id,
        "challenge_digest": hashlib.sha256(malformed).hexdigest(),
        "first_accepted_tuple": [0, 7, 7, 0],
        "first_accepted_position": 1010,
        "reason": "not_first_nonce_order_result",
    }


N24_SINGLE_CIRCULANT_FRONTIER = (
    b'{"doubly_even":true,"family":"n24_single_12x12_circulant_G_I_A_v1",'
    b'"k":12,"minimum_distance":8,"n":24,"self_dual":true}'
)


def n24_single_circulant_nonce_order_task() -> ComputationTaskSpec:
    return ComputationTaskSpec(
        task_template_id="docker_python_computation_v1",
        objective="Replay the sealed n24 single-circulant nonce challenge.",
        frontier_digest=hashlib.sha256(N24_SINGLE_CIRCULANT_FRONTIER).hexdigest(),
        expected_output_files=("result.json",),
        verification_profile="n24_single_circulant_nonce_order_v1",
        model_profile="codex-sol-computation-v1",
        rationale="Exercise the independent n24 single-circulant nonce verifier.",
    )


def n24_single_circulant_nonce_challenge(
    task: ComputationTaskSpec, nonce_hex: str, source_digest: str
) -> bytes:
    return json.dumps(
        {
            "candidate_count": 4096,
            "family": "n24_single_12x12_circulant_G_I_A_v1",
            "frontier_digest": task.frontier_digest,
            "nonce_hex": nonce_hex,
            "protocol": "dcss-n24-single-circulant-nonce-order-v1",
            "source_digest": source_digest,
            "task_id": canonicalize_task(task).task_id,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode()


def n24_single_circulant_nonce_result(
    challenge_bytes: bytes,
    source_digest: str,
    seed: int,
    position: int,
    rows: list[int],
) -> bytes:
    return json.dumps(
        {
            "candidate_count": 4096,
            "challenge_digest": hashlib.sha256(challenge_bytes).hexdigest(),
            "first_accepted_seed": seed,
            "first_accepted_position": position,
            "generator_rows": rows,
            "source_digest": source_digest,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode()


N24_SINGLE_CIRCULANT_FIXED_ROWS = [
    1822721,
    3645442,
    7290884,
    14581768,
    12390416,
    8007712,
    16015424,
    15257728,
    13742336,
    10711552,
    4649984,
    9299968,
]


def test_n24_single_circulant_nonce_profile_replays_the_full_4096_seed_order() -> None:
    task, source_digest = n24_single_circulant_nonce_order_task(), "2" * 64
    challenge = n24_single_circulant_nonce_challenge(task, "0" * 63 + "1", source_digest)
    result = n24_single_circulant_nonce_result(
        challenge, source_digest, 445, 188, N24_SINGLE_CIRCULANT_FIXED_ROWS
    )
    passed = verify_computation(
        task, N24_SINGLE_CIRCULANT_FRONTIER, {"result.json": result}, challenge, source_digest
    )
    assert passed.outcome == "PASSED"
    assert passed.tier == "exact-replayable"
    assert passed.details == {
        "verification_profile": "n24_single_circulant_nonce_order_v1",
        "candidate_count": 4096,
        "family": "n24_single_12x12_circulant_G_I_A_v1",
        "frontier_digest": task.frontier_digest,
        "nonce_hex": "0" * 63 + "1",
        "protocol": "dcss-n24-single-circulant-nonce-order-v1",
        "source_digest": source_digest,
        "task_id": canonicalize_task(task).task_id,
        "challenge_digest": hashlib.sha256(challenge).hexdigest(),
        "first_accepted_seed": 445,
        "first_accepted_position": 188,
    }


def test_n24_single_circulant_nonce_profile_rejects_canonical_seed_as_nonce_position() -> None:
    task, source_digest = n24_single_circulant_nonce_order_task(), "2" * 64
    challenge = n24_single_circulant_nonce_challenge(task, "0" * 63 + "1", source_digest)
    result = n24_single_circulant_nonce_result(
        challenge, source_digest, 445, 445, N24_SINGLE_CIRCULANT_FIXED_ROWS
    )
    failed = verify_computation(
        task, N24_SINGLE_CIRCULANT_FRONTIER, {"result.json": result}, challenge, source_digest
    )
    assert failed.outcome == "FAILED"
    assert failed.details["reason"] == "not_first_nonce_order_result"
    assert failed.details["first_accepted_seed"] == 445
    assert failed.details["first_accepted_position"] == 188


def test_n24_single_circulant_nonce_profile_rejects_stale_seed_rows_and_bad_challenge() -> None:
    task, source_digest = n24_single_circulant_nonce_order_task(), "2" * 64
    challenge = n24_single_circulant_nonce_challenge(task, "0" * 63 + "1", source_digest)
    stale = n24_single_circulant_nonce_result(
        challenge,
        source_digest,
        379,
        188,
        [
            1552385, 3104770, 6209540, 12419080, 8065040, 16130080,
            15487040, 14200960, 11628800, 6484480, 12968960, 9164800,
        ],
    )
    failed = verify_computation(
        task, N24_SINGLE_CIRCULANT_FRONTIER, {"result.json": stale}, challenge, source_digest
    )
    assert failed.outcome == "FAILED"
    assert failed.details["reason"] == "not_first_nonce_order_result"
    assert failed.details["first_accepted_seed"] == 445
    assert failed.details["first_accepted_position"] == 188

    malformed = n24_single_circulant_nonce_challenge(task, "F" * 64, source_digest)
    correct = n24_single_circulant_nonce_result(
        malformed, source_digest, 445, 188, N24_SINGLE_CIRCULANT_FIXED_ROWS
    )
    rejected = verify_computation(
        task, N24_SINGLE_CIRCULANT_FRONTIER, {"result.json": correct}, malformed, source_digest
    )
    assert rejected.outcome == "FAILED"
    assert rejected.details["reason"] == "ValueError"


N24_THREEBLOCK_CIRCULANT_FRONTIER = (
    b'{"doubly_even":true,"family":"n24_threeblock_circulant_3x3_4x4_v1",'
    b'"k":12,"minimum_distance":8,"n":24,"self_dual":true}'
)


def n24_threeblock_circulant_nonce_order_task() -> ComputationTaskSpec:
    return ComputationTaskSpec(
        task_template_id="docker_python_computation_v1",
        objective="Replay the sealed n24 three-block-circulant nonce challenge.",
        frontier_digest=hashlib.sha256(N24_THREEBLOCK_CIRCULANT_FRONTIER).hexdigest(),
        expected_output_files=("result.json",),
        verification_profile="n24_threeblock_circulant_nonce_order_v1",
        model_profile="codex-sol-computation-v1",
        rationale="Exercise the independent n24 three-block nonce verifier.",
    )


def n24_threeblock_circulant_nonce_challenge(
    task: ComputationTaskSpec, nonce_hex: str, source_digest: str
) -> bytes:
    return json.dumps(
        {
            "candidate_count": 4096,
            "family": "n24_threeblock_circulant_3x3_4x4_v1",
            "frontier_digest": task.frontier_digest,
            "nonce_hex": nonce_hex,
            "protocol": "dcss-n24-threeblock-circulant-nonce-order-v1",
            "source_digest": source_digest,
            "task_id": canonicalize_task(task).task_id,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode()


def n24_threeblock_circulant_nonce_result(
    challenge_bytes: bytes,
    source_digest: str,
    triple: list[int],
    position: int,
    rows: list[int],
) -> bytes:
    return json.dumps(
        {
            "candidate_count": 4096,
            "challenge_digest": hashlib.sha256(challenge_bytes).hexdigest(),
            "first_accepted_triple": triple,
            "first_accepted_position": position,
            "generator_rows": rows,
            "source_digest": source_digest,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode()


N24_THREEBLOCK_CIRCULANT_FIXED_ROWS = [
    4075521,
    7168002,
    13352964,
    9932808,
    14888976,
    14049312,
    12369984,
    7966848,
    3399936,
    6738432,
    13415424,
    10057728,
]


def test_n24_threeblock_circulant_nonce_profile_replays_full_4096_triple_order() -> None:
    task, source_digest = n24_threeblock_circulant_nonce_order_task(), "2" * 64
    challenge = n24_threeblock_circulant_nonce_challenge(task, "0" * 63 + "1", source_digest)
    result = n24_threeblock_circulant_nonce_result(
        challenge, source_digest, [3, 14, 3], 43, N24_THREEBLOCK_CIRCULANT_FIXED_ROWS
    )
    passed = verify_computation(
        task, N24_THREEBLOCK_CIRCULANT_FRONTIER, {"result.json": result}, challenge, source_digest
    )
    assert passed.outcome == "PASSED"
    assert passed.tier == "exact-replayable"
    assert passed.details == {
        "verification_profile": "n24_threeblock_circulant_nonce_order_v1",
        "candidate_count": 4096,
        "family": "n24_threeblock_circulant_3x3_4x4_v1",
        "frontier_digest": task.frontier_digest,
        "nonce_hex": "0" * 63 + "1",
        "protocol": "dcss-n24-threeblock-circulant-nonce-order-v1",
        "source_digest": source_digest,
        "task_id": canonicalize_task(task).task_id,
        "challenge_digest": hashlib.sha256(challenge).hexdigest(),
        "first_accepted_triple": [3, 14, 3],
        "first_accepted_position": 43,
    }


def test_n24_threeblock_circulant_nonce_profile_rejects_canonical_index_as_nonce_position() -> None:
    task, source_digest = n24_threeblock_circulant_nonce_order_task(), "2" * 64
    challenge = n24_threeblock_circulant_nonce_challenge(task, "0" * 63 + "1", source_digest)
    result = n24_threeblock_circulant_nonce_result(
        challenge, source_digest, [3, 14, 3], 995, N24_THREEBLOCK_CIRCULANT_FIXED_ROWS
    )
    failed = verify_computation(
        task, N24_THREEBLOCK_CIRCULANT_FRONTIER, {"result.json": result}, challenge, source_digest
    )
    assert failed.outcome == "FAILED"
    assert failed.details["reason"] == "not_first_nonce_order_result"
    assert failed.details["first_accepted_triple"] == [3, 14, 3]
    assert failed.details["first_accepted_position"] == 43


def test_n24_threeblock_circulant_nonce_profile_rejects_stale_triple_and_bad_challenge() -> None:
    task, source_digest = n24_threeblock_circulant_nonce_order_task(), "2" * 64
    challenge = n24_threeblock_circulant_nonce_challenge(task, "0" * 63 + "1", source_digest)
    stale = n24_threeblock_circulant_nonce_result(
        challenge,
        source_digest,
        [3, 3, 13],
        43,
        [
            13840385, 11952130, 8175620, 15306760, 3395600, 6729760,
            13398080, 10084480, 4010240, 7037440, 13091840, 10393600,
        ],
    )
    failed = verify_computation(
        task, N24_THREEBLOCK_CIRCULANT_FRONTIER, {"result.json": stale}, challenge, source_digest
    )
    assert failed.outcome == "FAILED"
    assert failed.details["reason"] == "not_first_nonce_order_result"
    assert failed.details["first_accepted_triple"] == [3, 14, 3]
    assert failed.details["first_accepted_position"] == 43

    malformed = n24_threeblock_circulant_nonce_challenge(task, "F" * 64, source_digest)
    correct = n24_threeblock_circulant_nonce_result(
        malformed, source_digest, [3, 14, 3], 43, N24_THREEBLOCK_CIRCULANT_FIXED_ROWS
    )
    rejected = verify_computation(
        task, N24_THREEBLOCK_CIRCULANT_FRONTIER, {"result.json": correct}, malformed, source_digest
    )
    assert rejected.outcome == "FAILED"
    assert rejected.details["reason"] == "ValueError"


def test_verifier_fails_closed_for_a_profile_that_bypasses_model_validation() -> None:
    task = sum_task().model_copy(update={"verification_profile": "unrecognized_profile"})
    verification = verify_computation(task, b"{}", {"result.json": b"{}"})
    assert verification.outcome == "FAILED"
    assert verification.details["reason"] == "unknown_verification_profile"
