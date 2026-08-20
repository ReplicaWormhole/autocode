"""Independently written semantic verifiers for explicit computation profiles."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations

from .binary_code import binary_codewords, binary_rank
from .canonical import canonicalize_task
from .models import ComputationTaskSpec
from .toy_code import candidate_from_index, is_valid_generator_pair


@dataclass(frozen=True, slots=True)
class ComputationVerification:
    outcome: str
    tier: str
    details: dict[str, object]


def verify_computation(
    task: ComputationTaskSpec,
    frontier_bytes: bytes,
    output_bytes: dict[str, bytes],
    challenge_bytes: bytes | None = None,
    source_digest: str | None = None,
) -> ComputationVerification:
    """Verify only the declared profile; unknown/generic work stays exploratory."""
    if task.verification_profile == "output_manifest_v1":
        return ComputationVerification(
            "INCONCLUSIVE",
            "exploratory",
            {"verification_profile": task.verification_profile},
        )
    if task.verification_profile == "sum_numbers_json_v1":
        return _verify_sum_numbers(frontier_bytes, output_bytes)
    if task.verification_profile == "toy_binary_self_dual_code_v1":
        return _verify_toy_binary_self_dual_code(frontier_bytes, output_bytes)
    if task.verification_profile == "n24_cyclic_degree11_weight7_packed_first_v1":
        return _verify_n24_cyclic_degree11_weight7_packed_first(frontier_bytes, output_bytes)
    if task.verification_profile == "n24_cyclic_degree11_weight7_nonce_order_v1":
        return _verify_n24_cyclic_degree11_weight7_nonce_order(
            task, frontier_bytes, output_bytes, challenge_bytes, source_digest
        )
    if task.verification_profile == "n16_block_circulant_nonce_order_v1":
        return _verify_n16_block_circulant_nonce_order(
            task, frontier_bytes, output_bytes, challenge_bytes, source_digest
        )
    if task.verification_profile == "n16_fourblock_circulant_nonce_order_v1":
        return _verify_n16_fourblock_circulant_nonce_order(
            task, frontier_bytes, output_bytes, challenge_bytes, source_digest
        )
    if task.verification_profile == "n24_single_circulant_nonce_order_v1":
        return _verify_n24_single_circulant_nonce_order(
            task, frontier_bytes, output_bytes, challenge_bytes, source_digest
        )
    if task.verification_profile == "n24_threeblock_circulant_nonce_order_v1":
        return _verify_n24_threeblock_circulant_nonce_order(
            task, frontier_bytes, output_bytes, challenge_bytes, source_digest
        )
    if task.verification_profile == "binary_linear_code_generator_v1":
        return _verify_binary_linear_code_generator(frontier_bytes, output_bytes)
    return ComputationVerification(
        "FAILED",
        "verification-failed",
        {"verification_profile": task.verification_profile, "reason": "unknown_verification_profile"},
    )


def _verify_sum_numbers(
    frontier_bytes: bytes, output_bytes: dict[str, bytes]
) -> ComputationVerification:
    """Recompute a small integer sum without trusting generated source or output shape."""
    try:
        frontier = json.loads(frontier_bytes)
        numbers = frontier["numbers"]
        if not isinstance(numbers, list) or any(type(value) is not int for value in numbers):
            raise ValueError("numbers must be a JSON array of integers")
        observed = json.loads(output_bytes["result.json"])
        if set(observed) != {"sum"} or type(observed["sum"]) is not int:
            raise ValueError("result must be exactly a JSON object with integer sum")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        return ComputationVerification(
            "FAILED",
            "verification-failed",
            {"verification_profile": "sum_numbers_json_v1", "reason": type(error).__name__},
        )
    expected = sum(numbers)
    if observed["sum"] != expected:
        return ComputationVerification(
            "FAILED",
            "verification-failed",
            {
                "verification_profile": "sum_numbers_json_v1",
                "expected_sum": expected,
                "observed_sum": observed["sum"],
            },
        )
    return ComputationVerification(
        "PASSED",
        "exact-replayable",
        {"verification_profile": "sum_numbers_json_v1", "expected_sum": expected},
    )


def _verify_toy_binary_self_dual_code(
    frontier_bytes: bytes, output_bytes: dict[str, bytes]
) -> ComputationVerification:
    """Independently re-enumerate the finite toy interval and compare the result."""
    try:
        frontier = json.loads(frontier_bytes)
        start, stop = frontier["candidate_start"], frontier["candidate_stop"]
        if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= 256:
            raise ValueError("invalid candidate interval")
        observed = json.loads(output_bytes["result.json"])
        if set(observed) != {"searched_start", "searched_stop", "generator_rows"}:
            raise ValueError("result shape differs from the profile")
        rows = observed["generator_rows"]
        if (
            observed["searched_start"] != start
            or observed["searched_stop"] != stop
            or not isinstance(rows, list)
            or len(rows) != 2
            or any(type(row) is not int or not 0 <= row <= 15 for row in rows)
        ):
            raise ValueError("result values differ from the declared interval contract")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        return ComputationVerification(
            "FAILED",
            "verification-failed",
            {
                "verification_profile": "toy_binary_self_dual_code_v1",
                "reason": type(error).__name__,
            },
        )
    expected: tuple[int, int] | None = None
    for index in range(start, stop):
        candidate = candidate_from_index(index)
        if is_valid_generator_pair(candidate):
            expected = candidate
            break
    if tuple(rows) != expected:
        return ComputationVerification(
            "FAILED",
            "verification-failed",
            {
                "verification_profile": "toy_binary_self_dual_code_v1",
                "expected_generator_rows": expected,
                "observed_generator_rows": rows,
            },
        )
    return ComputationVerification(
        "PASSED",
        "exact-replayable",
        {"verification_profile": "toy_binary_self_dual_code_v1", "generator_rows": expected},
    )


def _verify_binary_linear_code_generator(
    frontier_bytes: bytes, output_bytes: dict[str, bytes]
) -> ComputationVerification:
    """Independently check a bounded binary linear-code generator matrix."""
    profile = "binary_linear_code_generator_v1"
    try:
        frontier = json.loads(frontier_bytes)
        n, k, minimum_distance = (
            frontier["n"],
            frontier["k"],
            frontier["minimum_distance"],
        )
        self_dual, doubly_even = frontier["self_dual"], frontier["doubly_even"]
        if (
            type(n) is not int
            or type(k) is not int
            or type(minimum_distance) is not int
            or type(self_dual) is not bool
            or type(doubly_even) is not bool
            or not 1 <= n <= 24
            or not 1 <= k <= min(n, 12)
            or not 1 <= minimum_distance <= n
            or (self_dual and n != 2 * k)
        ):
            raise ValueError("invalid bounded binary-code frontier")
        observed = json.loads(output_bytes["result.json"])
        if set(observed) != {"generator_rows"}:
            raise ValueError("result shape differs from binary-code profile")
        values = observed["generator_rows"]
        if (
            not isinstance(values, list)
            or len(values) != k
            or any(type(row) is not int or not 0 <= row < (1 << n) for row in values)
        ):
            raise ValueError("invalid generator rows")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        return ComputationVerification(
            "FAILED",
            "verification-failed",
            {"verification_profile": profile, "reason": type(error).__name__},
        )
    rows = tuple(values)
    if binary_rank(rows) != k:
        return _binary_code_failure(profile, "rank", n, k)
    words = binary_codewords(rows)
    if len(set(words)) != 1 << k:
        return _binary_code_failure(profile, "span", n, k)
    observed_distance = min(word.bit_count() for word in words if word)
    if observed_distance < minimum_distance:
        return _binary_code_failure(profile, "minimum_distance", n, k, observed_distance)
    if self_dual and any((left & right).bit_count() % 2 for left in rows for right in rows):
        return _binary_code_failure(profile, "self_duality", n, k, observed_distance)
    if doubly_even and any(word.bit_count() % 4 for word in words):
        return _binary_code_failure(profile, "doubly_even", n, k, observed_distance)
    return ComputationVerification(
        "PASSED",
        "exact-replayable",
        {
            "verification_profile": profile,
            "n": n,
            "k": k,
            "minimum_distance": observed_distance,
            "self_dual": self_dual,
            "doubly_even": doubly_even,
        },
    )


_N24_PACKED_FRONTIER = {
    "doubly_even": True,
    "family": "n24_cyclic_degree11_endpoint_one_weight7_packed_order_v1",
    "k": 12,
    "minimum_distance": 8,
    "n": 24,
    "self_dual": True,
}
_N24_PACKED_PROFILE = "n24_cyclic_degree11_weight7_packed_first_v1"
_N24_NONCE_PROFILE = "n24_cyclic_degree11_weight7_nonce_order_v1"
_N24_NONCE_PROTOCOL = "dcss-n24-nonce-order-v1"
_N16_BLOCK_FRONTIER = {
    "doubly_even": True,
    "family": "n16_block_circulant_4x4_pairs_v1",
    "k": 8,
    "minimum_distance": 4,
    "n": 16,
    "self_dual": True,
}
_N16_BLOCK_NONCE_PROFILE = "n16_block_circulant_nonce_order_v1"
_N16_BLOCK_NONCE_PROTOCOL = "dcss-n16-block-circulant-nonce-order-v1"
_N16_FOURBLOCK_FRONTIER = {
    "doubly_even": True,
    "family": "n16_fourblock_circulant_4x4_v1",
    "k": 8,
    "minimum_distance": 4,
    "n": 16,
    "self_dual": True,
}
_N16_FOURBLOCK_NONCE_PROFILE = "n16_fourblock_circulant_nonce_order_v1"
_N16_FOURBLOCK_NONCE_PROTOCOL = "dcss-n16-fourblock-circulant-nonce-order-v1"
_N24_SINGLE_CIRCULANT_FRONTIER = {
    "doubly_even": True,
    "family": "n24_single_12x12_circulant_G_I_A_v1",
    "k": 12,
    "minimum_distance": 8,
    "n": 24,
    "self_dual": True,
}
_N24_SINGLE_CIRCULANT_NONCE_PROFILE = "n24_single_circulant_nonce_order_v1"
_N24_SINGLE_CIRCULANT_NONCE_PROTOCOL = "dcss-n24-single-circulant-nonce-order-v1"
_N24_THREEBLOCK_CIRCULANT_FRONTIER = {
    "doubly_even": True,
    "family": "n24_threeblock_circulant_3x3_4x4_v1",
    "k": 12,
    "minimum_distance": 8,
    "n": 24,
    "self_dual": True,
}
_N24_THREEBLOCK_CIRCULANT_NONCE_PROFILE = "n24_threeblock_circulant_nonce_order_v1"
_N24_THREEBLOCK_CIRCULANT_NONCE_PROTOCOL = "dcss-n24-threeblock-circulant-nonce-order-v1"


def _verify_n24_cyclic_degree11_weight7_packed_first(
    frontier_bytes: bytes, output_bytes: dict[str, bytes]
) -> ComputationVerification:
    """Replay the fixed 252-polynomial family without using the generic verifier."""
    try:
        frontier = json.loads(frontier_bytes)
        if frontier != _N24_PACKED_FRONTIER:
            raise ValueError("frontier is not the fixed packed-order family")
        observed = json.loads(output_bytes["result.json"])
        if set(observed) != {"generator_rows"}:
            raise ValueError("result shape differs from packed-order profile")
        values = observed["generator_rows"]
        if (
            not isinstance(values, list)
            or len(values) != 12
            or any(type(row) is not int or not 0 <= row < (1 << 24) for row in values)
        ):
            raise ValueError("invalid packed generator rows")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        return ComputationVerification(
            "FAILED",
            "verification-failed",
            {"verification_profile": _N24_PACKED_PROFILE, "reason": type(error).__name__},
        )

    replay = _replay_n24_packed_family()
    if replay is None:
        return ComputationVerification(
            "FAILED",
            "verification-failed",
            {"verification_profile": _N24_PACKED_PROFILE, "reason": "oracle_invariant"},
        )
    accepted, first_rows = replay
    if tuple(values) != first_rows:
        return ComputationVerification(
            "FAILED",
            "verification-failed",
            {
                "verification_profile": _N24_PACKED_PROFILE,
                "reason": "not_first_packed_result",
                "first_polynomial": 2787,
            },
        )
    return ComputationVerification(
        "PASSED",
        "exact-replayable",
        {
            "verification_profile": _N24_PACKED_PROFILE,
            "candidate_count": 252,
            "accepted_polynomials": [polynomial for polynomial, _, _ in accepted],
            "first_accepted_index": 87,
            "first_polynomial": 2787,
            "n": 24,
            "k": 12,
            "minimum_distance": 8,
        },
    )


def _verify_n24_cyclic_degree11_weight7_nonce_order(
    task: ComputationTaskSpec,
    frontier_bytes: bytes,
    output_bytes: dict[str, bytes],
    challenge_bytes: bytes | None,
    source_digest: str | None,
) -> ComputationVerification:
    """Replay the nonce/source-bound order of the fixed 252-polynomial family."""
    receipt: dict[str, object] = {"verification_profile": _N24_NONCE_PROFILE}
    try:
        if challenge_bytes is None or source_digest is None:
            raise ValueError("nonce profile requires sealed source and challenge bytes")
        if not _is_lower_sha256(source_digest):
            raise ValueError("invalid sealed source digest")
        frontier = json.loads(frontier_bytes)
        if frontier != _N24_PACKED_FRONTIER:
            raise ValueError("frontier is not the fixed packed-order family")
        actual_frontier_digest = sha256(frontier_bytes).hexdigest()
        if task.frontier_digest != actual_frontier_digest:
            raise ValueError("task frontier digest does not bind frontier bytes")

        challenge = json.loads(challenge_bytes)
        expected_challenge_keys = {
            "candidate_count", "family", "frontier_digest", "nonce_hex", "protocol", "source_digest", "task_id"
        }
        if set(challenge) != expected_challenge_keys:
            raise ValueError("challenge shape differs from nonce profile")
        canonical_challenge = json.dumps(
            challenge, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
        if canonical_challenge != challenge_bytes:
            raise ValueError("challenge bytes are not canonical")
        nonce_hex = challenge["nonce_hex"]
        if (
            type(challenge["candidate_count"]) is not int
            or challenge["candidate_count"] != 252
            or challenge["family"] != _N24_PACKED_FRONTIER["family"]
            or challenge["frontier_digest"] != actual_frontier_digest
            or challenge["protocol"] != _N24_NONCE_PROTOCOL
            or not _is_lower_sha256(nonce_hex)
            or challenge["source_digest"] != source_digest
            or challenge["task_id"] != canonicalize_task(task).task_id
        ):
            raise ValueError("challenge values do not bind the nonce execution")
        nonce = bytes.fromhex(nonce_hex)
        receipt.update(
            {
                "challenge_digest": sha256(challenge_bytes).hexdigest(),
                "candidate_count": challenge["candidate_count"],
                "protocol": challenge["protocol"],
                "source_digest": challenge["source_digest"],
            }
        )

        if set(output_bytes) != {"result.json"}:
            raise ValueError("nonce profile requires exactly result.json")
        observed = json.loads(output_bytes["result.json"])
        expected_result_keys = {
            "challenge_digest", "candidate_count", "first_accepted_polynomial",
            "first_accepted_position", "generator_rows", "source_digest",
        }
        if set(observed) != expected_result_keys:
            raise ValueError("result shape differs from nonce profile")
        rows = observed["generator_rows"]
        if (
            observed["challenge_digest"] != sha256(challenge_bytes).hexdigest()
            or observed["candidate_count"] != 252
            or observed["source_digest"] != source_digest
            or type(observed["first_accepted_polynomial"]) is not int
            or type(observed["first_accepted_position"]) is not int
            or not isinstance(rows, list)
            or len(rows) != 12
            or any(type(row) is not int or not 0 <= row < (1 << 24) for row in rows)
        ):
            raise ValueError("invalid nonce-profile result values")
    except (KeyError, TypeError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
        receipt["reason"] = type(error).__name__
        return ComputationVerification(
            "FAILED", "verification-failed", receipt
        )

    replay = _replay_n24_packed_family()
    if replay is None:
        receipt["reason"] = "oracle_invariant"
        return ComputationVerification(
            "FAILED", "verification-failed", receipt
        )
    accepted, _ = replay
    polynomials = _n24_packed_polynomials()
    accepted_by_polynomial = {polynomial: rows for polynomial, _, rows in accepted}
    order = sorted(
        range(len(polynomials)),
        key=lambda index: (
            sha256(
                _N24_NONCE_PROTOCOL.encode("ascii") + b"\0" + nonce
                + bytes.fromhex(source_digest) + index.to_bytes(2, "big")
            ).digest(),
            index,
        ),
    )
    expected_position, expected_index = next(
        (position, index)
        for position, index in enumerate(order)
        if polynomials[index] in accepted_by_polynomial
    )
    expected_polynomial = polynomials[expected_index]
    receipt.update(
        {
            "first_accepted_polynomial": expected_polynomial,
            "first_accepted_position": expected_position,
        }
    )
    if (
        observed["first_accepted_polynomial"] != expected_polynomial
        or observed["first_accepted_position"] != expected_position
        or tuple(observed["generator_rows"]) != accepted_by_polynomial[expected_polynomial]
    ):
        receipt["reason"] = "not_first_nonce_order_result"
        return ComputationVerification(
            "FAILED", "verification-failed", receipt
        )
    return ComputationVerification(
        "PASSED", "exact-replayable", receipt
    )


def _verify_n16_block_circulant_nonce_order(
    task: ComputationTaskSpec,
    frontier_bytes: bytes,
    output_bytes: dict[str, bytes],
    challenge_bytes: bytes | None,
    source_digest: str | None,
) -> ComputationVerification:
    """Replay the nonce/source-bound order of the closed 256-pair n=16 family."""
    receipt: dict[str, object] = {"verification_profile": _N16_BLOCK_NONCE_PROFILE}
    try:
        if challenge_bytes is None or source_digest is None:
            raise ValueError("nonce profile requires sealed source and challenge bytes")
        if not _is_lower_sha256(source_digest):
            raise ValueError("invalid sealed source digest")
        frontier = json.loads(frontier_bytes)
        if frontier != _N16_BLOCK_FRONTIER:
            raise ValueError("frontier is not the fixed n16 block-circulant family")
        actual_frontier_digest = sha256(frontier_bytes).hexdigest()
        if task.frontier_digest != actual_frontier_digest:
            raise ValueError("task frontier digest does not bind frontier bytes")

        challenge = json.loads(challenge_bytes)
        expected_challenge_keys = {
            "candidate_count", "family", "frontier_digest", "nonce_hex", "protocol", "source_digest", "task_id"
        }
        if set(challenge) != expected_challenge_keys:
            raise ValueError("challenge shape differs from nonce profile")
        canonical_challenge = json.dumps(
            challenge, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
        if canonical_challenge != challenge_bytes:
            raise ValueError("challenge bytes are not canonical")
        nonce_hex = challenge["nonce_hex"]
        if (
            type(challenge["candidate_count"]) is not int
            or challenge["candidate_count"] != 256
            or challenge["family"] != _N16_BLOCK_FRONTIER["family"]
            or challenge["frontier_digest"] != actual_frontier_digest
            or challenge["protocol"] != _N16_BLOCK_NONCE_PROTOCOL
            or not _is_lower_sha256(nonce_hex)
            or challenge["source_digest"] != source_digest
            or challenge["task_id"] != canonicalize_task(task).task_id
        ):
            raise ValueError("challenge values do not bind the nonce execution")
        nonce = bytes.fromhex(nonce_hex)
        # Preserve every sealed fact after parsing so semantic failures are auditable.
        receipt.update(challenge)
        receipt["challenge_digest"] = sha256(challenge_bytes).hexdigest()

        if set(output_bytes) != {"result.json"}:
            raise ValueError("nonce profile requires exactly result.json")
        observed = json.loads(output_bytes["result.json"])
        expected_result_keys = {
            "challenge_digest", "candidate_count", "first_accepted_pair",
            "first_accepted_position", "generator_rows", "source_digest",
        }
        if set(observed) != expected_result_keys:
            raise ValueError("result shape differs from nonce profile")
        rows = observed["generator_rows"]
        if (
            observed["challenge_digest"] != receipt["challenge_digest"]
            or observed["candidate_count"] != 256
            or observed["source_digest"] != source_digest
            or not isinstance(observed["first_accepted_pair"], list)
            or len(observed["first_accepted_pair"]) != 2
            or any(type(value) is not int or not 0 <= value < 16 for value in observed["first_accepted_pair"])
            or type(observed["first_accepted_position"]) is not int
            or not isinstance(rows, list)
            or len(rows) != 8
            or any(type(row) is not int or not 0 <= row < (1 << 16) for row in rows)
        ):
            raise ValueError("invalid nonce-profile result values")
    except (KeyError, TypeError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
        receipt["reason"] = type(error).__name__
        return ComputationVerification("FAILED", "verification-failed", receipt)

    accepted = _replay_n16_block_circulant_family()
    if accepted is None:
        receipt["reason"] = "oracle_invariant"
        return ComputationVerification("FAILED", "verification-failed", receipt)
    accepted_by_index = {index: rows for index, rows in accepted}
    order = sorted(
        range(256),
        key=lambda index: (
            sha256(
                _N16_BLOCK_NONCE_PROTOCOL.encode("ascii") + b"\0" + nonce
                + bytes.fromhex(source_digest) + index.to_bytes(2, "big")
            ).digest(),
            index,
        ),
    )
    expected_position, expected_index = next(
        (position, index)
        for position, index in enumerate(order)
        if index in accepted_by_index
    )
    receipt.update(
        {
            "first_accepted_pair": [expected_index // 16, expected_index % 16],
            "first_accepted_position": expected_position,
        }
    )
    if (
        observed["first_accepted_pair"] != receipt["first_accepted_pair"]
        or observed["first_accepted_position"] != expected_position
        or tuple(observed["generator_rows"]) != accepted_by_index[expected_index]
    ):
        receipt["reason"] = "not_first_nonce_order_result"
        return ComputationVerification("FAILED", "verification-failed", receipt)
    return ComputationVerification("PASSED", "exact-replayable", receipt)


def _verify_n24_single_circulant_nonce_order(
    task: ComputationTaskSpec,
    frontier_bytes: bytes,
    output_bytes: dict[str, bytes],
    challenge_bytes: bytes | None,
    source_digest: str | None,
) -> ComputationVerification:
    """Replay the sealed nonce order of the fixed 4,096-seed n=24 family."""
    receipt: dict[str, object] = {"verification_profile": _N24_SINGLE_CIRCULANT_NONCE_PROFILE}
    try:
        if challenge_bytes is None or source_digest is None:
            raise ValueError("nonce profile requires sealed source and challenge bytes")
        if not _is_lower_sha256(source_digest):
            raise ValueError("invalid sealed source digest")
        frontier = json.loads(frontier_bytes)
        if frontier != _N24_SINGLE_CIRCULANT_FRONTIER:
            raise ValueError("frontier is not the fixed n24 single-circulant family")
        actual_frontier_digest = sha256(frontier_bytes).hexdigest()
        if task.frontier_digest != actual_frontier_digest:
            raise ValueError("task frontier digest does not bind frontier bytes")

        challenge = json.loads(challenge_bytes)
        expected_challenge_keys = {
            "candidate_count", "family", "frontier_digest", "nonce_hex", "protocol", "source_digest", "task_id"
        }
        if set(challenge) != expected_challenge_keys:
            raise ValueError("challenge shape differs from nonce profile")
        canonical_challenge = json.dumps(
            challenge, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
        if canonical_challenge != challenge_bytes:
            raise ValueError("challenge bytes are not canonical")
        nonce_hex = challenge["nonce_hex"]
        if (
            type(challenge["candidate_count"]) is not int
            or challenge["candidate_count"] != 4096
            or challenge["family"] != _N24_SINGLE_CIRCULANT_FRONTIER["family"]
            or challenge["frontier_digest"] != actual_frontier_digest
            or challenge["protocol"] != _N24_SINGLE_CIRCULANT_NONCE_PROTOCOL
            or not _is_lower_sha256(nonce_hex)
            or challenge["source_digest"] != source_digest
            or challenge["task_id"] != canonicalize_task(task).task_id
        ):
            raise ValueError("challenge values do not bind the nonce execution")
        nonce = bytes.fromhex(nonce_hex)
        receipt.update(challenge)
        receipt["challenge_digest"] = sha256(challenge_bytes).hexdigest()

        if set(output_bytes) != {"result.json"}:
            raise ValueError("nonce profile requires exactly result.json")
        observed = json.loads(output_bytes["result.json"])
        expected_result_keys = {
            "challenge_digest", "candidate_count", "first_accepted_seed",
            "first_accepted_position", "generator_rows", "source_digest",
        }
        if set(observed) != expected_result_keys:
            raise ValueError("result shape differs from nonce profile")
        rows = observed["generator_rows"]
        if (
            observed["challenge_digest"] != receipt["challenge_digest"]
            or observed["candidate_count"] != 4096
            or observed["source_digest"] != source_digest
            or type(observed["first_accepted_seed"]) is not int
            or not 0 <= observed["first_accepted_seed"] < 4096
            or type(observed["first_accepted_position"]) is not int
            or not isinstance(rows, list)
            or len(rows) != 12
            or any(type(row) is not int or not 0 <= row < (1 << 24) for row in rows)
        ):
            raise ValueError("invalid nonce-profile result values")
    except (KeyError, TypeError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
        receipt["reason"] = type(error).__name__
        return ComputationVerification("FAILED", "verification-failed", receipt)

    accepted = _replay_n24_single_circulant_family()
    if accepted is None:
        receipt["reason"] = "oracle_invariant"
        return ComputationVerification("FAILED", "verification-failed", receipt)
    accepted_by_seed = dict(accepted)
    order = sorted(
        range(4096),
        key=lambda index: (
            sha256(
                _N24_SINGLE_CIRCULANT_NONCE_PROTOCOL.encode("ascii") + b"\0" + nonce
                + bytes.fromhex(source_digest) + index.to_bytes(2, "big")
            ).digest(),
            index,
        ),
    )
    expected_position, expected_seed = next(
        (position, index)
        for position, index in enumerate(order)
        if index in accepted_by_seed
    )
    receipt.update(
        {
            "first_accepted_seed": expected_seed,
            "first_accepted_position": expected_position,
        }
    )
    if (
        observed["first_accepted_seed"] != expected_seed
        or observed["first_accepted_position"] != expected_position
        or tuple(observed["generator_rows"]) != accepted_by_seed[expected_seed]
    ):
        receipt["reason"] = "not_first_nonce_order_result"
        return ComputationVerification("FAILED", "verification-failed", receipt)
    return ComputationVerification("PASSED", "exact-replayable", receipt)


def _verify_n24_threeblock_circulant_nonce_order(
    task: ComputationTaskSpec,
    frontier_bytes: bytes,
    output_bytes: dict[str, bytes],
    challenge_bytes: bytes | None,
    source_digest: str | None,
) -> ComputationVerification:
    """Replay the sealed nonce order of the fixed 4,096-triple n=24 family."""
    receipt: dict[str, object] = {"verification_profile": _N24_THREEBLOCK_CIRCULANT_NONCE_PROFILE}
    try:
        if challenge_bytes is None or source_digest is None:
            raise ValueError("nonce profile requires sealed source and challenge bytes")
        if not _is_lower_sha256(source_digest):
            raise ValueError("invalid sealed source digest")
        frontier = json.loads(frontier_bytes)
        if frontier != _N24_THREEBLOCK_CIRCULANT_FRONTIER:
            raise ValueError("frontier is not the fixed n24 three-block-circulant family")
        actual_frontier_digest = sha256(frontier_bytes).hexdigest()
        if task.frontier_digest != actual_frontier_digest:
            raise ValueError("task frontier digest does not bind frontier bytes")

        challenge = json.loads(challenge_bytes)
        expected_challenge_keys = {
            "candidate_count", "family", "frontier_digest", "nonce_hex", "protocol", "source_digest", "task_id"
        }
        if set(challenge) != expected_challenge_keys:
            raise ValueError("challenge shape differs from nonce profile")
        canonical_challenge = json.dumps(
            challenge, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
        if canonical_challenge != challenge_bytes:
            raise ValueError("challenge bytes are not canonical")
        nonce_hex = challenge["nonce_hex"]
        if (
            type(challenge["candidate_count"]) is not int
            or challenge["candidate_count"] != 4096
            or challenge["family"] != _N24_THREEBLOCK_CIRCULANT_FRONTIER["family"]
            or challenge["frontier_digest"] != actual_frontier_digest
            or challenge["protocol"] != _N24_THREEBLOCK_CIRCULANT_NONCE_PROTOCOL
            or not _is_lower_sha256(nonce_hex)
            or challenge["source_digest"] != source_digest
            or challenge["task_id"] != canonicalize_task(task).task_id
        ):
            raise ValueError("challenge values do not bind the nonce execution")
        nonce = bytes.fromhex(nonce_hex)
        receipt.update(challenge)
        receipt["challenge_digest"] = sha256(challenge_bytes).hexdigest()

        if set(output_bytes) != {"result.json"}:
            raise ValueError("nonce profile requires exactly result.json")
        observed = json.loads(output_bytes["result.json"])
        expected_result_keys = {
            "challenge_digest", "candidate_count", "first_accepted_triple",
            "first_accepted_position", "generator_rows", "source_digest",
        }
        if set(observed) != expected_result_keys:
            raise ValueError("result shape differs from nonce profile")
        rows = observed["generator_rows"]
        selected = observed["first_accepted_triple"]
        if (
            observed["challenge_digest"] != receipt["challenge_digest"]
            or observed["candidate_count"] != 4096
            or observed["source_digest"] != source_digest
            or not isinstance(selected, list)
            or len(selected) != 3
            or any(type(value) is not int or not 0 <= value < 16 for value in selected)
            or type(observed["first_accepted_position"]) is not int
            or not isinstance(rows, list)
            or len(rows) != 12
            or any(type(row) is not int or not 0 <= row < (1 << 24) for row in rows)
        ):
            raise ValueError("invalid nonce-profile result values")
    except (KeyError, TypeError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
        receipt["reason"] = type(error).__name__
        return ComputationVerification("FAILED", "verification-failed", receipt)

    accepted = _replay_n24_threeblock_circulant_family()
    if accepted is None:
        receipt["reason"] = "oracle_invariant"
        return ComputationVerification("FAILED", "verification-failed", receipt)
    accepted_by_index = {index: rows for index, rows in accepted}
    order = sorted(
        range(4096),
        key=lambda index: (
            sha256(
                _N24_THREEBLOCK_CIRCULANT_NONCE_PROTOCOL.encode("ascii") + b"\0" + nonce
                + bytes.fromhex(source_digest) + index.to_bytes(2, "big")
            ).digest(),
            index,
        ),
    )
    expected_position, expected_index = next(
        (position, index)
        for position, index in enumerate(order)
        if index in accepted_by_index
    )
    expected_triple = [expected_index // 256, (expected_index // 16) % 16, expected_index % 16]
    receipt.update(
        {
            "first_accepted_triple": expected_triple,
            "first_accepted_position": expected_position,
        }
    )
    if (
        observed["first_accepted_triple"] != expected_triple
        or observed["first_accepted_position"] != expected_position
        or tuple(observed["generator_rows"]) != accepted_by_index[expected_index]
    ):
        receipt["reason"] = "not_first_nonce_order_result"
        return ComputationVerification("FAILED", "verification-failed", receipt)
    return ComputationVerification("PASSED", "exact-replayable", receipt)


def _verify_n16_fourblock_circulant_nonce_order(
    task: ComputationTaskSpec,
    frontier_bytes: bytes,
    output_bytes: dict[str, bytes],
    challenge_bytes: bytes | None,
    source_digest: str | None,
) -> ComputationVerification:
    """Replay the nonce/source-bound order of the closed 65,536-tuple n=16 family."""
    receipt: dict[str, object] = {"verification_profile": _N16_FOURBLOCK_NONCE_PROFILE}
    try:
        if challenge_bytes is None or source_digest is None:
            raise ValueError("nonce profile requires sealed source and challenge bytes")
        if not _is_lower_sha256(source_digest):
            raise ValueError("invalid sealed source digest")
        frontier = json.loads(frontier_bytes)
        if frontier != _N16_FOURBLOCK_FRONTIER:
            raise ValueError("frontier is not the fixed n16 four-block-circulant family")
        actual_frontier_digest = sha256(frontier_bytes).hexdigest()
        if task.frontier_digest != actual_frontier_digest:
            raise ValueError("task frontier digest does not bind frontier bytes")

        challenge = json.loads(challenge_bytes)
        expected_challenge_keys = {
            "candidate_count", "family", "frontier_digest", "nonce_hex", "protocol", "source_digest", "task_id"
        }
        if set(challenge) != expected_challenge_keys:
            raise ValueError("challenge shape differs from nonce profile")
        canonical_challenge = json.dumps(
            challenge, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
        if canonical_challenge != challenge_bytes:
            raise ValueError("challenge bytes are not canonical")
        nonce_hex = challenge["nonce_hex"]
        if (
            type(challenge["candidate_count"]) is not int
            or challenge["candidate_count"] != 65536
            or challenge["family"] != _N16_FOURBLOCK_FRONTIER["family"]
            or challenge["frontier_digest"] != actual_frontier_digest
            or challenge["protocol"] != _N16_FOURBLOCK_NONCE_PROTOCOL
            or not _is_lower_sha256(nonce_hex)
            or challenge["source_digest"] != source_digest
            or challenge["task_id"] != canonicalize_task(task).task_id
        ):
            raise ValueError("challenge values do not bind the nonce execution")
        nonce = bytes.fromhex(nonce_hex)
        receipt.update(challenge)
        receipt["challenge_digest"] = sha256(challenge_bytes).hexdigest()

        if set(output_bytes) != {"result.json"}:
            raise ValueError("nonce profile requires exactly result.json")
        observed = json.loads(output_bytes["result.json"])
        expected_result_keys = {
            "challenge_digest", "candidate_count", "first_accepted_tuple",
            "first_accepted_position", "generator_rows", "source_digest",
        }
        if set(observed) != expected_result_keys:
            raise ValueError("result shape differs from nonce profile")
        rows = observed["generator_rows"]
        selected = observed["first_accepted_tuple"]
        if (
            observed["challenge_digest"] != receipt["challenge_digest"]
            or observed["candidate_count"] != 65536
            or observed["source_digest"] != source_digest
            or not isinstance(selected, list)
            or len(selected) != 4
            or any(type(value) is not int or not 0 <= value < 16 for value in selected)
            or type(observed["first_accepted_position"]) is not int
            or not isinstance(rows, list)
            or len(rows) != 8
            or any(type(row) is not int or not 0 <= row < (1 << 16) for row in rows)
        ):
            raise ValueError("invalid nonce-profile result values")
    except (KeyError, TypeError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
        receipt["reason"] = type(error).__name__
        return ComputationVerification("FAILED", "verification-failed", receipt)

    accepted = _replay_n16_fourblock_circulant_family()
    if accepted is None:
        receipt["reason"] = "oracle_invariant"
        return ComputationVerification("FAILED", "verification-failed", receipt)
    accepted_by_index = {index: rows for index, rows in accepted}
    order = sorted(
        range(65536),
        key=lambda index: (
            sha256(
                _N16_FOURBLOCK_NONCE_PROTOCOL.encode("ascii") + b"\0" + nonce
                + bytes.fromhex(source_digest) + index.to_bytes(2, "big")
            ).digest(),
            index,
        ),
    )
    expected_position, expected_index = next(
        (position, index)
        for position, index in enumerate(order)
        if index in accepted_by_index
    )
    receipt.update(
        {
            "first_accepted_tuple": [
                expected_index // 4096,
                (expected_index // 256) % 16,
                (expected_index // 16) % 16,
                expected_index % 16,
            ],
            "first_accepted_position": expected_position,
        }
    )
    if (
        observed["first_accepted_tuple"] != receipt["first_accepted_tuple"]
        or observed["first_accepted_position"] != expected_position
        or tuple(observed["generator_rows"]) != accepted_by_index[expected_index]
    ):
        receipt["reason"] = "not_first_nonce_order_result"
        return ComputationVerification("FAILED", "verification-failed", receipt)
    return ComputationVerification("PASSED", "exact-replayable", receipt)


def _replay_n16_block_circulant_family() -> list[tuple[int, tuple[int, ...]]] | None:
    """Independently construct and test every ordered four-bit block pair over GF(2)."""
    accepted: list[tuple[int, tuple[int, ...]]] = []
    for block_b in range(16):
        for block_c in range(16):
            rows = _n16_block_rows(block_b, block_c)
            if _n16_rows_pass(rows):
                accepted.append((16 * block_b + block_c, tuple(_n16_pack(row) for row in rows)))
    expected_indices = (
        7, 11, 13, 14, 21, 26, 37, 42, 69, 74, 81, 82, 84, 88, 112, 127,
        133, 138, 161, 162, 164, 168, 176, 191, 208, 223, 224, 239, 247, 251, 253, 254,
    )
    if len(accepted) != 32 or tuple(index for index, _ in accepted) != expected_indices:
        return None
    if accepted[0][1] != (28673, 57346, 53252, 45064, 1808, 3616, 3392, 2944):
        return None
    return accepted


def _replay_n16_fourblock_circulant_family() -> list[tuple[int, tuple[int, ...]]] | None:
    """Exhaustively test the fixed 16^4 ordered four-seed systematic family."""
    accepted: list[tuple[int, tuple[int, ...]]] = []
    for block_b in range(16):
        for block_c in range(16):
            for block_d in range(16):
                for block_e in range(16):
                    rows = _n16_fourblock_rows(block_b, block_c, block_d, block_e)
                    if _n16_rows_pass(rows):
                        index = 4096 * block_b + 256 * block_c + 16 * block_d + block_e
                        accepted.append((index, tuple(_n16_pack(row) for row in rows)))
    expected_first = (0, 7, 7, 0)
    expected_last = (15, 14, 14, 15)
    if len(accepted) != 128:
        return None
    if _n16_fourblock_tuple(accepted[0][0]) != expected_first:
        return None
    if _n16_fourblock_tuple(accepted[-1][0]) != expected_last:
        return None
    if accepted[0][1] != (28673, 57346, 53252, 45064, 1808, 3616, 3392, 2944):
        return None
    if accepted[-1][1] != (61185, 57090, 48900, 32520, 65040, 64800, 64320, 63360):
        return None
    if sum(
        tuple_ == (block_b, block_c, block_c, block_b)
        for index, _ in accepted
        for tuple_ in (_n16_fourblock_tuple(index),)
        for block_b, block_c in ((tuple_[0], tuple_[1]),)
    ) != 32:
        return None
    return accepted


def _n16_fourblock_tuple(index: int) -> tuple[int, int, int, int]:
    return index // 4096, (index // 256) % 16, (index // 16) % 16, index % 16


def _n16_fourblock_rows(
    block_b: int, block_c: int, block_d: int, block_e: int
) -> tuple[tuple[int, ...], ...]:
    def block(seed: int) -> tuple[tuple[int, ...], ...]:
        return tuple(
            tuple((seed >> ((column - row) % 4)) & 1 for column in range(4))
            for row in range(4)
        )

    upper_left, upper_right, lower_left, lower_right = (
        block(seed) for seed in (block_b, block_c, block_d, block_e)
    )
    parity = tuple(
        upper_left[row] + upper_right[row] for row in range(4)
    ) + tuple(lower_left[row] + lower_right[row] for row in range(4))
    return tuple(
        tuple(int(column == row) for column in range(8)) + parity[row]
        for row in range(8)
    )


def _n16_block_rows(block_b: int, block_c: int) -> tuple[tuple[int, ...], ...]:
    def block(seed: int) -> tuple[tuple[int, ...], ...]:
        return tuple(
            tuple((seed >> ((column - row) % 4)) & 1 for column in range(4))
            for row in range(4)
        )

    left, right = block(block_b), block(block_c)
    parity = tuple(left[row] + right[row] for row in range(4)) + tuple(
        right[row] + left[row] for row in range(4)
    )
    return tuple(
        tuple(int(column == row) for column in range(8)) + parity[row]
        for row in range(8)
    )


def _n16_rows_pass(rows: tuple[tuple[int, ...], ...]) -> bool:
    if _n16_rank(rows) != 8:
        return False
    if any(_n16_dot(left, right) for left in rows for right in rows):
        return False
    words = tuple(_n16_selected_xor(rows, coefficient) for coefficient in range(1 << 8))
    return (
        len(set(words)) == 1 << 8
        and all(sum(word) % 4 == 0 for word in words)
        and min(sum(word) for word in words if any(word)) >= 4
    )


def _n16_rank(rows: tuple[tuple[int, ...], ...]) -> int:
    pivots: dict[int, tuple[int, ...]] = {}
    for row in rows:
        value = row
        while any(value):
            pivot = max(index for index, bit in enumerate(value) if bit)
            if pivot in pivots:
                value = _n16_xor(value, pivots[pivot])
            else:
                pivots[pivot] = value
                break
    return len(pivots)


def _n16_selected_xor(
    rows: tuple[tuple[int, ...], ...], coefficient: int
) -> tuple[int, ...]:
    value = (0,) * 16
    for index, row in enumerate(rows):
        if coefficient & (1 << index):
            value = _n16_xor(value, row)
    return value


def _n16_xor(left: tuple[int, ...], right: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(a ^ b for a, b in zip(left, right))


def _n16_dot(left: tuple[int, ...], right: tuple[int, ...]) -> int:
    return sum(a * b for a, b in zip(left, right)) % 2


def _n16_pack(row: tuple[int, ...]) -> int:
    return sum(bit << index for index, bit in enumerate(row))


def _is_lower_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def _replay_n24_packed_family() -> tuple[list[tuple[int, int, tuple[int, ...]]], tuple[int, ...]] | None:
    """Return fixed-family passes using tuple GF(2) operations, or None on drift."""
    polynomials = _n24_packed_polynomials()
    if len(polynomials) != 252 or len(set(polynomials)) != 252 or any(
        left >= right for left, right in zip(polynomials, polynomials[1:])
    ):
        return None
    accepted: list[tuple[int, int, tuple[int, ...]]] = []
    for index, polynomial in enumerate(polynomials):
        exponents = tuple(bit for bit in range(12) if polynomial & (1 << bit))
        rows = tuple(
            tuple(int((coordinate - shift) % 23 in exponents) for coordinate in range(23))
            + (len(exponents) % 2,)
            for shift in range(12)
        )
        if not _n24_rows_pass(rows):
            continue
        accepted.append((polynomial, index, tuple(_n24_pack(row) for row in rows)))
    if [polynomial for polynomial, _, _ in accepted] != [2787, 3189]:
        return None
    if [index for _, index, _ in accepted] != [87, 139]:
        return None
    first_rows = accepted[0][2]
    expected_first_rows = (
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
    )
    if first_rows != expected_first_rows:
        return None
    return accepted, first_rows


def _replay_n24_single_circulant_family() -> list[tuple[int, tuple[int, ...]]] | None:
    """Independently exhaust the fixed systematic 12-by-12 circulant family."""
    accepted: list[tuple[int, tuple[int, ...]]] = []
    for seed in range(1 << 12):
        rows = tuple(
            tuple(int(column == row) for column in range(12))
            + tuple((seed >> ((column - row) % 12)) & 1 for column in range(12))
            for row in range(12)
        )
        if _n24_rows_pass(rows):
            accepted.append((seed, tuple(_n24_pack(row) for row in rows)))
    expected_first_rows = (
        1552385,
        3104770,
        6209540,
        12419080,
        8065040,
        16130080,
        15487040,
        14200960,
        11628800,
        6484480,
        12968960,
        9164800,
    )
    if len(accepted) != 24 or accepted[0][0] != 379 or accepted[-1][0] != 3938:
        return None
    if accepted[0][1] != expected_first_rows:
        return None
    return accepted


def _replay_n24_threeblock_circulant_family() -> list[tuple[int, tuple[int, ...]]] | None:
    """Independently exhaust the fixed 16^3 cyclic three-block n=24 family."""
    accepted: list[tuple[int, tuple[int, ...]]] = []
    for block_b in range(16):
        for block_c in range(16):
            for block_d in range(16):
                rows = _n24_threeblock_circulant_rows(block_b, block_c, block_d)
                if _n24_rows_pass(rows):
                    index = 256 * block_b + 16 * block_c + block_d
                    accepted.append((index, tuple(_n24_pack(row) for row in rows)))
    expected_indices = (
        829, 830, 979, 995, 1643, 1645, 1718, 1750, 1945, 1996, 2425, 2455,
        2462, 2537, 2918, 3020, 3196, 3260, 3271, 3275, 3379, 3430, 3635, 3737,
    )
    expected_first_rows = (
        13840385,
        11952130,
        8175620,
        15306760,
        3395600,
        6729760,
        13398080,
        10084480,
        4010240,
        7037440,
        13091840,
        10393600,
    )
    if len(accepted) != 24 or tuple(index for index, _ in accepted) != expected_indices:
        return None
    if accepted[0][1] != expected_first_rows:
        return None
    return accepted


def _n24_threeblock_circulant_rows(
    block_b: int, block_c: int, block_d: int
) -> tuple[tuple[int, ...], ...]:
    def block(seed: int) -> tuple[tuple[int, ...], ...]:
        return tuple(
            tuple((seed >> ((column - row) % 4)) & 1 for column in range(4))
            for row in range(4)
        )

    block_b_matrix, block_c_matrix, block_d_matrix = (
        block(seed) for seed in (block_b, block_c, block_d)
    )
    block_groups = (
        (block_b_matrix, block_c_matrix, block_d_matrix),
        (block_d_matrix, block_b_matrix, block_c_matrix),
        (block_c_matrix, block_d_matrix, block_b_matrix),
    )
    parity = tuple(
        sum((matrix[row] for matrix in group), ())
        for group in block_groups
        for row in range(4)
    )
    return tuple(
        tuple(int(column == row) for column in range(12)) + parity[row]
        for row in range(12)
    )


def _n24_packed_polynomials() -> list[int]:
    return sorted(
        (1 | (1 << 11) | sum(1 << exponent for exponent in interior))
        for interior in combinations(range(1, 11), 5)
    )


def _n24_rows_pass(rows: tuple[tuple[int, ...], ...]) -> bool:
    if _n24_rank(rows) != 12:
        return False
    if any(_n24_dot(left, right) for left in rows for right in rows):
        return False
    words = tuple(_n24_selected_xor(rows, coefficient) for coefficient in range(1 << 12))
    return (
        len(set(words)) == 1 << 12
        and all(sum(word) % 4 == 0 for word in words)
        and min(sum(word) for word in words if any(word)) >= 8
    )


def _n24_rank(rows: tuple[tuple[int, ...], ...]) -> int:
    pivots: dict[int, tuple[int, ...]] = {}
    for row in rows:
        value = row
        while any(value):
            pivot = max(index for index, bit in enumerate(value) if bit)
            if pivot in pivots:
                value = _n24_xor(value, pivots[pivot])
            else:
                pivots[pivot] = value
                break
    return len(pivots)


def _n24_selected_xor(
    rows: tuple[tuple[int, ...], ...], coefficient: int
) -> tuple[int, ...]:
    value = (0,) * 24
    for index, row in enumerate(rows):
        if coefficient & (1 << index):
            value = _n24_xor(value, row)
    return value


def _n24_xor(left: tuple[int, ...], right: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(a ^ b for a, b in zip(left, right))


def _n24_dot(left: tuple[int, ...], right: tuple[int, ...]) -> int:
    return sum(a * b for a, b in zip(left, right)) % 2


def _n24_pack(row: tuple[int, ...]) -> int:
    return sum(bit << index for index, bit in enumerate(row))


def _binary_code_failure(
    profile: str, reason: str, n: int, k: int, observed_distance: int | None = None
) -> ComputationVerification:
    details: dict[str, object] = {"verification_profile": profile, "reason": reason, "n": n, "k": k}
    if observed_distance is not None:
        details["observed_minimum_distance"] = observed_distance
    return ComputationVerification("FAILED", "verification-failed", details)
