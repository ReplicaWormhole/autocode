from __future__ import annotations

import pytest

from distributed_search.computation_agent import (
    ComputationAgentError,
    OpenRouterComputationAgent,
    _prompt,
)
from distributed_search.exploration_agent import OpenRouterSettings
from distributed_search.models import ComputationTaskSpec


def test_computation_agent_rejects_a_task_below_its_conservative_generation_cost() -> None:
    task = ComputationTaskSpec(
        task_template_id="docker_python_computation_v1",
        objective="Emit one JSON fixture.",
        frontier_digest="a" * 64,
        expected_output_files=("result.json",),
        model_profile="qwen-cheap-coder-v1",
        max_generation_cost_usd=0.000001,
        rationale="test configured budget preflight",
    )
    agent = OpenRouterComputationAgent(
        OpenRouterSettings("https://openrouter.ai/api/v1", "qwen/qwen3-8b", "not-a-real-key")
    )
    with pytest.raises(ComputationAgentError, match="cost_budget_rejected"):
        agent.generate(task, b'{"fixture":true}')


def test_allowlisted_coding_profiles_resolve_without_task_controlled_model_ids() -> None:
    settings = OpenRouterSettings("https://openrouter.ai/api/v1", "qwen/qwen3-8b", "not-a-real-key")
    assert settings.model_for("qwen-cheap-coder-v1") == "qwen/qwen3-8b"
    assert settings.model_for("qwen-coder-next-v1") == "qwen/qwen3-coder-next"
    assert settings.model_for("qwen-coder-escalated-v1") == "qwen/qwen3-coder"


def test_binary_code_prompt_states_the_exact_verifier_output_shape() -> None:
    task = ComputationTaskSpec(
        task_template_id="docker_python_computation_v1",
        objective="Emit a bounded generator matrix.",
        frontier_digest="a" * 64,
        expected_output_files=("result.json",),
        verification_profile="binary_linear_code_generator_v1",
        model_profile="qwen-coder-next-v1",
        rationale="Exercise verifier contract rendering.",
    )
    assert 'result.json must be exactly {"generator_rows": [<integer>, ...]}' in _prompt(task, "{}")


def test_n24_packed_first_prompt_states_the_closed_result_only_contract() -> None:
    task = ComputationTaskSpec(
        task_template_id="docker_python_computation_v1",
        objective="Replay the pinned finite family.",
        frontier_digest="a" * 64,
        expected_output_files=("result.json",),
        verification_profile="n24_cyclic_degree11_weight7_packed_first_v1",
        model_profile="codex-sol-computation-v1",
        rationale="Exercise packed-order contract rendering.",
    )
    prompt = _prompt(task, "{}")
    assert 'result.json must be exactly {"generator_rows": [8391395, 8394182' in prompt
    assert "n24_cyclic_degree11_endpoint_one_weight7_packed_order_v1" in prompt
    assert "increasing packed-polynomial order" in prompt
    assert "Emit no metadata or extra keys" in prompt


def test_n24_nonce_prompt_describes_runtime_challenge_without_expected_rows() -> None:
    task = ComputationTaskSpec(
        task_template_id="docker_python_computation_v1",
        objective="Search the nonce-selected bounded family.",
        frontier_digest="a" * 64,
        expected_output_files=("result.json",),
        verification_profile="n24_cyclic_degree11_weight7_nonce_order_v1",
        model_profile="codex-sol-computation-v1",
        rationale="Exercise post-generation challenge prompt rendering.",
    )
    prompt = _prompt(task, "{}")
    assert "/input/challenge.json" in prompt
    assert "after this source was generated" in prompt
    assert (
        "candidate_count, family, frontier_digest, nonce_hex, protocol, source_digest, task_id"
        in prompt
    )
    assert "nonce_hex is 64 lowercase hex characters encoding 32 nonce bytes" in prompt
    assert "There is no nonce key and no challenge_digest input key" in prompt
    assert "hashlib.sha256(open('/input/challenge.json', 'rb').read()).hexdigest()" in prompt
    assert "raw challenge.json bytes" in prompt
    assert "challenge['source_digest']" in prompt
    assert "define key = sha256(b'dcss-n24-nonce-order-v1\\0' + bytes.fromhex(nonce_hex) + " in prompt
    assert "bytes.fromhex(source_digest) + canonical_index.to_bytes(2, 'big'))" in prompt
    assert "sort candidates by (key, index)" in prompt
    assert (
        "g = 1 | (1 << 11) | sum(1 << exponent for exponent in interior)" in prompt
    )
    assert "interior ranges over all 5-element subsets of {1, ..., 10}" in prompt
    assert "Canonical candidate indices are the ascending packed-integer order" in prompt
    assert "for each shift s in 0, ..., 11 and coordinate j in 0, ..., 22" in prompt
    assert "row[j] to bit ((j - s) % 23) of g" in prompt
    assert "row[23] = sum(row[:23]) % 2" in prompt
    assert "Pack each row as sum(row[j] << j for j in range(24))" in prompt
    assert "GF(2) rank exactly 12" in prompt
    assert "every ordered pair of rows has GF(2) dot product 0" in prompt
    assert "all 4096 XOR spans are enumerated" in prompt
    assert "every span weight is divisible by 4" in prompt
    assert "minimum nonzero span weight is at least 8" in prompt
    # These prohibitions specifically block LOOP-0023's systematic construction
    # and its distance-only surrogate rather than merely naming the target family.
    assert "Do not replace this construction with [I_12|A], 12-bit rotations, or a distance-only predicate" in prompt
    assert '"challenge_digest": <lowercase SHA-256 hex>' in prompt
    assert '"first_accepted_polynomial": <integer>' in prompt
    assert '"source_digest": <lowercase SHA-256 hex>' in prompt
    assert "8391395" not in prompt
    assert "[<12 ints>]" not in prompt


def test_n16_nonce_prompt_describes_exact_block_circulant_challenge_without_target_rows() -> None:
    task = ComputationTaskSpec(
        task_template_id="docker_python_computation_v1",
        objective="Search the nonce-selected bounded family.",
        frontier_digest="a" * 64,
        expected_output_files=("result.json",),
        verification_profile="n16_block_circulant_nonce_order_v1",
        model_profile="codex-sol-computation-v1",
        rationale="Exercise post-generation challenge prompt rendering.",
    )
    prompt = _prompt(task, "{}")
    assert '"candidate_count": 256' in prompt
    assert '"first_accepted_pair": [<integer>, <integer>]' in prompt
    assert "/input/challenge.json" in prompt
    assert "after this source was generated" in prompt
    assert (
        "candidate_count, family, frontier_digest, nonce_hex, protocol, source_digest, task_id"
        in prompt
    )
    assert "candidate_count is 256" in prompt
    assert '"family": "n16_block_circulant_4x4_pairs_v1"' in prompt
    assert '"minimum_distance": 4' in prompt
    assert "There is no nonce key and no challenge_digest input key" in prompt
    assert "dcss-n16-block-circulant-nonce-order-v1\\0" in prompt
    assert "Canonical candidate indices are the 256 pairs (b, c) in lexicographic order" in prompt
    assert "index = 16*b + c" in prompt
    assert "B[i,j] = bit(b, (j-i) % 4)" in prompt
    assert "C[i,j] = bit(c, (j-i) % 4)" in prompt
    assert "A = [[B,C],[C,B]]" in prompt
    assert "G = [I8|A]" in prompt
    assert "all 256 XOR spans are enumerated" in prompt
    assert "minimum nonzero span weight is at least 4" in prompt
    assert "Do not replace this construction with an 8 by 8 single circulant, the n24 construction" in prompt
    assert "8391395" not in prompt
    assert "[28673" not in prompt


def test_n16_fourblock_nonce_prompt_describes_exact_bounded_challenge_without_target_rows() -> None:
    task = ComputationTaskSpec(
        task_template_id="docker_python_computation_v1",
        objective="Search the nonce-selected bounded four-block family.",
        frontier_digest="a" * 64,
        expected_output_files=("result.json",),
        verification_profile="n16_fourblock_circulant_nonce_order_v1",
        model_profile="codex-sol-computation-v1",
        rationale="Exercise post-generation four-block challenge prompt rendering.",
    )
    prompt = _prompt(task, "{}")
    assert '"candidate_count": 65536' in prompt
    assert '"first_accepted_tuple": [<integer>, <integer>, <integer>, <integer>]' in prompt
    assert "/input/challenge.json" in prompt
    assert "after this source was generated" in prompt
    assert "candidate_count, family, frontier_digest, nonce_hex, protocol, source_digest, task_id" in prompt
    assert '"family": "n16_fourblock_circulant_4x4_v1"' in prompt
    assert "dcss-n16-fourblock-circulant-nonce-order-v1\\0" in prompt
    assert "65536 tuples (b, c, d, e) in lexicographic order" in prompt
    assert "index = ((16*b + c)*16 + d)*16 + e" in prompt
    assert "sort candidates by (key, index), storing that list as ordered" in prompt
    assert "first_accepted_position is the zero-based rank in this nonce-sorted ordered list, not the canonical index" in prompt
    assert "for position, (_, index) in enumerate(ordered):" in prompt
    assert "emit that position when its tuple is the first accepted one" in prompt
    assert "B, C, D, and E" in prompt
    assert "A = [[B,C],[D,E]]" in prompt
    assert "Do not tie D=C or E=B" in prompt
    assert "all 256 XOR spans are enumerated" in prompt
    assert "8391395" not in prompt


def test_n24_single_circulant_nonce_prompt_describes_exact_bounded_challenge() -> None:
    task = ComputationTaskSpec(
        task_template_id="docker_python_computation_v1",
        objective="Search the nonce-selected single-circulant family.",
        frontier_digest="a" * 64,
        expected_output_files=("result.json",),
        verification_profile="n24_single_circulant_nonce_order_v1",
        model_profile="codex-sol-computation-v1",
        rationale="Exercise post-generation single-circulant challenge prompt rendering.",
    )
    prompt = _prompt(task, "{}")
    assert '"candidate_count": 4096' in prompt
    assert '"first_accepted_seed": <integer>' in prompt
    assert '"family": "n24_single_12x12_circulant_G_I_A_v1"' in prompt
    assert "dcss-n24-single-circulant-nonce-order-v1\\0" in prompt
    assert "4096 integer seeds in ascending order" in prompt
    assert "canonical_index = seed" in prompt
    assert "first_accepted_position is the zero-based rank in this nonce-sorted ordered list, not the canonical seed" in prompt
    assert "for position, (_, seed) in enumerate(ordered):" in prompt
    assert "A[i,j] = bit(seed, (j-i) % 12)" in prompt
    assert "G = [I12|A]" in prompt
    assert "all 4096 XOR spans are enumerated" in prompt
    assert "minimum nonzero span weight is at least 8" in prompt
    assert "target rows" in prompt


def test_n24_threeblock_circulant_nonce_prompt_describes_exact_bounded_challenge() -> None:
    task = ComputationTaskSpec(
        task_template_id="docker_python_computation_v1",
        objective="Search the nonce-selected three-block circulant family.",
        frontier_digest="a" * 64,
        expected_output_files=("result.json",),
        verification_profile="n24_threeblock_circulant_nonce_order_v1",
        model_profile="codex-sol-computation-v1",
        rationale="Exercise post-generation three-block challenge prompt rendering.",
    )
    prompt = _prompt(task, "{}")
    assert '"first_accepted_triple": [<integer>, <integer>, <integer>]' in prompt
    assert '"family": "n24_threeblock_circulant_3x3_4x4_v1"' in prompt
    assert "dcss-n24-threeblock-circulant-nonce-order-v1\\0" in prompt
    assert "index=((16*b+c)*16+d)" in prompt
    assert "first_accepted_position is the zero-based rank in ordered, not canonical index" in prompt
    assert "for position, (_, index) in enumerate(ordered):" in prompt
    assert "A=[[B,C,D],[D,B,C],[C,D,B]]" in prompt
    assert "all 4096 XOR spans" in prompt
