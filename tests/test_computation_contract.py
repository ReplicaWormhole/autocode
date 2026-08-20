from __future__ import annotations

import pytest
from pydantic import ValidationError

from distributed_search.models import ComputationProgramResponse, ComputationTaskSpec


def test_program_contract_rejects_path_escape_and_duplicate_outputs() -> None:
    with pytest.raises(ValidationError):
        ComputationProgramResponse(
            python_source="pass", expected_output_files=["../escape"], limitations=["test"]
        )
    with pytest.raises(ValidationError, match="distinct"):
        ComputationProgramResponse(
            python_source="pass", expected_output_files=["a.json", "a.json"], limitations=["test"]
        )


def test_computation_task_rejects_duplicate_declared_outputs() -> None:
    with pytest.raises(ValidationError, match="distinct"):
        ComputationTaskSpec(
            task_template_id="docker_python_computation_v1",
            objective="test",
            frontier_digest="a" * 64,
            expected_output_files=("a.json", "a.json"),
            model_profile="qwen-cheap-coder-v1",
            rationale="test",
        )


def test_program_and_task_contract_reject_dot_path_components() -> None:
    with pytest.raises(ValidationError, match="dot path"):
        ComputationProgramResponse(
            python_source="pass", expected_output_files=[".."], limitations=["test"]
        )
    with pytest.raises(ValidationError, match="dot path"):
        ComputationTaskSpec(
            task_template_id="docker_python_computation_v1",
            objective="test",
            frontier_digest="a" * 64,
            expected_output_files=(".",),
            model_profile="qwen-cheap-coder-v1",
            rationale="test",
        )


def test_binary_code_profile_requires_the_single_result_file() -> None:
    with pytest.raises(ValidationError, match="semantic verification"):
        ComputationTaskSpec(
            task_template_id="docker_python_computation_v1",
            objective="test",
            frontier_digest="a" * 64,
            expected_output_files=("candidate.json",),
            verification_profile="binary_linear_code_generator_v1",
            model_profile="qwen-cheap-coder-v1",
            rationale="test",
        )


def test_n24_packed_first_profile_requires_the_single_result_file() -> None:
    with pytest.raises(ValidationError, match="semantic verification"):
        ComputationTaskSpec(
            task_template_id="docker_python_computation_v1",
            objective="test",
            frontier_digest="a" * 64,
            expected_output_files=("candidate.json",),
            verification_profile="n24_cyclic_degree11_weight7_packed_first_v1",
            model_profile="qwen-cheap-coder-v1",
            rationale="test",
        )


def test_n24_nonce_profile_requires_the_single_result_file() -> None:
    with pytest.raises(ValidationError, match="semantic verification"):
        ComputationTaskSpec(
            task_template_id="docker_python_computation_v1",
            objective="test",
            frontier_digest="a" * 64,
            expected_output_files=("candidate.json",),
            verification_profile="n24_cyclic_degree11_weight7_nonce_order_v1",
            model_profile="codex-sol-computation-v1",
            rationale="test",
        )


def test_n24_nonce_profile_requires_local_codex_generation() -> None:
    with pytest.raises(ValidationError, match="local Codex"):
        ComputationTaskSpec(
            task_template_id="docker_python_computation_v1",
            objective="test",
            frontier_digest="a" * 64,
            expected_output_files=("result.json",),
            verification_profile="n24_cyclic_degree11_weight7_nonce_order_v1",
            model_profile="qwen-cheap-coder-v1",
            rationale="test",
        )


def test_n16_nonce_profile_requires_the_single_result_file_and_local_codex() -> None:
    with pytest.raises(ValidationError, match="semantic verification"):
        ComputationTaskSpec(
            task_template_id="docker_python_computation_v1",
            objective="test",
            frontier_digest="a" * 64,
            expected_output_files=("candidate.json",),
            verification_profile="n16_block_circulant_nonce_order_v1",
            model_profile="codex-sol-computation-v1",
            rationale="test",
        )
    with pytest.raises(ValidationError, match="local Codex"):
        ComputationTaskSpec(
            task_template_id="docker_python_computation_v1",
            objective="test",
            frontier_digest="a" * 64,
            expected_output_files=("result.json",),
            verification_profile="n16_block_circulant_nonce_order_v1",
            model_profile="qwen-cheap-coder-v1",
            rationale="test",
        )


def test_n16_fourblock_nonce_profile_requires_the_single_result_file_and_local_codex() -> None:
    with pytest.raises(ValidationError, match="semantic verification"):
        ComputationTaskSpec(
            task_template_id="docker_python_computation_v1",
            objective="test",
            frontier_digest="a" * 64,
            expected_output_files=("candidate.json",),
            verification_profile="n16_fourblock_circulant_nonce_order_v1",
            model_profile="codex-sol-computation-v1",
            rationale="test",
        )
    with pytest.raises(ValidationError, match="local Codex"):
        ComputationTaskSpec(
            task_template_id="docker_python_computation_v1",
            objective="test",
            frontier_digest="a" * 64,
            expected_output_files=("result.json",),
            verification_profile="n16_fourblock_circulant_nonce_order_v1",
            model_profile="qwen-cheap-coder-v1",
            rationale="test",
        )


def test_n24_single_circulant_nonce_profile_requires_result_file_and_local_codex() -> None:
    with pytest.raises(ValidationError, match="semantic verification"):
        ComputationTaskSpec(
            task_template_id="docker_python_computation_v1",
            objective="test",
            frontier_digest="a" * 64,
            expected_output_files=("candidate.json",),
            verification_profile="n24_single_circulant_nonce_order_v1",
            model_profile="codex-sol-computation-v1",
            rationale="test",
        )
    with pytest.raises(ValidationError, match="local Codex"):
        ComputationTaskSpec(
            task_template_id="docker_python_computation_v1",
            objective="test",
            frontier_digest="a" * 64,
            expected_output_files=("result.json",),
            verification_profile="n24_single_circulant_nonce_order_v1",
            model_profile="qwen-cheap-coder-v1",
            rationale="test",
        )
