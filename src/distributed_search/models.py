"""Versioned, strict data contracts for the first local-only task template."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ToyBinaryCodeConstraints(BaseModel):
    """The complete mathematical contract for the only executable toy task.

    This deliberately fixes the first worker to a finite, exhaustively checkable
    search: binary generator pairs for a self-dual [4, 2, 2] code.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    n: Literal[4] = 4
    k: Literal[2] = 2
    minimum_distance: Literal[2] = 2


class TaskSpec(BaseModel):
    """A bounded task that the local worker may execute.

    Preconditions are enforced by Pydantic; its postcondition is a value whose
    JSON form is canonicalizable by :func:`canonicalize_task`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    task_template_id: Literal["toy_binary_self_dual_code_search"]
    constraints: ToyBinaryCodeConstraints = Field(default_factory=ToyBinaryCodeConstraints)
    candidate_start: Annotated[int, Field(ge=0, le=255)]
    candidate_stop: Annotated[int, Field(ge=1, le=256)]
    max_wall_time_seconds: Annotated[int, Field(ge=1, le=60)] = 10
    rationale: Annotated[str, Field(min_length=1, max_length=1000)]

    @model_validator(mode="after")
    def has_nonempty_candidate_interval(self) -> TaskSpec:
        """Require an executable, half-open finite candidate interval."""
        if self.candidate_start >= self.candidate_stop:
            raise ValueError("candidate_start must be less than candidate_stop")
        return self


class ProposalResponse(BaseModel):
    """The only final-response shape accepted from a shadow proposer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    tasks: Annotated[list[TaskSpec], Field(min_length=1, max_length=3)]


class CandidateArtifact(BaseModel):
    """A candidate emitted by the toy worker for deterministic verification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    task_id: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    generator_rows: tuple[Annotated[int, Field(ge=0, le=15)], Annotated[int, Field(ge=0, le=15)]]


class ExplorationTaskSpec(BaseModel):
    """A bounded LLM investigation whose output is exploratory evidence only."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    task_template_id: Literal["exploration_synthesis_v1"]
    objective: Annotated[str, Field(min_length=1, max_length=4_000)]
    frontier_digest: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    allowed_outputs: tuple[Literal["observations", "hypotheses", "next_steps"], ...] = (
        "observations",
        "hypotheses",
        "next_steps",
    )
    model_profile: Literal["qwen-cheap-coder-v1"]
    max_frontier_bytes: Annotated[int, Field(ge=1, le=32_768)] = 16_384
    max_wall_time_seconds: Annotated[int, Field(ge=1, le=300)] = 120
    max_output_tokens: Annotated[int, Field(ge=64, le=4_000)] = 1_000
    max_cost_usd: Annotated[float, Field(gt=0, le=0.50)] = 0.05
    rationale: Annotated[str, Field(min_length=1, max_length=1_000)]

    @model_validator(mode="after")
    def has_each_required_output_once(self) -> ExplorationTaskSpec:
        if len(set(self.allowed_outputs)) != len(self.allowed_outputs):
            raise ValueError("allowed_outputs must not contain duplicates")
        return self


ComputationModelProfile = Literal[
    "qwen-cheap-coder-v1",
    "qwen-coder-next-v1",
    "qwen-coder-escalated-v1",
    "codex-sol-computation-v1",
]


class ComputationTaskSpec(BaseModel):
    """A bounded, source-generating Python computation with a fixed output contract.

    The generator receives no authority beyond returning source.  It must write
    exactly these files; the computation worker independently checks that fact
    after Docker has exited.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    task_template_id: Literal["docker_python_computation_v1"]
    objective: Annotated[str, Field(min_length=1, max_length=4_000)]
    frontier_digest: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    expected_output_files: Annotated[
        tuple[Annotated[str, Field(pattern=r"^[a-zA-Z0-9_.-]+$")], ...],
        Field(min_length=1, max_length=10),
    ]
    verification_profile: Literal[
        "output_manifest_v1",
        "sum_numbers_json_v1",
        "toy_binary_self_dual_code_v1",
        "binary_linear_code_generator_v1",
        "n24_cyclic_degree11_weight7_packed_first_v1",
        "n24_cyclic_degree11_weight7_nonce_order_v1",
        "n16_block_circulant_nonce_order_v1",
        "n16_fourblock_circulant_nonce_order_v1",
        "n24_single_circulant_nonce_order_v1",
        "n24_threeblock_circulant_nonce_order_v1",
    ] = "output_manifest_v1"
    model_profile: ComputationModelProfile
    max_frontier_bytes: Annotated[int, Field(ge=1, le=32_768)] = 16_384
    max_generation_tokens: Annotated[int, Field(ge=128, le=4_000)] = 2_000
    max_generation_cost_usd: Annotated[float, Field(gt=0, le=0.50)] = 0.10
    max_generation_wall_time_seconds: Annotated[int, Field(ge=1, le=120)] = 60
    max_wall_time_seconds: Annotated[int, Field(ge=1, le=300)] = 60
    max_memory_mebibytes: Annotated[int, Field(ge=32, le=1_024)] = 256
    max_cpu_cores: Annotated[float, Field(gt=0, le=1.0)] = 1.0
    rationale: Annotated[str, Field(min_length=1, max_length=1_000)]

    @model_validator(mode="after")
    def has_distinct_output_files(self) -> ComputationTaskSpec:
        if len(set(self.expected_output_files)) != len(self.expected_output_files):
            raise ValueError("expected_output_files must be distinct")
        if any(name in {".", ".."} for name in self.expected_output_files):
            raise ValueError("expected_output_files must not contain dot path components")
        if self.verification_profile in {
            "sum_numbers_json_v1",
            "toy_binary_self_dual_code_v1",
            "binary_linear_code_generator_v1",
            "n24_cyclic_degree11_weight7_packed_first_v1",
            "n24_cyclic_degree11_weight7_nonce_order_v1",
            "n16_block_circulant_nonce_order_v1",
            "n16_fourblock_circulant_nonce_order_v1",
            "n24_single_circulant_nonce_order_v1",
            "n24_threeblock_circulant_nonce_order_v1",
        } and self.expected_output_files != ("result.json",):
            raise ValueError("semantic verification profiles require exactly result.json")
        if self.verification_profile in {
            "n24_cyclic_degree11_weight7_nonce_order_v1",
            "n16_block_circulant_nonce_order_v1",
            "n16_fourblock_circulant_nonce_order_v1",
            "n24_single_circulant_nonce_order_v1",
            "n24_threeblock_circulant_nonce_order_v1",
        } and self.model_profile != "codex-sol-computation-v1":
            raise ValueError("nonce challenge profile requires the local Codex computation profile")
        return self


class ExplorationAgentResponse(BaseModel):
    """Strict model output; it may report observations but cannot assert a claim."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observations: Annotated[list[str], Field(min_length=1, max_length=20)]
    hypotheses: Annotated[list[str], Field(max_length=10)]
    next_steps: Annotated[list[str], Field(min_length=1, max_length=10)]
    limitations: Annotated[list[str], Field(min_length=1, max_length=10)]


class ExplorationEvidenceBundle(BaseModel):
    """Pinned agent receipt that deliberately has no claim or verified-result field."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    task_id: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    provider: Literal["openrouter"]
    model: Annotated[str, Field(min_length=1, max_length=200)]
    frontier_digest: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    response: ExplorationAgentResponse


class ExplorationProposalResponse(BaseModel):
    """The only exploration-task proposal shape accepted from Codex."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    frontier_digest: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    tasks: Annotated[
        list[ExplorationTaskSpec | ComputationTaskSpec], Field(min_length=1, max_length=3)
    ]

    @model_validator(mode="after")
    def pins_each_task_to_the_declared_frontier(self) -> ExplorationProposalResponse:
        if any(task.frontier_digest != self.frontier_digest for task in self.tasks):
            raise ValueError("every proposed task must reference the declared frontier digest")
        return self


class TaskPackageReview(BaseModel):
    """Adversarial decision over a proposed low-risk exploration package."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    decision: Literal["ACCEPT", "REVISE", "REJECT"]
    reasons: Annotated[list[str], Field(min_length=1, max_length=10)]
    revision_requests: Annotated[list[str], Field(max_length=10)]


class ComputationProgramResponse(BaseModel):
    """Only source code and a declared output manifest may cross into the Docker executor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    python_source: Annotated[str, Field(min_length=1, max_length=20_000)]
    expected_output_files: Annotated[
        list[Annotated[str, Field(pattern=r"^[a-zA-Z0-9_.-]+$")]],
        Field(min_length=1, max_length=10),
    ]
    limitations: Annotated[list[str], Field(min_length=1, max_length=10)]

    @model_validator(mode="after")
    def has_distinct_output_files(self) -> ComputationProgramResponse:
        if len(set(self.expected_output_files)) != len(self.expected_output_files):
            raise ValueError("expected output files must be distinct")
        if any(name in {".", ".."} for name in self.expected_output_files):
            raise ValueError("expected output files must not contain dot path components")
        return self


class ModelCallProvenance(BaseModel):
    """Identity of the concrete provider response that generated source.

    The requested profile and model are recorded separately from the model and
    provider actually reported by OpenRouter.  Neither is treated as evidence
    that the generated source is correct.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    requested_profile: ComputationModelProfile
    requested_model: Annotated[str, Field(min_length=1, max_length=200)]
    returned_model: Annotated[str, Field(min_length=1, max_length=200)]
    returned_provider: Annotated[str, Field(min_length=1, max_length=200)]
    reasoning_enabled: bool


class ComputationGeneration(BaseModel):
    """Source-generation result plus immutable model-routing provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    program: ComputationProgramResponse
    model_call: ModelCallProvenance


SupportedTaskSpec = TaskSpec | ExplorationTaskSpec | ComputationTaskSpec


def parse_task_spec(payload: str | bytes) -> SupportedTaskSpec:
    """Parse a stored task only through an allowlisted template dispatcher."""
    import json

    data = json.loads(payload)
    template = data.get("task_template_id")
    if template == "toy_binary_self_dual_code_search":
        return TaskSpec.model_validate(data)
    if template == "exploration_synthesis_v1":
        return ExplorationTaskSpec.model_validate(data)
    if template == "docker_python_computation_v1":
        return ComputationTaskSpec.model_validate(data)
    raise ValueError("unsupported task template")
