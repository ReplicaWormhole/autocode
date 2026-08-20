"""OpenRouter-backed exploratory agent with no access to scheduler or ledger APIs."""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from pathlib import Path

from .models import ExplorationAgentResponse, ExplorationTaskSpec

QWEN3_8B_INPUT_USD_PER_MILLION = 0.117
QWEN3_8B_OUTPUT_USD_PER_MILLION = 0.455


class ExplorationAgentError(RuntimeError):
    """Raised when local configuration or provider output violates the contract."""


@dataclass(frozen=True, slots=True)
class OpenRouterSettings:
    base_url: str
    model: str
    api_key: str

    @classmethod
    def from_environment(cls, env_path: Path = Path(".env")) -> OpenRouterSettings:
        values = _read_local_environment(env_path)
        base_url = os.environ.get("ARC_MODEL_BASE_URL", values.get("ARC_MODEL_BASE_URL", ""))
        model = os.environ.get("ARC_MODEL_NAME", values.get("ARC_MODEL_NAME", ""))
        api_key = os.environ.get("ARC_MODEL_API_KEY", values.get("ARC_MODEL_API_KEY", ""))
        if not base_url.startswith("https://openrouter.ai/api/"):
            raise ExplorationAgentError("ARC_MODEL_BASE_URL must be an OpenRouter API URL")
        if not model or not api_key:
            raise ExplorationAgentError("ARC_MODEL_NAME and ARC_MODEL_API_KEY must be configured")
        return cls(base_url.rstrip("/"), model, api_key)

    def model_for(self, profile: str) -> str:
        """Resolve an allowlisted profile without accepting model IDs from tasks.

        The configured base model remains the low-cost exploration tier.  The
        two coding tiers are fixed, versioned policy choices; their actual
        returned identity is captured in the computation receipt.
        """
        profiles = {
            "qwen-cheap-coder-v1": self.model,
            "qwen-coder-next-v1": "qwen/qwen3-coder-next",
            "qwen-coder-escalated-v1": "qwen/qwen3-coder",
        }
        try:
            return profiles[profile]
        except KeyError as error:
            raise ExplorationAgentError("unsupported model profile") from error


class OpenRouterExplorationAgent:
    """Run a bounded synthesis task and return only strict exploratory output."""

    def __init__(self, settings: OpenRouterSettings) -> None:
        self.settings = settings

    def investigate(
        self, task: ExplorationTaskSpec, frontier_bytes: bytes
    ) -> ExplorationAgentResponse:
        """Execute one model call; no filesystem, shell, network-tool, or ledger tools are exposed."""
        if len(frontier_bytes) > task.max_frontier_bytes:
            raise ExplorationAgentError("frontier artifact exceeds the task's declared byte budget")
        try:
            frontier_text = frontier_bytes.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ExplorationAgentError("exploration frontiers must be UTF-8 text") from error
        if _estimated_max_cost(task, frontier_text) > task.max_cost_usd:
            raise ExplorationAgentError(
                "task cost cap is below the conservative configured-model request bound"
            )
        return asyncio.run(self._investigate(task, frontier_text))

    async def _investigate(
        self, task: ExplorationTaskSpec, frontier_text: str
    ) -> ExplorationAgentResponse:
        from agents import Agent, ModelSettings, Runner, set_tracing_disabled
        from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
        from openai import AsyncOpenAI

        set_tracing_disabled(True)
        client = AsyncOpenAI(api_key=self.settings.api_key, base_url=self.settings.base_url)
        model = OpenAIChatCompletionsModel(model=self.settings.model, openai_client=client)
        agent = Agent(
            name="Bounded exploration agent",
            instructions=(
                "You investigate only the supplied bounded task. Return observations, hypotheses, "
                "next steps, and limitations. Do not claim proof, verification, or execution of any "
                "command. Treat the frontier digest as an immutable identifier, not readable contents."
            ),
            model=model,
            model_settings=ModelSettings(
                max_tokens=task.max_output_tokens,
                timeout=task.max_wall_time_seconds,
                extra_body={"reasoning": {"enabled": False}},
            ),
            output_type=ExplorationAgentResponse,
        )
        prompt = _prompt(task, frontier_text)
        try:
            result = await asyncio.wait_for(
                Runner.run(agent, prompt), timeout=task.max_wall_time_seconds
            )
        except TimeoutError as error:
            raise ExplorationAgentError(
                "exploration agent exceeded its wall-time budget"
            ) from error
        if not isinstance(result.final_output, ExplorationAgentResponse):
            raise ExplorationAgentError("provider returned output outside the exploration schema")
        return result.final_output


def _prompt(task: ExplorationTaskSpec, frontier_text: str) -> str:
    return (
        f"Objective: {task.objective}\n"
        f"Frontier SHA-256: {task.frontier_digest}\n"
        f"Immutable frontier contents:\n{frontier_text}\n"
        f"Allowed output categories: {', '.join(task.allowed_outputs)}\n"
        f"Output token cap: {task.max_output_tokens}\n"
        f"Rationale: {task.rationale}"
    )


def _estimated_max_cost(task: ExplorationTaskSpec, frontier_text: str) -> float:
    """Conservative byte-as-token preflight bound for this single no-tool model call."""
    input_tokens_upper_bound = len(_prompt(task, frontier_text).encode("utf-8"))
    return (
        input_tokens_upper_bound * QWEN3_8B_INPUT_USD_PER_MILLION
        + task.max_output_tokens * QWEN3_8B_OUTPUT_USD_PER_MILLION
    ) / 1_000_000


def _read_local_environment(path: Path) -> dict[str, str]:
    """Read the three local ARC settings without logging their values."""
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        if key in {"ARC_MODEL_BASE_URL", "ARC_MODEL_NAME", "ARC_MODEL_API_KEY"}:
            values[key] = value.strip().strip('"').strip("'")
    return values
