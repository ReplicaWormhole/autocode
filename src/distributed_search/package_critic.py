"""Cheap adversarial reviewer for Sol's proposed exploration packages."""

from __future__ import annotations

import asyncio
import json

from .exploration_agent import OpenRouterSettings
from .models import ExplorationProposalResponse, TaskPackageReview


class OpenRouterPackageCritic:
    """Review only package quality; it cannot submit tasks or access the ledger."""

    def __init__(self, settings: OpenRouterSettings) -> None:
        self.settings = settings

    def review(self, frontier: object, package: ExplorationProposalResponse) -> TaskPackageReview:
        return asyncio.run(self._review(frontier, package))

    async def _review(
        self, frontier: object, package: ExplorationProposalResponse
    ) -> TaskPackageReview:
        from agents import Agent, ModelSettings, Runner, set_tracing_disabled
        from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
        from openai import AsyncOpenAI

        set_tracing_disabled(True)
        agent = Agent(
            name="Adversarial task-package critic",
            instructions=(
                "Attempt to reject weak, redundant, unbounded, non-reproducible, or overclaimed "
                "exploration packages. ACCEPT only packages that are bounded, useful, executable by "
                "an allowlisted text synthesis or Docker Python worker, with declared low resource "
                "and cost budgets, and explicitly non-claim-making."
            ),
            model=OpenAIChatCompletionsModel(
                model=self.settings.model,
                openai_client=AsyncOpenAI(
                    api_key=self.settings.api_key, base_url=self.settings.base_url
                ),
            ),
            model_settings=ModelSettings(
                max_tokens=700,
                timeout=60,
                extra_body={"reasoning": {"enabled": False}},
            ),
            output_type=TaskPackageReview,
        )
        prompt = json.dumps({"frontier": frontier, "package": package.model_dump()}, sort_keys=True)
        result = await Runner.run(agent, prompt)
        if not isinstance(result.final_output, TaskPackageReview):
            raise RuntimeError("critic output did not satisfy the review schema")
        return result.final_output
