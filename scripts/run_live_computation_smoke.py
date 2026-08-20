"""Run one intentionally harmless real-provider computation and print its receipt.

This is an operator smoke test, not a source of scientific evidence. A semantic
fixture may reach VERIFIED, but it never creates a claim automatically.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from distributed_search.artifacts import ArtifactStore
from distributed_search.canonical import canonicalize_task
from distributed_search.computation_agent import OpenRouterComputationAgent
from distributed_search.computation_worker import LocalComputationWorker
from distributed_search.exploration_agent import OpenRouterSettings
from distributed_search.ledger import EvidenceLedger
from distributed_search.models import ComputationTaskSpec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runtime/live-computation-smoke"))
    parser.add_argument("--generation-tokens", type=int, default=1_000)
    parser.add_argument("--generation-wall-time", type=int, default=30)
    parser.add_argument(
        "--model-profile",
        choices=(
            "qwen-cheap-coder-v1",
            "qwen-coder-next-v1",
        ),
        default="qwen-cheap-coder-v1",
    )
    parser.add_argument("--scenario", choices=("sum", "toy-code"), default="sum")
    parser.add_argument(
        "--verification-profile",
        choices=("output_manifest_v1", "sum_numbers_json_v1", "toy_binary_self_dual_code_v1"),
        default=None,
    )
    arguments = parser.parse_args()
    root = arguments.root
    artifacts = ArtifactStore(root / "artifacts")
    ledger = EvidenceLedger(root / "ledger.sqlite")
    if arguments.scenario == "sum":
        frontier = b'{"numbers":[2,3,5],"schema_version":1,"task":"calculate their sum"}'
        objective = (
            "Read /input/frontier.json, compute the sum of its integer numbers field, and write "
            "exactly result.json containing a JSON object with the numeric sum. Do not make a claim."
        )
        default_profile = "output_manifest_v1"
    else:
        frontier = b'{"candidate_start":0,"candidate_stop":256,"schema_version":1}'
        objective = (
            "Read /input/frontier.json and enumerate candidate indices from candidate_start up to "
            "candidate_stop. Find the first ordered pair of four-bit generator rows forming a binary "
            "self-dual [4,2,2] code. Write exactly result.json with searched_start, searched_stop, "
            "and generator_rows. Do not make a claim."
        )
        default_profile = "toy_binary_self_dual_code_v1"
    frontier_digest = artifacts.put_bytes(frontier)
    task = ComputationTaskSpec(
        task_template_id="docker_python_computation_v1",
        objective=objective,
        frontier_digest=frontier_digest,
        expected_output_files=("result.json",),
        verification_profile=arguments.verification_profile or default_profile,
        model_profile=arguments.model_profile,
        max_generation_tokens=arguments.generation_tokens,
        max_generation_cost_usd=0.02,
        max_generation_wall_time_seconds=arguments.generation_wall_time,
        max_wall_time_seconds=45,
        max_memory_mebibytes=128,
        rationale="Live provider-and-sandbox smoke test with a deterministic fixture.",
    )
    task_id = ledger.submit_task(canonicalize_task(task))
    outcome = LocalComputationWorker(
        ledger,
        artifacts,
        OpenRouterComputationAgent(OpenRouterSettings.from_environment()),
        "live-computation-smoke-worker",
    ).run_next()
    print(
        json.dumps(
            {
                "task_id": task_id,
                "task_state": ledger.task_state(task_id),
                "outcome": None if outcome is None else asdict(outcome),
                "task_export": ledger.export_task(task_id),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
