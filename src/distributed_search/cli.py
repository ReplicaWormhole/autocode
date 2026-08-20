"""Small operator CLI for the local-first MVP."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .artifacts import ArtifactStore
from .autonomous import AutonomousScheduler
from .benchmarks import run_binary_code_benchmarks, run_toy_benchmarks
from .canonical import canonicalize_task
from .computation_agent import CodexComputationAgent, OpenRouterComputationAgent
from .computation_worker import LocalComputationWorker
from .exploration_agent import OpenRouterExplorationAgent, OpenRouterSettings
from .exploration_worker import LocalExplorationWorker
from .ledger import EvidenceLedger
from .models import ExplorationTaskSpec, ProposalResponse
from .package_critic import OpenRouterPackageCritic
from .proposer import CodexShadowProposer
from .protocol_model import check_protocol_safety
from .provenance_audit import audit_ledger, audit_task
from .worker import LocalToyWorker
from .worker_pool import LocalWorkerPool


def main() -> None:
    parser = argparse.ArgumentParser(prog="dcss")
    subparsers = parser.add_subparsers(dest="command", required=True)
    propose_parser = subparsers.add_parser(
        "propose", help="run the read-only Codex shadow proposer"
    )
    propose_parser.add_argument("--frontier", type=Path, required=True)
    propose_parser.add_argument("--database", type=Path, required=True)
    propose_parser.add_argument("--artifacts", type=Path, required=True)
    propose_parser.add_argument("--output", type=Path, required=True)
    propose_parser.add_argument("--timeout", type=int, default=120)
    run_parser = subparsers.add_parser("run-toy", help="run one already-submitted toy task")
    run_parser.add_argument("--database", type=Path, required=True)
    run_parser.add_argument("--artifacts", type=Path, required=True)
    run_parser.add_argument("--worker-id", default="local-worker")
    submit_parser = subparsers.add_parser("submit-toy", help="submit a validated toy task JSON")
    submit_parser.add_argument("--task", type=Path, required=True)
    submit_parser.add_argument("--database", type=Path, required=True)
    submit_exploration_parser = subparsers.add_parser(
        "submit-exploration", help="legacy: submit one validated exploration task JSON"
    )
    submit_exploration_parser.add_argument("--task", type=Path, required=True)
    submit_exploration_parser.add_argument("--database", type=Path, required=True)
    explore_parser = subparsers.add_parser(
        "run-exploration", help="run one queued exploration task through OpenRouter"
    )
    explore_parser.add_argument("--database", type=Path, required=True)
    explore_parser.add_argument("--artifacts", type=Path, required=True)
    explore_parser.add_argument("--worker-id", default="local-exploration-worker")
    computation_parser = subparsers.add_parser(
        "run-computation", help="run one queued Docker computation task through OpenRouter"
    )
    computation_parser.add_argument("--database", type=Path, required=True)
    computation_parser.add_argument("--artifacts", type=Path, required=True)
    computation_parser.add_argument("--worker-id", default="local-computation-worker")
    codex_computation_parser = subparsers.add_parser(
        "run-codex-computation", help="run one queued Codex-profile Docker computation"
    )
    codex_computation_parser.add_argument("--database", type=Path, required=True)
    codex_computation_parser.add_argument("--artifacts", type=Path, required=True)
    codex_computation_parser.add_argument("--worker-id", default="local-codex-computation-worker")
    codex_computation_parser.add_argument("--timeout", type=int, default=120)
    prepare_parser = subparsers.add_parser(
        "prepare-exploration", help="store a frontier and write an unsubmitted exploration task"
    )
    prepare_parser.add_argument("--frontier", type=Path, required=True)
    prepare_parser.add_argument("--artifacts", type=Path, required=True)
    prepare_parser.add_argument("--objective", required=True)
    prepare_parser.add_argument("--rationale", required=True)
    prepare_parser.add_argument("--output", type=Path, required=True)
    autonomous_parser = subparsers.add_parser(
        "autonomous-round", help="Sol proposes, Qwen critiques, scheduler automatically admits"
    )
    autonomous_parser.add_argument("--frontier", type=Path, required=True)
    autonomous_parser.add_argument("--database", type=Path, required=True)
    autonomous_parser.add_argument("--artifacts", type=Path, required=True)
    autonomous_parser.add_argument("--timeout", type=int, default=120)
    cycle_parser = subparsers.add_parser(
        "autonomous-cycle", help="run bounded propose-review-execute-reduce rounds"
    )
    cycle_parser.add_argument("--frontier", type=Path, required=True)
    cycle_parser.add_argument("--database", type=Path, required=True)
    cycle_parser.add_argument("--artifacts", type=Path, required=True)
    cycle_parser.add_argument("--rounds", type=int, default=2)
    cycle_parser.add_argument("--timeout", type=int, default=120)
    audit_parser = subparsers.add_parser("audit", help="read-only provenance integrity audit")
    audit_parser.add_argument("--task-id", required=True)
    audit_parser.add_argument("--database", type=Path, required=True)
    audit_parser.add_argument("--artifacts", type=Path, required=True)
    list_parser = subparsers.add_parser("list-tasks", help="read-only task inventory")
    list_parser.add_argument("--database", type=Path, required=True)
    ledger_audit_parser = subparsers.add_parser(
        "audit-ledger", help="read-only provenance audit of every task"
    )
    ledger_audit_parser.add_argument("--database", type=Path, required=True)
    ledger_audit_parser.add_argument("--artifacts", type=Path, required=True)
    benchmark_parser = subparsers.add_parser(
        "benchmark-toy", help="run deterministic binary-code release benchmarks"
    )
    benchmark_parser.add_argument(
        "--json", action="store_true", help="emit machine-readable results"
    )
    binary_benchmark_parser = subparsers.add_parser(
        "benchmark-binary-code", help="run E8 binary-code semantic-verifier controls"
    )
    binary_benchmark_parser.add_argument(
        "--json", action="store_true", help="emit machine-readable results"
    )
    protocol_parser = subparsers.add_parser(
        "check-protocol", help="exhaustively check the bounded abstract lifecycle protocol"
    )
    protocol_parser.add_argument("--tasks", type=int, default=2)
    arguments = parser.parse_args()
    if arguments.command == "autonomous-cycle":
        _autonomous_cycle(arguments)
    elif arguments.command == "autonomous-round":
        _autonomous_round(arguments)
    elif arguments.command == "prepare-exploration":
        _prepare_exploration(arguments)
    elif arguments.command == "propose":
        _propose(arguments)
    elif arguments.command == "submit-toy":
        response = ProposalResponse.model_validate_json(arguments.task.read_text())
        ledger = EvidenceLedger(arguments.database)
        task_ids = [ledger.submit_task(canonicalize_task(task)) for task in response.tasks]
        print(json.dumps({"submitted_task_ids": task_ids}, sort_keys=True))
    elif arguments.command == "submit-exploration":
        task = ExplorationTaskSpec.model_validate_json(arguments.task.read_text())
        task_id = EvidenceLedger(arguments.database).submit_task(canonicalize_task(task))
        print(json.dumps({"submitted_task_id": task_id}, sort_keys=True))
    elif arguments.command == "run-exploration":
        outcome = LocalExplorationWorker(
            EvidenceLedger(arguments.database),
            ArtifactStore(arguments.artifacts),
            OpenRouterExplorationAgent(OpenRouterSettings.from_environment()),
            arguments.worker_id,
        ).run_next()
        print("no queued exploration task" if outcome is None else json.dumps(asdict(outcome)))
    elif arguments.command == "run-computation":
        outcome = LocalComputationWorker(
            EvidenceLedger(arguments.database),
            ArtifactStore(arguments.artifacts),
            OpenRouterComputationAgent(OpenRouterSettings.from_environment()),
            arguments.worker_id,
        ).run_next()
        print("no queued computation task" if outcome is None else json.dumps(asdict(outcome)))
    elif arguments.command == "run-codex-computation":
        outcome = LocalComputationWorker(
            EvidenceLedger(arguments.database),
            ArtifactStore(arguments.artifacts),
            CodexComputationAgent(timeout_seconds=arguments.timeout),
            arguments.worker_id,
            model_profiles={"codex-sol-computation-v1"},
        ).run_next()
        print(
            "no queued Codex computation task" if outcome is None else json.dumps(asdict(outcome))
        )
    elif arguments.command == "audit":
        report = audit_task(
            EvidenceLedger(arguments.database),
            ArtifactStore(arguments.artifacts),
            arguments.task_id,
        )
        print(json.dumps(asdict(report), sort_keys=True))
        if not report.valid:
            raise SystemExit(1)
    elif arguments.command == "list-tasks":
        print(json.dumps(EvidenceLedger(arguments.database).list_tasks(), sort_keys=True))
    elif arguments.command == "audit-ledger":
        report = audit_ledger(
            EvidenceLedger(arguments.database), ArtifactStore(arguments.artifacts)
        )
        print(json.dumps(asdict(report), sort_keys=True))
        if not report.valid:
            raise SystemExit(1)
    elif arguments.command == "benchmark-toy":
        outcomes = run_toy_benchmarks()
        if arguments.json:
            print(json.dumps([asdict(outcome) for outcome in outcomes], sort_keys=True))
        else:
            for outcome in outcomes:
                print(f"{outcome.name}: {'PASS' if outcome.passed else 'FAIL'}")
        if not all(outcome.passed for outcome in outcomes):
            raise SystemExit(1)
    elif arguments.command == "check-protocol":
        report = check_protocol_safety(arguments.tasks)
        print(json.dumps(asdict(report), sort_keys=True))
        if not report.valid:
            raise SystemExit(1)
    elif arguments.command == "benchmark-binary-code":
        outcomes = run_binary_code_benchmarks()
        if arguments.json:
            print(json.dumps([asdict(outcome) for outcome in outcomes], sort_keys=True))
        else:
            for outcome in outcomes:
                print(f"{outcome.name}: {'PASS' if outcome.passed else 'FAIL'}")
        if not all(outcome.passed for outcome in outcomes):
            raise SystemExit(1)
    else:
        outcome = LocalToyWorker(
            EvidenceLedger(arguments.database),
            ArtifactStore(arguments.artifacts),
            arguments.worker_id,
        ).run_next()
        print("no queued task" if outcome is None else json.dumps(asdict(outcome), sort_keys=True))


def _propose(arguments: argparse.Namespace) -> None:
    frontier_bytes = arguments.frontier.read_bytes()
    frontier = json.loads(frontier_bytes)
    artifacts = ArtifactStore(arguments.artifacts)
    receipt = CodexShadowProposer(timeout_seconds=arguments.timeout).propose(frontier)
    raw_output_digest = artifacts.put_bytes(receipt.raw_output.encode("utf-8"))
    response_bytes = receipt.response.model_dump_json(indent=2).encode("utf-8")
    response_digest = artifacts.put_bytes(response_bytes)
    frontier_digest = artifacts.put_bytes(frontier_bytes)
    proposal_id = EvidenceLedger(arguments.database).record_proposal(
        "codex-exec", frontier_digest, list(receipt.command), raw_output_digest, response_digest
    )
    arguments.output.write_bytes(response_bytes)
    print(
        json.dumps({"proposal_id": proposal_id, "response_digest": response_digest}, sort_keys=True)
    )


def _prepare_exploration(arguments: argparse.Namespace) -> None:
    frontier_bytes = arguments.frontier.read_bytes()
    artifacts = ArtifactStore(arguments.artifacts)
    task = ExplorationTaskSpec(
        task_template_id="exploration_synthesis_v1",
        objective=arguments.objective,
        frontier_digest=artifacts.put_bytes(frontier_bytes),
        model_profile="qwen-cheap-coder-v1",
        rationale=arguments.rationale,
    )
    arguments.output.write_text(task.model_dump_json(indent=2), encoding="utf-8")
    print(json.dumps({"task_draft": str(arguments.output)}, sort_keys=True))


def _autonomous_round(arguments: argparse.Namespace) -> None:
    frontier_bytes = arguments.frontier.read_bytes()
    frontier = json.loads(frontier_bytes)
    settings = OpenRouterSettings.from_environment()
    outcome = AutonomousScheduler(
        EvidenceLedger(arguments.database),
        ArtifactStore(arguments.artifacts),
        CodexShadowProposer(timeout_seconds=arguments.timeout),
        OpenRouterPackageCritic(settings),
    ).run_round(frontier, frontier_bytes)
    print(json.dumps(asdict(outcome), sort_keys=True))


def _autonomous_cycle(arguments: argparse.Namespace) -> None:
    frontier_bytes = arguments.frontier.read_bytes()
    frontier = json.loads(frontier_bytes)
    settings = OpenRouterSettings.from_environment()
    ledger = EvidenceLedger(arguments.database)
    artifacts = ArtifactStore(arguments.artifacts)
    scheduler = AutonomousScheduler(
        ledger,
        artifacts,
        CodexShadowProposer(timeout_seconds=arguments.timeout),
        OpenRouterPackageCritic(settings),
    )
    worker = LocalWorkerPool(
        LocalComputationWorker(
            ledger, artifacts, OpenRouterComputationAgent(settings), "autonomous-computation-worker"
        ),
        LocalExplorationWorker(
            ledger, artifacts, OpenRouterExplorationAgent(settings), "autonomous-exploration-worker"
        ),
    )
    outcomes = scheduler.run_cycle(frontier, frontier_bytes, worker, arguments.rounds)
    print(json.dumps([asdict(outcome) for outcome in outcomes], sort_keys=True))
