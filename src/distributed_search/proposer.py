"""A real, read-only Codex CLI shadow proposer with strict output validation."""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

from pydantic import ValidationError

from .models import ExplorationProposalResponse, ProposalResponse

T = TypeVar("T", ProposalResponse, ExplorationProposalResponse)


class ProposerError(RuntimeError):
    """Raised when Codex fails or emits output outside the proposal contract."""

    def __init__(self, message: str, raw_output: str = "", command: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.raw_output = raw_output
        self.command = command


@dataclass(frozen=True, slots=True)
class ProposalReceipt(Generic[T]):
    """Complete auditable result of a shadow-proposer invocation."""

    response: T
    command: tuple[str, ...]
    raw_output: str
    stderr: str


class CodexShadowProposer:
    """Invoke ``codex exec`` without granting it task or ledger authority.

    The child runs in Codex's read-only sandbox.  Its only accepted final output
    is JSON that validates against ``ProposalResponse``; invoking this class does
    not submit a task and cannot promote a claim.
    """

    def __init__(self, executable: str = "codex", timeout_seconds: int = 120) -> None:
        self.executable = executable
        self.timeout_seconds = timeout_seconds

    def propose(self, frontier: object) -> ProposalReceipt[ProposalResponse]:
        """Return up to three schema-valid task drafts for immutable frontier data."""
        return self._invoke(ProposalResponse, _proposal_prompt(_json(frontier)))

    def propose_exploration(
        self, frontier: object, frontier_digest: str, critique: str | None = None
    ) -> ProposalReceipt[ExplorationProposalResponse]:
        """Draft bounded investigations only; this method cannot submit a task."""
        return self._invoke(
            ExplorationProposalResponse,
            _exploration_proposal_prompt(_json(frontier), frontier_digest, critique),
        )

    def _invoke(self, response_type: type[T], prompt: str) -> ProposalReceipt[T]:
        with tempfile.TemporaryDirectory(prefix="dcss-codex-proposal-") as temporary_directory:
            temporary = Path(temporary_directory)
            schema_path = temporary / "proposal.schema.json"
            output_path = temporary / "proposal.json"
            schema_path.write_text(
                json.dumps(_codex_strict_schema(response_type.model_json_schema())),
                encoding="utf-8",
            )
            command = (
                self.executable,
                "exec",
                "--ephemeral",
                "--sandbox",
                "read-only",
                "--output-schema",
                str(schema_path),
                "--output-last-message",
                str(output_path),
                prompt,
            )
            try:
                completed = subprocess.run(
                    command,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                )
            except FileNotFoundError as error:
                raise ProposerError(f"Codex executable was not found: {self.executable}") from error
            except subprocess.TimeoutExpired as error:
                raise ProposerError("Codex shadow proposer exceeded its time budget") from error
            raw_output = (
                output_path.read_text(encoding="utf-8")
                if output_path.exists()
                else completed.stdout
            )
        if completed.returncode != 0:
            raise ProposerError(
                f"Codex shadow proposer failed with exit code {completed.returncode}",
                raw_output,
                command,
            )
        try:
            response = response_type.model_validate_json(raw_output)
        except (ValidationError, json.JSONDecodeError) as error:
            raise ProposerError(
                "Codex output did not satisfy the proposal JSON schema", raw_output, command
            ) from error
        return ProposalReceipt(response, command, raw_output, completed.stderr)


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _proposal_prompt(frontier_json: str) -> str:
    """Make scope, budget, and no-side-effect rules explicit to the proposer."""
    return f"""You are a shadow proposer for a research experiment system.
You are not allowed to execute commands, modify files, submit tasks, or assert
that any mathematical result is true. Return only JSON matching the supplied
schema. Every task must use task_template_id
`toy_binary_self_dual_code_search`, have 0 <= candidate_start < candidate_stop
<= 256, max_wall_time_seconds <= 60, and a concise rationale. Propose one to
three non-overlapping bounded intervals that are useful for the toy benchmark.

The immutable current frontier is this JSON value:
{frontier_json}
"""


def _exploration_proposal_prompt(
    frontier_json: str, frontier_digest: str, critique: str | None
) -> str:
    return f"""You are Sol, the read-only strategic proposer for a research experiment system.
You may not execute commands, modify files, submit tasks, access a ledger, or assert that a
mathematical result is true. Return only JSON matching the supplied schema.

Propose one to three bounded tasks for the immutable frontier below. You may use
`exploration_synthesis_v1` for text-only evidence synthesis, or
`docker_python_computation_v1` for a low-risk deterministic Python experiment.
Every task must copy this exact frontier digest: `{frontier_digest}`. Each objective must ask for
observations or reproducible next steps, never a proof or verified conclusion.
For Docker tasks: declare one to ten simple output filenames, keep resource and generation budgets
small, and do not request filesystem access beyond its pinned frontier. Use
`qwen-cheap-coder-v1` only for generic manifest experiments; use
`qwen-coder-next-v1` for tasks that target a semantic verifier. Never use
`qwen-coder-escalated-v1`: that profile is reserved for a scheduler-owned,
single retry after a typed generation failure. Keep budgets small and provide a
concrete rationale.
Use `output_manifest_v1` unless the frontier exactly matches a narrow semantic profile;
never imply that a profile proves anything beyond its stated verifier.
For `sum_numbers_json_v1`, `toy_binary_self_dual_code_v1`, and
`binary_linear_code_generator_v1`, expected_output_files must be exactly `["result.json"]`
(not `results.json` or any other name).

The immutable frontier JSON is:
{frontier_json}

Prior adversarial critique, if any (address it rather than arguing with it):
{critique or "None; produce an initial package."}
"""


def _codex_strict_schema(schema: object) -> object:
    """Convert Pydantic's optional-default schema into Codex strict-output form.

    Codex requires each object schema to enumerate every property in ``required``.
    Defaults are removed because the model, rather than Pydantic, must emit every
    field for the downstream parser to have a complete provenance record.
    """
    if isinstance(schema, list):
        return [_codex_strict_schema(value) for value in schema]
    if not isinstance(schema, dict):
        return schema
    strict = {key: _codex_strict_schema(value) for key, value in schema.items() if key != "default"}
    properties = strict.get("properties")
    if isinstance(properties, dict):
        strict["required"] = sorted(properties)
        strict["additionalProperties"] = False
    return strict
