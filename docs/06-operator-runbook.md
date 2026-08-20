# Single-machine operator runbook

This runbook starts bounded autonomous work. It does not authorize a scientific
claim; promotion remains a separate evidence-gated ledger operation.

## 1. Preflight

```bash
uv sync --group dev
uv run pytest
uv run ruff check .
uv run pyright src tests scripts
uv run dcss benchmark-toy --json
uv run dcss benchmark-binary-code --json
uv run dcss check-protocol --tasks 3
```

Configure the ignored local `.env` with `ARC_MODEL_BASE_URL`,
`ARC_MODEL_NAME`, and `ARC_MODEL_API_KEY`. The current local profile uses
OpenRouter and Qwen; no credential is stored in artifacts or the ledger.

### Model policy

Sol is the read-only strategic proposer. The configured `ARC_MODEL_NAME` is
the cheap exploration/manifest tier (`qwen-cheap-coder-v1`); semantic
computations use `qwen-coder-next-v1` (`qwen/qwen3-coder-next`). Only the
scheduler may create `qwen-coder-escalated-v1` (`qwen/qwen3-coder`), and only
once after a typed source-generation contract failure or a non-zero model
program exit. It never escalates a semantic-verifier rejection, exploratory
synthesis, provider/infrastructure failure, or an already escalated task.
Each generated computation receipt records requested profile/model, returned
model/provider, and its reasoning setting.

## 2. Run a bounded autonomous cycle

```bash
uv run dcss autonomous-cycle \
  --frontier frontier.json \
  --database runtime/ledger.sqlite \
  --artifacts runtime/artifacts \
  --rounds 2
```

Sol runs through read-only `codex exec`; the Qwen critic returns `ACCEPT`,
`REVISE`, or `REJECT`; accepted packages are admitted by the fixed scheduler
policy; the local worker pool dispatches exploration and Docker computation
tasks. Provider/schema failures become durable rejected/inconclusive records.
The scheduler writes an `ESCALATE` or `NO_ESCALATION` receipt for every
completed worker task; workers and models have no retry authority.

## 3. Inspect and audit

```bash
uv run dcss list-tasks --database runtime/ledger.sqlite
uv run dcss audit-ledger \
  --database runtime/ledger.sqlite \
  --artifacts runtime/artifacts
uv run dcss audit \
  --task-id <task-sha256> \
  --database runtime/ledger.sqlite \
  --artifacts runtime/artifacts
```

`audit` verifies the task identity, artifact hashes, run/verification links,
claim prerequisites, and—for scheduler-admitted work—the proposal/review/
admission chain. A valid audit does not itself establish a mathematical claim.
`audit-ledger` applies that same read-only check to every persisted task and
returns any invalid task IDs.

## 4. Interpret outcomes

- `INCONCLUSIVE` is normal for exploration and generic generated computation.
- `FAILED` means the independent verifier or execution contract rejected it.
- `VERIFIED` requires an explicit semantic profile and means only that profile's
  stated computation was independently replayed.
- A claim is created only by a subsequent explicit `ledger.promote` operation
  and only from an allowed passing tier.
