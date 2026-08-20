# autocode

`autocode` is a local-first Python framework for **auditable distributed
scientific search**.  It treats model output as a proposal, never as evidence:
each result must be connected to immutable inputs and outputs, a deterministic
verification step, and an explicit promotion decision.

The included reference domain is bounded search over binary self-dual codes.
It is a reproducible systems and verification project; it makes **no claim**
to have resolved the open existence question for an extremal binary Type-II
`[72,36,16]` code.

## What it demonstrates

- Canonical task specifications with content-addressed identities and
  deduplication.
- An append-only SQLite evidence ledger with leases, retries, artifacts, and
  explicit claim-promotion gates.
- Deterministic toy and binary-code verifiers, including known-positive and
  known-negative controls.
- A bounded, exhaustively checked model of the task lifecycle.
- Optional, locally configured model-proposal and container-execution paths;
  provider output remains inconclusive until independently verified.

The design documents explain the intended claim boundaries and verification
model:

1. [`docs/00-charter.md`](docs/00-charter.md) — purpose, scope, and evidence
   boundaries.
2. [`docs/01-system-contract.md`](docs/01-system-contract.md) — state and
   provenance invariants.
3. [`docs/02-provenance-and-evidence.md`](docs/02-provenance-and-evidence.md)
   — evidence and promotion model.
4. [`docs/03-verification-plan.md`](docs/03-verification-plan.md) — test and
   formal-verification gates.
5. [`docs/05-protocol-model.md`](docs/05-protocol-model.md) — limits of the
   bounded lifecycle check.

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --group dev
uv run pytest
uv run ruff check .
uv run pyright src tests scripts

uv run dcss benchmark-toy --json
uv run dcss benchmark-binary-code --json
uv run dcss check-protocol --tasks 3
```

The first three commands validate the source, while the final three run the
deterministic release controls.  Passing them does not by itself establish a
new mathematical result.

## Credential and artifact policy

Model-provider settings are read only from a local, ignored `.env` file.  Do
not commit credentials, SQLite ledgers, generated artifacts, or local research
bundles.  The public repository deliberately contains only source, tests, and
documentation required to reproduce its software controls.

## License

MIT.  See [`LICENSE`](LICENSE).
