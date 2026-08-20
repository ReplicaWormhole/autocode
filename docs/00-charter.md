# System charter

## Purpose

Build a research-experiment system that can distribute bounded computational
searches, preserve complete provenance, and promote only independently
checkable results.  An LLM may propose or prioritize work, but it is never an
authority for a scientific claim.

The first domain is the open search for a binary doubly-even self-dual
`[72,36,16]` code.  The system must first demonstrate its correctness on small,
known instances and public reproduction bundles before it is used for new
research claims.

## Scope of the first implementation

- Submit, canonicalize, deduplicate, lease, execute, and verify bounded tasks.
- Store immutable input and output artifacts by content hash.
- Keep an append-only evidence ledger that connects a claim to its inputs,
  implementation revision, environment, run, artifact, and verification.
- Run locally with SQLite and a small number of local worker processes.
- Replay a public certificate bundle and run a toy exhaustive code search.

## Explicit non-goals for the first implementation

- No autonomous open-ended research loop.
- No cloud deployment, multi-tenant security boundary, or public API.
- No claim that task hashes alone detect semantic overlap of search regions.
- No assertion that a passing worker log, LLM explanation, coverage metric, or
  successful build proves a mathematical statement.
- No direct publication or modification of an external research ledger.

## Success criteria

The MVP is successful only if all of the following hold:

1. Submitting equivalent canonical task specifications creates one logical
   task, even if submission is retried.
2. Worker failure at every defined crash point cannot create an untraceable
   promotion, lose a completed verified result, or leave two active leases.
3. The system can replay a selected public verifier bundle using pinned inputs.
4. A known small search has an independently checked expected outcome.
5. Every promoted result has a complete provenance chain and passes its declared
   verification tier.
6. The acceptance scenarios and critical state-machine properties pass.

## Correctness boundaries

The project uses four different claims, which must never be conflated:

| Claim | Meaning | Required evidence |
| --- | --- | --- |
| Workflow correctness | The scheduler preserves its state and retry invariants. | State-machine, integration, and fault-injection tests. |
| Provenance integrity | A record accurately links immutable artifacts and activities. | Schema validation, hashes, append-only ledger checks. |
| Computational correctness | A task output satisfies its deterministic verifier. | Replayed verifier result over pinned bytes. |
| Mathematical correctness | A construction or elimination follows from stated mathematics. | Exact certificate/checker; independent reproduction where practical. |

## Decision rule

When an engineering choice conflicts with convenience, prefer the option that
makes an eventual scientific claim easier to independently audit.  When it
conflicts with mathematical performance, preserve the evidence trail and record
the performance limitation explicitly.
