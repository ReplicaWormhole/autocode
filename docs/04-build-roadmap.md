# Build roadmap

Each phase is an exit-gated dependency, not merely a calendar milestone.

## Phase 0 — specification baseline

Build: the documents in `docs/`, versioned schemas on paper, and Gherkin
acceptance scenarios.

Exit: terminology is consistent; every proposed `verified` transition has an
evidence requirement; the MVP has an unambiguous non-goal boundary.

## Phase 1A — real shadow proposer

Build: a read-only `codex exec` adapter that asks for JSON Schema-constrained
task drafts, validates each draft, and records the frontier, raw response,
validated response, and invocation receipt as immutable artifacts.

Exit: a live Codex invocation returns only allowlisted, bounded toy-task drafts;
invalid output is rejected and a proposal receipt creates neither a task nor a
claim. **Initial implementation: complete.**

## Phase 1 — pure reference model and contracts

Build: a dependency-light in-memory state machine for tasks, leases, runs,
verifications, and claims; data schemas; property-test generators.

Exit: all mandatory properties run against the reference model, including
randomized submit/retry/expiry sequences.  This is TDD: tests first, then the
smallest model that satisfies them. **Initial implementation: complete.**

## Phase 2 — local durable ledger

Build: SQLite implementation, content-addressed filesystem store, append-only
records, and a CLI for audit/export.

Exit: differential/stateful tests show observational equivalence with the
reference model; crash points are fault-injected; no worker process exists yet.

The current local ledger implements task submission, leases, expiry recovery,
runs, verifier records, claims, proposal receipts, and content-addressed
artifacts. **Initial implementation: complete.**

## Phase 3 — bounded local workers

Build: process worker protocol, resource/time limits, lease renewal, run
submission, deterministic verifier interface.

Exit: duplicated submissions, lost acknowledgements, worker termination, stale
leases, malformed artifacts, and verifier timeout have tested outcomes.

The current worker is intentionally restricted to one finite binary-code toy
template. It independently re-enumerates the declared interval before recording
an `exact-replayable` verification. **Initial implementation: complete for the
toy template only.**

## Phase 4 — scientific demonstration

Build: adapter to replay a selected public Extremal-72 certificate bundle;
small known-code search and independent reference checker.

Exit: the system replays the public result and gets the known toy result from an
empty local store.  Neither demonstration creates a new scientific claim.

## Phase 5 — formal-methods spike

Build: a small protocol model and one verified pure kernel.

Exit: model checking/proof explicitly covers the intended invariants, documents
assumptions, and adds value beyond the property suite.  If it does not, retain
the model as design documentation and do not block progress on it.

## Phase 6 — controlled proposer

Build: a read-only frontier summary and a proposer that emits only schema-valid,
budgeted task drafts requiring human/scheduler acceptance.

Exit: model identity, prompt/input digest, output, cost, and human acceptance
are all recorded; the proposer has no database write/promotion privilege.

## Phase 7 — distributed backend

Build: an adapter for a selected distributed executor, initially on trusted
machines only.

Exit: Phase 3 fault scenarios pass against the real backend; cross-machine
artifact access and clock/lease assumptions are documented; the formal protocol
model is revisited before new claims are run at scale.

## Deferred decisions

- Python packaging/runtime and exact schema library.
- SQLite migration point and choice of durable remote database.
- Artifact-store implementation and retention policy.
- Local process executor versus Ray backend.
- Exact public certificate bundle selected for the first replay.
- Whether a TLA+ model, Dafny model, Nagini checks, or a combination offers the
  best return after the Phase 1 reference model exists.
