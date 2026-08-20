# System contract

## Components

| Component | Responsibility | Must not do |
| --- | --- | --- |
| Proposer | Draft a bounded `TaskSpec` from the current evidence frontier. | Mark any result verified or write ledger state directly. |
| Canonicalizer | Validate and normalize a task before computing its identity. | Infer unstated mathematical constraints. |
| Scheduler | Atomically own lifecycle transitions and issue expiring leases. | Trust a worker's success assertion. |
| Worker | Execute exactly one leased task and emit declared artifacts. | Promote a claim or mutate another task. |
| Artifact store | Persist immutable bytes addressable by their digest. | Overwrite a digest's bytes. |
| Verifier | Determine the declared verification outcome from pinned artifacts. | Use unrecorded inputs or mutate an artifact. |
| Evidence ledger | Append activities, entities, claims, and supersessions. | Rewrite historical evidence. |
| Observer | Query and render the ledger and live status. | Alter evidence or scheduler state. |

## Logical task lifecycle

```text
DRAFT -> VALIDATED -> QUEUED -> LEASED -> RUNNING -> SUBMITTED
                  \-> REJECTED                   -> VERIFIED
                      ^              \-> FAILED  -> INCONCLUSIVE
                      |                    |
                      +---- retryable -------+
```

`VERIFIED`, `INCONCLUSIVE`, and non-retryable `FAILED` are terminal task
outcomes.  A correction creates a new revision linked by `supersedes`; it does
not mutate a terminal record.

## Required contracts

### `canonicalize_task(spec) -> CanonicalTask`

- Preconditions: `spec` parses against the versioned schema; referenced inputs
  identify immutable bytes or immutable source revisions.
- Postconditions: output has a normalized representation, schema version, and
  deterministic `task_id = hash(normalized_representation)`.
- Failure behavior: reject ambiguous, incomplete, unsupported-version, or
  non-canonical input with a structured reason; do not create a task record.
- Invariants: canonicalization is deterministic and idempotent.

### `submit_task(canonical_task) -> TaskRecord`

- Preconditions: canonical task has passed validation.
- Postconditions: exactly one logical record exists for `task_id`; repeated
  submission returns that record.
- Failure behavior: transaction failure creates neither a partial record nor a
  fabricated success response.
- Invariants: equivalent canonical task submissions are idempotent.

### `lease_next(worker_id, now) -> Lease | None`

- Preconditions: worker identity is registered; `now` is a monotone service
  time for the database transaction.
- Postconditions: returned lease names one queued/retryable task, one unique
  token, and an expiry.  The task becomes leased atomically.
- Failure behavior: no lease is returned when no eligible task exists.
- Invariants: at most one non-expired active lease exists per logical task.

### `submit_run(lease, manifest) -> RunRecord`

- Preconditions: lease token is valid and unexpired; manifest validates; every
  referenced artifact exists and matches its digest.
- Postconditions: a run record is immutable and is tied to task, lease, source
  revision, environment fingerprint, inputs, and artifact digests.
- Failure behavior: an expired/invalid lease is rejected without promotion;
  identical replay is idempotent only when manifest bytes match exactly.
- Invariants: worker output is evidence, never a verified claim.

### `renew_lease(lease, now) -> Lease`

- Preconditions: lease token is valid; the named task is non-terminal; the
  existing lease is still owned by the requesting worker.
- Postconditions: the same logical task and lease token receive one later expiry
  atomically, or the renewal is rejected.
- Failure behavior: an expired, revoked, stale, or already-completed lease is
  rejected; renewal never resurrects a terminal task.
- Invariants: renewal does not create a second lease or change task ownership.

### `recover_expired_leases(now) -> RecoveryReport`

- Preconditions: `now` is the scheduler's durable time source.
- Postconditions: every eligible expired lease is recorded as expired and its
  task follows the declared retry policy atomically.
- Failure behavior: a recovery scan may be retried safely and never expires a
  lease whose expiry is later than `now`.
- Invariants: recovery can create a new attempt, but cannot discard the prior
  attempt or accept output from its stale token.

### `verify(run_id, verifier_revision) -> VerificationRecord`

- Preconditions: run is submitted; verifier and all declared inputs are
  available by pinned digest/revision.
- Postconditions: exactly one immutable outcome is recorded per verifier
  revision and run.  The record stores stdout/stderr, command, input digests,
  environment fingerprint, and result tier.
- Failure behavior: unavailable dependencies or timeouts yield `INCONCLUSIVE`,
  never `VERIFIED`.
- Invariants: a verifier is observationally pure over its declared inputs.

### `promote(verification_id) -> ClaimRecord`

- Preconditions: verification succeeded at or above the policy-required tier;
  policy checks the complete provenance chain.
- Postconditions: the claim links the exact verification, run, artifacts,
  inputs, and stated scope.
- Failure behavior: missing provenance, failed verification, or policy mismatch
  prevents promotion.
- Invariants: only this transition may create a verified claim.

## Global state invariants

1. A logical task has at most one active lease.
2. Each task state is one legal lifecycle state; all transitions are recorded.
3. Artifact bytes are immutable under their digest.
4. Retrying an operation either has no additional effect or creates a separately
   identified, traceable attempt.
5. No verified claim lacks a complete path through `TaskSpec -> Run -> Artifact
   -> Verification -> Claim`.
6. An evidence record is append-only.  Retraction/supersession preserves the
   original record and records why it was superseded.
7. No model output or worker status alone changes a claim's verification status.

## Loop and retry rules

For every retry/dispatch loop, document: the loop condition, state invariant,
progress metric or timeout, maximum retry policy, and the exact durable action
that makes another iteration safe.  In particular, the dispatcher must never
hold a database transaction while running worker code, and a lease renewal must
prove it still owns the same non-terminal task.
