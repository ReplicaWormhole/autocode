# Verification plan

## Verification philosophy

Tests establish evidence about an implementation’s behavior; they do not prove
the scientific statement searched for.  The test plan emphasizes requirements
and mutation resistance over raw line coverage.  Coverage is a diagnostic floor,
not a release criterion by itself.

## Test layers

| Layer | Target | Required examples |
| --- | --- | --- |
| Schema/unit | Parsing, validation, canonicalization, hashing | rejected unknown fields; field-order-independent canonical ID; changed bytes change digest. |
| Property-based | Deterministic pure logic and state transitions | idempotent canonicalization; no invalid transition accepted; verifier replay determinism. |
| Stateful model-based | Scheduler versus simple reference model | arbitrary submit/lease/renew/expire/complete/retry sequences preserve all invariants. |
| Acceptance/BDD | User-visible contract | deduplicated resubmission, worker crash, rejected promotion, provenance audit. |
| Integration | SQLite + filesystem + worker process | lease atomicity; recovery after process death; content-addressed upload. |
| End-to-end | Research workflow | replay a public bundle; toy code search with known outcome. |
| Differential | Mathematical/verifier kernels | primary and independently written reference agree on small exhaustive cases. |
| Fault/security | Failure and untrusted output surfaces | malformed artifact, stale token, tampered bytes, timeout, duplicate worker. |

## Mandatory properties

Implement these as property tests before the corresponding production behavior:

1. `canonicalize(canonicalize(x)) == canonicalize(x)` for valid tasks.
2. Equivalent valid representations produce the same task ID; a semantically
   meaningful declared change produces a different ID.
3. An artifact accepted under digest `d` hashes to `d` exactly.
4. Retrying `submit_task` produces one logical task.
5. No generated operation sequence yields two active leases for one task.
6. Expired or stale lease tokens cannot submit a run or promote a result.
7. Replaying a verifier with identical declared bytes and revision yields the
   same outcome, or records an explicit environment nondeterminism failure.
8. A claim cannot reach `verified` without a passing verification record and a
   complete provenance path.
9. A later supersession does not modify the old claim/evidence bytes.

Hypothesis should generate both structured task inputs and stateful operation
sequences.  Preserve every minimized counterexample as a named regression test.

## Acceptance scenarios

The scenarios in `spec/features/` are the initial executable-specification
boundary and run through `pytest-bdd`. Keep them focused on system promises,
not internal table layout.

## Formal-methods boundary

Formal verification is targeted, not ceremonial:

1. Model the lease/renew/expire/promote protocol before a distributed backend is
   introduced.  Prove/check safety: no two active leases and no promotion without
   successful verification.  State liveness assumptions explicitly.
2. Write contracts for every public state-mutating method and every
   proof-critical pure algorithm.  Document loop invariants and termination or
   bounded-work arguments for dispatch, retries, enumeration, and certificate
   checks.
3. Trial Nagini on a small typed Python kernel or write a Dafny reference model
   for a pure critical transition.  Keep this an opt-in gate until its toolchain
   and proof scope are stable.
4. A formal proof concerns only its stated model.  Database I/O, serialization,
   external solvers, and deployment assumptions remain separately tested risks.

## Release gates

### Before merging any stateful implementation

- Type checking, linting, unit tests, and property tests pass.
- Relevant BDD scenarios pass.
- A deliberate double-lease mutation and a bypass-promotion mutation are caught.
- Fault injection covers every durable-action boundary in the method contract.

### Before using a backend for a new mathematical task

- Local end-to-end replay succeeds from an empty artifact store.
- A known small benchmark agrees with an independent reference.
- Provenance export passes schema, reference, and digest validation.
- An adversarial review checks that results are not promoted beyond evidence.

### Before calling a mathematical result verified

- Its verification tier meets the promotion policy.
- All inputs, programs, certificates, and outputs are immutable and retrievable.
- The verification command is independently runnable.
- Any remaining assumptions, solver trust, and unformalized mathematics are
  stated beside the claim.
