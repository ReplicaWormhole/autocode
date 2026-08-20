# Provenance and evidence contract

## Principle

The ledger is an evidence-navigation layer, not the evidence itself.  Canonical
evidence remains the task specification, source revision, input bytes, program,
run output, certificate, and verifier output that the record locates.

## Record kinds

| Kind | Immutable fields | Meaning |
| --- | --- | --- |
| `TaskSpec` | normalized JSON, schema version, task ID, declared bounds | The requested bounded computation. |
| `InputArtifact` | digest, media type, byte size, origin locator | Bytes consumed by a task/verifier. |
| `Environment` | OS, interpreter, dependency lock hash, hardware summary | Reproduction context, not a trust claim. |
| `Run` | task, attempt, lease, command, seed, limits, environment, outputs | One execution attempt. |
| `Artifact` | digest, media type, producer run, role | Immutable produced bytes. |
| `Verification` | verifier revision, command, inputs, result, logs, tier | A checker’s outcome. |
| `Claim` | statement, scope, status, supporting verification | A human-readable assertion backed by evidence. |
| `Supersession` | old ID, new ID, reason, actor | A non-destructive correction relationship. |

Every record also has a format version, creation time, producing software or
human identity, and an optional parent-causation reference.

## Required relations

- `Run used TaskSpec`, `InputArtifact`, and `Environment`.
- `Run generated Artifact`.
- `Verification used Artifact`, `InputArtifact`, and a versioned verifier.
- `Claim wasDerivedFrom Verification`.
- `Claim mayBeSupersededBy Claim`; it must never be edited in place.
- A model proposal may `informed TaskSpec`, but it is not evidence for the
  mathematical statement.

## Content-addressing rules

1. The digest algorithm and byte framing are versioned and fixed by policy.
2. Digests identify exact bytes, not a filename, database row, or mutable URL.
3. The artifact store verifies digest equality before accepting bytes.
4. A task may name a source URL only together with a retrieved immutable digest
   or pinned revision.
5. A canonical task ID is a digest of canonical serialized task content, with
   its schema version included.

## Verification tiers

| Tier | Permitted wording | Minimum requirement |
| --- | --- | --- |
| `exploratory` | observed / candidate / scout result | Traceable run; no promotion to a scientific conclusion. |
| `witnessed` | candidate passes checker X | Deterministic checker over pinned candidate bytes. |
| `exact-replayable` | exact result reproduced by checker X | Public/pinned inputs and dependency-light exact verifier. |
| `independently-reproduced` | reproduced independently | A separately maintained implementation/environment reaches the same result. |
| `formalized` | formalized kernel/property | A declared theorem/checker property is machine checked; its scope is explicit. |

The tier is a property of a named verification, not a permanent quality label on
an entire topic.

## Promotion policy

For the initial project, only `exact-replayable` or stronger verification may
promote an elimination.  A candidate construction may be stored as `witnessed`,
but it must not be described as a solution until its complete parameter checks,
including a valid minimum-distance argument, have been independently replayed.

## Audit query

For every claim, the system must answer without consulting mutable worker
state: what was asserted; who/what produced it; which exact inputs and code were
used; which verifier accepted it; what the verifier actually established; and
what scope or assumptions limit it.
