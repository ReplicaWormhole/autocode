"""SQLite-backed append-only evidence ledger for the local MVP."""

from __future__ import annotations

import json
import secrets
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from .canonical import CanonicalTask
from .models import SupportedTaskSpec, parse_task_spec


class LedgerError(RuntimeError):
    """Base class for lifecycle contract violations."""


class LeaseError(LedgerError):
    """Raised when an operation does not own a valid current lease."""


class PromotionError(LedgerError):
    """Raised when verification policy does not permit a claim."""


@dataclass(frozen=True, slots=True)
class Lease:
    task_id: str
    token: str
    worker_id: str
    expires_at: float


@dataclass(frozen=True, slots=True)
class RunRecord:
    run_id: str
    task_id: str
    manifest_digest: str


class EvidenceLedger:
    """Own task state transitions; workers can contribute evidence only.

    SQLite transactions are the single-machine atomicity boundary.  Every
    mutating method starts with ``BEGIN IMMEDIATE`` so selection of a queued task
    and creation of its lease is one indivisible operation.
    """

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connection(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        return connection

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    canonical_json TEXT NOT NULL,
                    task_template_id TEXT NOT NULL,
                    state TEXT NOT NULL CHECK (state IN ('QUEUED', 'LEASED', 'SUBMITTED', 'VERIFIED', 'FAILED', 'INCONCLUSIVE')),
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS leases (
                    token TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL REFERENCES tasks(task_id),
                    worker_id TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('ACTIVE', 'EXPIRED', 'CONSUMED')),
                    created_at REAL NOT NULL
                );
                CREATE UNIQUE INDEX IF NOT EXISTS one_active_lease_per_task
                    ON leases(task_id) WHERE status = 'ACTIVE';
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL REFERENCES tasks(task_id),
                    lease_token TEXT NOT NULL REFERENCES leases(token),
                    manifest_digest TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    UNIQUE(lease_token, manifest_digest)
                );
                CREATE TABLE IF NOT EXISTS verifications (
                    verification_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id),
                    verifier_revision TEXT NOT NULL,
                    outcome TEXT NOT NULL CHECK (outcome IN ('PASSED', 'FAILED', 'INCONCLUSIVE')),
                    tier TEXT NOT NULL,
                    details_digest TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    UNIQUE(run_id, verifier_revision)
                );
                CREATE TABLE IF NOT EXISTS claims (
                    claim_id TEXT PRIMARY KEY,
                    verification_id TEXT NOT NULL UNIQUE REFERENCES verifications(verification_id),
                    statement TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS supersessions (
                    old_claim_id TEXT PRIMARY KEY REFERENCES claims(claim_id),
                    new_claim_id TEXT NOT NULL REFERENCES claims(claim_id),
                    reason TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS proposals (
                    proposal_id TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    frontier_digest TEXT NOT NULL,
                    command_json TEXT NOT NULL,
                    raw_output_digest TEXT NOT NULL,
                    response_digest TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS package_reviews (
                    review_id TEXT PRIMARY KEY,
                    proposal_id TEXT NOT NULL REFERENCES proposals(proposal_id),
                    review_round INTEGER NOT NULL,
                    reviewer TEXT NOT NULL,
                    decision TEXT NOT NULL CHECK (decision IN ('ACCEPT', 'REVISE', 'REJECT')),
                    review_digest TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS package_admissions (
                    admission_id TEXT PRIMARY KEY,
                    proposal_id TEXT NOT NULL REFERENCES proposals(proposal_id),
                    review_id TEXT NOT NULL REFERENCES package_reviews(review_id),
                    policy_revision TEXT NOT NULL,
                    task_ids_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS escalation_decisions (
                    escalation_id TEXT PRIMARY KEY,
                    original_task_id TEXT NOT NULL REFERENCES tasks(task_id),
                    verification_id TEXT NOT NULL UNIQUE REFERENCES verifications(verification_id),
                    policy_revision TEXT NOT NULL,
                    decision TEXT NOT NULL CHECK (decision IN ('ESCALATE', 'NO_ESCALATION')),
                    details_digest TEXT NOT NULL,
                    successor_task_id TEXT REFERENCES tasks(task_id),
                    created_at REAL NOT NULL
                );
                """
            )
            columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(tasks)").fetchall()
            }
            if "task_template_id" not in columns:
                connection.execute(
                    "ALTER TABLE tasks ADD COLUMN task_template_id TEXT NOT NULL "
                    "DEFAULT 'toy_binary_self_dual_code_search'"
                )

    def submit_task(self, task: CanonicalTask) -> str:
        """Idempotently persist one logical task and return its stable ID."""
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "INSERT OR IGNORE INTO tasks(task_id, canonical_json, task_template_id, state, created_at) VALUES (?, ?, ?, 'QUEUED', ?)",
                (task.task_id, task.canonical_json, task.spec.task_template_id, time.time()),
            )
            stored = connection.execute(
                "SELECT canonical_json FROM tasks WHERE task_id = ?", (task.task_id,)
            ).fetchone()
            if stored is None or stored["canonical_json"] != task.canonical_json:
                connection.rollback()
                raise LedgerError("task ID collision with non-equivalent canonical content")
            connection.commit()
        return task.task_id

    def recover_expired_leases(self, now: float | None = None) -> int:
        """Return expired tasks to ``QUEUED`` without losing their lease record."""
        observed_now = time.time() if now is None else now
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            expired = connection.execute(
                "SELECT task_id FROM leases WHERE status = 'ACTIVE' AND expires_at <= ?",
                (observed_now,),
            ).fetchall()
            for row in expired:
                connection.execute(
                    "UPDATE leases SET status = 'EXPIRED' WHERE task_id = ? AND status = 'ACTIVE'",
                    (row["task_id"],),
                )
                connection.execute(
                    "UPDATE tasks SET state = 'QUEUED' WHERE task_id = ? AND state = 'LEASED'",
                    (row["task_id"],),
                )
            connection.commit()
        return len(expired)

    def lease_next(
        self,
        worker_id: str,
        duration_seconds: int,
        now: float | None = None,
        task_template_ids: set[str] | None = None,
        model_profiles: set[str] | None = None,
    ) -> Lease | None:
        """Atomically select one queued task and issue its sole active lease."""
        if duration_seconds < 1 or duration_seconds > 480:
            raise ValueError("lease duration must be between 1 and 480 seconds")
        observed_now = time.time() if now is None else now
        self.recover_expired_leases(observed_now)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            query = "SELECT task_id FROM tasks WHERE state = 'QUEUED'"
            parameters: list[object] = []
            if task_template_ids:
                placeholders = ",".join("?" for _ in task_template_ids)
                query += f" AND task_template_id IN ({placeholders})"
                parameters.extend(sorted(task_template_ids))
            if model_profiles:
                placeholders = ",".join("?" for _ in model_profiles)
                query += f" AND json_extract(canonical_json, '$.model_profile') IN ({placeholders})"
                parameters.extend(sorted(model_profiles))
            query += " ORDER BY created_at, task_id LIMIT 1"
            row = connection.execute(query, parameters).fetchone()
            if row is None:
                connection.commit()
                return None
            token = secrets.token_urlsafe(32)
            expires_at = observed_now + duration_seconds
            connection.execute(
                "UPDATE tasks SET state = 'LEASED' WHERE task_id = ?", (row["task_id"],)
            )
            connection.execute(
                "INSERT INTO leases(token, task_id, worker_id, expires_at, status, created_at) VALUES (?, ?, ?, ?, 'ACTIVE', ?)",
                (token, row["task_id"], worker_id, expires_at, observed_now),
            )
            connection.commit()
        return Lease(row["task_id"], token, worker_id, expires_at)

    def renew_lease(self, lease: Lease, duration_seconds: int, now: float | None = None) -> Lease:
        """Extend an owned, unexpired lease without changing task ownership."""
        observed_now = time.time() if now is None else now
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = self._active_lease(connection, lease, observed_now)
            new_expiry = observed_now + duration_seconds
            connection.execute(
                "UPDATE leases SET expires_at = ? WHERE token = ?", (new_expiry, row["token"])
            )
            connection.commit()
        return Lease(lease.task_id, lease.token, lease.worker_id, new_expiry)

    def submit_run(self, lease: Lease, manifest_digest: str, now: float | None = None) -> RunRecord:
        """Consume a valid lease and append one immutable run manifest reference."""
        observed_now = time.time() if now is None else now
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT run_id FROM runs WHERE lease_token = ? AND manifest_digest = ?",
                (lease.token, manifest_digest),
            ).fetchone()
            if existing is not None:
                connection.commit()
                return RunRecord(existing["run_id"], lease.task_id, manifest_digest)
            self._active_lease(connection, lease, observed_now)
            run_id = uuid.uuid4().hex
            connection.execute(
                "INSERT INTO runs(run_id, task_id, lease_token, manifest_digest, created_at) VALUES (?, ?, ?, ?, ?)",
                (run_id, lease.task_id, lease.token, manifest_digest, observed_now),
            )
            connection.execute(
                "UPDATE leases SET status = 'CONSUMED' WHERE token = ?", (lease.token,)
            )
            connection.execute(
                "UPDATE tasks SET state = 'SUBMITTED' WHERE task_id = ?", (lease.task_id,)
            )
            connection.commit()
        return RunRecord(run_id, lease.task_id, manifest_digest)

    def record_verification(
        self,
        run: RunRecord,
        verifier_revision: str,
        outcome: str,
        tier: str,
        details_digest: str,
    ) -> str:
        """Append a deterministic verifier outcome and update only task status."""
        if outcome not in {"PASSED", "FAILED", "INCONCLUSIVE"}:
            raise ValueError("unknown verifier outcome")
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT verification_id FROM verifications WHERE run_id = ? AND verifier_revision = ?",
                (run.run_id, verifier_revision),
            ).fetchone()
            if existing is not None:
                connection.commit()
                return existing["verification_id"]
            verification_id = uuid.uuid4().hex
            connection.execute(
                "INSERT INTO verifications VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    verification_id,
                    run.run_id,
                    verifier_revision,
                    outcome,
                    tier,
                    details_digest,
                    time.time(),
                ),
            )
            state = {"PASSED": "VERIFIED", "FAILED": "FAILED", "INCONCLUSIVE": "INCONCLUSIVE"}[
                outcome
            ]
            connection.execute("UPDATE tasks SET state = ? WHERE task_id = ?", (state, run.task_id))
            connection.commit()
        return verification_id

    def promote(self, verification_id: str, statement: str) -> str:
        """Create a claim only from an exact-replayable successful verification."""
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            verification = connection.execute(
                "SELECT outcome, tier FROM verifications WHERE verification_id = ?",
                (verification_id,),
            ).fetchone()
            if verification is None or verification["outcome"] != "PASSED":
                connection.rollback()
                raise PromotionError("only a passing verification can support a claim")
            if verification["tier"] not in {
                "exact-replayable",
                "independently-reproduced",
                "formalized",
            }:
                connection.rollback()
                raise PromotionError("verification tier is insufficient for promotion")
            claim_id = uuid.uuid4().hex
            connection.execute(
                "INSERT INTO claims(claim_id, verification_id, statement, created_at) VALUES (?, ?, ?, ?)",
                (claim_id, verification_id, statement, time.time()),
            )
            connection.commit()
        return claim_id

    def supersede_claim(self, old_claim_id: str, new_claim_id: str, reason: str) -> None:
        """Append a non-destructive correction relationship between two claims."""
        if not reason.strip():
            raise ValueError("supersession reason must be non-empty")
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            claim_count = connection.execute(
                "SELECT COUNT(*) AS count FROM claims WHERE claim_id IN (?, ?)",
                (old_claim_id, new_claim_id),
            ).fetchone()["count"]
            if claim_count != 2 or old_claim_id == new_claim_id:
                connection.rollback()
                raise LedgerError("supersession requires two distinct existing claims")
            connection.execute(
                "INSERT INTO supersessions(old_claim_id, new_claim_id, reason, created_at) VALUES (?, ?, ?, ?)",
                (old_claim_id, new_claim_id, reason, time.time()),
            )
            connection.commit()

    def task_state(self, task_id: str) -> str:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT state FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
        if row is None:
            raise LedgerError("unknown task")
        return str(row["state"])

    def list_tasks(self) -> list[dict[str, object]]:
        """Return a compact read-only task inventory for an operator or audit script."""
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT task_id, task_template_id, state, created_at
                FROM tasks ORDER BY created_at, task_id"""
            ).fetchall()
        return [dict(row) for row in rows]

    def task_spec(self, task_id: str) -> SupportedTaskSpec:
        """Load the exact validated task that was originally submitted."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT canonical_json FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
        if row is None:
            raise LedgerError("unknown task")
        return parse_task_spec(row["canonical_json"])

    @staticmethod
    def _active_lease(connection: sqlite3.Connection, lease: Lease, now: float) -> sqlite3.Row:
        row = connection.execute(
            "SELECT token, task_id, worker_id, expires_at, status FROM leases WHERE token = ?",
            (lease.token,),
        ).fetchone()
        if (
            row is None
            or row["task_id"] != lease.task_id
            or row["worker_id"] != lease.worker_id
            or row["status"] != "ACTIVE"
            or row["expires_at"] <= now
        ):
            raise LeaseError("lease is not active and owned by this worker")
        return row

    def export_task(self, task_id: str) -> dict[str, object]:
        """Return a read-only audit view suitable for a later observer CLI."""
        with self._connection() as connection:
            task = connection.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            if task is None:
                raise LedgerError("unknown task")
            runs = connection.execute("SELECT * FROM runs WHERE task_id = ?", (task_id,)).fetchall()
            return {
                "task": dict(task),
                "runs": [dict(run) for run in runs],
                "canonical_spec": json.loads(task["canonical_json"]),
            }

    def provenance_records(self, task_id: str) -> dict[str, object]:
        """Return immutable-record references required for an offline provenance audit."""
        with self._connection() as connection:
            task = connection.execute(
                "SELECT task_id, canonical_json, state FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            if task is None:
                raise LedgerError("unknown task")
            runs = connection.execute(
                "SELECT run_id, task_id, manifest_digest FROM runs WHERE task_id = ? ORDER BY created_at",
                (task_id,),
            ).fetchall()
            verifications = connection.execute(
                """SELECT v.verification_id, v.run_id, v.verifier_revision, v.outcome, v.tier, v.details_digest
                FROM verifications v JOIN runs r ON r.run_id = v.run_id
                WHERE r.task_id = ? ORDER BY v.created_at""",
                (task_id,),
            ).fetchall()
            claims = connection.execute(
                """SELECT c.claim_id, c.verification_id, c.statement
                FROM claims c JOIN verifications v ON v.verification_id = c.verification_id
                JOIN runs r ON r.run_id = v.run_id WHERE r.task_id = ? ORDER BY c.created_at""",
                (task_id,),
            ).fetchall()
            admissions = connection.execute(
                """SELECT a.admission_id, a.policy_revision, a.task_ids_json,
                    p.proposal_id, p.frontier_digest, p.raw_output_digest, p.response_digest,
                    r.review_id, r.decision, r.review_digest
                FROM package_admissions a
                JOIN proposals p ON p.proposal_id = a.proposal_id
                JOIN package_reviews r ON r.review_id = a.review_id
                ORDER BY a.created_at"""
            ).fetchall()
            escalations = connection.execute(
                """SELECT escalation_id, original_task_id, verification_id, policy_revision,
                    decision, details_digest, successor_task_id
                FROM escalation_decisions
                WHERE original_task_id = ? OR successor_task_id = ?
                ORDER BY created_at""",
                (task_id, task_id),
            ).fetchall()
        return {
            "task": dict(task),
            "runs": [dict(row) for row in runs],
            "verifications": [dict(row) for row in verifications],
            "claims": [dict(row) for row in claims],
            "admissions": [dict(row) for row in admissions],
            "escalations": [dict(row) for row in escalations],
        }

    def frontier_records(self, task_ids: list[str]) -> list[dict[str, object]]:
        """Return the immutable outcome references needed to construct the next frontier."""
        if not task_ids:
            return []
        placeholders = ",".join("?" for _ in task_ids)
        with self._connection() as connection:
            rows = connection.execute(
                f"""SELECT t.task_id, t.state, r.manifest_digest, v.verifier_revision, v.outcome, v.tier, v.details_digest
                FROM tasks t LEFT JOIN runs r ON r.task_id = t.task_id
                LEFT JOIN verifications v ON v.run_id = r.run_id
                WHERE t.task_id IN ({placeholders}) ORDER BY t.task_id""",
                task_ids,
            ).fetchall()
        return [dict(row) for row in rows]

    def verification_record(self, verification_id: str) -> dict[str, object]:
        """Return the task-bound immutable facts used by scheduler policy."""
        with self._connection() as connection:
            row = connection.execute(
                """SELECT v.verification_id, v.verifier_revision, v.outcome, v.tier, v.details_digest,
                    r.task_id FROM verifications v JOIN runs r ON r.run_id = v.run_id
                    WHERE v.verification_id = ?""",
                (verification_id,),
            ).fetchone()
        if row is None:
            raise LedgerError("unknown verification")
        return dict(row)

    def record_escalation_decision(
        self,
        original_task_id: str,
        verification_id: str,
        policy_revision: str,
        decision: str,
        details_digest: str,
        successor_task_id: str | None = None,
    ) -> str:
        """Append one scheduler-owned retry decision for one completed run."""
        if decision not in {"ESCALATE", "NO_ESCALATION"}:
            raise ValueError("unknown escalation decision")
        if (decision == "ESCALATE") != (successor_task_id is not None):
            raise ValueError("only an escalation may name a successor task")
        escalation_id = uuid.uuid4().hex
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            verification = connection.execute(
                """SELECT r.task_id FROM verifications v JOIN runs r ON r.run_id = v.run_id
                WHERE v.verification_id = ?""",
                (verification_id,),
            ).fetchone()
            if verification is None or verification["task_id"] != original_task_id:
                connection.rollback()
                raise LedgerError("escalation does not bind to the original task verification")
            connection.execute(
                """INSERT INTO escalation_decisions(
                    escalation_id, original_task_id, verification_id, policy_revision,
                    decision, details_digest, successor_task_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    escalation_id,
                    original_task_id,
                    verification_id,
                    policy_revision,
                    decision,
                    details_digest,
                    successor_task_id,
                    time.time(),
                ),
            )
            connection.commit()
        return escalation_id

    def record_proposal(
        self,
        provider: str,
        frontier_digest: str,
        command: list[str],
        raw_output_digest: str,
        response_digest: str,
    ) -> str:
        """Append a shadow-proposer receipt; it creates no task or claim."""
        proposal_id = uuid.uuid4().hex
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """INSERT INTO proposals(
                    proposal_id, provider, frontier_digest, command_json,
                    raw_output_digest, response_digest, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    proposal_id,
                    provider,
                    frontier_digest,
                    json.dumps(command, separators=(",", ":")),
                    raw_output_digest,
                    response_digest,
                    time.time(),
                ),
            )
            connection.commit()
        return proposal_id

    def record_package_review(
        self, proposal_id: str, review_round: int, reviewer: str, decision: str, review_digest: str
    ) -> str:
        review_id = uuid.uuid4().hex
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "INSERT INTO package_reviews VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    review_id,
                    proposal_id,
                    review_round,
                    reviewer,
                    decision,
                    review_digest,
                    time.time(),
                ),
            )
            connection.commit()
        return review_id

    def admit_package(
        self, proposal_id: str, review_id: str, policy_revision: str, task_ids: list[str]
    ) -> str:
        admission_id = uuid.uuid4().hex
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "INSERT INTO package_admissions VALUES (?, ?, ?, ?, ?, ?)",
                (
                    admission_id,
                    proposal_id,
                    review_id,
                    policy_revision,
                    json.dumps(task_ids),
                    time.time(),
                ),
            )
            connection.commit()
        return admission_id
