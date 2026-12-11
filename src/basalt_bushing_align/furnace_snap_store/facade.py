"""SQLite WAL snapshot store using BEGIN IMMEDIATE, optimistic locks, and idempotency."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .schemas import CalibrationProfile, CommitRecord, CommitResult, RollbackEvent


class SnapStoreError(RuntimeError):
    """Base exception raised by FurnaceSnapStore operations."""


class VersionConflictError(SnapStoreError):
    """Raised when an optimistic-locking revision check fails."""


class IdempotencyConflictError(SnapStoreError):
    """Raised when a duplicate batch_key carries a conflicting payload digest."""


DEFAULT_CALIBRATION_PROFILES: tuple[CalibrationProfile, ...] = (
    CalibrationProfile(
        version=1,
        target_temp_c=1380.0,
        target_tension_n=2.40,
        step_gain=0.05,
        drift_alarm_c=6.5,
        min_tension_n=1.10,
        expected_rev=1,
        is_active=True,
        note="Baseline alkali-resistant basalt 1200-tip bushing profile",
    ),
    CalibrationProfile(
        version=2,
        target_temp_c=1386.0,
        target_tension_n=2.55,
        step_gain=0.04,
        drift_alarm_c=5.0,
        min_tension_n=1.25,
        expected_rev=1,
        is_active=False,
        note="High-viscosity basalt melt draw-rate tuning profile",
    ),
)


class FurnaceSnapStore:
    """Thread-safe SQLite WAL persistence for bushing calibrations, commits, and rollbacks."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self._db_path,
            timeout=10.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._initialize_schema()

    def _initialize_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            if self._db_path != ":memory:":
                cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA foreign_keys=ON;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS bushing_calibrations (
                    version INTEGER PRIMARY KEY,
                    target_temp_c REAL NOT NULL,
                    target_tension_n REAL NOT NULL,
                    step_gain REAL NOT NULL,
                    drift_alarm_c REAL NOT NULL,
                    min_tension_n REAL NOT NULL,
                    expected_rev INTEGER NOT NULL,
                    is_active INTEGER NOT NULL,
                    created_at_ms INTEGER NOT NULL,
                    note TEXT NOT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS nozzle_commits (
                    batch_key TEXT PRIMARY KEY,
                    calibration_version INTEGER NOT NULL,
                    commit_seq INTEGER NOT NULL,
                    watermark_ts_ms INTEGER NOT NULL,
                    active_count INTEGER NOT NULL,
                    masked_count INTEGER NOT NULL,
                    digest TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS furnace_rollbacks (
                    rollback_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    from_version INTEGER NOT NULL,
                    to_version INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    invalidated_commits INTEGER NOT NULL,
                    created_at_ms INTEGER NOT NULL
                );
                """
            )
            row = cur.execute("SELECT COUNT(*) AS cnt FROM bushing_calibrations").fetchone()
            if int(row["cnt"]) == 0:
                now_ms = int(time.time() * 1000)
                cur.execute("BEGIN IMMEDIATE;")
                try:
                    for profile in DEFAULT_CALIBRATION_PROFILES:
                        cur.execute(
                            """
                            INSERT INTO bushing_calibrations (
                                version, target_temp_c, target_tension_n, step_gain,
                                drift_alarm_c, min_tension_n, expected_rev, is_active,
                                created_at_ms, note
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                            """,
                            (
                                profile.version,
                                profile.target_temp_c,
                                profile.target_tension_n,
                                profile.step_gain,
                                profile.drift_alarm_c,
                                profile.min_tension_n,
                                profile.expected_rev,
                                1 if profile.is_active else 0,
                                now_ms,
                                profile.note,
                            ),
                        )
                    cur.execute("COMMIT;")
                except Exception:
                    cur.execute("ROLLBACK;")
                    raise

    def close(self) -> None:
        """Close the underlying SQLite connection safely."""
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_profile(row: sqlite3.Row) -> CalibrationProfile:
        return CalibrationProfile(
            version=int(row["version"]),
            target_temp_c=float(row["target_temp_c"]),
            target_tension_n=float(row["target_tension_n"]),
            step_gain=float(row["step_gain"]),
            drift_alarm_c=float(row["drift_alarm_c"]),
            min_tension_n=float(row["min_tension_n"]),
            expected_rev=int(row["expected_rev"]),
            is_active=bool(row["is_active"]),
            note=str(row["note"]),
        )

    @staticmethod
    def _row_to_commit(row: sqlite3.Row) -> CommitRecord:
        return CommitRecord(
            batch_key=str(row["batch_key"]),
            calibration_version=int(row["calibration_version"]),
            commit_seq=int(row["commit_seq"]),
            watermark_ts_ms=int(row["watermark_ts_ms"]),
            active_count=int(row["active_count"]),
            masked_count=int(row["masked_count"]),
            digest=str(row["digest"]),
            payload_json=str(row["payload_json"]),
            status=str(row["status"]),
            created_at_ms=int(row["created_at_ms"]),
        )

    def get_active_calibration(self) -> CalibrationProfile:
        """Fetch the currently active calibration profile."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM bushing_calibrations WHERE is_active = 1 LIMIT 1;"
            ).fetchone()
            if row is None:
                raise SnapStoreError("No active bushing calibration profile found.")
            return self._row_to_profile(row)

    def get_calibration(self, version: int) -> CalibrationProfile:
        """Fetch a specific calibration version."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM bushing_calibrations WHERE version = ?;",
                (version,),
            ).fetchone()
            if row is None:
                raise SnapStoreError(f"Calibration version {version} does not exist.")
            return self._row_to_profile(row)

    def register_or_update_calibration(
        self,
        profile: CalibrationProfile,
        expected_rev: int | None = None,
    ) -> CalibrationProfile:
        """Insert a new calibration version or update an existing one with optimistic locking."""
        now_ms = int(time.time() * 1000)
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                existing = cur.execute(
                    "SELECT * FROM bushing_calibrations WHERE version = ?;",
                    (profile.version,),
                ).fetchone()
                if existing is None:
                    cur.execute(
                        """
                        INSERT INTO bushing_calibrations (
                            version, target_temp_c, target_tension_n, step_gain,
                            drift_alarm_c, min_tension_n, expected_rev, is_active,
                            created_at_ms, note
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?);
                        """,
                        (
                            profile.version,
                            profile.target_temp_c,
                            profile.target_tension_n,
                            profile.step_gain,
                            profile.drift_alarm_c,
                            profile.min_tension_n,
                            1,
                            now_ms,
                            profile.note,
                        ),
                    )
                else:
                    current_rev = int(existing["expected_rev"])
                    if expected_rev is None or expected_rev != current_rev:
                        raise VersionConflictError(
                            f"Optimistic lock mismatch for version {profile.version}: "
                            f"expected {expected_rev}, actual {current_rev}"
                        )
                    cur.execute(
                        """
                        UPDATE bushing_calibrations
                        SET target_temp_c = ?, target_tension_n = ?, step_gain = ?,
                            drift_alarm_c = ?, min_tension_n = ?, expected_rev = ?, note = ?
                        WHERE version = ? AND expected_rev = ?;
                        """,
                        (
                            profile.target_temp_c,
                            profile.target_tension_n,
                            profile.step_gain,
                            profile.drift_alarm_c,
                            profile.min_tension_n,
                            current_rev + 1,
                            profile.note,
                            profile.version,
                            current_rev,
                        ),
                    )
                cur.execute("COMMIT;")
            except Exception:
                cur.execute("ROLLBACK;")
                raise
            return self.get_calibration(profile.version)

    def commit_batch(
        self,
        batch_key: str,
        calibration_version: int,
        watermark_ts_ms: int,
        active_count: int,
        masked_count: int,
        digest: str,
        payload: dict[str, Any],
    ) -> CommitResult:
        """Atomically persist a batch alignment snapshot with idempotent key deduplication."""
        now_ms = int(time.time() * 1000)
        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                existing = cur.execute(
                    "SELECT * FROM nozzle_commits WHERE batch_key = ?;",
                    (batch_key,),
                ).fetchone()
                if existing is not None:
                    record = self._row_to_commit(existing)
                    if record.digest != digest:
                        raise IdempotencyConflictError(
                            f"Conflicting digest for duplicate batch_key={batch_key}"
                        )
                    cur.execute("COMMIT;")
                    return CommitResult(record=record, idempotent_replay=True)

                seq_row = cur.execute(
                    "SELECT COALESCE(MAX(commit_seq), 0) AS max_seq FROM nozzle_commits;"
                ).fetchone()
                next_seq = int(seq_row["max_seq"]) + 1
                cur.execute(
                    """
                    INSERT INTO nozzle_commits (
                        batch_key, calibration_version, commit_seq, watermark_ts_ms,
                        active_count, masked_count, digest, payload_json, status, created_at_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'COMMITTED', ?);
                    """,
                    (
                        batch_key,
                        calibration_version,
                        next_seq,
                        watermark_ts_ms,
                        active_count,
                        masked_count,
                        digest,
                        payload_json,
                        now_ms,
                    ),
                )
                row = cur.execute(
                    "SELECT * FROM nozzle_commits WHERE batch_key = ?;",
                    (batch_key,),
                ).fetchone()
                cur.execute("COMMIT;")
                return CommitResult(record=self._row_to_commit(row), idempotent_replay=False)
            except Exception:
                cur.execute("ROLLBACK;")
                raise

    def retract_commit(self, batch_key: str, reason: str) -> CommitRecord:
        """Mark a committed batch as RETRACTED atomically during late-shard correction."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                row = cur.execute(
                    "SELECT * FROM nozzle_commits WHERE batch_key = ?;",
                    (batch_key,),
                ).fetchone()
                if row is None:
                    raise SnapStoreError(f"Cannot retract unknown batch_key={batch_key}")
                cur.execute(
                    "UPDATE nozzle_commits SET status = 'RETRACTED' WHERE batch_key = ?;",
                    (batch_key,),
                )
                updated = cur.execute(
                    "SELECT * FROM nozzle_commits WHERE batch_key = ?;",
                    (batch_key,),
                ).fetchone()
                cur.execute("COMMIT;")
                return self._row_to_commit(updated)
            except Exception:
                cur.execute("ROLLBACK;")
                raise

    def activate_version(
        self,
        target_version: int,
        reason: str,
        invalidate_newer_commits: bool = False,
    ) -> tuple[CalibrationProfile, RollbackEvent]:
        """Switch or roll back the active calibration version and audit the transition."""
        now_ms = int(time.time() * 1000)
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                active_row = cur.execute(
                    "SELECT * FROM bushing_calibrations WHERE is_active = 1 LIMIT 1;"
                ).fetchone()
                target_row = cur.execute(
                    "SELECT * FROM bushing_calibrations WHERE version = ?;",
                    (target_version,),
                ).fetchone()
                if target_row is None:
                    raise SnapStoreError(f"Target calibration version {target_version} not found.")
                from_version = int(active_row["version"]) if active_row is not None else 0

                cur.execute("UPDATE bushing_calibrations SET is_active = 0;")
                cur.execute(
                    "UPDATE bushing_calibrations SET is_active = 1 WHERE version = ?;",
                    (target_version,),
                )
                invalidated = 0
                if invalidate_newer_commits:
                    res = cur.execute(
                        """
                        UPDATE nozzle_commits
                        SET status = 'SUPERSEDED'
                        WHERE calibration_version = ? AND status = 'COMMITTED';
                        """,
                        (from_version,),
                    )
                    invalidated = res.rowcount

                cur.execute(
                    """
                    INSERT INTO furnace_rollbacks (
                        from_version, to_version, reason, invalidated_commits, created_at_ms
                    ) VALUES (?, ?, ?, ?, ?);
                    """,
                    (from_version, target_version, reason, invalidated, now_ms),
                )
                rollback_id = int(cur.lastrowid)
                cur.execute("COMMIT;")
            except Exception:
                cur.execute("ROLLBACK;")
                raise

            profile = self.get_calibration(target_version)
            event = RollbackEvent(
                rollback_id=rollback_id,
                from_version=from_version,
                to_version=target_version,
                reason=reason,
                invalidated_commits=invalidated,
                created_at_ms=now_ms,
            )
            return profile, event

    def list_commits(self, status: str | None = None, limit: int = 50) -> list[CommitRecord]:
        """Return recent commits ordered by commit_seq descending."""
        with self._lock:
            if status is None:
                rows = self._conn.execute(
                    "SELECT * FROM nozzle_commits ORDER BY commit_seq DESC LIMIT ?;",
                    (limit,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM nozzle_commits WHERE status = ? ORDER BY commit_seq DESC LIMIT ?;",
                    (status, limit),
                ).fetchall()
            return [self._row_to_commit(row) for row in rows]

    def list_rollbacks(self, limit: int = 20) -> list[RollbackEvent]:
        """Return recent calibration switch and rollback audit events."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM furnace_rollbacks ORDER BY rollback_id DESC LIMIT ?;",
                (limit,),
            ).fetchall()
            return [
                RollbackEvent(
                    rollback_id=int(row["rollback_id"]),
                    from_version=int(row["from_version"]),
                    to_version=int(row["to_version"]),
                    reason=str(row["reason"]),
                    invalidated_commits=int(row["invalidated_commits"]),
                    created_at_ms=int(row["created_at_ms"]),
                )
                for row in rows
            ]
