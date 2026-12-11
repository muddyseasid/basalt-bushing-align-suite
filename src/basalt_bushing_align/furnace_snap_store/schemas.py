"""Public data contracts for SQLite WAL furnace calibration and commit snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class CalibrationProfile:
    """Versioned basalt bushing calibration profile propagated across downstream modules."""

    version: int
    target_temp_c: float
    target_tension_n: float
    step_gain: float
    drift_alarm_c: float
    min_tension_n: float
    expected_rev: int = 1
    is_active: bool = True
    note: str = ""
    # Phase-2 hook: optional shadow canary calibration version for dual-path evaluation.
    shadow_version: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibration profile to a JSON-compatible dictionary."""
        return {
            "version": self.version,
            "target_temp_c": self.target_temp_c,
            "target_tension_n": self.target_tension_n,
            "step_gain": self.step_gain,
            "drift_alarm_c": self.drift_alarm_c,
            "min_tension_n": self.min_tension_n,
            "expected_rev": self.expected_rev,
            "is_active": self.is_active,
            "note": self.note,
            "shadow_version": self.shadow_version,
        }


@dataclass(frozen=True, slots=True)
class CommitRecord:
    """Persisted batch alignment commit record stored in nozzle_commits."""

    batch_key: str
    calibration_version: int
    commit_seq: int
    watermark_ts_ms: int
    active_count: int
    masked_count: int
    digest: str
    payload_json: str
    status: str
    created_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize commit metadata without expanding raw payload JSON."""
        return {
            "batch_key": self.batch_key,
            "calibration_version": self.calibration_version,
            "commit_seq": self.commit_seq,
            "watermark_ts_ms": self.watermark_ts_ms,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "digest": self.digest,
            "status": self.status,
            "created_at_ms": self.created_at_ms,
        }


@dataclass(frozen=True, slots=True)
class CommitResult:
    """Outcome returned when attempting to commit an aligned batch."""

    record: CommitRecord
    idempotent_replay: bool


@dataclass(frozen=True, slots=True)
class RollbackEvent:
    """Audit record created whenever active calibration version switches or reverts."""

    rollback_id: int
    from_version: int
    to_version: int
    reason: str
    invalidated_commits: int
    created_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize rollback event for HTTP/CLI diagnostics."""
        return {
            "rollback_id": self.rollback_id,
            "from_version": self.from_version,
            "to_version": self.to_version,
            "reason": self.reason,
            "invalidated_commits": self.invalidated_commits,
            "created_at_ms": self.created_at_ms,
        }
