"""Dedicated unit tests for furnace_snap_store."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from basalt_bushing_align.furnace_snap_store import (
    CalibrationProfile,
    FurnaceSnapStore,
    IdempotencyConflictError,
    SnapStoreError,
    VersionConflictError,
)


class TestFurnaceSnapStore(unittest.TestCase):
    """Covers SQLite WAL mode, optimistic locking, idempotent commits, retraction, and rollback."""

    def test_default_calibrations_initialized_with_v1_active(self) -> None:
        store = FurnaceSnapStore(":memory:")
        try:
            active = store.get_active_calibration()
            self.assertEqual(active.version, 1)
            self.assertTrue(active.is_active)
            v2 = store.get_calibration(2)
            self.assertEqual(v2.version, 2)
            self.assertFalse(v2.is_active)
        finally:
            store.close()

    def test_file_backed_wal_mode_enabled_and_persists(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "furnace.db"
            store = FurnaceSnapStore(db_path)
            try:
                res = store.commit_batch(
                    batch_key="wal-batch-1",
                    calibration_version=1,
                    watermark_ts_ms=50_000,
                    active_count=12,
                    masked_count=2,
                    digest="abc123",
                    payload={"ok": True},
                )
                self.assertFalse(res.idempotent_replay)
                self.assertEqual(res.record.status, "COMMITTED")
            finally:
                store.close()

            reopened = FurnaceSnapStore(db_path)
            try:
                commits = reopened.list_commits()
                self.assertEqual(len(commits), 1)
                self.assertEqual(commits[0].batch_key, "wal-batch-1")
            finally:
                reopened.close()

    def test_optimistic_locking_and_idempotent_commit(self) -> None:
        store = FurnaceSnapStore(":memory:")
        try:
            v1 = store.get_calibration(1)
            updated = store.register_or_update_calibration(
                CalibrationProfile(
                    version=1,
                    target_temp_c=1381.5,
                    target_tension_n=2.42,
                    step_gain=0.05,
                    drift_alarm_c=6.0,
                    min_tension_n=1.15,
                    note="tuned",
                ),
                expected_rev=v1.expected_rev,
            )
            self.assertEqual(updated.expected_rev, 2)
            with self.assertRaises(VersionConflictError):
                store.register_or_update_calibration(updated, expected_rev=1)

            r1 = store.commit_batch("idem-k", 1, 1000, 10, 1, "dig-1", {"a": 1})
            r2 = store.commit_batch("idem-k", 1, 1000, 10, 1, "dig-1", {"a": 1})
            self.assertFalse(r1.idempotent_replay)
            self.assertTrue(r2.idempotent_replay)
            self.assertEqual(r1.record.commit_seq, r2.record.commit_seq)

            with self.assertRaises(IdempotencyConflictError):
                store.commit_batch("idem-k", 1, 1000, 10, 1, "dig-different", {"a": 2})
        finally:
            store.close()

    def test_retract_commit_marks_retracted_atomically(self) -> None:
        store = FurnaceSnapStore(":memory:")
        try:
            store.commit_batch("ret-1", 1, 1000, 8, 0, "dig-r", {})
            rec = store.retract_commit("ret-1", reason="late_thermocouple_fault")
            self.assertEqual(rec.status, "RETRACTED")
            self.assertEqual(len(store.list_commits(status="RETRACTED")), 1)
            with self.assertRaises(SnapStoreError):
                store.retract_commit("nonexistent-key", reason="missing")
        finally:
            store.close()

    def test_activate_version_records_rollback_and_invalidates_stale_commits(self) -> None:
        store = FurnaceSnapStore(":memory:")
        try:
            store.commit_batch("v1-batch", 1, 2000, 16, 2, "d-v1", {})
            prof2, ev = store.activate_version(
                target_version=2,
                reason="melt_viscosity_shift",
                invalidate_newer_commits=True,
            )
            self.assertEqual(prof2.version, 2)
            self.assertTrue(prof2.is_active)
            self.assertEqual(ev.from_version, 1)
            self.assertEqual(ev.to_version, 2)
            self.assertEqual(ev.invalidated_commits, 1)

            superseded = store.list_commits(status="SUPERSEDED")
            self.assertEqual(len(superseded), 1)
            rollbacks = store.list_rollbacks()
            self.assertEqual(len(rollbacks), 1)
            self.assertEqual(rollbacks[0].to_version, 2)
        finally:
            store.close()

    def test_register_new_calibration_version_and_activate(self) -> None:
        store = FurnaceSnapStore(":memory:")
        try:
            created = store.register_or_update_calibration(
                CalibrationProfile(
                    version=3,
                    target_temp_c=1390.0,
                    target_tension_n=2.60,
                    step_gain=0.03,
                    drift_alarm_c=4.5,
                    min_tension_n=1.30,
                    note="high-alkali batch",
                )
            )
            self.assertEqual(created.version, 3)
            self.assertEqual(created.expected_rev, 1)
            prof3, _ = store.activate_version(3, reason="promote_v3")
            self.assertEqual(prof3.target_temp_c, 1390.0)
        finally:
            store.close()

    def test_missing_version_raises_snap_store_error(self) -> None:
        store = FurnaceSnapStore(":memory:")
        try:
            with self.assertRaises(SnapStoreError):
                store.get_calibration(999)
            with self.assertRaises(SnapStoreError):
                store.activate_version(999, reason="invalid")
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
