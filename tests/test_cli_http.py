"""End-to-end tests for CLI subcommands, HTTP router dispatch, and live server smoke."""

from __future__ import annotations

import io
import json
import threading
import unittest
from urllib.request import urlopen

from basalt_bushing_align.__main__ import execute_entry, resolve_default_args
from basalt_bushing_align.bushing_audit_replay import generate_bushing_frames
from basalt_bushing_align.cli import run_cli
from basalt_bushing_align.http_api import BushingHttpRouter, create_http_server
from basalt_bushing_align.workflow import BushingAlignmentWorkflow


class TestCliAndHttpApi(unittest.TestCase):
    """Covers CLI demo/bench/fault-replay/fuzz, HTTP endpoints, 404 handling, and live smoke."""

    def test_cli_demo_outputs_valid_json_and_passes(self) -> None:
        buf = io.StringIO()
        code = run_cli(["demo", "--seed", "42"], stdout=buf)
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["mode"], "demo")
        self.assertTrue(payload["parity_passed"])
        self.assertTrue(payload["fault_replay_passed"])
        self.assertIn("Z04", payload["quarantined_zones"])

    def test_cli_bench_outputs_tracemalloc_and_p95_metrics(self) -> None:
        buf = io.StringIO()
        code = run_cli(["bench", "--items", "120", "--batches", "4", "--seed", "9"], stdout=buf)
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["total_items"], 120)
        self.assertEqual(payload["batch_count"], 4)
        self.assertGreater(payload["peak_memory_bytes"], 0)
        self.assertGreater(payload["throughput_items_per_sec"], 0.0)

    def test_cli_fault_replay_and_fuzz_alias(self) -> None:
        for subcmd in ("fault-replay", "fuzz"):
            buf = io.StringIO()
            code = run_cli([subcmd, "--seed", "15", "--items", "48"], stdout=buf)
            self.assertEqual(code, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["all_passed"])
            self.assertTrue(payload["parity_audit"]["all_passed"])
            self.assertTrue(payload["fault_replay"]["all_passed"])

    def test_http_router_healthz_routes_and_not_found(self) -> None:
        wf = BushingAlignmentWorkflow(":memory:")
        try:
            router = BushingHttpRouter(wf)
            code_h, body_h = router.dispatch("GET", "/healthz")
            self.assertEqual(code_h, 200)
            self.assertEqual(body_h["status"], "ok")
            self.assertEqual(body_h["active_version"], 1)

            code_r, body_r = router.dispatch("GET", "/routes")
            self.assertEqual(code_r, 200)
            paths = {r["path"] for r in body_r["routes"]}
            self.assertIn("/api/v1/bushing/frames", paths)
            self.assertIn("/api/v1/bushing/snapshot", paths)
            self.assertIn("/api/v1/bushing/audit", paths)
            self.assertIn("/api/v1/bushing/revert", paths)

            code_404, body_404 = router.dispatch("GET", "/api/v1/bushing/unknown")
            self.assertEqual(code_404, 404)
            self.assertEqual(body_404["error"], "not_found")
        finally:
            wf.close()

    def test_http_router_frames_snapshot_audit_and_idempotency(self) -> None:
        wf = BushingAlignmentWorkflow(":memory:")
        try:
            router = BushingHttpRouter(wf)
            frames = generate_bushing_frames(item_count=24, seed=12, include_padding=True)
            wm = max(f.event_ts_ms for f in frames) + 50
            req = json.dumps(
                {
                    "batch_key": "http-b-01",
                    "watermark_ts_ms": wm,
                    "frames": [f.to_dict() for f in frames],
                }
            ).encode("utf-8")

            c1, b1 = router.dispatch("POST", "/api/v1/bushing/frames", req)
            self.assertEqual(c1, 200)
            self.assertFalse(b1["idempotent_replay"])
            self.assertEqual(b1["ingest"]["stats"]["active_count"], 24)

            c2, b2 = router.dispatch("POST", "/api/v1/bushing/frames", req)
            self.assertEqual(c2, 200)
            self.assertTrue(b2["idempotent_replay"])

            cs, bs = router.dispatch("GET", "/api/v1/bushing/snapshot")
            self.assertEqual(cs, 200)
            self.assertEqual(bs["committed_batches"], 1)
            self.assertEqual(bs["fold_snapshot"]["total_active_count"], 24)

            ca, ba = router.dispatch("GET", "/api/v1/bushing/audit?seed=7&items=40")
            self.assertEqual(ca, 200)
            self.assertTrue(ba["all_passed"])
        finally:
            wf.close()

    def test_http_router_revert_version_and_retract_batch(self) -> None:
        wf = BushingAlignmentWorkflow(":memory:")
        try:
            router = BushingHttpRouter(wf)
            frames = generate_bushing_frames(item_count=20, seed=6, include_padding=False)
            wm = max(f.event_ts_ms for f in frames) + 10
            post_body = json.dumps(
                {
                    "batch_key": "http-ret-01",
                    "watermark_ts_ms": wm,
                    "frames": [f.to_dict() for f in frames],
                }
            ).encode("utf-8")
            c_post, _ = router.dispatch("POST", "/api/v1/bushing/frames", post_body)
            self.assertEqual(c_post, 200)

            retract_body = json.dumps(
                {
                    "action": "retract_batch",
                    "batch_key": "http-ret-01",
                    "reason": "sensor_drift",
                    "frames": [f.to_dict() for f in frames[:8]],
                }
            ).encode("utf-8")
            c_ret, b_ret = router.dispatch("POST", "/api/v1/bushing/revert", retract_body)
            self.assertEqual(c_ret, 200)
            self.assertEqual(b_ret["retracted_commit"]["status"], "RETRACTED")
            self.assertEqual(b_ret["fold_snapshot"]["total_active_count"], 12)

            switch_body = json.dumps(
                {
                    "action": "switch_version",
                    "target_version": 2,
                    "reason": "rollback_test",
                }
            ).encode("utf-8")
            c_sw, b_sw = router.dispatch("POST", "/api/v1/bushing/revert", switch_body)
            self.assertEqual(c_sw, 200)
            self.assertEqual(b_sw["active_calibration"]["version"], 2)
        finally:
            wf.close()

    def test_live_http_server_ephemeral_port_and_main_entry(self) -> None:
        self.assertEqual(resolve_default_args(["bench"]), ["bench"])
        buf = io.StringIO()
        self.assertEqual(execute_entry(["bench", "--items", "24", "--batches", "2"], stdout=buf), 0)
        self.assertEqual(json.loads(buf.getvalue())["total_items"], 24)

        wf = BushingAlignmentWorkflow(":memory:")
        server = create_http_server("127.0.0.1", 0, wf)
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            wf.close()


if __name__ == "__main__":
    unittest.main()
