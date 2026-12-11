"""Pure-stdlib ThreadingHTTPServer and directly-testable router for bushing alignment APIs."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .furnace_snap_store import IdempotencyConflictError, SnapStoreError, VersionConflictError
from .nozzle_frame_ingest import NozzleReading
from .workflow import BushingAlignmentWorkflow

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service liveness and active version"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP API routes"},
    {
        "method": "POST",
        "path": "/api/v1/bushing/frames",
        "summary": "Ingest and align basalt bushing thermal micro-batch frames",
    },
    {
        "method": "GET",
        "path": "/api/v1/bushing/snapshot",
        "summary": "Inspect active calibration, folded zones, draw speeds, and drift alerts",
    },
    {
        "method": "GET",
        "path": "/api/v1/bushing/audit",
        "summary": "Execute six-regime parity check and transactional fault replay",
    },
    {
        "method": "POST",
        "path": "/api/v1/bushing/revert",
        "summary": "Switch or roll back calibration version or retract a late batch",
    },
)


class BushingHttpRouter:
    """Framework-free JSON request dispatcher usable both in-process and over HTTP."""

    def __init__(self, workflow: BushingAlignmentWorkflow) -> None:
        self._workflow = workflow

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Route an HTTP request and return (status_code, json_payload)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        upper_method = method.upper()

        try:
            if upper_method == "GET" and path == "/healthz":
                snap = self._workflow.current_snapshot()
                return (
                    int(HTTPStatus.OK),
                    {
                        "status": "ok",
                        "service": "basalt_bushing_align",
                        "active_version": snap["active_calibration"]["version"],
                        "committed_batches": snap["committed_batches"],
                    },
                )

            if upper_method == "GET" and path == "/routes":
                return (
                    int(HTTPStatus.OK),
                    {"routes": list(REGISTERED_ROUTES)},
                )

            if upper_method == "GET" and path == "/api/v1/bushing/snapshot":
                return (int(HTTPStatus.OK), self._workflow.current_snapshot())

            if upper_method == "GET" and path == "/api/v1/bushing/audit":
                seed = int(query.get("seed", ["42"])[0])
                items = int(query.get("items", ["80"])[0])
                items = max(16, min(400, items))
                return (
                    int(HTTPStatus.OK),
                    self._workflow.run_audit_summary(seed=seed, item_count=items),
                )

            if upper_method == "POST" and path == "/api/v1/bushing/frames":
                payload = self._decode_json(body)
                return self._handle_post_frames(payload)

            if upper_method == "POST" and path == "/api/v1/bushing/revert":
                payload = self._decode_json(body)
                return self._handle_post_revert(payload)

            return (
                int(HTTPStatus.NOT_FOUND),
                {"error": "not_found", "path": path, "method": upper_method},
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return (
                int(HTTPStatus.BAD_REQUEST),
                {"error": "bad_request", "detail": str(exc)},
            )
        except (IdempotencyConflictError, VersionConflictError) as exc:
            return (
                int(HTTPStatus.CONFLICT),
                {"error": "conflict", "detail": str(exc)},
            )
        except SnapStoreError as exc:
            return (
                int(HTTPStatus.BAD_REQUEST),
                {"error": "store_error", "detail": str(exc)},
            )

    @staticmethod
    def _decode_json(body: bytes | None) -> dict[str, Any]:
        if not body:
            return {}
        data = json.loads(body.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object.")
        return data

    def _handle_post_frames(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw_frames = payload.get("frames")
        if not isinstance(raw_frames, list) or not raw_frames:
            raise ValueError("Field 'frames' must be a non-empty JSON list.")
        batch_key = str(payload.get("batch_key", "")).strip()
        if not batch_key:
            raise ValueError("Field 'batch_key' is required.")
        zone = payload.get("zone")
        if zone is not None:
            zone = str(zone).strip() or None
        round_key = payload.get("round_key")
        if round_key is not None:
            round_key = str(round_key).strip() or None
        expected_zones = payload.get("expected_zones")
        if expected_zones is not None:
            if not isinstance(expected_zones, list):
                raise ValueError("Field 'expected_zones' must be a JSON list of zone names.")
            expected_zones = [str(item) for item in expected_zones]
        now_ts_ms = payload.get("now_ts_ms")
        if now_ts_ms is not None:
            now_ts_ms = int(now_ts_ms)
        readings = [NozzleReading.from_dict(item) for item in raw_frames]
        watermark_ts_ms = int(
            payload.get(
                "watermark_ts_ms",
                max(r.event_ts_ms for r in readings),
            )
        )
        apply_step = bool(payload.get("apply_draw_step", True))
        result = self._workflow.ingest_and_align(
            readings=readings,
            batch_key=batch_key,
            watermark_ts_ms=watermark_ts_ms,
            apply_draw_step=apply_step,
            zone=zone,
            round_key=round_key,
            expected_zones=expected_zones,
            now_ts_ms=now_ts_ms,
        )
        return (int(HTTPStatus.OK), result)

    def _handle_post_revert(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        action = str(payload.get("action", "switch_version"))
        reason = str(payload.get("reason", "api_request"))
        if action == "switch_version":
            target_version = int(payload["target_version"])
            invalidate = bool(payload.get("invalidate_newer_commits", True))
            res = self._workflow.switch_or_revert_version(
                target_version=target_version,
                reason=reason,
                invalidate_newer_commits=invalidate,
            )
            return (int(HTTPStatus.OK), res)
        if action == "retract_batch":
            batch_key = str(payload["batch_key"])
            raw_frames = payload.get("frames", [])
            if not isinstance(raw_frames, list):
                raise ValueError("Field 'frames' must be a JSON list for retraction.")
            readings = [NozzleReading.from_dict(item) for item in raw_frames]
            res = self._workflow.retract_batch(
                batch_key=batch_key,
                retracted_readings=readings,
                reason=reason,
            )
            return (int(HTTPStatus.OK), res)
        raise ValueError(f"Unsupported revert action: {action}")


def create_http_server(
    host: str,
    port: int,
    workflow: BushingAlignmentWorkflow,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer bound to the provided workflow."""
    router = BushingHttpRouter(workflow)

    class _BushingRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            code, payload = router.dispatch("GET", self.path)
            self._send_json(code, payload)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            code, payload = router.dispatch("POST", self.path, body)
            self._send_json(code, payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), _BushingRequestHandler)
    return server
