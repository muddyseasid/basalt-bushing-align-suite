"""Command-line interface for basalt bushing alignment demos, benchmarks, audits, and serving."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .http_api import create_http_server
from .workflow import BushingAlignmentWorkflow


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI parser with demo, bench, fault-replay, and serve commands."""
    parser = argparse.ArgumentParser(
        prog="basalt-bushing-align",
        description="Batch-invariant thermal field aggregation for basalt fiber bushings.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser(
        "demo",
        help="Run end-to-end synthetic basalt bushing alignment pipeline.",
    )
    demo_cmd.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    demo_cmd.add_argument("--db", type=str, default=":memory:", help="SQLite database path.")

    bench_cmd = sub.add_parser(
        "bench",
        help="Run streaming throughput, P95 latency, and tracemalloc peak memory benchmark.",
    )
    bench_cmd.add_argument("--items", type=int, default=600, help="Total frames to process.")
    bench_cmd.add_argument("--batches", type=int, default=12, help="Number of streaming batches.")
    bench_cmd.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")

    fault_cmd = sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Verify six-regime parity, late retraction, idempotency, and version rollback.",
    )
    fault_cmd.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    fault_cmd.add_argument("--items", type=int, default=100, help="Synthetic frame count.")

    serve_cmd = sub.add_parser(
        "serve",
        help="Launch pure-stdlib ThreadingHTTPServer API.",
    )
    serve_cmd.add_argument("--host", type=str, default="127.0.0.1", help="Bind host address.")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind TCP port.")
    serve_cmd.add_argument("--db", type=str, default=":memory:", help="SQLite database path.")

    return parser


def _emit_json(payload: dict[str, object], stream: object = None) -> None:
    target = sys.stdout if stream is None else stream
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    target.write(text + "\n")  # type: ignore[union-attr]


def run_cli(argv: Sequence[str] | None = None, stdout: object = None) -> int:
    """Execute CLI command and return POSIX exit status code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        workflow = BushingAlignmentWorkflow(db_path=args.db)
        try:
            report = workflow.run_demo(seed=args.seed)
            _emit_json(report, stream=stdout)
            return 0 if report["parity_passed"] and report["fault_replay_passed"] else 1
        finally:
            workflow.close()

    if args.command == "bench":
        report = BushingAlignmentWorkflow.run_benchmark(
            items=args.items,
            batches=args.batches,
            seed=args.seed,
        )
        _emit_json(report, stream=stdout)
        return 0

    if args.command in ("fault-replay", "fuzz"):
        workflow = BushingAlignmentWorkflow(db_path=":memory:")
        try:
            report = workflow.run_audit_summary(seed=args.seed, item_count=args.items)
            _emit_json(report, stream=stdout)
            return 0 if report["all_passed"] else 1
        finally:
            workflow.close()

    if args.command == "serve":
        workflow = BushingAlignmentWorkflow(db_path=args.db)
        server = create_http_server(args.host, args.port, workflow)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            workflow.close()
        return 0

    return 2


def main() -> None:
    """Entry point invoked by python -m basalt_bushing_align.cli."""
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()
