"""Package module entry point enabling `python3 -m basalt_bushing_align <cmd>`."""

from __future__ import annotations

import os
import sys
from typing import Sequence

from .cli import run_cli


def resolve_default_args(argv: Sequence[str] | None = None) -> list[str]:
    """Normalize incoming arguments and apply safe default command when invoked bare."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        return args
    default_cmd = os.environ.get("BASALT_DEFAULT_CMD", "demo").strip()
    if default_cmd in ("demo", "bench", "fault-replay", "fuzz"):
        return [default_cmd]
    return ["demo"]


def execute_entry(argv: Sequence[str] | None = None, stdout: object = None) -> int:
    """Dispatch normalized CLI arguments and return POSIX exit status."""
    resolved = resolve_default_args(argv)
    return run_cli(resolved, stdout=stdout)


if __name__ == "__main__":
    raise SystemExit(execute_entry())
