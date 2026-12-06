"""Standalone CLI: compile augmented pure-Python modules in an external tree.

Usage: ``hb-cython-compile --root <tree> [--paths <dir>]... [--dry-run]``.

Running this command is the opt-in, so ``HB_COMPILE_AUGMENTED`` is ignored.
Prints one artifact path per line (or, with ``--dry-run``, one source module
path per line). Exit codes: 0 success, 1 compile failure, 2 usage error.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from cython_framework.buildhook.compiler import CompileError, compile_augmented


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hb-cython-compile",
        description="Compile modules carrying '# cython: augmented_pure_python=True'.",
    )
    parser.add_argument("--root", default=".", help="project root (default: .)")
    parser.add_argument(
        "--paths",
        action="append",
        default=None,
        help="scan path relative to --root; repeatable (default: the root)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="list modules that would be compiled"
    )
    parser.add_argument("--verbose", action="store_true", help="enable debug logging")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _build_parser().parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code in (0, None) else 2

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING, format="%(message)s"
    )
    root = Path(args.root)
    if not root.is_dir():
        print(f"error: --root {root} is not a directory", file=sys.stderr)
        return 2

    try:
        # Cython prints progress to stdout; keep stdout for artifact paths only.
        with contextlib.redirect_stdout(sys.stderr):
            results = compile_augmented(root, args.paths, dry_run=args.dry_run)
    except CompileError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for path in results:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
