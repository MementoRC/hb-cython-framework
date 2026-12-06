#!/usr/bin/env python3
"""Create/cleanup .pyx symlinks for Cython augmented pure-python files.

Scans staged .py files for the `# cython: augmented_pure_python=True` pragma.
Creates relative .pyx symlinks so Cython build discovers them.
Removes stale .pyx symlinks pointing to non-augmented .py files.
"""

import shutil

# Justification: fixed argv list, no shell, only used to invoke git.
import subprocess  # nosec B404
import sys
from pathlib import Path

PRAGMA = "# cython: augmented_pure_python=True"


class GitNotFoundError(RuntimeError):
    """Raised when the git executable cannot be resolved on PATH."""


def get_staged_py_files() -> list[Path]:
    git_path = shutil.which("git")
    if git_path is None:
        raise GitNotFoundError("git executable not found on PATH")
    # Justification: resolved absolute git path, list args, no shell.
    result = subprocess.run(  # nosec B603
        [git_path, "diff", "--cached", "--name-only", "--diff-filter=ACM"],
        capture_output=True,
        text=True,
    )
    return [Path(f) for f in result.stdout.strip().split("\n") if f.endswith(".py")]


def is_augmented(path: Path) -> bool:
    try:
        with open(path) as f:
            for line in f:
                if line.strip() == PRAGMA:
                    return True
                if not line.startswith("#") and line.strip():
                    break
    except (OSError, UnicodeDecodeError):
        pass
    return False


def main() -> int:
    try:
        staged = get_staged_py_files()
    except GitNotFoundError as exc:
        print(f"link-augmented-pyx: error: {exc}; cannot manage .pyx links", file=sys.stderr)
        return 1
    for py_file in staged:
        pyx_file = py_file.with_suffix(".pyx")
        if is_augmented(py_file):
            if not pyx_file.is_symlink():
                pyx_file.symlink_to(py_file.name)
                print(f"  Created symlink: {pyx_file} -> {py_file.name}")
        else:
            if pyx_file.is_symlink() and pyx_file.resolve().name == py_file.name:
                pyx_file.unlink()
                print(f"  Removed stale symlink: {pyx_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
