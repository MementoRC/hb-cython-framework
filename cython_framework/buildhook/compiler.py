"""Hatchling-free discovery and compilation of augmented pure-Python modules.

Shared by the hatch build hook (:mod:`cython_framework.buildhook.hook`) and the
standalone CLI (:mod:`cython_framework.compile_cli`). Eligibility is decided per
file by the augmented pragma (``# cython: augmented_pure_python=True``).

Importing this module never imports Cython, numpy or setuptools; those are
deferred until a real compile is requested.
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

# Single source of truth for pragma detection (reused from the pre-commit hook).
from cython_framework.hooks.link_augmented_pyx import is_augmented

_log = logging.getLogger(__name__)

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_ENV_VAR = "HB_COMPILE_AUGMENTED"
_SKIP_DIRS = frozenset(
    {
        "__pure_python__",
        "__pure_cython__",
        ".git",
        ".pixi",
        "build",
        "dist",
        ".tox",
        ".venv",
        "__pycache__",
    }
)


class CompileError(RuntimeError):
    """Raised when augmented modules cannot be compiled."""


def compilation_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True iff ``HB_COMPILE_AUGMENTED`` is set to a truthy value."""
    env = os.environ if env is None else env
    return env.get(_ENV_VAR, "").strip().lower() in _TRUTHY


def discover_augmented(base) -> list[Path]:
    """Return every ``.py`` under *base* carrying the augmented pragma.

    Eligibility is per file (the pragma) -- never a central manifest. Variant
    fallback directories (``__pure_python__``/``__pure_cython__``) and build
    scratch dirs are skipped, as is anything under a dot-prefixed path
    component (``.worktrees``, ``.pixi``, ``.git``, ``.mypy_cache``, ...).

    Files whose path relative to *base* is not importable (a component that is
    not a Python identifier, e.g. ``my-dir/mod.py``) cannot be built as a
    module, so they are skipped with a debug log rather than handed to Cython.
    """
    base = Path(base)
    if not base.exists():
        return []
    out: list[Path] = []
    for py in sorted(base.rglob("*.py")):
        parts = py.relative_to(base).with_suffix("").parts
        if _SKIP_DIRS & set(parts) or any(p.startswith(".") for p in parts):
            continue
        if not all(p.isidentifier() for p in parts):
            _log.debug("skipping %s: path is not a valid module name", py)
            continue
        if is_augmented(py):
            out.append(py)
    return out


def _module_name(py: Path, root: Path) -> str:
    parts = py.relative_to(root).with_suffix("").parts
    if not all(p.isidentifier() for p in parts):
        # Backstop: discovery filters these, but a ``paths`` entry that is
        # itself not an identifier (e.g. ``my-src``) still reaches here.
        raise ValueError(
            f"{py} cannot be compiled: {'/'.join(parts)!r} is not a valid "
            "dotted module path relative to the project root"
        )
    return ".".join(parts)


def _find_artifact(py: Path) -> Path | None:
    # An in-place build drops ``<stem>.<abi>.so`` (or ``.pyd``) next to the source.
    for pattern in (f"{py.stem}.*.so", f"{py.stem}.*.pyd"):
        matches = sorted(py.parent.glob(pattern))
        if matches:
            return matches[-1]
    return None


def _outputs_of(py: Path) -> set[Path]:
    """Every file a build of *py* may leave beside it (.so/.pyd/.c)."""
    found = set(py.parent.glob(f"{py.stem}.*.so"))
    found.update(py.parent.glob(f"{py.stem}.*.pyd"))
    c_file = py.with_suffix(".c")
    if c_file.exists():
        found.add(c_file)
    return found


def _unique(paths: Sequence[Path]) -> list[Path]:
    seen: set[Path] = set()
    return [p for p in paths if not (p in seen or seen.add(p))]  # type: ignore[func-returns-value]


def compile_targets(targets: Sequence[Path], root: Path) -> list[Path]:
    """Cythonize and build *targets* in place; return one artifact per target.

    On any failure, artifacts (.so/.pyd/.c) created during this run are removed
    and :class:`CompileError` is raised. Pre-existing files are never removed.
    """
    root = Path(root)
    names = {py: _module_name(py, root) for py in targets}  # ValueError on bad names
    before = {py: _outputs_of(py) for py in targets}
    build_tmp = tempfile.mkdtemp(prefix="hb-cython-build-")
    try:
        _build(names, build_tmp)
        artifacts: list[Path] = []
        for py in targets:
            so = _find_artifact(py)
            if so is None:
                raise CompileError(f"no compiled artifact was produced for {py.relative_to(root)}")
            artifacts.append(so)
        return artifacts
    except CompileError:
        _cleanup(targets, before)
        raise
    except (Exception, SystemExit) as exc:
        _cleanup(targets, before)
        raise CompileError(f"compilation failed: {exc}") from exc
    finally:
        shutil.rmtree(build_tmp, ignore_errors=True)


def _build(names: Mapping[Path, str], build_tmp: str) -> None:
    # Deferred imports: required only when compiling, so discovery and the
    # hook's OFF path never need Cython/setuptools/a C compiler.
    import numpy
    from Cython.Build import cythonize
    from setuptools import Distribution, Extension
    from setuptools.command.build_ext import build_ext as _build_ext

    directives = {
        "boundscheck": False,
        "nonecheck": False,
        "language_level": "3str",
        "binding": True,
    }
    macros = [("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")]
    include_dirs = [numpy.get_include()]
    extra_compile_args = ["-O2"] if sys.platform in ("linux", "darwin") else []

    extensions = [
        Extension(
            name,
            [str(py)],
            define_macros=macros,
            include_dirs=include_dirs,
            extra_compile_args=extra_compile_args,
        )
        for py, name in names.items()
    ]
    ext_modules = cythonize(extensions, compiler_directives=directives, force=True)

    dist = Distribution({"ext_modules": ext_modules})
    cmd = _build_ext(dist)
    cmd.inplace = True
    cmd.ensure_finalized()
    cmd.build_temp = build_tmp
    cmd.run()


def _cleanup(targets: Sequence[Path], before: Mapping[Path, set[Path]]) -> None:
    for py in targets:
        for created in _outputs_of(py) - before[py]:
            created.unlink(missing_ok=True)


def compile_augmented(
    root: Path, paths: Sequence[str] | None, *, dry_run: bool = False
) -> list[Path]:
    """Discover and compile augmented modules under *paths* (relative to *root*).

    *paths* defaults to the root itself. Returns the artifact paths; with
    ``dry_run`` nothing is built and the source files that would be compiled are
    returned instead. Raises :class:`CompileError` on failure.
    """
    root = Path(root)
    targets: list[Path] = []
    for rel in paths or ["."]:
        targets.extend(discover_augmented(root / rel))
    targets = _unique(targets)
    if dry_run or not targets:
        return targets
    return compile_targets(targets, root)
