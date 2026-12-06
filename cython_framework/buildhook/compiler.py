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
import sysconfig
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


def discover_augmented(base, root=None) -> list[Path]:
    """Return every ``.py`` under *base* carrying the augmented pragma.

    Eligibility is per file (the pragma) -- never a central manifest. Variant
    fallback directories (``__pure_python__``/``__pure_cython__``) and build
    scratch dirs are skipped, as is anything under a dot-prefixed path
    component (``.worktrees``, ``.pixi``, ``.git``, ``.mypy_cache``, ...).

    Skip and identifier rules apply to the FULL path relative to *root*
    (default: *base*), so an explicit scan of ``root/__pure_python__`` or
    ``root/.git`` is skipped just like an implicit one. *base* must lie inside
    *root*.

    Files whose path relative to *root* is not importable (a component that is
    not a Python identifier, e.g. ``my-dir/mod.py``) cannot be built as a
    module, so they are skipped with a warning rather than handed to Cython.
    """
    base = Path(base)
    root = base if root is None else Path(root)
    if not base.exists():
        return []
    out: list[Path] = []
    for py in sorted(base.rglob("*.py")):
        parts = py.relative_to(root).with_suffix("").parts
        if _SKIP_DIRS & set(parts) or any(p.startswith(".") for p in parts):
            continue
        if not all(p.isidentifier() for p in parts):
            _log.warning("skipping %s: path is not a valid module name", py)
            continue
        if is_augmented(py):
            out.append(py)
    return out


def _module_name(py: Path, root: Path) -> str:
    parts = py.relative_to(root).with_suffix("").parts
    if not all(p.isidentifier() for p in parts):
        # Backstop: discovery filters these, but a direct caller may not.
        raise ValueError(
            f"{py} cannot be compiled: {'/'.join(parts)!r} is not a valid "
            "dotted module path relative to the project root"
        )
    if parts[-1] == "__init__":
        # A package initializer is the module named after its package.
        parts = parts[:-1]
        if not parts:
            raise ValueError(f"{py} cannot be compiled: a top-level __init__.py has no module name")
    return ".".join(parts)


def _ext_suffix() -> str:
    return sysconfig.get_config_var("EXT_SUFFIX") or (".pyd" if sys.platform == "win32" else ".so")


def _find_artifact(py: Path) -> Path | None:
    # Exact match on this interpreter's EXT_SUFFIX: an extension left over from
    # another ABI/platform is never reported as the artifact of this build.
    candidate = py.parent / f"{py.stem}{_ext_suffix()}"
    return candidate if candidate.is_file() else None


def _unique(paths: Sequence[Path]) -> list[Path]:
    seen: set[Path] = set()
    return [p for p in paths if not (p in seen or seen.add(p))]  # type: ignore[func-returns-value]


def _stage_sources(targets: Sequence[Path], root: Path, stage: Path) -> None:
    """Copy targets (plus sibling .pxd and package ``__init__`` files) to *stage*."""
    for py in targets:
        rel = py.relative_to(root)
        wanted = [rel, rel.with_suffix(".pxd")]
        for parent in rel.parents:
            if parent != Path("."):
                wanted += [parent / "__init__.py", parent / "__init__.pxd"]
        for item in wanted:
            src, dest = root / item, stage / item
            if src.is_file() and not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)  # follows symlinks: copies contents


def _install(pairs: Sequence[tuple[Path, Path]]) -> None:
    """Copy each ``(built, dest)`` pair into place via same-directory temp + replace.

    ``os.replace`` swaps the directory entry, so a symlink at *dest* is replaced
    itself and the file it points to is never written through.
    """
    tmps: list[Path] = []
    try:
        for built, dest in pairs:
            fd, name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".hbtmp")
            os.close(fd)
            tmp = Path(name)
            tmps.append(tmp)
            shutil.copyfile(built, tmp)
            shutil.copymode(built, tmp)
        for (_built, dest), tmp in zip(pairs, tmps, strict=True):
            os.replace(tmp, dest)
    finally:
        for tmp in tmps:
            tmp.unlink(missing_ok=True)


def compile_targets(targets: Sequence[Path], root: Path) -> list[Path]:
    """Cythonize and build *targets*; return one artifact per target.

    All generated output (``.c``, objects, extension) is produced in a private
    temporary directory. Only after every target built successfully are the
    ``.c`` and extension files moved next to their sources (atomic replace per
    file). On any failure -- including ``KeyboardInterrupt`` -- the source tree
    is left exactly as it was; :class:`CompileError` is raised for build errors.

    Two concurrent runs on the same tree are not supported.
    """
    root = Path(root).resolve()
    targets = [Path(t).resolve() for t in targets]
    names = {py: _module_name(py, root) for py in targets}  # ValueError on bad names
    suffix = _ext_suffix()
    work = Path(tempfile.mkdtemp(prefix="hb-cython-build-"))
    try:
        stage, build_lib, build_tmp = work / "src", work / "lib", work / "tmp"
        for d in (stage, build_lib, build_tmp):
            d.mkdir()
        _stage_sources(targets, root, stage)
        try:
            _build(
                {stage / py.relative_to(root): names[py] for py in targets}, build_lib, build_tmp
            )
        except CompileError:
            raise
        except (Exception, SystemExit) as exc:
            raise CompileError(f"compilation failed: {exc}") from exc

        pairs: list[tuple[Path, Path]] = []
        artifacts: list[Path] = []
        for py in targets:
            rel = py.relative_to(root)
            built_so = build_lib / (names[py].replace(".", os.sep) + suffix)
            built_c = (stage / rel).with_suffix(".c")
            if not built_so.is_file() or not built_c.is_file():
                raise CompileError(f"no compiled artifact was produced for {rel}")
            dest_so = py.parent / f"{py.stem}{suffix}"
            pairs += [(built_c, py.with_suffix(".c")), (built_so, dest_so)]
            artifacts.append(dest_so)
        try:
            _install(pairs)
        except OSError as exc:
            raise CompileError(f"could not install build outputs: {exc}") from exc
        return artifacts
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _build(names: Mapping[Path, str], build_lib: Path, build_tmp: Path) -> None:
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
    macros: list[tuple[str, str | None]] = [("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")]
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
    cmd.inplace = False
    cmd.ensure_finalized()
    cmd.build_lib = str(build_lib)
    cmd.build_temp = str(build_tmp)
    cmd.run()


def compile_augmented(
    root: Path, paths: Sequence[str] | None = None, *, dry_run: bool = False
) -> list[Path]:
    """Discover and compile augmented modules under *paths* (relative to *root*).

    *paths* defaults to the root itself. Returns the artifact paths; with
    ``dry_run`` nothing is built and the source files that would be compiled are
    returned instead. Raises :class:`CompileError` on build failure and
    :class:`ValueError` (a usage error) when a path does not exist or lies
    outside *root*; all paths are validated before anything is built. Modules
    whose path is not a valid dotted name are skipped with a warning and never
    block the valid ones. Two concurrent runs on the same tree are unsupported.
    """
    root = Path(root).resolve()
    bases: list[Path] = []
    for rel in paths or ["."]:
        base = (root / rel).resolve()
        if not base.is_relative_to(root):
            raise ValueError(f"--paths entry {str(rel)!r} is outside the root {root}")
        if not base.exists():
            raise ValueError(f"--paths entry {str(rel)!r} does not exist under {root}")
        bases.append(base)
    targets: list[Path] = []
    for base in bases:
        targets.extend(discover_augmented(base, root))
    targets = _unique(targets)
    if dry_run or not targets:
        return targets
    return compile_targets(targets, root)
