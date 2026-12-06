"""Env-gated, pragma-driven Cython build hook for augmented pure-Python modules.

Eligibility is decided per file by the augmented pragma
(``# cython: augmented_pure_python=True``) -- there is no central manifest.

Compilation is activated only when ``HB_COMPILE_AUGMENTED`` is truthy
(default OFF). When OFF the hook is a strict no-op: it never scans, never imports
Cython, and never invokes a C compiler, so bleeding-edge and ordinary CI can
build a pure-Python wheel with no toolchain present.

Discovery and compilation live in :mod:`cython_framework.buildhook.compiler`
(hatchling-free); this module is the thin hatchling adapter.
"""

from __future__ import annotations

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface
from hatchling.plugin import hookimpl

from cython_framework.buildhook.compiler import (
    _ENV_VAR,
    _SKIP_DIRS,
    _TRUTHY,
    CompileError,
    _find_artifact,
    _module_name,
    compilation_enabled,
    compile_targets,
    discover_augmented,
    is_augmented,
)

__all__ = [
    "_ENV_VAR",
    "_SKIP_DIRS",
    "_TRUTHY",
    "AugmentedCythonBuildHook",
    "CompileError",
    "_default_scan_paths",
    "_find_artifact",
    "_module_name",
    "compilation_enabled",
    "discover_augmented",
    "hatch_register_build_hook",
    "is_augmented",
]


def _default_scan_paths(build_config) -> list[str]:
    # Prefer the target's declared ``packages`` / ``only-include`` over the
    # whole project dir; fall back to ``.`` when neither is configured.
    packages = getattr(build_config, "packages", None) or []
    if packages:
        return list(packages)
    only_include = getattr(build_config, "only_include", None) or {}
    return list(only_include) or ["."]


class AugmentedCythonBuildHook(BuildHookInterface):
    """Compile pragma-eligible augmented modules only when explicitly enabled."""

    PLUGIN_NAME = "augmented-cython"

    def initialize(self, version, build_data):
        if not compilation_enabled():
            # No-op: pure-Python build. Cython/setuptools are never imported and
            # no C compiler is required.
            return

        root = Path(self.root).resolve()
        scan_paths = self.config.get("paths") or _default_scan_paths(self.build_config)
        targets: list[Path] = []
        for rel in scan_paths:
            targets.extend(discover_augmented((root / rel).resolve(), root))
        seen: set[Path] = set()
        targets = [t for t in targets if not (t in seen or seen.add(t))]
        if not targets:
            self.app.display_warning(
                f"{_ENV_VAR} is set but no augmented modules (pragma) were found "
                f"under {scan_paths}; producing a pure-Python wheel."
            )
            return

        artifacts = self._compile(targets, root)
        if not artifacts:
            return

        build_data["pure_python"] = False
        build_data["infer_tag"] = True
        force_include = build_data.setdefault("force_include", {})
        for so_path, rel_target in artifacts:
            force_include[str(so_path)] = rel_target

    def _compile(self, targets, root):
        return [(so, str(so.relative_to(root))) for so in compile_targets(targets, root)]


@hookimpl
def hatch_register_build_hook():
    return AugmentedCythonBuildHook
