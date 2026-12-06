"""Tests for the standalone compile CLI and the hatchling-free compiler module."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from cython_framework.buildhook import compiler, hook
from cython_framework.compile_cli import main

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
AUGMENTED = FIXTURES / "augmented_example"


def _has_c_compiler() -> bool:
    return bool(shutil.which("cc") or shutil.which("gcc") or shutil.which("clang"))


@pytest.fixture
def consumer(tmp_path):
    """Consumer tree: one pragma module and one plain module."""
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    shutil.copy(AUGMENTED / "example.py", pkg / "example.py")
    (pkg / "plain.py").write_text("def f():\n    return 1\n")
    return tmp_path


class TestDryRun:
    def test_lists_pragma_module_only(self, consumer, capsys):
        assert main(["--root", str(consumer), "--dry-run"]) == 0
        lines = capsys.readouterr().out.splitlines()
        assert lines == [str(consumer / "pkg" / "example.py")]

    def test_dry_run_builds_nothing(self, consumer):
        main(["--root", str(consumer), "--dry-run"])
        assert not list((consumer / "pkg").glob("*.c"))
        assert not list((consumer / "pkg").glob("*.so"))

    def test_paths_restricts_scan(self, consumer, capsys):
        other = consumer / "other"
        other.mkdir()
        shutil.copy(AUGMENTED / "example.py", other / "mod.py")
        assert main(["--root", str(consumer), "--paths", "other", "--dry-run"]) == 0
        assert capsys.readouterr().out.splitlines() == [str(other / "mod.py")]

    def test_no_modules_found_is_success(self, tmp_path, capsys):
        (tmp_path / "plain.py").write_text("x = 1\n")
        assert main(["--root", str(tmp_path)]) == 0
        assert capsys.readouterr().out == ""


class TestExitCodes:
    def test_usage_error_is_2(self, capsys):
        assert main(["--bogus"]) == 2

    def test_missing_root_is_2(self, tmp_path):
        assert main(["--root", str(tmp_path / "nope")]) == 2

    def test_help_is_0(self, capsys):
        assert main(["--help"]) == 0

    def test_compile_failure_is_1_and_cleans_up(self, tmp_path, capsys):
        if not _has_c_compiler():
            pytest.skip("no C compiler available")
        pkg = tmp_path / "pkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        (pkg / "bad.py").write_text("# cython: augmented_pure_python=True\ndef f(:\n    return 1\n")
        assert main(["--root", str(tmp_path)]) == 1
        assert not list(pkg.glob("bad.*.so")) and not (pkg / "bad.c").exists()

    def test_preexisting_files_survive_failure(self, tmp_path):
        if not _has_c_compiler():
            pytest.skip("no C compiler available")
        pkg = tmp_path / "pkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        (pkg / "bad.py").write_text("# cython: augmented_pure_python=True\ndef f(:\n    return 1\n")
        keep = pkg / "bad.c"
        keep.write_text("/* keep */")
        assert main(["--root", str(tmp_path)]) == 1
        assert keep.read_text() == "/* keep */"


class TestCompile:
    def test_real_compile_prints_artifact(self, consumer, capsys, monkeypatch):
        if not _has_c_compiler():
            pytest.skip("no C compiler available")
        monkeypatch.chdir(consumer)
        assert main(["--root", str(consumer)]) == 0
        lines = capsys.readouterr().out.splitlines()
        assert len(lines) == 1
        artifact = Path(lines[0])
        assert artifact.exists()
        assert artifact.parent == consumer / "pkg"
        assert artifact.suffix in {".so", ".pyd"}
        assert (consumer / "pkg" / "example.c").exists()
        assert not list((consumer / "pkg").glob("plain.*.so"))


class TestEnvVarIgnored:
    @pytest.mark.parametrize("val", ["", "0", "1"])
    def test_cli_independent_of_env(self, consumer, capsys, monkeypatch, val):
        monkeypatch.setenv("HB_COMPILE_AUGMENTED", val)
        assert main(["--root", str(consumer), "--dry-run"]) == 0
        assert len(capsys.readouterr().out.splitlines()) == 1


class TestHookReexports:
    @pytest.mark.parametrize(
        "name",
        [
            "compilation_enabled",
            "discover_augmented",
            "_module_name",
            "_default_scan_paths",
            "_find_artifact",
            "AugmentedCythonBuildHook",
            "hatch_register_build_hook",
        ],
    )
    def test_old_names_exposed(self, name):
        assert hasattr(hook, name)

    def test_shared_implementation(self):
        assert hook.discover_augmented is compiler.discover_augmented
        assert hook.compilation_enabled is compiler.compilation_enabled
        assert hook.AugmentedCythonBuildHook.PLUGIN_NAME == "augmented-cython"

    def test_compiler_does_not_import_hatchling(self):
        import subprocess
        import sys

        code = (
            "import sys, cython_framework.buildhook.compiler;sys.exit('hatchling' in sys.modules)"
        )
        assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0  # noqa: S603
