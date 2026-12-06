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


def _bad_pkg(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "bad.py").write_text("# cython: augmented_pure_python=True\ndef f(:\n    return 1\n")
    return pkg


def _snapshot(root):
    """Map every path under *root* (symlinks not followed) to its content/target."""
    snap = {}
    for p in sorted(Path(root).rglob("*")):
        rel = p.relative_to(root)
        if p.is_symlink():
            snap[rel] = ("link", str(p.readlink()))
        elif p.is_file():
            snap[rel] = ("file", p.read_bytes())
        else:
            snap[rel] = ("dir", None)
    return snap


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
        pkg = _bad_pkg(tmp_path)
        before = _snapshot(tmp_path)
        assert main(["--root", str(tmp_path)]) == 1
        # The build really ran and failed (not a vacuous "nothing happened")...
        assert "error:" in capsys.readouterr().err
        # ...and the source tree is byte-for-byte what it was: no .c, .so,
        # temp files or any other leftovers anywhere under the root.
        assert _snapshot(tmp_path) == before
        assert not list(pkg.glob("bad.*.so"))

    def test_preexisting_files_survive_failure(self, tmp_path):
        pkg = _bad_pkg(tmp_path)
        keep = pkg / "bad.c"
        keep.write_text("/* keep */")
        assert main(["--root", str(tmp_path)]) == 1
        assert keep.read_text() == "/* keep */"

    def test_failed_build_does_not_overwrite_old_artifacts(self, tmp_path):
        pkg = _bad_pkg(tmp_path)
        old_so = pkg / f"bad{compiler._ext_suffix()}"
        old_so.write_bytes(b"old-so")
        (pkg / "bad.c").write_text("/* old c */")
        before = _snapshot(tmp_path)
        assert main(["--root", str(tmp_path)]) == 1
        assert _snapshot(tmp_path) == before
        assert old_so.read_bytes() == b"old-so"

    def test_keyboard_interrupt_leaves_tree_untouched(self, consumer, monkeypatch):
        before = _snapshot(consumer)

        def interrupted(names, build_lib, build_tmp):
            # Simulate output already produced, then the user hits Ctrl-C.
            (Path(build_lib) / "partial.so").write_bytes(b"partial")
            for staged in names:
                staged.with_suffix(".c").write_text("/* partial */")
            raise KeyboardInterrupt

        monkeypatch.setattr(compiler, "_build", interrupted)
        with pytest.raises(KeyboardInterrupt):
            compiler.compile_augmented(consumer)
        assert _snapshot(consumer) == before

    @pytest.mark.parametrize("bad", ["missing", ".."])
    def test_bad_path_is_usage_error_2(self, consumer, bad):
        assert main(["--root", str(consumer), "--paths", bad, "--dry-run"]) == 2

    def test_bad_path_alongside_valid_is_still_2(self, consumer, capsys):
        # One consistent rule: invalid --paths entries are a usage error and
        # nothing is built or listed.
        rc = main(["--root", str(consumer), "--paths", "pkg", "--paths", "missing", "--dry-run"])
        assert rc == 2
        assert capsys.readouterr().out == ""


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

    def test_cwd_independent(self, consumer, tmp_path_factory, monkeypatch, capsys):
        if not _has_c_compiler():
            pytest.skip("no C compiler available")
        elsewhere = tmp_path_factory.mktemp("elsewhere")
        monkeypatch.chdir(elsewhere)
        assert main(["--root", str(consumer)]) == 0
        artifact = Path(capsys.readouterr().out.strip())
        assert artifact.parent == consumer / "pkg"
        assert artifact.is_file()
        assert list(elsewhere.iterdir()) == []

    def test_symlinked_c_is_replaced_not_written_through(self, consumer):
        if not _has_c_compiler():
            pytest.skip("no C compiler available")
        external = consumer.parent / f"{consumer.name}-external.c"
        external.write_text("/* external, must survive */")
        link = consumer / "pkg" / "example.c"
        link.symlink_to(external)
        assert main(["--root", str(consumer)]) == 0
        assert external.read_text() == "/* external, must survive */"
        assert not link.is_symlink()
        assert link.read_text() != external.read_text()

    def test_no_leftover_temp_files(self, consumer):
        if not _has_c_compiler():
            pytest.skip("no C compiler available")
        assert main(["--root", str(consumer)]) == 0
        names = sorted(p.name for p in (consumer / "pkg").iterdir())
        assert not [n for n in names if n.endswith(".hbtmp")]
        assert not (consumer / "build").exists()

    def test_package_init_compiles_as_package(self, tmp_path, capsys):
        if not _has_c_compiler():
            pytest.skip("no C compiler available")
        pkg = tmp_path / "pkg"
        pkg.mkdir()
        shutil.copy(AUGMENTED / "example.py", pkg / "__init__.py")
        assert main(["--root", str(tmp_path)]) == 0
        artifact = Path(capsys.readouterr().out.strip())
        assert artifact == pkg / f"__init__{compiler._ext_suffix()}"
        assert artifact.is_file()


class TestDiscoveryRules:
    def test_explicit_skip_dir_path_is_skipped(self, consumer):
        variant = consumer / "pkg" / "__pure_python__"
        variant.mkdir()
        shutil.copy(AUGMENTED / "example.py", variant / "mod.py")
        assert compiler.compile_augmented(consumer, ["pkg/__pure_python__"], dry_run=True) == []

    def test_explicit_dot_dir_path_is_skipped(self, consumer):
        hidden = consumer / ".worktrees"
        hidden.mkdir()
        shutil.copy(AUGMENTED / "example.py", hidden / "mod.py")
        assert compiler.compile_augmented(consumer, [".worktrees"], dry_run=True) == []

    def test_bad_identifier_path_does_not_block_valid_targets(self, consumer):
        bad = consumer / "my-src"
        bad.mkdir()
        shutil.copy(AUGMENTED / "example.py", bad / "mod.py")
        found = compiler.compile_augmented(consumer, ["my-src", "pkg"], dry_run=True)
        assert found == [consumer / "pkg" / "example.py"]

    def test_paths_default_to_root(self, consumer):
        assert compiler.compile_augmented(consumer, dry_run=True) == [
            consumer / "pkg" / "example.py"
        ]

    def test_path_outside_root_rejected(self, consumer):
        with pytest.raises(ValueError, match="outside"):
            compiler.compile_augmented(consumer, ["../elsewhere"], dry_run=True)


class TestModuleNaming:
    def test_package_init_is_package_name(self, tmp_path):
        assert compiler._module_name(tmp_path / "pkg" / "__init__.py", tmp_path) == "pkg"
        assert compiler._module_name(tmp_path / "a" / "b" / "__init__.py", tmp_path) == "a.b"

    def test_top_level_init_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="__init__"):
            compiler._module_name(tmp_path / "__init__.py", tmp_path)


class TestFindArtifact:
    def test_exact_ext_suffix_only(self, tmp_path):
        py = tmp_path / "mod.py"
        py.write_text("")
        # Extensions from other ABIs/platforms (sorting before or after ours).
        for other in ("mod.cpython-27mu-x86_64-linux-gnu.so", "mod.zzz-other-abi.so", "mod.pyd"):
            (tmp_path / other).write_bytes(b"x")
        assert compiler._find_artifact(py) is None
        ours = tmp_path / f"mod{compiler._ext_suffix()}"
        ours.write_bytes(b"x")
        assert compiler._find_artifact(py) == ours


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
            "is_augmented",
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
