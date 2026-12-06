"""Tests for the link_augmented_pyx pre-commit hook."""

import pytest

from cython_framework.hooks import link_augmented_pyx as hook


def test_missing_git_raises(monkeypatch):
    monkeypatch.setattr(hook.shutil, "which", lambda _name: None)
    with pytest.raises(hook.GitNotFoundError):
        hook.get_staged_py_files()


def test_main_missing_git_exits_nonzero(monkeypatch, capsys):
    monkeypatch.setattr(hook.shutil, "which", lambda _name: None)
    assert hook.main() == 1
    err = capsys.readouterr().err
    assert "git executable not found" in err


def test_main_no_staged_files_ok(monkeypatch):
    monkeypatch.setattr(hook, "get_staged_py_files", lambda: [])
    assert hook.main() == 0
