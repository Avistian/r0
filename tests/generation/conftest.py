"""Opt-in access to the script entry points used by the main campaign."""

import sys

import pytest


@pytest.fixture
def pretrain_scripts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
