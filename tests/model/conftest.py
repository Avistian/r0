"""Import the standalone search commands only for the corresponding model tests."""

import sys

import pytest


@pytest.fixture
def architecture35_scripts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
