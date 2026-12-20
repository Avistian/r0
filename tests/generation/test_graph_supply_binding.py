"""Only verified prior modules may see a graph's private random stream."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch


def test_install_limits_temporary_random_bindings_to_the_pinned_modules(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", *sys.path])
    graph = import_module("graph_supply.graph")
    forest = import_module("graph_supply.forest")
    kernels = import_module("graph_supply.kernels")
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    prefix = "tabicl.prior.graph_lib."
    folder = tmp_path / "src/tabicl/prior/graph_lib"
    folder.mkdir(parents=True)
    for name in ("_dataset", "_properties"):
        (folder / f"{name}.py").touch()
        monkeypatch.setitem(sys.modules, prefix + name, ModuleType(prefix + name))
    local: Any = sys.modules[prefix + "_dataset"]
    local.np, local.torch = np, torch
    monkeypatch.setattr(forest, "install", lambda: None)
    monkeypatch.setattr(kernels, "enable_simd", lambda: None)
    monkeypatch.setattr(import_module("mixture366.upstream"), "install", Mock(return_value=None))
    monkeypatch.setattr(graph, "_PIN", None)
    monkeypatch.delitem(sys.modules, "tabicl", raising=False)
    graph.install(tmp_path)
    other: Any = ModuleType(prefix + "_other")
    other.np, other.torch = np, torch
    monkeypatch.setitem(sys.modules, prefix + "_other", other)
    graph.install(tmp_path)

    def interrupted() -> None:
        with graph.seeded(8654):
            assert local.np is not np
            assert local.torch is not torch
            assert np.allclose(local.np.random.rand(2), [0.36153389, 0.67003094])
            assert other.np is np
            assert other.torch is torch
            raise RuntimeError("deliberate")

    with pytest.raises(RuntimeError, match="deliberate"):
        interrupted()
    assert local.np is np
    assert local.torch is torch
    with graph.seeded(8654):
        assert np.allclose(local.np.random.rand(2), [0.36153389, 0.67003094])
    monkeypatch.setitem(sys.modules, prefix + "_dataset", ModuleType(prefix + "_dataset"))
    with pytest.raises(RuntimeError, match="pinned graph module changed"), graph.seeded(8456):
        pass
