"""Exact helper threads for large CPU distances in the long-stage feeder."""

import sys
import threading
from importlib import import_module
from typing import Any

import pytest
import torch


@pytest.fixture
def distance(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.distances")


@pytest.mark.parametrize("p", [0.511, 1.318, 3.53372591372086, 4.0])
def test_split_rows_reproduce_dense_distances_bit_for_bit(
    distance: Any, p: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(distance, "THRESHOLD", 1)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    gen = torch.Generator().manual_seed(1562)
    x = torch.randn(67, 55, generator=gen)[:, ::2]
    c = torch.randn(35, 28, generator=gen)
    c[0] = c[1]
    expected = torch.cdist(x, c, p)
    team = distance.Team(2, 3)
    with torch.inference_mode(), distance.helping(team, 0):
        assert torch.equal(distance.cdist(x, c, p), expected)
    assert team.report() == {"spares": 3, "splits": 1, "extra_tasks": 3}
    assert torch.equal(distance.cdist(x, c, p), expected)
    assert team.report()["splits"] == 1


def test_helpers_are_shared_and_never_delay_the_next_worker(
    distance: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(distance, "THRESHOLD", 1)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    x = torch.arange(65, dtype=torch.float32).reshape(-1, 1)
    team = distance.Team(2, 2)
    assert team.permits.acquire(False)
    with torch.inference_mode(), distance.helping(team, 1):
        assert torch.equal(distance.cdist(x, x, 3.2), torch.cdist(x, x, 3.2))
        assert team.permits.acquire(False)
        assert torch.equal(distance.cdist(x, x, 3.2), torch.cdist(x, x, 3.2))
        team.permits.release()
    team.permits.release()
    assert team.report() == {"spares": 2, "splits": 1, "extra_tasks": 1}


def test_serial_distance_modes_and_small_tensors_are_untouched(
    distance: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.arange(51, dtype=torch.float32).reshape(-1, 1)
    team = distance.Team(1, 1)
    with torch.inference_mode(), distance.helping(team, 0):
        assert torch.equal(distance.cdist(x, x, 3.5), torch.cdist(x, x, 3.5))
        monkeypatch.setattr(distance, "THRESHOLD", 1)
        for p in (1, 2):
            assert torch.equal(distance.cdist(x, x, p), torch.cdist(x, x, p))
    assert team.report()["splits"] == 0


def test_background_errors_propagate_and_return_cpu_permits(
    distance: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(distance, "THRESHOLD", 1)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    original = torch.cdist

    def checked(x: torch.Tensor, y: torch.Tensor, p: float) -> torch.Tensor:
        if threading.current_thread() is not threading.main_thread():
            raise ArithmeticError("helper failed")
        return original(x, y, p)

    monkeypatch.setattr(torch, "cdist", checked)
    x = torch.ones(120, 23)
    team = distance.Team(1, 2)
    with (
        torch.inference_mode(),
        distance.helping(team, 0),
        pytest.raises(ArithmeticError, match="helper failed"),
    ):
        distance.cdist(x, x, 3.4)
    assert team.permits.acquire(False)
    assert team.permits.acquire(False)
    assert not team.permits.acquire(False)
    team.permits.release()
    team.permits.release()


def test_never_claim_more_than_sixty_four_cores_including_the_four_support_cores(
    distance: Any,
) -> None:
    assert distance.Team(56, 4).report()["spares"] == 4
    for workers, spares in [(57, 4), (0, 3), (16, 5), (16, True), (16, -1), (16, 0)]:
        with pytest.raises(ValueError, match="CPU"):
            distance.Team(workers, spares)
