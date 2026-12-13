"""Public revised split inventory is addressed, pinned, and selected as one unit."""

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from r0.modules import generation as g


def test_revised_split_reproduces_block_48_schedule_and_supports_new_blocks() -> None:
    plan = g.TrainingMixture("revised-split", core="official")
    requests = plan.inventory_requests(48)
    assert len(requests) == 1200
    assert len({r.address for r in requests}) == 1200
    assert sum(r.classification for r in requests) == 824
    assert [r.address for r in requests[:2]] == [722401, 722408]
    assert [r.address for r in requests[-2:]] == [656182, 656183]
    assert [r.width for r in requests[1152:1159]] == [96, 192, 384, 96, 192, 96, 512]
    assert requests[1152].seed == 4265760
    assert Counter(r.width for r in requests[:1152]) == {8: 288, 16: 288, 32: 288, 64: 288}
    assert not {r.address for r in plan.inventory_requests(64)}.intersection(
        r.address for r in requests
    )
    with pytest.raises(ValueError, match="inventory"):
        plan.draw(722401)


def test_revised_split_rejects_missing_sources_before_ranking(tmp_path: Path) -> None:
    plan = g.TrainingMixture("revised-split", core="official")
    with pytest.raises(ValueError, match="source addresses"):
        plan.ranked_inventory(48, {}, library=tmp_path / "library.bin")


def test_pinned_input_cannot_change_dtype_to_bypass_overlap_check(tmp_path: Path) -> None:
    plan = g.TrainingMixture("revised-split", core="official")
    raw: dict[int, tuple[NDArray[Any], NDArray[Any]]] = {
        r.address: (
            np.zeros((1024, 1), dtype=np.float32),
            np.zeros(1024, dtype=np.int64 if r.classification else np.float32),
        )
        for r in plan.inventory_requests(48)
    }
    raw[722401] = (np.zeros((1024, 1), dtype=np.float64), raw[722401][1])
    with pytest.raises(ValueError, match="invalid upstream source at 722401"):
        plan.ranked_inventory(48, raw, library=tmp_path / "library.bin")


def test_library_is_pinned_before_routing_and_separate_from_recipe(tmp_path: Path) -> None:
    plan = g.TrainingMixture("revised-split", core="official")
    assert plan.identity == "e1feb6564b924bcb94a39b8fa75eb656c872f22059505921deffab4a2fcb8d3f"
    assert (
        plan.ranking_library_sha256
        == "b65bf74b2c704c574e43f6454318f599f00093cddc7690cc26e5c69b7dfabfd4"
    )
    raw: dict[int, tuple[NDArray[Any], NDArray[Any]]] = {
        r.address: (
            np.full((1024, 1), r.address, dtype=np.float32),
            np.zeros(1024, dtype=np.int64 if r.classification else np.float32),
        )
        for r in plan.inventory_requests(48)
    }
    path = tmp_path / "library.bin"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="ranking library"):
        plan.ranked_inventory(48, raw, library=path)


def test_feasible_wide_selection_has_an_independent_identity_and_the_same_inputs() -> None:
    frozen = g.TrainingMixture("revised-split", core="official")
    variant = g.TrainingMixture("revised-split", core="official", feasible_wide=True)
    assert variant.identity == "187445e6a74ef74e320c58f933e436724e29425441d50795b46265a5e92c0013"
    assert variant.identity != frozen.identity
    assert variant.inventory_requests(64) == frozen.inventory_requests(64)
    assert variant.ranking_library_sha256 == frozen.ranking_library_sha256
    with pytest.raises(ValueError, match="feasible wide"):
        g.TrainingMixture("compact", feasible_wide=True)


def test_default_preparation_uses_the_frozen_weighted_inventory() -> None:
    plan = g.TrainingMixture()
    assert plan.identity == "e1feb6564b924bcb94a39b8fa75eb656c872f22059505921deffab4a2fcb8d3f"
    assert plan.weights["graph-augmented"] == 720
    assert sum(plan.weights.values()) == 1200
    assert len(plan.inventory_requests(66)) == 1200
    with pytest.raises(ValueError, match="complete inventory"):
        plan.draw(0)
    # Explicit historical runs retain their independent sampling law and identity.
    control = g.TrainingMixture("control")
    assert control.identity == "e365bd46b67d7d03d9c3153f0f3ce28a9f3f57aaf370147874222f682a362bac"
    assert len(control.weights) == 48
    with pytest.raises(ValueError, match="pinned official core"):
        g.TrainingMixture(core="reconstructed")


def test_fresh_inventories_end_before_the_upstream_seed_wraps() -> None:
    plan = g.TrainingMixture()
    last = 64 + (2**32 - 3_660_000 - 3_600_000) // 7200 - 1
    assert all(r.seed < 2**32 for r in plan.inventory_requests(last))
    with pytest.raises(ValueError, match="seed range"):
        plan.inventory_requests(last + 1)
