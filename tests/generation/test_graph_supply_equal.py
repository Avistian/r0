"""The wide schedule uses the real controls, with explicit domain failures."""

import sys
from collections import Counter
from importlib import import_module
from typing import Any

import pytest

from r0.modules import priors as p
from r0.modules.generation import TrainingMixture


@pytest.fixture
def equal(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", *sys.path])
    return import_module("graph_supply.equal")


def test_census_preserves_all_48_families(equal: Any) -> None:
    mixture = TrainingMixture("control-fp32", rows=4096, context=3072)
    tasks = list(equal.census())
    assert Counter((i.family, i.classes) for i in tasks) == Counter(
        (family, k) for family in mixture.weights for k in (0, 2, 4)
    )
    assert len({i.family for i in tasks}) == 48
    assert all((i.rows, i.context, i.width) == (4096, 3072, 512) for i in tasks)
    assert all(mixture.proposal(i.index).family == i.family for i in tasks)
    assert max(mixture.proposal(i.index).width for i in tasks) == 64
    fitted = next(i for i in tasks if i.family == "fitted-tree/dt")
    assert fitted.component()["mechanism"]["recipe"]["plan"]["version"] == "mitra-fit128-plan-r0-v1"


@pytest.mark.parametrize("name", ["analytic/periodic", "analytic/grouped", "fitted-tree/dt"])
def test_wide_uses_real_fp32_outputs(equal: Any, name: str) -> None:
    proposal = next(q for q in equal.census() if q.family == name)
    x, y, levels = equal.raw(proposal)
    assert x.shape == (4096, 512)
    assert y.shape == (4096,)
    assert x.dtype.name == y.dtype.name == "float32"
    assert len(levels) == 512


def test_fp32_analytic_limits_do_not_change_original_recipe() -> None:
    old = p.LinearRecipe(features=128, active_features=128, signal_features=128)
    with pytest.raises(ValueError, match="64"):
        p.FourierRecipe(task=old, family="periodic", terms=128)
    wide = p.LinearRecipe(
        features=512, active_features=512, signal_features=512, version="linear-fp32-v1"
    )
    p.FourierRecipe(task=wide, family="periodic", terms=512)
    with pytest.raises(ValueError, match="512"):
        p.FourierRecipe(task=wide, family="periodic", terms=513)
    p.GroupedLinearRecipe(task=wide, group_size=512)


@pytest.mark.parametrize("classes", [0, 2, 4])
def test_direct_forest_matches_canonical_draw_before_widening(equal: Any, classes: int) -> None:
    from dataclasses import replace

    import numpy as np

    q = next(i for i in equal.census() if i.family == "tree/direct-forest" and i.classes == classes)
    narrow = replace(q, width=8, rows=64, context=48)
    old = narrow.raw(fp32=True)
    order = np.concatenate((old.context_indices.numpy(), old.query_indices.numpy()))
    x, y, levels = equal.direct(narrow)
    np.testing.assert_array_equal(x, old.inputs.numpy()[order])
    np.testing.assert_array_equal(y, old.targets.numpy()[order])
    assert len(levels) == 8
    wide, targets, levels = equal.raw(q)
    assert wide.shape == (4096, 512)
    assert len(targets) == 4096
    assert len(levels) == 512


@pytest.mark.parametrize(
    ("name", "classes"),
    [
        ("graph/lin", 0),
        ("graph/attachment", 2),
        ("graph/parents-extension", 4),
        ("graph/source-i2", 2),
    ],
)
def test_streamed_geometry_matches_canonical_draw(equal: Any, name: str, classes: int) -> None:
    from dataclasses import replace

    import numpy as np

    item = next(i for i in equal.census() if i.family == name and i.classes == classes)
    narrow = replace(item, width=8, rows=128, context=96)
    old = narrow.raw(fp32=True)
    order = np.concatenate((old.context_indices.numpy(), old.query_indices.numpy()))
    x, y, levels = equal.geometry(narrow)
    np.testing.assert_array_equal(x, old.inputs.numpy()[order])
    np.testing.assert_array_equal(y, old.targets.numpy()[order])
    assert len(levels) == 8


@pytest.mark.parametrize("replay", ["alias", "missing", "full"])
def test_wide_census_reports_production_admission(
    equal: Any, replay: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    q = next(q for q in equal.census() if q.classes == 2)
    rng = np.random.default_rng(1287)
    x = rng.standard_normal((4096, 512), dtype=np.float32)
    y = (x[:, 0] > x[:, 1]).astype(np.int64)
    if replay == "alias":
        x[:, -1] = y
    elif replay == "missing":
        y[:3072] = 0

    def draw(request: Any) -> Any:
        assert request is q
        return x, y, (0,) * 512

    monkeypatch.setattr(equal, "raw", draw)
    report = equal._measure(q)
    if replay == "full":
        assert report["outcome"] == "accepted"
        assert report["pack_s"] > 0
        assert report["packed"] == [4096, 512]
        assert report["fit_rows"] == 3072
        assert report["oob"] == "accepted"
    else:
        expected = "target_copy" if replay == "alias" else "constant_target"
        assert report["outcome"] == expected
        assert "pack_s" not in report
        assert "oob" not in report


@pytest.mark.parametrize("classes", [0, 2, 4])
def test_composition_stream_replays_the_archived_input_target_and_split(
    equal: Any,
    classes: int,
) -> None:
    from dataclasses import replace

    import numpy as np
    import torch

    # Exercise the actual broad-v1 controls on a small profile, retaining
    # the full record independently for the comparison.
    q = replace(equal.proposal(9, classes=classes), width=8, rows=32, context=24)
    assert q.family == "analytic/composition"
    original = q.raw(fp32=True)
    order = torch.cat((original.context_indices, original.query_indices))
    x, y, codes = equal.composition(q)
    np.testing.assert_array_equal(x, original.inputs[order].numpy())
    np.testing.assert_array_equal(y, original.targets[order].numpy())
    assert codes == (0,) * 8


def test_declared_equal_domains_never_depend_on_a_query_value(equal: Any) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    import numpy as np
    import torch

    source = import_module("graph_supply.source")
    table = SimpleNamespace(
        context_indices=torch.arange(4),
        query_indices=torch.arange(4, 6),
        inputs=torch.tensor(
            [[0.0, 2.0], [1.0, 3.0], [0.0, 4.0], [1.0, 5.0], [2.0, 6.0], [2.0, 7.0]]
        ),
        targets=torch.tensor([0, 1, 1, 0, 1, 0]),
        feature_schema=(
            SimpleNamespace(kind="categorical", vocabulary=("a", "b", "c", "d")),
            SimpleNamespace(kind="continuous", vocabulary=()),
        ),
    )
    q = SimpleNamespace(
        family="test", raw=Mock(return_value=table), rows=6, context=4, width=2, classes=2
    )
    first, labels, levels = equal.raw(q)
    assert levels == (4, 0)
    actual = source.prepare(first, labels, levels, q.classes, q.context)
    table.inputs[-1, 0] = 3
    changed, target, kinds = equal.raw(q)
    assert kinds == levels
    other = source.prepare(changed, target, kinds, q.classes, q.context)
    np.testing.assert_array_equal(actual.values, other.values)
    np.testing.assert_array_equal(actual.support, other.support)
    table.inputs[-1, 0] = 4
    invalid, y, domains = equal.raw(q)
    with pytest.raises(ValueError, match="categorical code"):
        source.prepare(invalid, y, domains, q.classes, q.context)
