"""Only supported, recurring and task-adjusted differences can steer slot nominations."""

from importlib import import_module

import pytest

pytestmark = pytest.mark.usefixtures("pretrain_scripts")


def example(repeat: int = 0) -> list[dict[str, object]]:
    return [
        dict(
            accepted=True,
            spec=(84, i + 5 * repeat, i, name, 2, None, 1536, 12, repeat),
            baseline=0.6,
            loss=0.48 if name == "native" else 0.12,
            tree=0.4,
            r0=0.2,
        )
        for i, name in enumerate(("native", "typed", "history", "nine-wide", "equal"))
    ]


def test_strata_use_heads_separately_and_require_repeated_batches() -> None:
    fit = import_module("pretrain.loss_priority")
    pressure = import_module("graph_supply.pressure")
    one = [
        [1, 3, 0, 100, 8, 60.0, 0.2],
        [1, 0, 0, 900, 12, 360.0, 0.3],
        [0, 2, 0, 100, 8, 8.0, 0.2],
        [0, 0, 0, 900, 12, 36.0, 0.3],
    ]
    data = [dict(bins=one) for _ in range(10)]
    data[0] = dict(bins=[*one, [0, 2, 5, 5, 1, 50.0, 0.2]])
    scores, _ = fit.by_shape(data)
    assert scores[1][pressure.cell(1500, 9)] == 255
    assert scores[0][pressure.cell(980, 9)] == 255
    assert scores[0][pressure.cell(980, 400)] == 0
    assert scores[1][pressure.cell(200, 3)] == 0
    short, _ = fit.by_shape(data[:2])
    assert not any(map(any, short))


def test_family_comparison_uses_paired_complete_strata_only() -> None:
    fit = import_module("pretrain.loss_priority")
    pressure = import_module("graph_supply.pressure")
    complete = [r for i in range(12) for r in example(i)]
    partial = example(15)[:3]
    partial[1]["loss"] = 9000.0
    result, info = fit.by_family(complete + partial)
    assert result[1][pressure.GROUPS.index("native")] == 255
    assert sum(map(sum, result)) == 255
    assert info["matched"] == 12
    assert info["incomplete"] == 1
    assert fit.by_family(complete)[0] == result
    assert not any(map(any, fit.by_family(example())[0]))
    with pytest.raises(ValueError, match="duplicate source"):
        fit.by_family(complete + complete)


def test_large_losses_without_support_signal_do_not_promote_a_generator() -> None:
    fit = import_module("pretrain.loss_priority")
    rows = [dict(r, tree=-0.3) for i in range(18) for r in example(i)]
    assert not any(map(any, fit.by_family(rows)[0]))
    rows[0]["loss"] = float("nan")
    with pytest.raises(ValueError, match="comparison loss"):
        fit.by_family(rows)
