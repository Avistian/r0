"""Fresh nominal tasks must replay without fitting anything to a future row."""

import sys
from importlib import import_module
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
effects = import_module("mixture367.category_effects")


def test_context_and_schema_independent_of_requested_query_count() -> None:
    tasks: set[str] = set()
    saw_missing = False
    for i in range(32):
        original, y = effects.draw(i, queries=16)
        longer, _ = effects.draw(i, queries=128)
        assert effects.draw(i, queries=16) == (original, y)
        assert longer.context == original.context
        assert longer.context_targets == original.context_targets
        assert longer.features == original.features
        assert longer.classes == original.classes
        assert len(y) == 16
        assert {f.kind for f in original.features} == {"continuous", "categorical"}
        assert not {r.id for r in original.context}.intersection(original.query_ids)
        if original.classes:
            assert set(original.context_targets) == set(original.classes)
            assert set(y) <= set(original.classes)
        tasks.add(original.task_type)
        saw_missing |= any(None in r.values for r in original.context)
    assert tasks == {"binary", "multiclass", "regression"}
    assert saw_missing


def test_rejects_bad_generation_request() -> None:
    for seed, n, q in ((-1, 128, 32), (5, 0, 1), (5, 3072, 1025)):
        with pytest.raises(ValueError, match="invalid nominal"):
            effects.draw(seed, context=n, queries=q)
