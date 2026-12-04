"""Corpus vector leaves require an explicitly named extension, never a prose fallback."""

import importlib.util
from pathlib import Path

import pytest

from r0.modules import priors as p


def test_direct_multiclass_corpus_admits_explicit_extension_profile():
    path = Path(__file__).resolve().parents[1] / "scripts/generate_readiness_corpus/recipes.py"
    spec = importlib.util.spec_from_file_location("corpus_recipes", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    entry = {
        "family": "direct",
        "task_type": "multiclass",
        "seed": 290014,
        "features": 2,
        "depth": 4,
        "hidden_width": 16,
        "regime": "higher-noise",
    }
    recipe, _ = module.recipe_for(entry)
    assert recipe.nodes[1].function.source.plan.source == "r0-extension-v1"
    task = p.generate_task(recipe, seed=290014, task_id=14)
    assert task.task_type == "multiclass"
    assert task.inputs.shape == (256, 2)
    assert len(task.classes) == 3


def test_prose_profile_still_refuses_vector_leaf_configuration():
    with pytest.raises(ValueError, match="source profile"):
        p.RecursiveForestPlan(leaf_mean=(0.0,) * 3, leaf_scale=(1.0,) * 3, source="mitra-prose-v1")
