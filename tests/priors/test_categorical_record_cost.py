"""Repeated categorical draws must share exact mass calculation during validation."""

import cProfile
import json
from dataclasses import asdict

import numpy as np

from r0.modules import priors as p


def test_frozen_categorical_record_resolves_shared_weights_once() -> None:
    sampler = p.CategoricalSampler(np.random.default_rng(42))
    request = p.CategoricalParameter("shared", ("a", "b", "c", "d"))
    for _ in range(128):
        sampler.categorical(request)
    profile = cProfile.Profile()
    with profile:
        record = sampler.freeze()
    values_calls = sum(
        stat.callcount
        for stat in profile.getstats()
        if not isinstance(stat.code, str)
        and stat.code.co_filename.endswith("/weight_vectors.py")
        and stat.code.co_name == "values"
    )
    assert values_calls <= 1
    assert p.categorical_preferences_from_dict(json.loads(json.dumps(asdict(record)))) == record
