"""Retained random-mixture CLI generation verifies sampling custody on resume."""

import io
import json
from pathlib import Path

import numpy as np
import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.cli import run


def test_mixture_cli_generation_resume_and_inspection(tmp_path: Path) -> None:
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        seed=5,
        count=1,
        group_size=1,
        max_seconds=30,
        max_bytes=8_000_000,
        sampling=g.RecipeSampling("polynomial"),
    )
    prior = g.CoverageMixturePrior(
        g.CoveragePlan((g.CoverageStratum("a", request),), total=1), (("a", 1.0),)
    )
    record = g.sample_coverage_mixture(prior, rng=np.random.default_rng(2))
    config = tmp_path / "mixture.json"
    config.write_text(record.to_json())
    args = [
        "generate-mixture",
        "--config",
        str(config),
        "--out",
        str(tmp_path / "run"),
        "--shard",
        "0",
    ]
    for expected in (1, 0):
        stdout, stderr = io.StringIO(), io.StringIO()
        run(args, stdout=stdout, stderr=stderr)
        report = json.loads(stdout.getvalue())
        assert report["generated"] == expected
        assert report["mixture_id"] == record.identity
        assert not stderr.getvalue()
    stdout = io.StringIO()
    run(
        ["inspect-mixture", "--config", str(config), "--out", str(tmp_path / "run")],
        stdout=stdout,
        stderr=io.StringIO(),
    )
    assert json.loads(stdout.getvalue())["coverage"]["totals"]["committed"] == 1
    with pytest.raises(SystemExit) as error:
        run(
            ["generate-mixture", "--config", str(config), "--out", str(tmp_path / "run")],
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
    assert error.value.code == 2
