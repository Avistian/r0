"""CLI generates exactly the selected curriculum shard and reports resume."""

import io
import json
from pathlib import Path

import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.cli import run


def test_cli_curriculum_generation_inspection_and_resume(tmp_path: Path) -> None:
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        seed=9,
        count=1,
        group_size=1,
        max_seconds=30,
        max_bytes=8_000_000,
        sampling=g.RecipeSampling("polynomial"),
    )
    coverage = g.CoveragePlan((g.CoverageStratum("poly", request),), total=1)
    plan = g.CurriculumPlan(
        (g.CurriculumPhase("early", coverage), g.CurriculumPhase("late", coverage))
    )
    config = tmp_path / "curriculum.json"
    config.write_text(plan.to_json())
    output = tmp_path / "out"
    args = ["generate-curriculum", "--config", str(config), "--out", str(output), "--shard", "1"]
    stdout, stderr = io.StringIO(), io.StringIO()
    run(args, stdout=stdout, stderr=stderr)
    report = json.loads(stdout.getvalue())
    assert report["generated"] == 1
    assert report["phase"] == "late"
    assert report["curriculum_id"] == plan.identity
    stdout = io.StringIO()
    run(args, stdout=stdout, stderr=stderr)
    assert json.loads(stdout.getvalue())["generated"] == 0
    stdout = io.StringIO()
    run(
        ["inspect-curriculum", "--config", str(config), "--out", str(output)],
        stdout=stdout,
        stderr=stderr,
    )
    report = json.loads(stdout.getvalue())
    assert report["totals"]["committed"] == 1
    assert report["totals"]["pending"] == 1
    assert not stderr.getvalue()


@pytest.mark.parametrize(
    "args",
    [["generate-curriculum"], ["generate", "--shard", "0"], ["inspect-curriculum", "--shard", "0"]],
)
def test_curriculum_cli_requires_explicit_bounded_shard(args: list[str]) -> None:
    stderr = io.StringIO()
    with pytest.raises(SystemExit) as error:
        run(args, stdout=io.StringIO(), stderr=stderr)
    assert error.value.code == 2
    assert "--shard" in stderr.getvalue()
