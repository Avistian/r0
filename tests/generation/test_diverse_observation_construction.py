"""Both diversity selectors are available through guarded save/reload/resume paths."""

import json
from io import StringIO
from pathlib import Path

import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.cli import run
from r0.modules.generation.lib.requests import record_matches


@pytest.mark.parametrize("method", ["kmeans", "farthest-point"])
def test_diverse_selection_cli_archive_and_resume(method: str, tmp_path: Path):
    config = Path(f"configs/generation/{method}-observations-cpu.json")
    output = StringIO()
    run(
        ["generate", "--config", str(config), "--out", str(tmp_path)],
        stdout=output,
        stderr=StringIO(),
    )
    assert json.loads(output.getvalue())["generated"] == 2
    request = g.load_request(config)
    archives = sorted(tmp_path.rglob("data-*.zip"))
    assert len(archives) == 2
    before = [archive.read_bytes() for archive in archives]
    for archive in archives:
        for task in g.load_group(archive):
            record = json.loads(task.recipe_json)
            assert record_matches(record, request, record["task_id"])
            trace = p.explain_generation(task, (0, 1))
            assert trace["selection_plan"]["method"] == method
            assert len(set(trace["diversity_selection"]["indices"])) == 3
    output = StringIO()
    run(
        ["generate", "--config", str(config), "--out", str(tmp_path)],
        stdout=output,
        stderr=StringIO(),
    )
    assert json.loads(output.getvalue())["generated"] == 0
    assert [archive.read_bytes() for archive in archives] == before
