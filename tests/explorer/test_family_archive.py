"""Family preview/replay uses published archives, preserving interrupted attempts."""

import json
from dataclasses import asdict
from pathlib import Path

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer.lib.saved import run_saved_document


def test_family_preview_ignores_unpublished_archive(tmp_path: Path):
    family = g.dataset_family_request(
        task=p.LinearRecipe(),
        shape=p.TabICLShapeOptions(
            min_features=2, max_features=2, max_seq_len=16, min_train_size=0.5, max_train_size=0.5
        ),
        mechanism={"sampling": {"family": "linear"}},
        seed=5,
        count=1,
    )
    first, archive, _ = run_saved_document(tmp_path, asdict(family))
    interrupted = (tmp_path / archive).with_name("data-interrupted.zip")
    interrupted.write_bytes(b"unfinished archive evidence")
    replay, reopened, _ = run_saved_document(tmp_path, asdict(family))
    assert archive == reopened
    assert json.loads(first.recipe_json) == json.loads(replay.recipe_json)
    assert interrupted.read_bytes() == b"unfinished archive evidence"
