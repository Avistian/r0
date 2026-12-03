"""Teaching outputs must come from generators and match independent small arithmetic."""

import json
from pathlib import Path

from r0.modules import generation as g
from r0.modules.explorer import ExplorerSession


def test_worked_flows_have_literal_oracles_and_separate_query_truth(tmp_path: Path):
    session = ExplorerSession(tmp_path)
    packet = session.request("learning_flows", {})["learning_flows"]
    cases = packet["cases"]
    assert cases["clean"]["learner_rows"][0]["inputs"] == [0.0, 2.0]
    assert cases["masked"]["learner_rows"][0]["inputs"] == [0.0, None]
    assert cases["masked"]["learner_rows"][0]["mask"] == [False, True]
    assert cases["imputed"]["learner_rows"][0]["inputs"] == [0.0, 0.0]
    assert cases["affine_clip"]["learner_rows"][0]["inputs"] == [0.0, 3.0]
    assert cases["clip_affine"]["learner_rows"][0]["inputs"] == [0.0, 5.0]
    assert cases["basis_current"]["learner_rows"][0]["inputs"] == [4.0, 4.0]
    assert cases["basis_origin"]["learner_rows"][0]["inputs"] == [4.0, 2.0]
    assert cases["clamp_then_soft"]["learner_rows"][0]["inputs"] == [10.0, 4.0]
    fit = packet["fixed_fit"]
    assert fit["raw_target"] == 6.0
    assert abs(fit["actual_target"] - (6.0 - fit["center"]) / fit["scale"]) < 1e-12
    assert fit["query_fit"] is False
    for case in cases.values():
        query = next(row for row in case["learner_rows"] if row["role"] == "query")
        assert query["label"] is None
        assert case["record_json"]
    assert session.task is None
    assert not list(tmp_path.iterdir())

    for key in ("affine_clip", "basis_origin", "fixed_fit_changed"):
        request = g.request_from_dict(json.loads(cases[key]["run_request_json"]))
        result = g.run_generation(request, tmp_path / key)
        assert result.completed == 1
        replay = next(iter(g.load_group(next((tmp_path / key).rglob("data-*.zip")))))
        assert replay.episode_id == cases[key]["episode_id"]
    session.request(
        "generate", {"record_json": cases["basis_origin"]["record_json"], "max_seconds": 30}
    )
    assert session.task is not None
    prior = session.task
    before = {
        str(path.relative_to(tmp_path)): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    again = session.request("learning_flows", {})["learning_flows"]
    assert again == packet
    assert session.task is prior
    assert before == {
        str(path.relative_to(tmp_path)): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
