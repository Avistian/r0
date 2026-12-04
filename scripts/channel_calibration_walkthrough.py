"""Finite workbench channel edits with literal calibration and identity oracles."""

import argparse
import hashlib
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer import ExplorerSession


def moments(values: list[float]) -> tuple[float, float]:
    mean = math.fsum(values) / len(values)
    return mean, math.sqrt(math.fsum((x - mean) ** 2 for x in values) / len(values))


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    function = p.FrozenNetworkFunction(
        2, (p.NetworkBlock((0,), (p.NetworkAffine(((2.0, 3.0),), (0.1,)),)),)
    )
    base = p.NetworkRecipe(task, function)
    matching = p.fit_network_variance_match(
        base, before_inputs=(0, 1), after_inputs=(1,), rows=37, rng=np.random.default_rng(42)
    )
    view = p.MatchedNetworkInputView(
        base, replace(task, features=4, active_features=1), (1,), matching=matching
    )
    results: list[dict[str, Any]] = []
    for policy in ("raw", "recalibrate"):
        folder = out / policy
        session = ExplorerSession(folder)
        before = session.request("generate", {"recipe": asdict(view), "seed": 9, "task_id": 2})
        baseline = p.generate_task(view, seed=9, task_id=2)
        draft = session.request("mechanism", {})["editable_recipe"]
        draft["active_inputs"] = [0]
        draft["base"]["network"]["blocks"][0]["experts"][0]["matrix"] = [[4.0, 5.0]]
        declared = session.request("network_draft", {"recipe": draft, "matching_policy": policy})[
            "recipe"
        ]
        edited = p.recipe_from_dict(declared)
        assert isinstance(edited, p.NetworkInputView)
        after = p.generate_task(edited, seed=9, task_id=2)
        assert torch.equal(baseline.inputs, after.inputs)
        assert baseline.source_task_id != after.source_task_id
        raw_scores = [4.0 * float(x) + 0.1 for x in after.inputs[:, 0]]
        if policy == "recalibrate":
            assert isinstance(edited, p.MatchedNetworkInputView)
            fit = edited.matching
            assert fit is not None
            assert fit.population == matching.population
            assert fit.initial == matching.initial
            assert fit.final == matching.final
            assert fit.after_inputs == (0,)
            assert fit.before_inputs == (0, 1)
            full_scores = [4.0 * x + 5.0 * y + 0.1 for x, y in matching.population]
            masked_scores = [4.0 * x + 0.1 for x, _ in matching.population]
            full_mean, full_std = moments(full_scores)
            masked_mean, masked_std = moments(masked_scores)
            np.testing.assert_allclose(
                np.asarray(fit.before_scores).ravel(), full_scores, atol=1e-13
            )
            np.testing.assert_allclose(
                np.asarray(fit.after_scores).ravel(), masked_scores, atol=1e-13
            )
            np.testing.assert_allclose(
                [fit.before_mean[0], fit.before_std[0], fit.after_mean[0], fit.after_std[0]],
                [full_mean, full_std, masked_mean, masked_std],
                atol=1e-13,
            )
            expected = [
                (score - masked_mean) * full_std / masked_std + full_mean for score in raw_scores
            ]
        else:
            assert type(edited) is p.NetworkInputView
            expected = raw_scores
        error = float(
            torch.max(torch.abs(after.scores[:, 0] - torch.tensor(expected, dtype=torch.float64)))
        )
        assert error < 1e-12
        saved = session.request("edit", {"recipe": declared})
        assert saved["recipe_json"] == before["recipe_json"]
        assert saved["edit"]["after"]["recipe"]["recipe"] == json.loads(json.dumps(declared))
        manifest = json.loads((folder / saved["edit"]["path"]).read_text())
        for archive_key, reference in (("before_archive", baseline), ("after_archive", after)):
            retained = list(g.load_group(folder / manifest[archive_key]))
            assert len(retained) == 1
            loaded = retained[0]
            assert loaded.source_task_id == reference.source_task_id
            assert loaded.episode_id == reference.episode_id
            for field in ("inputs", "targets", "scores", "context_indices", "query_indices"):
                assert torch.equal(getattr(loaded, field), getattr(reference, field))
        reopened = ExplorerSession(folder).request("open_edit", {"path": saved["edit"]["path"]})
        assert reopened["edit"]["card"] == saved["edit"]["card"]
        assert reopened["recipe_json"] == before["recipe_json"]
        new = session.request(
            "generate",
            {
                "record_json": before["recipe_json"],
                "frozen_identity": {"seed": "9", "task_id": "3"},
            },
        )
        original_record, new_record = (
            json.loads(before["recipe_json"]),
            json.loads(new["recipe_json"]),
        )
        assert original_record["recipe"] == new_record["recipe"]
        fresh = p.generate_task(view, seed=9, task_id=3)
        assert fresh.source_task_id != baseline.source_task_id
        assert not torch.equal(fresh.inputs, baseline.inputs)
        results.append(
            {
                "matching_policy": policy,
                "channel_edit": "active input 1 to 0",
                "mechanism_edit": "2*x0+3*x1+.1 to 4*x0+5*x1+.1",
                "rows": 16,
                "calibration_rows": 37,
                "scalar_error": error,
                "same_identity_inputs_preserved": True,
                "edited_source_identity_changed": True,
                "reopened_edit": "PASS",
                "guarded_saved_arrays_match_scalar_checked_tasks": True,
                "new_identity_same_frozen_recipe": True,
                "new_identity_population_changed": True,
                "status": "PASS",
            }
        )
    report = {
        "inventory": ["SPEC.I02.03", "SPEC.I02.04"],
        "cases": results,
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "browser_evidence": "NOT_RUN",
        "training_updates": 0,
        "scope": "finite public workbench API channel edits and fixed calibration population",
        "status": "PASS",
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "cases": len(results), "report": str(out / "report.json")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
