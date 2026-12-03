"""Finite mixed accepted/exhausted/aborted quality custody through saved and online APIs."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from r0.modules import generation as g
from r0.modules import priors as p


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def component(kind):
    source = g.RunRequest(
        p.LinearRecipe(
            rows=64,
            context_rows=32,
            features=2,
            signal_features=2,
            active_features=2,
            noise_ratio=1e308 if kind == "abort" else 0,
        ),
        seed=3,
        count=1,
        max_seconds=30,
        max_bytes=8_000_000,
    )
    return g.source_quality_request(
        source,
        p.SourceQualityPolicy(
            "op",
            signal_check=False,
            minimum_active_features=3 if kind == "exhausted" else 1,
            max_attempts=2,
        ),
        retry_seed=17,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    template = g.categorical_source_request(
        tuple((kind, 1, component(kind)) for kind in ("accepted", "exhausted", "abort")),
        seed=7700000,
        count=1,
        selector_seed=7700001,
        max_seconds=30,
        max_bytes=32_000_000,
        require_fresh=False,
    )
    manifest = {
        "version": "categorical-quality-custody-witness-v1",
        "template": asdict(template),
        "task_ids": list(range(12)),
        "policy": "no redraw or replacement of failed/weak outcomes",
        "training": "NOT_RUN",
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    rows = []
    for task_id in manifest["task_ids"]:
        request = replace(template, start=task_id)
        directory = args.out / f"task-{task_id:02}"
        report = g.run_generation(request, directory)
        row = {"task_id": task_id, "completed": report.completed, "failed": report.failed}
        with g.OnlineDatasetStream(request) as stream:
            initial = stream.state_dict()
            if report.failed:
                evidence = json.loads(next(directory.rglob("*-quality.json")).read_text())
                try:
                    next(stream)
                    raise AssertionError("aborted saved task unexpectedly succeeded online")
                except ValueError as error:
                    online_evidence = error.__dict__["evidence"]
                assert canonical(online_evidence) == canonical(evidence)
                assert stream.state_dict() == initial
                assert (
                    evidence["request_sha256"]
                    == hashlib.sha256(canonical(asdict(request)).encode()).hexdigest()
                )
                selection = evidence["outer_selection"]
                assert selection["selected"] == "abort"
                row.update(status="ABORT_RETAINED", evidence=evidence, online_cursor="UNCHANGED")
            else:
                saved = next(g.load_group(next(directory.rglob("data-*.zip"))))
                online = next(stream)
                torch.testing.assert_close(saved.inputs, online.task.inputs, rtol=0, atol=0)
                torch.testing.assert_close(saved.targets, online.task.targets, rtol=0, atol=0)
                assert saved.recipe_json == online.task.recipe_json
                record = json.loads(saved.recipe_json)
                selection = record["outer_selection"]
                receipt = record["quality_retry"]
                expected_accept = selection["selected"] == "accepted"
                assert receipt["accepted"] == expected_accept
                assert online.accepted_by_source == expected_accept
                # The fixed two-feature task cannot satisfy minimum_active_features=3.
                assert saved.inputs.shape[1] == 2
                assert len(receipt["attempts"]) == (1 if expected_accept else 2)
                row.update(
                    status="ACCEPTED" if expected_accept else "EXHAUSTED_RETAINED",
                    selection=selection,
                    attempts=len(receipt["attempts"]),
                    source_seeds=[a["source"]["seed"] for a in receipt["attempts"]],
                    input_width=saved.inputs.shape[1],
                    online="EXACT",
                )
                stream.acknowledge(online.task_id, used_for_training=False)
            # Independent integer interval check, not a call to the production selector.
            ticket = selection["ticket"]
            keys = [k for k, weight in selection["weights"] for _ in range(weight)]
            assert keys[ticket] == selection["selected"]
            row["selector_interval"] = "PASS"
            row["trained"] = stream.state_dict()["trained"]
        resumed = g.run_generation(request, directory)
        assert resumed.attempted == 0
        row["resume_attempts"] = resumed.attempted
        (args.out / f"case-{task_id:02}.json").write_text(json.dumps(row, indent=2) + "\n")
        rows.append(row)
    summary = {
        "requested": len(rows),
        "accepted": sum(r["status"] == "ACCEPTED" for r in rows),
        "exhausted_retained": sum(r["status"] == "EXHAUSTED_RETAINED" for r in rows),
        "aborted_retained": sum(r["status"] == "ABORT_RETAINED" for r in rows),
        "pending": 0,
        "trained": 0,
        "saved_online": "PASS",
        "resume": "PASS",
        "selector_intervals": "PASS",
        "scope": "finite custody witness; not scientific usefulness",
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
