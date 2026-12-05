"""Freeze additional risk-selected compositions, outside the starting catalog."""

import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer.lib.construction import construction_examples
from r0.modules.explorer.lib.converted import converted_examples


def main():
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=False, parents=True)
    jobs = []
    shape = p.TabICLShapeOptions(
        min_features=4, max_features=4, max_seq_len=32, min_train_size=0.5, max_train_size=0.5
    )

    def family(mechanism, kind, i, varying=False, weak=False):
        task = p.LinearRecipe(
            task_type=kind,
            classes={"regression": 0, "binary": 2, "multiclass": 3}[kind],
            noise_ratio=20 if weak and kind == "regression" else 0,
            separation=0 if weak and kind != "regression" else 1,
        )
        options = (
            p.TabICLShapeOptions(
                min_features=2,
                max_features=12,
                min_seq_len=16,
                max_seq_len=129,
                min_train_size=0.25,
                max_train_size=0.75,
            )
            if varying
            else shape
        )
        return g.dataset_family_request(
            task=task,
            shape=options,
            mechanism=mechanism,
            seed=739,
            count=1,
            start=i,
            max_seconds=15,
            max_bytes=8 * 1024**2,
        )

    def add(name, mechanism, kinds, varying=False, weak=False):
        tasks = []
        for i, kind in enumerate(kinds):
            req = family(mechanism, kind, i, varying, weak)
            _, receipt = g.select_dataset_family(req, i)
            tasks.append(
                dict(
                    task_id=i,
                    request=asdict(req),
                    rows=receipt["shape"]["sequence"]["rows"],
                    features=receipt["shape"]["subgroup"]["features"],
                    task_type=kind,
                    inspect=i == 0,
                    replay=i == 0,
                )
            )
        jobs.append(
            dict(
                id=f"{len(jobs):03d}",
                family=name,
                tasks=tasks,
                expected_refusal=False,
                observation=False,
            )
        )

    for name in [
        "Source root: p1-code-mixed / standard Gaussian parameters / dense",
        "Prototype root: dense / dirichlet-concentration-r0 / ceil-r0",
        "Noisy Source root: p1-code-mixed / standard Gaussian parameters / dense",
    ]:
        mechanism = g.construction_family_mechanism(construction_examples()[name])
        assert mechanism is not None
        add(name, mechanism, ["regression", "binary", "multiclass"])
    typed = g.construction_family_mechanism(
        converted_examples()["Typed categorical converter pipelines"]
    )
    assert typed is not None
    add("typed-converter", typed, ["regression", "binary", "multiclass"])
    stages = (
        p.MeasurementObservationStage(
            (p.MeasurementStage("gaussian-noise", (0,), parameters=(("scale", 0.2),)),)
        ),
        p.MomentObservationStage((p.SupportMomentSpec(0),)),
    )
    for reverse in [False, True]:
        sequence = p.ObservationSequence(tuple(reversed(stages)) if reverse else stages)
        observation = asdict(g.OrderedObservationRequest.from_sequence(sequence, seed=42))
        add(
            "ordered-observation-" + str(reverse),
            {"sampling": {"family": "linear"}, "observation": observation},
            ["regression", "multiclass"],
        )
    add("varying-shape", {"sampling": {"family": "linear"}}, ["regression"] * 12, varying=True)
    add(
        "weak-signal",
        {"sampling": {"family": "linear"}},
        ["regression", "binary", "multiclass"],
        weak=True,
    )
    components = []
    for name in ["analytic/linear", "network/dense"]:
        components.append(
            (
                name.replace("/", "-"),
                1,
                family(g.dataset_family_components()[name]["mechanism"], "regression", 0),
            )
        )
    mixture = g.categorical_source_request(tuple(components), seed=739, count=4)
    tasks = [
        dict(
            task_id=i,
            request=asdict(mixture),
            rows=32,
            features=4,
            task_type="regression",
            inspect=False,
            replay=i == 0,
        )
        for i in range(4)
    ]
    jobs.append(
        dict(
            id=f"{len(jobs):03d}",
            family="outer-mixture",
            tasks=tasks,
            expected_refusal=False,
            observation=False,
        )
    )
    manifest = {
        "version": "issue348-supplement-v1",
        "jobs": jobs,
        "limits": {
            "whole_run_seconds": 300,
            "job_wall_seconds": 30,
            "output_admission_bytes": 128 * 1024**2,
        },
        "purpose": ("Risk compositions from #348; separate from census outcomes."),
        "policy": ("No retries/filtering; seed739, equal job quotas; not a training mixture."),
        "source_hashes": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path("scripts/audit_generator348").glob("*.py")
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    for job in jobs:
        folder = out / "jobs" / job["id"]
        folder.mkdir(parents=True)
        (folder / "job.json").write_text(json.dumps(job, indent=2))
    print(json.dumps({"jobs": len(jobs), "requested": sum(len(j["tasks"]) for j in jobs)}))


if __name__ == "__main__":
    main()
