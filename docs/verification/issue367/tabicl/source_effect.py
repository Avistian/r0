"""Paired source effects at fixed step counts on real development and synthetic tasks."""

import argparse
from pathlib import Path

import numpy as np
from compare_reference import digest, estimate, matched, official
from context_study import read
from encoding_study import bootstrap, save, skill
from mixture367 import modal_reference, typed_schedule
from panel_study import development
from paper_learning import SEEDS
from paper_panels import linked, measure
from scale_cpu import settings
from screen_readiness import paired_checks
from train_candidate import candidate_spec

DOC = Path(__file__).parent
STEPS = (5000, 10000)


def local(report, mix, letter, schedule, receipt=None):
    if mix in ("typed", "codes"):
        spec = candidate_spec(receipt, letter, codes=mix == "codes")
    else:
        spec = settings(mix, letter)
    points = report["checkpoints"]
    if (
        report["seed"] != SEEDS[letter]
        or report["spec"] != spec
        or report["schedule"] != schedule
        or report["parameters"] != 333921
        or report["diagnostic_only"] is not True
        or set(points) != {"0", "5000", "10000"}
        or len({v["fingerprint"] for v in points.values()}) != 3
    ):
        raise ValueError("unexpected local checkpoints")
    return dict(
        initial=points["0"]["fingerprint"],
        spec=spec,
        schedule=schedule,
        exports={s: points[str(s)]["fingerprint"] for s in STEPS},
    )


def paper(report, mix, letter, schedule):
    condition = f"v2-{mix}-{letter}"
    spec = modal_reference.spec(condition)
    exports = [r for r in report["reservations"] if r["planned"]]
    if (
        report["seed"] != SEEDS[letter]
        or report["schedule_sha256"] != schedule
        or report["condition"] != condition
        or report["steps"] != report["total_steps"]
        or report["total_steps"] != 10000
        or report["diagnostic_only"] is not True
        or [r["end"] for r in exports]
        != list(range(spec["segment_steps"], 10001, spec["segment_steps"]))
        or len({report["initial"], *(r["fingerprint"] for r in exports)}) != 1 + len(exports)
        or report["balanced_validation_sha256"] != typed_schedule.MONITORS["balanced_validation"]
    ):
        raise ValueError("unexpected paper-size checkpoints")
    return dict(
        initial=report["initial"],
        spec=spec,
        schedule=schedule,
        exports={r["end"]: r["fingerprint"] for r in exports if r["end"] in STEPS},
    )


def check_pair(typed, codes):
    """The schedule includes the observation choice. The table order must match exactly."""
    if (
        typed["schedule_sha256"] == codes["schedule_sha256"]
        or typed != dict(codes, schedule_sha256=typed["schedule_sha256"])
        or typed["diagnostic_only"] is not True
    ):
        raise ValueError("the observation policy must be the only schedule change")


def record(root, scale, mix, letter):
    label = f"{scale}-v2-{mix}-{letter}"
    receipt = None
    if mix in ("typed", "codes"):
        receipt = read(root / "typed-10000/receipt.json")
        plan = read(root / f"cpu-v2-{mix}-{letter}-inputs.json")
        if mix == "codes":
            check_pair(read(root / f"cpu-v2-typed-{letter}-inputs.json"), plan)
        if plan["seed"] != SEEDS[letter] or plan["coverage"] != receipt["accepted"]:
            raise ValueError("typed plan does not match the publication")
        schedule = plan["schedule_sha256"]
    else:
        plan = read(DOC / f"mixture-plans-{letter}.json")
        schedule = plan["schedules"][mix]["schedule"]
    if scale == "cpu":
        path = root / f"{label}-replay.json"
        info = local(read(path), mix, letter, schedule, receipt)
    else:
        path = root / f"{label}-learning-10000.json"
        info = paper(read(path), mix, letter, schedule)
        if mix == "typed" and info["spec"]["graph_index"] != receipt["index_sha256"]:
            raise ValueError("paper-size run used a different publication")
    return label, dict(info, report=digest(path))


def measure_pair(root, reference, scale, candidate, control):
    if control != "10000" and (control, scale, candidate) != ("codes", "cpu", "typed"):
        raise ValueError("codes are a matched control for the local typed model only")
    if reference["frozen_primary"] is not None:
        raise ValueError("development comparisons only")
    ref, raw, _ = official(root / "official" / "single", reference)
    controls = reference["rows"]
    reports = {}
    conditions = {}
    anchor = None
    initial = {}
    schedules = {}
    contrasts = {}
    effects = {}
    real = {}
    mechanism = {}
    for mix in (control, candidate):
        cases = {}
        scores = {}
        real[mix] = {step: [] for step in STEPS}
        mechanism[mix] = []
        for letter in SEEDS:
            label, run = record(root, scale, mix, letter)
            schedules[f"{mix}-{letter}"] = run["schedule"]
            if initial.setdefault(letter, run["initial"]) != run["initial"]:
                raise ValueError("different initial weights")
            reports[label] = dict(training=run["report"])
            cases[label] = (run["exports"][10000], run["schedule"])
            for step in STEPS:
                name = label if step == 10000 else f"{label}-step-{step}"
                rows, source = matched(root, name, reference, raw)
                data = read(root / f"{name}-dev.json")
                if (
                    source["weights"] != run["exports"][step]
                    or source["schedule"] != run["schedule"]
                    or data["spec"] != run["spec"]
                    or data.get("step", 10000) != step
                ):
                    raise ValueError("development report does not match checkpoint")
                scores[name] = development(rows, controls)
                reports[label][str(step)] = source["report_sha256"]
                real[mix][step].append(skill(rows, "dev", controls))
            path = root / f"{label}-panel.json"
            panel = read(path)
            rows = linked(panel, run["exports"][10000], "panel", anchor)
            if anchor is None:
                anchor = panel
            mechanism[mix].append(measure(rows, "loss"))
        check = paired_checks(root, reference, 10000, cases)
        conditions[mix] = dict(
            real=scores,
            ready=check["ready_for_pilot_screen"],
            checks=check["positive"],
            contrasts=check["contrasts"],
            panel=check["mechanisms"],
        )
        for label in cases:
            reports[label]["panel"] = check["reports"][label]["panel"]
            if reports[label]["10000"] != check["reports"][label]["development"]:
                raise ValueError("mismatched development report")
    if len(set(initial.values())) != 2:
        raise ValueError("expected two initializations")
    for step in STEPS:
        diff = np.stack(real[candidate][step]) - np.stack(real[control][step])
        effects[step] = diff
        result = estimate(ref, diff, by_task=True)
        for key in ("categorical", "numeric"):
            indices = [
                i
                for i, c in enumerate(controls)
                if bool(c["categorical"]) == (key == "categorical")
            ]
            if not indices:
                raise ValueError("need both feature slices")
            result[key] = dict(datasets=len(indices), per_seed=diff[:, indices].mean(1).tolist())
        contrasts[str(step)] = result
    delta = np.stack(mechanism[candidate]) - np.stack(mechanism[control])
    panel = bootstrap(anchor["rows"], delta, "panel")
    panel["family"] = {
        f: delta[:, [r["family"] == f for r in anchor["rows"]]].mean(1).tolist()
        for f in sorted({r["family"] for r in anchor["rows"]})
    }
    report = dict(
        split="development",
        diagnostic_only=True,
        frozen_primary=None,
        scale=scale,
        candidate=candidate,
        control=control,
        seeds=list(SEEDS.values()),
        conditions=conditions,
        reports=reports,
        development_effects=contrasts,
        independent_mechanisms=panel,
        mechanisms_sha256=anchor["panel_sha256"],
        development_sha256=reference["panel_sha256"],
    )
    return report, effects, schedules


def across_scales(rows, cpu, paper):
    """Keep predictions paired by dataset and seed through both subtractions."""
    if len(rows) != 48 or any(v.shape != (2, 48) or not np.isfinite(v).all() for v in (cpu, paper)):
        raise ValueError("need two matched seeds and all 48 development datasets")
    positive = (cpu > 0) & (paper > 0)
    negative = (cpu < 0) & (paper < 0)
    tie = (cpu == 0) | (paper == 0)
    same = positive | negative
    return dict(
        paper_minus_cpu=estimate(rows, paper - cpu, by_task=True),
        same_sign=same.sum(axis=1).tolist(),
        opposite_sign=(~(same | tie)).sum(axis=1).tolist(),
        ties_on_either_scale=tie.sum(axis=1).tolist(),
        same_direction_both_seeds=int((positive.all(0) | negative.all(0)).sum()),
    )


def paired(root, reference, scale, candidate, *, control="10000"):
    if scale in ("cpu", "paper"):
        return measure_pair(root, reference, scale, candidate, control)[0]
    if scale != "both" or control != "10000":
        raise ValueError("the codes control is unavailable across scales")
    cpu, small, schedules = measure_pair(root, reference, "cpu", candidate, control)
    paper, large, other = measure_pair(root, reference, "paper", candidate, control)
    shared = (
        "split",
        "diagnostic_only",
        "frozen_primary",
        "control",
        "candidate",
        "seeds",
        "mechanisms_sha256",
        "development_sha256",
    )
    if schedules != other or any(cpu[k] != paper[k] for k in shared):
        raise ValueError("different inputs for the two model sizes")
    return dict(
        **{k: cpu[k] for k in shared},
        scale="both",
        schedules=schedules,
        models={
            r["scale"]: dict(
                reports=r["reports"],
                control_ready=r["conditions"][control]["ready"],
                candidate_ready=r["conditions"][candidate]["ready"],
                effects={s: c["per_seed"] for s, c in r["development_effects"].items()},
            )
            for r in (cpu, paper)
        },
        comparisons={str(s): across_scales(reference["rows"], small[s], large[s]) for s in STEPS},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--scale", choices=["cpu", "paper", "both"], required=True)
    parser.add_argument("--control", choices=["10000", "codes"], default="10000")
    parser.add_argument("--candidate", choices=["native45", "history-nine", "typed"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(
        args.out,
        paired(args.root, read(args.reference), args.scale, args.candidate, control=args.control),
    )
