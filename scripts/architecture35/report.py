"""Reconcile the paired #35 cells. Only anonymous numeric evidence leaves the run folder."""

import argparse
import json
import tempfile
from pathlib import Path

from . import (
    audit,
    budget,
    confirm,
    continuation,
    continuity,
    costs,
    diagnostics,
    draw,
    evaluate,
    evidence,
    frozen,
    plots,
    rank,
    train,
    watch,
)


def order(jobs, horizon):
    """Trace a single terminal checkpoint backwards through hashes and exact update cursors."""
    candidates = [job for job in jobs if job[3] == horizon and job[5] == 0]
    if len(candidates) != 1:
        raise ValueError("missing or ambiguous terminal result")
    chain = []
    while True:
        folder, start, previous, end, _, _ = candidates[0]
        if not 0 <= start < end or bool(start) != bool(previous):
            raise ValueError("invalid checkpoint range")
        chain.append(folder)
        if not start:
            return chain[::-1]
        candidates = [job for job in jobs if job[3] == start and job[4] == previous]
        if len(candidates) != 1:
            raise ValueError("missing or ambiguous previous checkpoint")


def segments(cloud, survey, recipe, ledger):
    jobs = []
    for path in cloud.glob("*/reservation.json"):
        reservation = audit.read(path)
        packet = reservation["packet"]
        folder = path.parent
        if (
            packet.get("survey") != survey["app"]
            or packet.get("recipe") != recipe.record()
            or not (folder / "result.json").exists()
        ):
            continue
        if reservation not in ledger:
            raise ValueError("unaccounted job")
        result = audit.read(folder / "result.json")
        if "state.pt" in result["files"] and "step" in result:
            jobs.append(
                (
                    folder,
                    packet["start"],
                    packet["resume"],
                    result["step"],
                    result["files"]["state.pt"],
                    result["exit_code"],
                )
            )
    return order(jobs, recipe.steps)


def runs(root, survey, ledger):
    extend = survey.get("extend", False)
    meta = frozen.verify(root / "prepared", extend=extend)
    if frozen.sha(root / "prepared/ranks.bin") != survey["data"]:
        raise ValueError("unmatched data archive")
    all_cells, controls = {}, {}
    for arm, seed in evidence.keys(survey["profile"]):
        recipe = train.Recipe.qualified(arm, seed, survey)
        paths = segments(root / "cloud", survey, recipe, ledger)
        all_cells[arm, seed] = audit.cell(paths, recipe, meta, survey)
        if recipe.method != "original":
            start = evaluate.load(recipe, paths[0], 0)
            if extend:
                from r0.modules import model

                if model.weight_fingerprint(start) != continuation.PARENTS[arm, seed][1]:
                    raise ValueError("unmatched opening weights")
            elif arm == rank.CONTROL:
                controls[seed] = start.state_dict()
            else:
                confirm.match_start(controls[seed], start.state_dict())
    return all_cells


def training(cells):
    records = []
    for (arm, seed), cell in cells.items():
        control = cells[rank.CONTROL, seed]
        duration = cell["worker_seconds"]
        records.append(
            dict(
                arm=arm,
                seed=seed,
                steps=cell["updates"],
                views=cell["updates"] * frozen.BATCH,
                **cell["counts"],
                calls=len(cell["calls"]),
                gpu="|".join(cell["devices"]),
                forward_flops=cell["forward_flops"],
                train_s=cell["seconds"],
                worker_s=duration,
                tables_s=cell["tables_s"],
                peak_gib=cell["peak_gib"],
                mfu=cell["mfu"],
                flags=" ".join(evidence.flags(cell["mfu"], control["mfu"])),
                modeled_compute_usd=duration * float(budget.COST),
            )
        )
    return records


def evaluations(base, label, step, *, profile="small"):
    dirs = {key: base / f"{label}-{key[0]}-{key[1]}-{step}" for key in evidence.keys(profile)}
    reports = {key: audit.read(folder / "metrics.json") for key, folder in dirs.items()}
    files = {key: folder / "queries.json" for key, folder in dirs.items()}
    return reports, files


def snapshots(reports, files, step):
    rows = []
    for (arm, seed), item in reports.items():
        times = item["predict_and_score_s"]
        if len(times) != 48 or not all(0 < t < float("inf") for t in times):
            raise ValueError("invalid development timings")
        rows.append(
            dict(
                arm=arm,
                seed=seed,
                step=step,
                fingerprint=item["model"]["fingerprint"],
                queries_sha256=item["private_sha256"],
                scores_sha256=frozen.sha(files[arm, seed].with_name("metrics.json")),
                prediction_and_score_s=sum(times),
            )
        )
    return rows


def results(out, root, survey, cells, tables):
    step = survey["steps"]
    extend = survey.get("extend", False)
    profile = survey["profile"]
    arms = train.arms(profile)
    method = survey["method"]
    checks = [r["confirmation"] for r in cells.values() if r["confirmation"]]
    evidence.write_json(out / "confirmation.json", checks)
    if method != "original" and not rank.ready(
        checks, method, profile=profile, steps=step, extend=extend
    ):
        raise ValueError("stability failed. No comparison released")
    if method == "original":
        print("Original recipe excluded after label intervention. Reporting diagnostics only.")
    label = survey["profile"] if method == "original" else f"{survey['profile']}-{method}"
    if checks:
        local = []
        for check in checks:
            arm, seed = check["arm"], check["seed"]
            cpu = audit.read(root / "confirm" / f"{label}-{arm}-{seed}.json")
            confirm.check(
                check, cpu, cells[arm, seed]["fingerprints"][step], survey["data"], profile=profile
            )
            local.append(cpu)
        evidence.write_json(out / "cpu-confirmation.json", local)
    progress = {}
    identities = []
    variation = []
    minority = []
    for checkpoint in (0, step // 2, step):
        reports, files = evaluations(root / "eval", label, checkpoint, profile=profile)
        rows, values = rank.matched(reports, survey, cells, step=checkpoint)
        if extend and not checkpoint:
            evidence.write_json(out / "continuity.json", continuity.match(reports, files))
        evidence.write_errors(out / f"errors-{checkpoint}.csv", reports, profile=profile)
        tasks = [r["task"] for r in rows]
        progress[str(checkpoint)] = {
            arm: rank.estimate(tasks, values[arm], profile=profile)["overall"] for arm in arms
        }
        identities.extend(snapshots(reports, files, checkpoint))
        final = checkpoint == step
        if final and extend:
            evidence.write_csv(out / "identities.csv", identities)
            watch.release(root / "validation" / "fast", out, extend=True)
            watch.preflight(endpoint=out)
            continuity.verify(out)
        ranking = (
            rank.summarize(
                rows,
                values,
                survey["peaks"],
                checks=checks,
                method=method,
                profile=profile,
                steps=step,
                extend=extend,
            )
            if final and method != "original"
            else None
        )
        diagnostics_data = diagnostics.describe(reports, files, tables, values, ranking)
        variation.extend(dict(step=checkpoint, **r) for r in diagnostics_data["spread"])
        minority.extend(dict(step=checkpoint, **r) for r in diagnostics_data["minority"])
        if ranking:
            evidence.write_json(out / "decision.json", ranking)
            total = step + (continuation.PARENT_STEPS if extend else 0)
            (out / "effects.svg").write_text(plots.effects(ranking, steps=total))
            evidence.write_json(out / "curves.json", diagnostics_data["curves"])
            plots.render(out, diagnostics_data["curves"])
            evidence.write_json(out / "traces.json", diagnostics_data["traces"])
            evidence.write_json(
                out / "metrics.json", {arm: evidence.metrics(arm, reports) for arm in arms}
            )
        print(f"verified {len(files) * len(rows)} raw query sets at step {checkpoint}", flush=True)
    evidence.write_json(out / "progress.json", progress)
    if not extend:
        evidence.write_csv(out / "identities.csv", identities)
    evidence.write_csv(out / "spread.csv", variation)
    evidence.write_csv(out / "minority.csv", minority)


def qualification(out, folder):
    survey = audit.survey(folder)
    if survey.get("extend"):
        _, _, events = audit.receipt(folder)
        evidence.write_json(
            out / "boundaries.json", [e for e in events if e["stage"] == "boundary"]
        )
    evidence.write_json(out / "survey.json", survey)
    evidence.write_csv(out / "hardware.csv", evidence.hardware(survey))
    return survey


def build(root, folder, ledgers, tables, out):
    """Expose a decision only after every check and independent replay succeeds."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        release = Path(temp) / "release"
        result = _build(root, folder, ledgers, tables, release)
        release.rename(out)
        return result


def _build(root, folder, ledgers, tables, out):
    import torch

    torch.set_num_threads(1)
    booking = audit.read(folder / "reservation.json")
    filename = budget.ledger(booking["packet"]["profile"])
    ledger = [json.loads(row) for row in (ledgers / filename).read_text().splitlines()]
    costs.entries(root, ledger, extend=booking["packet"].get("extend", False))
    if booking not in ledger:
        raise ValueError("unaccounted hardware survey")
    out.mkdir(parents=True, exist_ok=False)
    survey = qualification(out, folder)
    if survey.get("extend"):
        draw.release(root, out)
    if not survey["steps"]:
        print("No qualifying training horizon. Only hardware results are available.")
        return
    if survey["profile"] == "medium":
        evidence.verify_method(survey, None)
    elif survey["method"] != "original":
        paths = [
            path.parent
            for path in (root / "cloud").glob("*/app.json")
            if audit.read(path)["id"] == survey["pilot"]
        ]
        if len(paths) != 1:
            raise ValueError("missing or duplicate stability pilot")
        proof = audit.pilot(paths[0])
        evidence.verify_method(survey, proof)
        evidence.write_json(out / "pilot.json", proof)
    cells = runs(root, survey, ledger)
    if survey.get("extend"):
        for (arm, seed), run in cells.items():
            evidence.write_json(out / f"probes-{arm}-{seed}.json", run["probes"])
    if survey["profile"] == "medium":
        evidence.write_json(
            out / "interim.json", [row for cell in cells.values() for row in cell["interim"]]
        )
    evidence.write_csv(out / "training.csv", training(cells))
    evidence.write_csv(
        out / "losses.csv",
        [
            dict(arm=arm, seed=seed, **window)
            for (arm, seed), cell in cells.items()
            for window in cell["curve"]
        ],
    )
    results(out, root, survey, cells, tables)
    if survey["method"] != "original":
        return evidence.replay(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    release = commands.add_parser("build")
    for key in ("root", "survey", "ledgers", "tables", "out"):
        release.add_argument("--" + key, type=Path, required=True)
    commands.add_parser("verify").add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        result = build(args.root, args.survey, args.ledgers, args.tables, args.out)
    else:
        result = evidence.replay(args.folder)
    if result:
        scores, decision = result
        print(
            json.dumps(
                dict(
                    progress=scores,
                    eligible=decision["eligible"],
                    retain=decision["within_one_point"],
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
