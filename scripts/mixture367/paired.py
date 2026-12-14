"""Paired pilot development evidence, independent of the D3 selection rule."""

import csv
import hashlib
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from evidence367 import cli, digest, name, number, record, require

TASKS = ("binary", "multiclass", "regression")
PANEL = (
    Path(__file__).resolve().parents[2] / "docs/verification/issue366/search/robust/tabarena.csv"
)
PIN = "47cf502c2ba141e790eb60e886c135d364d7a2492c2acb6b1c21e5f31f026bb0"


def panel():
    raw = PANEL.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PIN, "descriptor file changed")
    result = {}
    for fields in csv.DictReader(raw.decode().splitlines()):
        spec = {k: int(v) for k, v in fields.items()}
        if spec["predictors"] > 256:
            continue
        task = {2: "binary", 0: "regression"}.get(spec["classes"], "multiclass")
        total = 4096 if spec["rows"] >= 4096 else min(spec["rows"], 2560)
        context = 3072 if total == 4096 else total * 3 // 5
        result[spec["did"]] = dict(
            **spec,
            task=task,
            context=context,
            queries=total - context,
            metric="rmse" if task == "regression" else "brier",
        )
    return result


def skill(row):
    simple, tree, loss = (number(row[k]) for k in ("simple", "boosted_tree", "r0"))
    if simple <= tree:
        require(
            row["status"] == "NONPOSITIVE_DENOMINATOR" and row["skill"] is None, "invalid exclusion"
        )
        return None
    value = (simple - loss) / (simple - tree)
    require(
        row["status"] == "SCORED"
        and math.isfinite(value)
        and math.isclose(value, row["skill"], rel_tol=1e-12, abs_tol=1e-12),
        "incorrect Skill",
    )
    return value


def load(root, entry, arm, seed, specs, common, seen):
    doc, cost = (record(root, entry, k) for k in ("evaluation", "receipt"))
    run = name(doc["run_id"])
    checkpoint = digest(doc["checkpoint_sha256"])
    require(
        run not in seen
        and checkpoint not in seen
        and doc.get("arm", arm) == cost["arm"] == arm
        and cost["run_id"] == run
        and cost["status"] == "MEASURED",
        "duplicate or unmatched run",
    )
    seen.update([run, checkpoint])
    config = dict(doc["training_config"])
    require(
        doc["version"] == "tabarena-v0.1-dev-367-v1"
        and doc["descriptors_sha256"] == PIN
        and doc["training_seed"] == config.pop("seed") == seed
        and doc["seed"] == 367
        and (doc["step"], doc["tasks"], doc["examples"]) == (2500, 10000, 10240000),
        "pilot identity",
    )
    settings = (config, doc["model"], doc["target"], doc["device"])
    require(common.setdefault("settings", settings) == settings, "different settings")
    rows = {}
    for row in doc["datasets"]:
        did = row["did"]
        require(
            type(did) is int
            and did in specs
            and did not in rows
            and all(row[k] == v for k, v in specs[did].items()),
            "dataset identity",
        )
        signature = (
            digest(row["source_sha256"]),
            digest(row["split_sha256"]),
            row["missing"],
            row["simple"],
            row["boosted_tree"],
        )
        require(
            common.setdefault(did, signature) == signature, "different source, split or baseline"
        )
        rows[did] = dict(row, skill=skill(row))
    refused = {}
    for item in doc["refusals"]:
        did = item["did"]
        require(did not in rows and did not in refused, "duplicate refusal")
        refused[did] = name(item["reason"])
    require(set(rows) | set(refused) == set(specs), "incomplete panel ledger")
    by_task = defaultdict(list)
    for row in rows.values():
        if row["skill"] is not None:
            by_task[row["task"]].append(row["skill"])
    if refused or len(by_task) != 3:
        require(doc["status"] == "INCOMPLETE" and doc["primary"] is None, "unreported failure")
    else:
        mean = fmean(fmean(group) for group in by_task.values())
        require(
            doc["status"] == "SCORED" and math.isclose(mean, doc["primary"], abs_tol=1e-12),
            "incorrect primary",
        )
    receipt = dict(
        arm=arm,
        seed=seed,
        run_id=run,
        checkpoint_sha256=checkpoint,
        weights_sha256=digest(doc["weights_sha256"]),
        observed_usd=number(cost["observed_usd"]),
        status=doc["status"],
        refusals=doc["refusals"],
        evaluation_sha256=entry["evaluation_sha256"],
        receipt_sha256=entry["receipt_sha256"],
    )
    return rows, receipt


def bootstrap(pairs, seeds, draws, seed):
    """Resample clusters once per replicate, crossing them with the same sampled runs."""
    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in pairs:
        if row["skill_delta"] is not None:
            cells[row["source_family"]][row["task"]][row["seed"]].append(row["skill_delta"])
    strata = defaultdict(list)
    for source, tasks in sorted(cells.items()):
        strata[tuple(sorted(tasks))].append(source)
    rng = random.Random(seed)
    values = {key: [] for key in (*TASKS, "primary")}
    for i in range(draws + 1):
        chosen = rng.choices(seeds, k=len(seeds)) if i else seeds
        groups = defaultdict(list)
        for group in strata.values():
            for source in rng.choices(group, k=len(group)) if i else group:
                for task, runs in cells[source].items():
                    for train_seed in chosen:
                        groups[task].extend(runs[train_seed])
        for task in TASKS:
            values[task].append(fmean(groups[task]))
        values["primary"].append(fmean(values[t][-1] for t in TASKS))
    result = dict(
        source_families=len(cells),
        training_seeds=len(seeds),
        draws=draws,
        seed=seed,
        strata={"+".join(k): v for k, v in strata.items()},
        method="crossed" if len(seeds) > 1 else "source_only_fixed_seed",
        percentile_levels=[2.5, 97.5],
        single_source_strata=["+".join(k) for k, v in strata.items() if len(v) == 1],
    )
    for key, series in values.items():
        ordered = sorted(series[1:])
        bounds = [ordered[math.ceil(p * draws) - 1] for p in (0.025, 0.975)]
        result[key] = dict(mean=series[0], percentiles=bounds)
    return result


def analyze(root, plan):
    """Read paired #367 development evaluations and their measured cost receipts."""
    packet = record(root, plan, "packet")
    evidence_root = root / Path(plan["packet"]).parent
    specs = panel()
    sources = plan["sources"]
    require(set(sources) == {str(did) for did in specs}, "source map must cover panel")
    for source in sources.values():
        require(name(source).strip().lower() not in ("unknown", "unverified"), "unknown source")
    control, candidate = name(plan["control"]), name(plan["candidate"])
    require(control != candidate and "S1" in packet, "invalid comparison")
    draws, seed = plan["draws"], plan["seed"]
    require(
        type(draws) is int and 100 <= draws <= 20000 and type(seed) is int, "bootstrap controls"
    )
    pairs, runs, unmatched, summaries = [], [], [], []
    common, seen, aliases = {}, set(), {}
    for phase, train_seed in (("S1", 36701), ("S2", 36702)):
        if phase not in packet:
            continue
        records = {}
        for arm in (control, candidate):
            if arm in packet[phase]:
                records[arm], receipt = load(
                    evidence_root, packet[phase][arm], arm, train_seed, specs, common, seen
                )
                for did, row in records[arm].items():
                    group = sources[str(did)]
                    require(
                        aliases.setdefault(row["source_sha256"], group) == group,
                        "same source assigned to different families",
                    )
                runs.append(receipt)
        if len(records) != 2:
            unmatched.append(dict(seed=train_seed, available=list(records)))
            continue
        groups = defaultdict(list)
        for did, spec in specs.items():
            a, b = (records[arm].get(did) for arm in (control, candidate))
            if a is None or b is None:
                continue
            delta = None if a["skill"] is None else b["skill"] - a["skill"]
            if delta is not None:
                groups[spec["task"]].append(delta)
            pairs.append(
                dict(
                    **spec,
                    seed=train_seed,
                    source_family=sources[str(did)],
                    split_sha256=a["split_sha256"],
                    source_sha256=a["source_sha256"],
                    status=a["status"],
                    missing=a["missing"],
                    simple=a["simple"],
                    boosted_tree=a["boosted_tree"],
                    control_loss=a["r0"],
                    candidate_loss=b["r0"],
                    loss_delta=b["r0"] - a["r0"],
                    control_skill=a["skill"],
                    candidate_skill=b["skill"],
                    skill_delta=delta,
                )
            )
        means = {t: fmean(v) for t, v in groups.items()}
        summaries.append(
            dict(
                seed=train_seed,
                scored=sum(map(len, groups.values())),
                by_task=means,
                primary=fmean(means.values()) if len(means) == 3 else None,
            )
        )
    complete = (
        bool(summaries)
        and summaries[0]["seed"] == 36701
        and all(r["status"] == "SCORED" for r in runs)
    )
    uncertainty = None
    if complete:
        uncertainty = bootstrap(pairs, [s["seed"] for s in summaries], draws, seed)
    return dict(
        status="DESCRIPTIVE" if complete else "INCOMPLETE",
        control=control,
        candidate=candidate,
        packet_sha256=plan["packet_sha256"],
        scope="development_only",
        runs=runs,
        unmatched=unmatched,
        seeds=summaries,
        pairs=pairs,
        uncertainty=uncertainty,
    )


if __name__ == "__main__":
    cli(analyze)
