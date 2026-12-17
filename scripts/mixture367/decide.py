"""Reconcile local #367 pilot evidence. Never contacts a provider or launches a job."""

import argparse
import csv
import hashlib
import json
import math
import re
import zipfile
from decimal import Decimal
from pathlib import Path

DRAWS = {
    "native": 1200,
    "history": 2400,
    "nine-wide": 1200,
    "equal-weight": 1152,
}
SEEDS = {"S1": 36701, "S2": 36702}
CAP = Decimal("65")
TASKS = ("binary", "multiclass", "regression")
BAND = Decimal("0.01")
PANEL = (
    Path(__file__).resolve().parents[2] / "docs/verification/issue366/search/robust/tabarena.csv"
)
DESCRIPTORS = "47cf502c2ba141e790eb60e886c135d364d7a2492c2acb6b1c21e5f31f026bb0"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def number(value, *, positive=False):
    require(type(value) in (int, float), "expected a numeric measurement")
    amount = Decimal(str(value))
    require(amount.is_finite() and (amount > 0 if positive else amount >= 0), "invalid measurement")
    return amount


def identity(value):
    require(type(value) is str and re.fullmatch("[a-f0-9]{64}", value), "invalid SHA-256")
    return value


def unique(pairs):
    doc = dict(pairs)
    require(len(pairs) == len(doc), "duplicate JSON key")
    return doc


def check_score(reported, computed):
    require(
        type(reported) in (float, int)
        and math.isclose(reported, float(computed), rel_tol=1e-12, abs_tol=1e-12),
        "reported skill differs from losses",
    )


def scores(doc, panel):
    require(
        doc["descriptors_sha256"] == DESCRIPTORS
        and doc["seed"] == 367
        and doc["version"] == "tabarena-v0.1-dev-367-v1",
        "unexpected evaluation panel",
    )
    require(doc["status"] == "SCORED" and doc["refusals"] == [], "incomplete evaluation")
    datasets = doc["datasets"]
    require(
        len(datasets) == len(panel) == 48 and {r["did"] for r in datasets} == set(panel),
        "need every pinned dataset exactly once",
    )
    signature = {}
    groups = {task: [] for task in TASKS}
    for row in datasets:
        spec = panel[row["did"]]
        task = {0: "regression", 2: "binary"}.get(spec["classes"], "multiclass")
        rows = spec["rows"]
        count = 4096 if rows >= 4096 else min(rows, 2560)
        context = 3072 if count == 4096 else count * 3 // 5
        expected = dict(
            **spec,
            task=task,
            context=context,
            queries=count - context,
            metric="rmse" if task == "regression" else "brier",
        )
        require(
            all(row[k] == v for k, v in expected.items()) and type(row["missing"]) is bool,
            "unexpected evaluation dimensions or metric",
        )
        simple, tree, learner = (number(row[k]) for k in ("simple", "boosted_tree", "r0"))
        signature[row["did"]] = (
            identity(row["source_sha256"]),
            identity(row["split_sha256"]),
            row["missing"],
            simple,
            tree,
        )
        if simple <= tree:
            require(
                row["status"] == "NONPOSITIVE_DENOMINATOR" and row["skill"] is None,
                "invalid denominator exclusion",
            )
            continue
        require(row["status"] == "SCORED", "lost comparable dataset")
        # Match Step 0d float64 arithmetic before applying decimal decision thresholds.
        value = (float(simple) - float(learner)) / (float(simple) - float(tree))
        check_score(row["skill"], value)
        groups[task].append(Decimal(str(value)))
    means = {}
    for task, values in groups.items():
        summary = doc["slices"][task]
        require(values and summary["count"] == len(values), "incomplete task coverage")
        means[task] = sum(values) / len(values)
        check_score(summary["mean_skill"], means[task])
    means["primary"] = sum(means.values()) / 3
    check_score(doc["primary"], means["primary"])
    return means, (signature, doc["target"], doc["device"], doc["model"])


def evidence(root, entry, kind):
    path = (root / entry[kind]).resolve()
    require(path.is_relative_to(root.resolve()) and path.is_file(), "missing local evidence")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == entry[kind + "_sha256"], kind + " digest mismatch")
    doc = json.loads(raw, object_pairs_hook=unique)
    require(isinstance(doc, dict), "expected a JSON object")
    return doc


def read_runs(root, records, result):
    from dataclasses import asdict, replace

    from r0.modules.model import LearnerConfig

    raw = PANEL.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == DESCRIPTORS, "changed panel metadata")
    panel = {
        int(row["did"]): {k: int(v) for k, v in row.items()}
        for row in csv.DictReader(raw.decode().splitlines())
        if int(row["predictors"]) <= 256
    }
    model = LearnerConfig.a100(scale="small", max_features=512)
    common = None
    ids, checkpoints, receipts = set(), set(), {result["probe_receipt_sha256"]}
    outcomes = {}
    costs = {}
    for phase, entries in records.items():
        require(
            isinstance(entries, dict) and entries and set(entries) <= set(DRAWS),
            "each phase must map known arms to records",
        )
        outcomes[phase] = {}
        result[phase] = {}
        spent = Decimal(0)
        seed = SEEDS[phase]
        for arm, entry in entries.items():
            doc = evidence(root, entry, "evaluation")
            cost = evidence(root, entry, "receipt")
            require(cost["arm"] == arm and cost["status"] == "MEASURED", "unmatched measured cost")
            run_id = cost["run_id"]
            checkpoint = identity(doc["checkpoint_sha256"])
            identity(doc["weights_sha256"])
            receipt = identity(entry["receipt_sha256"])
            require(
                isinstance(run_id, str)
                and run_id.strip()
                and doc["run_id"] == run_id
                and run_id not in ids
                and checkpoint not in checkpoints
                and receipt not in receipts,
                "duplicate or mismatched run, checkpoint or cost record",
            )
            ids.add(run_id)
            checkpoints.add(checkpoint)
            receipts.add(receipt)
            amount = number(cost["observed_usd"], positive=True)
            spent += amount
            require(
                type(doc["training_seed"]) is int and doc["training_seed"] == seed,
                f"{phase} requires training seed {seed}",
            )
            cfg = doc["training_config"]
            expected = dict(
                seed=seed,
                max_steps=2500,
                learning_rate=0.001,
                weight_decay=0.01,
                clip_norm=1.0,
                learning_rate_schedule="linear-cooldown",
            )
            profile = model
            if doc["model"]["execution_profile"] == "a100-context-v2":
                profile = replace(model, execution_profile="a100-context-v2")
                expected.update(
                    learning_rate=0.0003,
                    learning_rate_schedule="warmup-cosine",
                    warmup_updates=125,
                    final_fraction=0.1,
                )
            require(
                all(cfg[k] == v for k, v in expected.items())
                and doc["step"] == 2500
                and doc["tasks"] == 10000
                and doc["examples"] == 10240000,
                "unmatched training budget",
            )
            learner = LearnerConfig(**doc["model"])
            require(
                learner.max_context >= 3072
                and learner.max_queries >= 1024
                and doc["model"]
                == asdict(
                    replace(
                        profile, max_context=learner.max_context, max_queries=learner.max_queries
                    )
                ),
                "wrong learner profile",
            )
            values, signature = scores(doc, panel)
            if common is None:
                common = signature
                result["scored_counts"] = {k: doc["slices"][k]["count"] for k in TASKS}
            require(common == signature, "unpaired tables, splits, baselines, learner or device")
            outcomes[phase][arm] = values
            result[phase][arm] = dict(
                evaluation_sha256=entry["evaluation_sha256"],
                receipt_sha256=receipt,
                run_id=run_id,
                observed_usd=float(amount),
                checkpoint_sha256=checkpoint,
                **{k: float(v) for k, v in values.items()},
            )
        result[phase + "_training_seed"] = seed
        result[phase + "_observed_usd"] = float(spent)
        costs[phase] = spent
    return outcomes, costs


def select(packet, root, result, observed, per_arm):
    screen = packet["S1"]
    require(set(screen) == set(DRAWS), "need all four screening arms")
    phases = {"S1": screen}
    if "S2" in packet:
        phases["S2"] = packet["S2"]
    outcomes, costs = read_runs(root, phases, result)
    total = observed + costs["S1"]
    result["observed_screen_with_probe_usd"] = float(total)
    if total > CAP:
        return dict(result, status="HOLD", reason="SCREEN_OVER_BUDGET")
    s1 = outcomes["S1"]
    native = s1["native"]
    eligible = []
    for arm, row in s1.items():
        delta = {k: row[k] - native[k] for k in row}
        result["S1"][arm]["delta"] = {k: float(v) for k, v in delta.items()}
        if delta["primary"] >= BAND and min(delta[k] for k in TASKS) >= -2 * BAND:
            eligible.append(arm)
    result["eligible"] = sorted(eligible)
    if not eligible:
        return dict(result, status="HOLD", reason="KEEP_NATIVE")
    leader = max(row["primary"] for row in s1.values())
    band = sorted(a for a in s1 if leader - s1[a]["primary"] <= BAND)
    contenders = set(band).intersection(eligible)
    if not contenders:
        return dict(result, status="HOLD", reason="INELIGIBLE_LEADER_REVIEW")
    if len(band) == 1:
        require("S2" not in packet and "s2_approval" not in packet, "unexpected tie-break")
        return dict(result, status="SELECTED", winner=band[0], reason="S1_LEAD")
    price = per_arm * len(band)
    frozen = {k: v for k, v in packet.items() if k not in ("S2", "s2_approval")}
    digest = hashlib.sha256(
        json.dumps(frozen, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    result.update(s2_required=band, estimated_s2_usd=float(price), screen_sha256=digest)
    if "S2" in packet:
        require(set(packet["S2"]) == set(band), "S2 must cover the entire tie band exactly")
    approval = packet.get("s2_approval")
    if approval is None:
        return dict(result, status="HOLD", reason="S2_NEEDS_SECOND_OK")
    require(
        approval["by"] == "Piotr"
        and approval["screen_sha256"] == digest
        and isinstance(approval["reference"], str)
        and approval["reference"].strip(),
        "need separate human approval for this screening result",
    )
    ceiling = number(approval["ceiling_usd"], positive=True)
    observed_s2 = costs.get("S2", 0)
    if max(observed_s2, price) > min(ceiling, CAP - total):
        return dict(result, status="HOLD", reason="S2_OVER_BUDGET")
    if "S2" not in packet:
        return dict(result, status="HOLD", reason="S2_RESULTS_REQUIRED")
    means = {a: (s1[a]["primary"] + outcomes["S2"][a]["primary"]) / 2 for a in band}
    result["means"] = {a: float(v) for a, v in means.items()}
    finalists = [a for a in contenders if max(means.values()) - means[a] <= BAND]
    if not finalists:
        return dict(result, status="HOLD", reason="INELIGIBLE_LEADER_REVIEW")
    minimum = min(packet["draws"][a] for a in finalists)
    fewest = sorted(a for a in finalists if packet["draws"][a] == minimum)
    if len(fewest) > 1:
        return dict(result, status="HOLD", reason="TIED_DRAWS", tied=fewest)
    return dict(
        result,
        status="SELECTED",
        reason="S2_MEAN" if len(finalists) == 1 else "FEWER_DRAWS",
        winner=fewest[0],
    )


def _calculate(packet, root):
    require(
        isinstance(packet, dict) and set(packet) <= {"probe", "draws", "S1", "S2", "s2_approval"},
        "unexpected packet fields",
    )
    probe = evidence(root, packet["probe"], "receipt")
    draws = packet["draws"]
    require(draws == DRAWS and all(type(n) is int for n in draws.values()), "changed draw counts")
    expected = dict(
        status="MEASURED",
        updates=200,
        batch_datasets=4,
        rows=4096,
        context_rows=3072,
        max_features=512,
    )
    require(all(probe[k] == v for k, v in expected.items()), "expected measured 200-update probe")
    require(
        isinstance(probe["rate_source"], str) and probe["rate_source"].strip(),
        "missing rate source",
    )
    seconds = number(probe["seconds"], positive=True)
    observed = number(probe["observed_usd"], positive=True)
    hourly = number(probe["usd_per_hour"], positive=True)
    speed = 800 / seconds
    per_arm = 10000 * seconds * hourly / (800 * 3600) + number(probe["extra_usd_per_run"])
    estimate = observed + len(DRAWS) * per_arm
    result = dict(
        status="PRICED",
        tables_per_second=float(speed),
        probe_receipt_sha256=identity(packet["probe"]["receipt_sha256"]),
        estimated_screen_with_probe_usd=float(estimate),
        observed_probe_usd=float(observed),
        available_per_arm_usd=float((CAP - observed) / len(DRAWS)),
        estimated_per_arm_usd=float(per_arm),
        screen_cap_usd=65,
        draws=draws,
        training_seeds=SEEDS,
    )
    if speed < 3:
        return dict(result, status="HOLD", reason="REPRICE_SLOW_PROBE")
    if estimate > CAP:
        return dict(result, status="HOLD", reason="SCREEN_OVER_BUDGET")
    if "S1" not in packet:
        require("S2" not in packet and "s2_approval" not in packet, "S2 requires S1")
        return result
    return select(packet, root, result, observed, per_arm)


def decision(packet, root, *, fixture=False):
    from linked367 import verify

    links = verify(packet, root, SEEDS, DRAWS, fixture=fixture)
    result = _calculate(packet, root)
    if fixture:
        return dict(status="FIXTURE_ONLY", simulation=result)
    return dict(result, kind="experiment", proofs=links)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument(
        "--fixture", action="store_true", help="Unlinked arithmetic simulation only"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.packet.read_bytes()
    try:
        result = decision(
            json.loads(raw, object_pairs_hook=unique), args.packet.parent, fixture=args.fixture
        )
        result.update(packet_sha256=hashlib.sha256(raw).hexdigest(), launch_authorized=False)
        output = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    except (
        ValueError,
        csv.Error,
        zipfile.BadZipFile,
        KeyError,
        TypeError,
        OSError,
        ArithmeticError,
        IndexError,
        AttributeError,
        RuntimeError,
    ) as error:
        result = dict(status="INVALID", reason=str(error), launch_authorized=False)
        output = json.dumps(result, indent=2)
    with args.out.open("x") as stream:
        print(output, file=stream)
    print(result["status"], result.get("reason", ""))
    if result["status"] == "INVALID":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
