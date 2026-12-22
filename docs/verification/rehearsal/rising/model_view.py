"""Separate full-model memory observations, shape replay and price scenarios."""

import csv
import hashlib
import io
import math
from pathlib import Path

from model_capacity import first_stage, parameters, scenario
from released_view import table
from stage_prices import coverage

PRIOR = Path(__file__).resolve().parents[2] / "graph-supply"
FILES = {
    "gate-live": "f5e6f0ae3f7f528037996e0e911431c48487a668b59f4f67ae1ca548d75036f9",
    "linked-summary": "2d01eb09fb5e4e9c9c63d5d5fab0abecfe4624d205c16b2ca2d2321a49ab6fd4",
    "variable": "73f65dd8e6d602e96e6e8319cff501b6176333a3b982599997b70b05cf4ee618",
}


def archived(folder):
    def read(stem):
        raw = (folder / (stem + ".csv")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != FILES[stem]:
            raise ValueError("unverified A100 comparison")
        return list(csv.DictReader(io.StringIO(raw.decode())))

    bounds = read("gate-live")
    variable = read("linked-summary") + read("variable")
    old = []
    for phase in ("linked", "long25", "long60"):
        [trial] = [r for r in variable if r["phase"] == phase]
        old.append(trial)
    return list(zip(bounds, old, strict=True))


def stage(s, plan, dimensions, timing, inv, cost, mfu):
    before = plan["original_groups"]
    after = plan["new_groups"]
    parts = plan["split_groups"]
    if (
        any(q["stage"] != s for q in (dimensions, timing, inv, cost))
        or any(plan["tables"] != int(q["tables"]) for q in (dimensions, timing, inv))
        or any(plan[k] != int(dimensions[k]) for k in ("cells", "rows"))
        or plan["classification"] + int(inv["regression"]) != plan["tables"]
        or not 1 <= before == int(timing["microbatches"]) <= after <= plan["tables"]
        or not 0 <= parts <= min(before, after - before)
        or (parts == 0) != (after == before)
        or not 0 <= plan["checkpointed"] <= after
        or not 0 < plan["max_estimate"] <= 72
        or not math.isclose(plan["paper_work"], float(cost["paper_flops"]), rel_tol=0.001)
    ):
        raise ValueError("capacity replay differs from the measured workload")
    return scenario(cost, plan, mfu)


def reprice(costs, trial):
    """Replace active pace only, keeping the worker rate and the original review schedule."""
    return [
        dict(
            row,
            active_usd=q["active"],
            active_s=q["active"] * float(row["active_s"]) / float(row["active_usd"]),
            budgeted_worker_usd=q["plus_overhead"],
        )
        for row, q in zip(costs, trial, strict=True)
    ]


def hurdles(arm, price, trials, ratio):
    for budget in (900, 1250):
        for fraction in (1, 0.9):
            limit = fraction * budget
            row = [arm.title(), f"${budget:,}", f"${limit:,.0f}"]
            r = first_stage(price, trials, ratio, limit)
            if r is None:
                yield [*row, *(["Pending"] * 5)]
                continue
            exhausted = r["required"] is None
            yield [
                *row,
                f"${r['fixed']:,.2f}",
                "No room" if exhausted else f"{r['required']:.1f}",
                "No room" if exhausted else f"{r['mfu']:.2%}",
                f"{r['capacity']:.1f}",
                f"{r['target30']:.1f}",
            ]


def section(data, packets, folder=PRIOR):
    sizes = parameters()
    profiles = []
    for profile, label in (("medium", "Rehearsal"), ("paper", "Larger")):
        pair = sizes[profile]
        profiles.append(
            [
                label,
                *[f"{pair[t]:,}" for t in ("classification", "regression")],
                f"{sum(pair.values()):,}",
            ]
        )
    scale = sum(sizes["paper"].values()) / sum(sizes["medium"].values())
    old = archived(folder)
    history = []
    pace = {}
    for full, variable in old:
        s = full["stage"]
        if variable["stage"] != s or int(full["batch"]) != 2:
            raise ValueError("inconsistent earlier qualification")
        pace[s] = float(variable["mfu_pct"]) / 100
        history.append(
            [
                s,
                f"{int(full['rows']):,} × 512",
                f"{float(full['peak_gib']):.2f}",
                f"{float(full['mfu_pct']):.2f}%",
                f"{int(variable['tables']):,}",
                f"{pace[s]:.2%}",
            ]
        )
    proposed = []
    estimates = []
    minimums = []
    alternatives = {}
    for arm, packet in zip(("control", "rising"), packets, strict=True):
        arm_data = data[arm]
        if (
            packet["arm"] != arm
            or packet["profiles"] != sizes
            or packet["version"] != arm_data["summary"]["version"]
        ):
            raise ValueError("changed model or rehearsal")
        costs = [r for r in data["costs"] if r["arm"] == arm]
        out = []
        for i, s in enumerate("ABC"):
            plan = packet["stages"][s]
            args = [arm_data[k][i] for k in ("dimensions", "timings", "inventory")]
            out.append(stage(s, plan, *args, costs[i], pace[s]))
            proposed.append(
                [
                    arm.title() + " · " + s,
                    *[
                        f"{plan[k]:,}"
                        for k in ("original_groups", "split_groups", "new_groups", "checkpointed")
                    ],
                    f"{plan['max_estimate']:.2f}",
                ]
            )
        active = sum(r["active"] for r in out)
        worker = sum(r["plus_overhead"] for r in out)
        ratio = arm_data["charges"]["ratio"]
        alternatives[arm] = coverage(reprice(costs, out), arm_data["dimensions"], ratio)
        minimums.extend(hurdles(arm, costs[0], out, ratio))

        def estimate(usable, ratio=ratio, worker=worker):
            return "Pending" if ratio is None else f"${worker * ratio / usable:,.2f}"

        estimates.append(
            [arm.title(), f"${active:,.2f}", f"${worker:,.2f}", estimate(1), estimate(0.9)]
        )
    models = ["Model pair", "Classifier", "Regressor", "Total weights"]
    measured = ["Stage", "Shape", "Peak GiB", "MFU", "Variable tables", "Variable MFU"]
    shapes = ["Plan", "Original batches", "Split", "New total", "Recomputed", "Est. peak GiB"]
    bills = ["Plan", "Active", "Worker", "Est. bill", "Budget with 10% held back"]
    rates = [
        "Plan",
        "Budget",
        "Spend up to",
        "Fixed cost",
        "Min A tables/s",
        "Min A MFU",
        "Ideal supply/s",
        "Tables/s at 30%",
    ]
    panel = f"""<details id="upgrade"><summary>Could we train a bigger model on this A100?</summary>
<p>Both networks reside on the GPU. Every table trains one of the two.
The next configured pair has {scale:.2f} times as many parameters.</p>
{table(models, profiles)}
<p>After one CPU update per specialist on toy batches, the weights, packed
copies, gradients and Muon momentum occupied 0.210 GiB for the rehearsal
pair and 0.774 GiB for the larger one. At 60,000 × 512, one BF16 tensor
with two tables and one vector per cell grows from 9.16 GiB at width 80
to 14.65 GiB at width 128. These calculations leave out the rest of the
activations and temporary buffers. The GPU measurements below include them.</p>
<h3>Measured memory at batch size two</h3>
<p>Earlier tests ran the larger pair together on one A100 80 GB with fused AdamW,
BF16 and activation checkpointing. The first four columns show the training
boundaries. The final two show separate variable-shape trials.</p>
{table(measured, history)}
<h3>What would have to change?</h3>
<p>Replay both shape lists on CPU. Keep the row count, width, specialist and
every table. Split each batch that exceeds the larger model’s estimated capacity.
Use tiled recomputation where the planner requires it. Count the resulting
microbatches. This calculation says nothing about whether an actual Muon
run will stay within the memory limit.</p>
{table(shapes, proposed)}
<h3>50M tables at the earlier variable-shape rates</h3>
<p>Use the larger network’s operation counts and the last column of the measured
table. In each stage, charge at least the rehearsal’s ideal CPU supply time.
Add the smaller model’s overhead and apply its observed billing factor.
The last column leaves a tenth of the total budget available for surprises.</p>
{table(bills, estimates)}
<h3>How fast would stage A have to run?</h3>
<p>Keep the estimated cost of B and C plus all A overhead fixed. Find how
many active seconds remain for A. Divide A's table count and useful work
by those seconds to find the required input rate and active MFU. The second
row for each budget leaves 10% unspent. “No room” means the fixed costs
already use the available budget.</p>
{table(rates, minimums)}
<p>Compare the required rate to ideal CPU supply for those same shapes.
If the requirement exceeds supply, speeding up the learner alone cannot
close the gap. The last column shows the separate goal of 30% active MFU.
A run could meet the budget while missing that target.</p>
<p class="caption">These estimates reuse earlier rates. The trials had different
task mixes, CPU allocations, batching and optimizer settings. A larger learner
could take longer to compile, validate or save. Measure the combined setup
before training. Neither the largest feasible network nor its learning quality
has been established.</p></details>"""
    return panel, alternatives


def review_timing(data, rows):
    """Use the last worker call for timeout checks and all three exits for the price change."""
    from review_capacity import headroom, summarize

    estimates = summarize(rows)
    names = [
        "Review cap",
        "Small forward (s)",
        "Large forward (s)",
        "Ratio",
        "Larger peak RSS (GiB)",
    ]
    summary = []
    for s, cap in zip("ABC", ("4,096", "10,000", "60,000"), strict=True):
        item = estimates[s]
        peak = max(r["peak_kib"] for r in rows if r["case"][0] == s and r["case"][-1] == "paper")
        summary.append(
            [
                cap,
                f"{item['medium']:,.2f}",
                f"{item['paper']:,.2f}",
                f"{item['factor']:.2f}×",
                f"{peak / 2**20:.2f}",
            ]
        )
    labels = [
        "Schedule",
        "Final call limit (s)",
        "Observed C review (s)",
        "Break-even ratio",
        "Repriced final call (s)",
        "Seconds left",
        "At 12,000 s",
        "Added cost, A + B + C",
    ]
    limits = []
    for arm in ("control", "rising"):
        endpoint = data[arm]["final_call"]
        limit = int(endpoint["timeout"])
        last = float(endpoint["worker_seconds"])
        factor = data[arm]["charges"]["ratio"]
        costs = [r for r in data["costs"] if r["arm"] == arm]
        final = data[arm]["reviews"][-1]
        review = float(final["worker_seconds"])
        if (
            final["stage"] != final["scope"]
            or final["stage"] != "C"
            or int(final["tables"]) != 1_000_000
            or [r["stage"] for r in costs] != list("ABC")
            or float(costs[-1]["exit_s"]) != review
        ):
            raise ValueError("unmatched C review clock")
        q = headroom(last, review, limit, estimates["C"]["factor"])
        other = headroom(last, review, 12000, estimates["C"]["factor"])
        overhead = sum(
            float(c["exit_s"])
            * (estimates[c["stage"]]["factor"] - 1)
            * float(c["active_usd"])
            / float(c["active_s"])
            for c in costs
        )
        limits.append(
            [
                arm.title(),
                f"{limit:,}",
                f"{review:,.0f}",
                f"{q['slowdown_limit']:.2f}×",
                f"{q['required']:,.0f}",
                f"{q['room']:+,.0f}",
                f"{other['room']:+,.0f}",
                f"${overhead * factor:,.2f}" if factor is not None else "Pending",
            ]
        )
    return f"""<details id="review-time">
<summary>Why move reviews off the A100 worker?</summary>
<p>Both rehearsals held the remote worker until the local reviewer returned a decision.
Measure CPU inference on synthetic inputs with 128 queries and four threads.
At the longest context, use 60,000 labels with 10 and 170 predictors
for classification, plus 53,812 labels and 9 predictors for regression.
Use the same widths at shorter caps. Time one forward per shape and profile,
alternating which model goes first. Sum the three times at each cap.</p>
{table(names, summary)}
<p>RSS measures local process memory, including both networks. Prepared tensors
omit file reads and feature preparation. This timing sample uses untrained
weights and supplies no validation scores.</p>
<p>As a stress test, multiply each observed exit wait by the ratio above.
Leave every other second in the last C call fixed. Reserve 55 seconds for
returning evidence and the child's 35-second safety margin. Negative time
left means the projected call overruns the limit. The second limit is the
maximum permitted by this launcher.</p>
{table(labels, limits)}
<p class="caption">The final column shows the incremental bill across all three
exits if they finish, using the observed billing factor. It is separate from
the main projection. A full review includes 96 splits of different sizes.
In a future run, release the worker before scoring. A slow CPU review then
delays the stage decision while the saved checkpoint remains available.</p></details>"""
