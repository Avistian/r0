"""Audit failed A100 receipts separately from completed trials and arithmetic controls."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

from graph_supply import capability, gpu_budget, modal_a100

from . import accelerator, receipt, regional, report
from .clocks import check


def partial(groups):
    steps = groups["update"]
    offered = groups["buffer"]
    (total,) = groups["case"]
    (final,) = groups["live"]
    ids = [r["gid"] for r in steps]
    slots = [slot for r in steps for slot in r["slots"]]
    check(
        final["status"] == "failed"
        and len(offered) > len(steps) > 0
        and len(set(ids)) == len(ids)
        and ids == [r["gid"] for r in offered[: len(ids)]]
        and all(r["count"] == len(r["slots"]) > 0 for r in steps)
        and len(slots) == len(set(slots)) < total["count"]
        and all(0 <= slot < total["count"] for slot in slots),
        "partial result",
    )
    return len(steps), len(slots), offered[len(steps)]["gid"]


def failures(root, out):
    out.mkdir(parents=True, exist_ok=False)
    regional.rejected(root / "gpu26", out)
    regional.rejected_pair(root / "gpu27", out)
    rows = []
    for num, phase, reason in (
        (13, "storage", "expected scalar type BFloat16 but found Float"),
        (26, "regional", "FailOnRecompileLimitHit: Hard failure due to fullgraph=True"),
        (27, "candidate", "resident input refused target_copy"),
        (32, "long60", "FailOnRecompileLimitHit: Hard failure due to fullgraph=True"),
        (35, "holdC2", "invalid compact episode dictionary index"),
    ):
        info, events, _ = receipt.packet(
            root / f"gpu{num}", phase, gpu_budget, modal_a100.PAYLOAD, expected_exit=1
        )
        log = (root / f"gpu{num}.log").read_bytes()
        check(reason.encode() in log and info["app"].encode() in log, "failure log")
        groups = defaultdict(list)
        for event in events:
            groups[event["section"]].append(event)
        completed = 0
        if num == 13:
            check(
                len(groups["resident"]) == 1 and not groups["precision"],
                "interrupted precision test",
            )
        if num == 32:
            measured, completed, gid = partial(groups)
            check((measured, completed, gid) == (124, 618, 124), "incomplete 60k schedule")
        if num == 35:
            measured, completed, _ = partial(groups)
            (failure,) = groups["failure"]
            check(
                (measured, completed, failure["gid"], failure["slots"]) == (44, 5675, 71, [28067])
                and reason in failure["reason"],
                "History schema failure",
            )
        rows.append(
            dict(
                status="REJECT",
                reason=reason,
                live_tables=completed,
                log_sha256=hashlib.sha256(log).hexdigest(),
                **info,
            )
        )
    report._write(out, "rejected", rows)


def controls(records, host, addresses):
    configs = capability.protocols(host)
    check([r["mode"] for r in records] == list(configs), "protocol list")
    result = {}
    for record in records:
        mode = record["mode"]
        check(record["config"] == configs[mode], "protocol configuration")
        if record["status"] != "complete":
            check(record["status"] in ("timeout", "error") and record["reason"], "diagnostic exit")
            result[mode] = None
            continue
        check(record["capability"] == (host if mode == "native" else "AVX2"), "CPU capability")
        result[mode] = capability.review(record["events"], addresses)
    return result


def _prior(root, addresses, out):
    history = {}
    selected = {}
    for folder in ("gpu25", "gpu29"):
        info, groups = accelerator.load(root / folder)
        isa = info["isa"]
        proposed = groups["attempt"]
        selected[isa] = {r["slot"]: r for r in proposed if r["status"] == "accepted"}
        history[isa] = {r["address"]: r for r in proposed}
        check(
            len(selected[isa]) == 10000 and len(history[isa]) == len(proposed),
            "historical inventory",
        )
    a, b = selected["AVX2"], selected["AVX512"]
    check(a.keys() == b.keys(), "historical slot keys")
    before = history["AVX2"]
    after = history["AVX512"]
    names = ("slot", "rows", "width", "group", "classes", "attempt")
    check(
        all(all(before[k][n] == after[k][n] for n in names) for k in before.keys() & after.keys()),
        "address replay",
    )
    changes = []
    for group in sorted({r["group"] for r in a.values()}):
        slots = [s for s in a if a[s]["group"] == group]
        shared = [k for k in before.keys() & after.keys() if before[k]["group"] == group]
        paired = [k for k in shared if "origin" not in before[k] and "origin" not in after[k]]
        changes.append(
            dict(
                group=group,
                slots=len(slots),
                changed_address=sum(a[s]["address"] != b[s]["address"] for s in slots),
                compared_fresh=len(paired),
                changed_fresh=sum(before[k]["status"] != after[k]["status"] for k in paired),
            )
        )
    report._write(out, "admission-drift", changes)
    check(
        all(
            k in before
            and k in after
            and before[k]["status"] != after[k]["status"]
            and "origin" not in before[k]
            and "origin" not in after[k]
            for k in addresses[:-1]
        ),
        "reference choices",
    )
    expected = {
        isa: [rows[k].get("reason", rows[k]["status"]) for k in addresses[:-1]]
        for isa, rows in history.items()
    }
    # The last case is a separate full-width target-copy disagreement.
    a_info, a_groups = accelerator.load(root / "gpu28")
    b_info, b_events, _ = receipt.packet(
        root / "gpu27", "candidate", gpu_budget, modal_a100.PAYLOAD, expected_exit=1
    )
    (item,) = a_groups["admission"]
    (alias,) = (r for r in b_events if r.get("address") == addresses[-1])
    check(
        a_info["isa"] == "AVX2"
        and b_info["isa"] == "AVX512"
        and item["address"] == addresses[-1]
        and item["passed"]
        and item["identical"]
        and item["after"]["reason"] is None
        and alias["reason"] == "target_copy",
        "reference full-width control",
    )
    expected["AVX2"].append("accepted")
    expected["AVX512"].append(alias["reason"])
    return expected


def arithmetic(root, out, trials):
    out.mkdir(parents=True, exist_ok=False)
    addresses = [job.address for job, _ in capability.inputs()]
    expected = _prior(root, addresses, out)
    summary = []
    panels = []
    decisions = []
    for trial in trials:
        info, groups = accelerator.load(root / trial)
        isa = info["isa"]
        cases = controls(groups["arithmetic"], isa, addresses)
        for record in groups["arithmetic"]:
            mode = record["mode"]
            rows = cases[mode]

            def matches(name, rows=rows):
                return (
                    sum(a["disposition"] == b for a, b in zip(rows, expected[name], strict=True))
                    if rows
                    else None
                )

            summary.append(
                dict(
                    phase=info["phase"],
                    host=isa,
                    mode=mode,
                    isa=record.get("capability"),
                    status=record["status"],
                    reason=record.get("reason"),
                    controls=len(rows or []),
                    seconds=record.get("seconds"),
                    match_avx2=matches("AVX2"),
                    match_avx512=matches("AVX512"),
                )
            )
            if rows:
                decisions.extend(
                    dict(
                        phase=info["phase"],
                        mode=mode,
                        address=r["address"],
                        disposition=r["disposition"],
                        active=r["active"],
                        sha256=r["digest"],
                    )
                    for r in rows
                )
                panels.append((info["phase"] + "/" + mode, rows))
    report._write(out, "cpu-controls", summary)
    for name in set(r["phase"] for r in decisions):
        report._write(out, "decisions-" + name, [r for r in decisions if r["phase"] == name])
    pairs = []
    for i, (left, a) in enumerate(panels):
        for right, b in panels[i + 1 :]:
            joined = list(zip(a, b, strict=True))
            accepted = [(x, y) for x, y in joined if x["digest"] and y["digest"]]
            pairs.append(
                dict(
                    left=left,
                    right=right,
                    compared=len(a),
                    changed_decision=sum(bool(x["digest"]) != bool(y["digest"]) for x, y in joined),
                    changed_reason=sum(x["disposition"] != y["disposition"] for x, y in joined),
                    both_accepted=len(accepted),
                    changed_bytes=sum(x["digest"] != y["digest"] for x, y in accepted),
                )
            )
    if pairs:
        report._write(out, "cpu-comparisons", pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--controls", nargs="+")
    args = p.parse_args()
    if args.controls:
        arithmetic(args.root, args.out, args.controls)
    else:
        failures(args.root, args.out)
