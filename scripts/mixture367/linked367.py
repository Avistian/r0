"""Join the pilot publication to physical training records and the final arena score."""

from collections import Counter
from pathlib import Path

from evidence367 import checked, digest, name, number, parse, record, require
from substitute import fingerprint, inventory


def verify(packet, root, seeds, draws, *, fixture):
    entries = [("probe", None, packet["probe"])]
    for phase in seeds:
        for arm, entry in packet.get(phase, {}).items():
            require(arm in draws, "unknown arm")
            entries.append((phase, arm, entry))
    links = {}
    for phase, arm, entry in entries:
        if fixture:
            require(
                not ({"proof", "proof_sha256"} & entry.keys()),
                "linked records require experiment mode",
            )
            continue
        require("proof" in entry and "proof_sha256" in entry, "missing experiment proof")
        links[f"{phase}/{arm}" if arm else "probe"] = run_link(
            root, entry, arm, seeds.get(phase, 36701), draws
        )
    for key in ("run_id", "checkpoint_sha256"):
        require(len({r[key] for r in links.values()}) == len(links), "duplicate measured run")
    attempts = [a for r in links.values() for a in r["accounting"]["records"]]
    require(len(attempts) == len(set(attempts)), "duplicate charged attempt")
    settings = None
    for phase, link in links.items():
        require(
            link["settings"]["model"] == links["probe"]["settings"]["model"], "probe model mismatch"
        )
        if phase == "probe":
            continue
        if settings is None:
            settings = link["settings"]
        require(link["settings"] == settings, "mismatched training settings")
        if phase.startswith("S2/"):
            require(link["recipe"] == links["S1/" + link["arm"]]["recipe"], "changed S2 recipe")
    return links


def physical(out, measurement, source, rows):
    """Match every acknowledged slot, training step and resume to the same trace."""
    cursor = 0
    checkpoints = []
    config = None
    for i, attempt in enumerate(measurement["attempts"]):
        require(
            Path(name(attempt)).name == attempt and attempt not in (".", ".."),
            "invalid attempt path",
        )
        raw = checked(out, f"consumption-{i}/events.jsonl", measurement["consumption_sha256"][i])
        start = cursor
        pending = 0
        restored = False
        for line in raw.splitlines():
            event = parse(line)
            if event["event"] == "restored":
                require(
                    i > 0 and not restored and cursor == start == event["cursor"],
                    "wrong restored cursor",
                )
                restored = True
            elif event["event"] == "batch_consumed":
                require(
                    not pending and event["datasets"] == 4 and event["targets"] == 4096,
                    "invalid acknowledged batch",
                )
                pending = 4
            elif event["event"] == "consumed":
                require(
                    pending
                    and event["exposure"] == cursor
                    and event["targets"] == 1024
                    and event["task_id"] == event["key"] == rows[cursor]["identity"],
                    "physical consumption differs from published order",
                )
                cursor += 1
                pending -= 1
        require(cursor > start and not pending and restored == (i > 0), "incomplete consumption")
        trace = checked(
            out, f"training/attempts/{attempt}/trace.jsonl", measurement["trace_sha256"][i]
        )
        records = [parse(line) for line in trace.splitlines()]
        require(
            records
            and all(
                (r["run_id"], r["attempt_id"]) == (measurement["run_id"], attempt) for r in records
            ),
            "attempt identity mismatch",
        )
        first, last = records[0], records[-1]
        if config is None:
            config = first["config"]
        require(
            first["event"] == "attempt_started"
            and first["source_identity"] == source
            and first["config"] == config,
            "wrong source or configuration",
        )
        labels = [r for r in records if r["event"] == "pilot_attempt"]
        phase = "probe" if measurement["probe"] else "screen"
        require(
            len(labels) == 1
            and (labels[0]["arm"], labels[0]["seed"], labels[0]["phase"], labels[0]["batch"])
            == (measurement["arm"], measurement["seed"], phase, 4),
            "wrong pilot attempt",
        )
        resumes = [r for r in records if r["event"] == "resumed"]
        require(
            len(resumes) == int(i > 0)
            and (
                not i
                or (
                    resumes[0]["previous_attempt"] == measurement["attempts"][i - 1]
                    and resumes[0]["step"] == start // 4
                    and resumes[0]["sha256"] == checkpoints[-1][1]
                )
            ),
            "wrong resume provenance",
        )
        position = start
        for event in records:
            if event["event"] == "step":
                batch = [r["identity"] for r in rows[position : position + 4]]
                position += 4
                require(
                    event["task_ids"] == batch
                    and event["step"] * 4 == position == event["tasks"]
                    and event["examples"] == position * 1024,
                    "step disagrees with acknowledgements",
                )
            elif event["event"] == "checkpoint":
                require(event["step"] * 4 == position, "checkpoint at wrong cursor")
                checkpoints.append((event["step"], digest(event["sha256"]), attempt))
            elif event["event"] in ("update_failed", "checkpoint_fallback"):
                raise ValueError("unreconciled failure in completed attempt")
        require(
            position == cursor
            and checkpoints
            and checkpoints[-1][0] * 4 == cursor
            and last["event"] == "attempt_finished"
            and last["step"] * 4 == cursor
            and last["status"] == ("COMPLETED" if cursor == measurement["tasks"] else "INCOMPLETE"),
            "missing terminal checkpoint or attempt boundary",
        )
    require(cursor == measurement["tasks"], "wrong consumed count")
    return config, checkpoints


def retained(out, measurement, source, trace, config):
    from dataclasses import asdict, replace

    import torch

    from r0.modules import model, training

    expected = model.LearnerConfig.a100(scale="small", max_features=512)
    v2 = config["model"]["execution_profile"] == "a100-context-v2"
    if v2:
        expected = replace(expected, execution_profile="a100-context-v2")
        require(
            measurement.get("execution_profile") == expected.execution_profile
            and all(
                0 <= number(measurement["context_ratios"][task]) < 1
                for task in ("binary", "regression")
            ),
            "failed context checks",
        )
    steps = measurement["steps"]
    cadence = 200 if measurement["probe"] else 625
    required = dict(
        model=asdict(expected),
        device="cuda",
        seed=measurement["seed"],
        max_steps=steps,
        checkpoint_steps=cadence,
        learning_rate=0.001,
        learning_rate_schedule="linear-cooldown",
        weight_decay=0.01,
        clip_norm=1.0,
        overfit=False,
        log_every=measurement["log_every"],
    )
    if v2:
        required.update(
            learning_rate=0.0003,
            learning_rate_schedule="warmup-cosine",
            warmup_updates=20 if measurement["probe"] else 125,
            final_fraction=0.1,
            compile_fallback="eager",
        )
    require(
        all(config[k] == v for k, v in required.items())
        and config.get("shape_window", 32) == 32
        and config.get("stage_a_peak_gib") == measurement["stage_a_peak_gib"],
        "wrong pilot settings",
    )
    first = 0 if v2 and not measurement["probe"] else cadence
    require(
        [step for step, _, _ in trace] == list(range(first, steps + 1, cadence)),
        "missing checkpoint boundary",
    )
    folder = out / "training/checkpoints"
    for item, (step, pin, attempt) in zip(measurement["checkpoints"], trace, strict=True):
        path = folder / Path(item["path"]).name
        require(
            item["step"] == step
            and item["manifest_sha256"] == pin
            and path.resolve().parent == folder.resolve()
            and folder.resolve().is_relative_to(out.resolve()),
            "wrong checkpoint location or trace",
        )
        checked(path, "manifest.json", pin)
        state = training.load_checkpoint(path)
        require(
            state["config"] == config
            and state["run_id"] == measurement["run_id"]
            and state["attempt_id"] == attempt
            and state["steps"] == step
            and state["tasks"] == 4 * step
            and state["examples"] == 4096 * step
            and state["source"] == dict(identity=source, cursor=4 * step)
            and state["environment"]["device"] == "cuda"
            and "A100" in state["environment"]["device_name"],
            "checkpoint provenance mismatch",
        )
        if step == steps:
            learner = model.TinyLearner(expected, rng=torch.Generator().manual_seed(config["seed"]))
            learner.load_state_dict(state["model"], strict=True)
            require(
                model.weight_fingerprint(learner) == measurement["weights"], "changed final weights"
            )
        del state


def query_digest(root, proof, arena):
    import hashlib
    import json

    if "query_evidence" not in arena:
        require("queries" not in proof, "unexpected private evidence")
        return None
    report = dict(arena)
    binding = report.pop("query_evidence")
    evidence = parse(checked(root, proof["queries"], binding["sha256"]))
    encoded = json.dumps(
        report, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()
    require(
        binding["version"] == evidence["version"] == "tabarena-367-queries-v1"
        and binding["queries"] == sum(r["queries"] for r in report["datasets"])
        and evidence["result_sha256"] == hashlib.sha256(encoded).hexdigest()
        and all(
            evidence[k] == report[k]
            for k in (
                "training_seed",
                "step",
                "run_id",
                "checkpoint_sha256",
                "weights_sha256",
                "arm",
            )
        ),
        "unmatched private query evidence",
    )
    return binding["sha256"]


def run_link(root, entry, arm, seed, draws):
    import math

    from pilot_costs import reconcile

    proof = record(root, entry, "proof")
    require(proof["kind"] == "experiment", "expected experiment proof")
    cost = record(root, entry, "receipt")
    m = record(root, proof, "measurement")
    probe = arm is None
    if probe:
        arm = cost["arm"]
        require(arm in draws and cost["seconds"] == m["seconds"], "unmatched probe timer or arm")
    require(
        m["status"] == "COMPLETED"
        and m["arm"] == arm == cost["arm"]
        and m["seed"] == seed
        and m["run_id"] == name(cost["run_id"])
        and m["probe"] is probe
        and m["steps"] == (200 if probe else 2500)
        and m["batch_datasets"] == 4
        and m["tasks"] == 4 * m["steps"]
        and m["examples"] == 1024 * m["tasks"]
        and m["launch_authorized"] is False
        and m["precision"] == "bf16"
        and m["optimizer"] == "AdamW",
        "unmatched pilot measurement",
    )
    require(
        number(m["seconds"]) > 0
        and math.isclose(number(m["tables_per_second"]), m["tasks"] / m["seconds"])
        and number(m["wait_fraction"]) <= 1
        and number(m["peak_gib"]) > 0
        and math.isclose(number(m["mfu"]), number(m["training_tflops"]) / 312),
        "invalid throughput measurements",
    )
    if not probe:
        arena = record(root, entry, "evaluation")
        require(
            arena.get("arm", arm) == arm
            and arena["checkpoint_sha256"] == m["checkpoints"][-1]["manifest_sha256"]
            and arena["weights_sha256"] == m["weights"]
            and arena["run_id"] == m["run_id"]
            and (arena["training_seed"], arena["step"], arena["tasks"], arena["examples"])
            == (m["seed"], m["steps"], m["tasks"], m["examples"]),
            "arena is not the measured final checkpoint",
        )
    queries = None if probe else query_digest(root, proof, arena)
    attempts = m["attempts"]
    require(
        type(attempts) is list
        and 0
        < len(attempts)
        == len(set(attempts))
        == len(m["trace_sha256"])
        == len(m["consumption_sha256"]),
        "missing or duplicate attempt",
    )
    published = record(root, proof, "published")
    audit = record(root, proof, "audit")
    blocks = 14 if arm == "native" else 20 if arm == "equal-weight" else 10
    require(
        published["arm"] == arm == audit["arm"]
        and published["seed"] == seed
        and published["window"] == 32
        and published["tasks"] == 10000
        and published["attempts"] == blocks * draws[arm]
        and len(published["blocks"]) == blocks
        and all(
            (b["rows"], b["context"], b["arm"], b["recipe"], b["status"], b["attempts"])
            == (4096, 3072, arm, published["recipe"], "READY", draws[arm])
            for b in published["blocks"]
        )
        and m["publication"] == audit["publication"] == proof["published_sha256"]
        and m["audit_sha256"] == proof["audit_sha256"]
        and audit["status"] == "PACKED"
        and m["schedule"] == published["schedule"],
        "unmatched publication or packing audit",
    )
    rows, _, _ = inventory(root, {k: proof[k] for k in ("published", "published_sha256")})
    require(audit["widths"] == Counter(str(r["active"]) for r in rows), "wrong audited widths")
    source = fingerprint(dict(manifest=published["identity"], passes=1, batch_datasets=4))
    out = (root / proof["measurement"]).resolve().parent
    config, checkpoints = physical(out, m, source, rows)
    retained(out, m, source, checkpoints, config)
    if not probe:
        require(
            arena["model"] == config["model"]
            and all(config[k] == v for k, v in arena["training_config"].items()),
            "arena settings mismatch",
        )
    accounting = reconcile(root, proof, cost, m, config)
    return dict(
        proof_sha256=entry["proof_sha256"],
        publication=m["publication"],
        arm=arm,
        recipe=published["recipe"],
        schedule=m["schedule"],
        measurement_sha256=proof["measurement_sha256"],
        audit_sha256=m["audit_sha256"],
        checkpoint_sha256=checkpoints[-1][1],
        weights_sha256=m["weights"],
        query_sha256=queries,
        run_id=m["run_id"],
        seed=seed,
        consumed=m["tasks"],
        query_targets=m["examples"],
        consumed_families=dict(Counter(r["family"] for r in rows[: m["tasks"]])),
        attempts=attempts,
        accounting=accounting,
        settings={
            k: config.get(k)
            for k in (
                "model",
                "stage",
                "stage_a_peak_gib",
                "shape_window",
                "microbatch",
                "compile_fallback",
            )
        },
    )
