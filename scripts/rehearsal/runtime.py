"""One live learner with deferred CPU reviews and separately gated stage transitions."""

import json
import shutil
import time
from pathlib import Path
from statistics import fmean

import torch
from graph_supply import (
    a100,
    checkpoint_store,
    deferred,
    demand,
    on_track,
    paired_session,
    review_rules,
    session_inventory,
    stability,
    stage_checkpoint,
    variable_gpu,
)

from . import content, plan
from . import progress as logs

STORAGE = Path("/results")
WORK = Path("/tmp/rehearse")


def check_baseline(item, path, sha, scope):
    if on_track.file_digest(path) != sha:
        raise ValueError("changed review file")
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    if (
        snapshot["step"] != 0
        or snapshot["weights"] != item["weights"]
        or snapshot["weights"] != on_track.fingerprint(snapshot["states"])
    ):
        raise ValueError("different stage entry weights")
    review_rules.validate(item["scores"], scope)
    return dict(sha256=sha, scores=item["scores"])


def cached(root, path, sha, scope):
    return check_baseline(json.loads((root / (scope + ".json")).read_text()), path, sha, scope)


def ask_host(item, deadline):
    """The isolated subprocess has no credential. The parent bridges a narrow mailbox."""
    req = WORK / "request.json"
    out = WORK / "reply.json"
    if req.exists() or out.exists():
        raise ValueError("unfinished previous request")
    on_track._commit(req, item)
    while not out.exists():
        if time.monotonic() > deadline:
            raise TimeoutError("operator handoff missed the deadline")
        time.sleep(0.25)
    result = json.loads(out.read_bytes())
    out.unlink()
    return result


def reviewed(root, stage, state, *, approval=None, recipe=plan):
    """Validate both specialists and the development scores before any transfer."""
    session_inventory.check_completion(state, recipe.Layout(), recipe.inventory(stage))
    if stage_checkpoint._pair_progress(state["identity"], state["heads"]) != (
        state["step"],
        state["cursor"],
    ):
        raise ValueError("incorrect parent counts")
    marker = state["journal"]["validation"]
    offline = marker["version"] == deferred.VERSION
    if approval is not None and not offline:
        raise ValueError("synchronous reviews cannot initialize deferred training")
    for name, spec in state["identity"].items():
        head = state["heads"][name]
        if (
            spec["profile"] != recipe.PROFILE
            or spec["optimizer"] != recipe.OPTIMIZER
            or spec["plan"]["version"] != recipe.VERSION
            or spec["plan"]["validation_panel"]
            != (deferred.VERSION if offline else on_track.VERSION)
            or spec["plan"]["stage"] != stage
            or head["tables"] != head["validated_tables"]
            or not head["reference"]
        ):
            raise ValueError("unapproved rehearsal specialist")
    if offline:
        sha = checkpoint_store.latest(root)[1]["sha256"]
        deferred.approved(
            state, sha, approval if approval is not None else deferred.read(root, sha)
        )
        return
    on_track.verify(
        marker,
        stage,
        state["step"],
        final_states={key: entry["model"] for key, entry in state["heads"].items()},
    )
    index = json.loads((root / "reviews" / "index.json").read_bytes())
    if index.get("rejected") or index["history"] != marker["history"]:
        raise stability.Stop("inconsistent decision on parent checkpoint")


def predecessors(storage, stage, cursor, parents, *, approvals=None, recipe=plan):
    """Fresh optimizers at boundaries. Restore all clocks within a stage."""
    need = "ABC"[: "ABC".index(stage) + int(bool(cursor))]
    required = set(need) if recipe.PRODUCTION else set(need) - {stage}
    if (approvals is not None or recipe.PRODUCTION) and (
        not isinstance(approvals, dict)
        or set(approvals) != required
        or not all(isinstance(item, dict) for item in approvals.values())
    ):
        raise ValueError("missing or unexpected off-worker approval")
    if len(parents) != len(need):
        raise ValueError("missing parent checkpoint")
    seen = content.Unique()
    parent = None
    for s, sha in zip(need, parents, strict=True):
        root = storage / s
        if checkpoint_store.latest(root)[1]["sha256"] != sha:
            raise ValueError("stale parent checksum")
        state = checkpoint_store._load(root, previous=False)
        if recipe.PRODUCTION:
            recipe.check_resume(s, state)
        if approvals is not None:
            deferred.guard(root)
            if deferred.pending(state)["complete"] != (s != stage):
                raise ValueError("unexpected deferred training boundary")
        if s != stage:
            reviewed(
                root, s, state, approval=None if approvals is None else approvals[s], recipe=recipe
            )
        elif state["cursor"] != cursor:
            raise ValueError("stale parent cursor")
        elif recipe.PRODUCTION:
            deferred.approved(state, sha, approvals[s], final=False)
        for keys in content.committed(root, state["journal"], state["cursor"]):
            seen._insert(keys)
        parent = state
    if len(seen.seen) != sum(recipe.COUNTS[: "ABC".index(stage)]) + cursor:
        raise ValueError("unexpected parent unique count")
    return seen, parent


def write_initial(windows, path):
    """Serialize only freshly initialized tensors. CPU RNG kernels can vary by host."""
    stage_checkpoint._fresh(windows)
    states = {name: windows[key].trainer.net.state_dict() for key, name in on_track.HEADS.items()}
    on_track._commit(path, states)
    return on_track.fingerprint(states)


def load_initial(windows, path, sha, weights):
    stage_checkpoint._fresh(windows)
    if on_track.file_digest(path) != sha:
        raise ValueError("unapproved initial digest")
    states = torch.load(path, map_location="cpu", weights_only=True)
    if set(states) != set(on_track.HEADS.values()) or on_track.fingerprint(states) != weights:
        raise ValueError("different initial weights")
    for key, name in on_track.HEADS.items():
        windows[key].trainer.net.load_state_dict(states[name], strict=True)


def prepare(packet, device, recipe=plan):
    stage, cursor = packet["stage"], packet["cursor"]
    if not isinstance(packet["approvals"], dict):
        raise ValueError("off-worker approval packet required")
    unique, parent = predecessors(
        STORAGE, stage, cursor, packet["parents"], approvals=packet["approvals"], recipe=recipe
    )
    rows = recipe.inventory(stage)
    plans, windows = recipe.create(stage, rows, device)
    folder = (STORAGE if recipe.PRODUCTION else WORK) / stage
    if cursor and recipe.PRODUCTION:
        if parent["journal"]["bytes"] != packet["parent_bytes"]:
            raise ValueError("unapproved journal prefix")
    elif cursor:
        shutil.copytree(STORAGE / stage, folder)
    elif (STORAGE / stage / "latest.json").exists():
        raise ValueError("refusing to overwrite an existing stage")
    elif stage != "A" and recipe.PRODUCTION:
        from pretrain import plan as production_plan

        previous = "ABC"["ABC".index(stage) - 1]
        stage_checkpoint.advance_pair(
            STORAGE / previous,
            windows,
            source_digest=packet["parents"][-1],
            evidence=stability.Evidence(**packet["evidence"]),
            layout=recipe.Layout(),
            inventory=recipe.inventory(previous),
            approval=packet["approvals"][previous],
            metered=production_plan.metered(packet),
        )
    elif stage != "A":
        for key, name in on_track.HEADS.items():
            t = windows[key].trainer
            t.net.load_state_dict(parent["heads"][name]["model"], strict=True)
            t.review_required = True
            t.campaign_layout = recipe.Layout()
    else:
        load_initial(
            windows,
            Path("/packet/initial.pt"),
            packet["initial"],
            packet["initial_weights"],
        )
    return folder, rows, plans, windows, unique


def publish(root, dest):
    """Copy the committed state first. Switch the remote index last."""
    dest.mkdir(exist_ok=True, parents=True)
    old = dest / "latest.json"
    snapshots = sorted((root / "reviews").glob("*.pt"))
    manifest = json.loads((root / "latest.json").read_bytes())
    copies = []
    for entry in manifest.values():
        if entry:
            path = root / entry["name"]
            if path.parent != root or on_track.file_digest(path) != entry["sha256"]:
                raise ValueError("invalid generation before publication")
            copies.append(path)
    for p in (
        *copies,
        root / "events.jsonl",
        *snapshots,
        root / "reviews" / "index.json",
        root / "latest.json",
    ):
        target = dest / p.relative_to(root)
        target.parent.mkdir(exist_ok=True)
        if (
            (p in snapshots or p in copies)
            and target.is_file()
            and on_track.file_digest(p) == on_track.file_digest(target)
        ):
            continue
        temp = target.with_suffix(".pending")
        shutil.copyfile(p, temp)
        if on_track.file_digest(p) != on_track.file_digest(temp):
            raise ValueError("checkpoint copy failed")
        temp.replace(target)
    active = {v["name"] for v in json.loads(old.read_bytes()).values() if v}
    for path in dest.glob("stage-*.pt"):
        if path.name not in active:
            path.unlink()
    for path in (dest / "reviews").glob("review-*.pt"):
        if not (root / "reviews" / path.name).exists():
            path.unlink()


def quarantine(job, windows, stage, cursor):
    """Preserve finite weights for diagnosis only. A stop cannot produce a resume index."""
    states = {
        on_track.HEADS[key]: {
            name: tensor.detach().cpu() for name, tensor in w.trainer.net.state_dict().items()
        }
        for key, w in windows.items()
    }
    checkpoint_store._check_finite(states)
    summary = dict(
        stage=stage,
        cursor=cursor,
        step=sum(w.step for w in windows.values()),
        applied={on_track.HEADS[k]: w.tables for k, w in windows.items()},
        pending={on_track.HEADS[k]: w.pending for k, w in windows.items()},
        weights=on_track.fingerprint(states),
    )
    path = job / "stopped.pt"
    on_track._commit(path, dict(**summary, states=states))
    on_track._commit(job / "stopped.json", dict(**summary, sha256=on_track.file_digest(path)))


def progress(stage, cursor, applied, recipe=plan):
    """Report the global learner count, excluding refused and prefetched inputs."""
    index = "ABC".index(stage)
    if not 0 <= applied <= cursor <= recipe.COUNTS[index]:
        raise ValueError("invalid rehearsal progress")
    offset = sum(recipe.COUNTS[:index])
    total = sum(recipe.COUNTS)
    return (
        f" processed_tables={offset + cursor}/{total}"
        f" progress_pct={100 * (offset + cursor) / total:.2f}"
        f" optimizer_tables={offset + applied}"
    )


def check_peak(shape, stats):
    if not 0 < stats["peak_gib"] <= 72:
        batch, rows, width = shape
        raise stability.Stop(
            f"peak exceeded 72 GiB shape={rows}x{width} batch={batch} "
            f"peak_gib={stats['peak_gib']:.3f} reserved_gib={stats['reserved_gib']:.3f}"
        )


class Session(paired_session.Session):
    def __init__(self, packet, prepared, pages, recipe=plan, *, committed=None):
        folder, rows, plans, windows, _ = prepared
        self.recipe = recipe
        self.packet = packet
        self.committed = committed
        self.pages = pages
        super().__init__(
            folder,
            windows,
            plans,
            inventory=rows,
            layout=recipe.Layout(),
            defer_reviews=True,
            resume_run=bool(packet["cursor"]),
            resume_approval=packet["approvals"].get(packet["stage"]) if recipe.PRODUCTION else None,
        )
        if self.cursor != packet["cursor"]:
            raise ValueError("restored a different rehearsal prefix")

    def _halt(self, exc):
        super()._halt(exc)
        if isinstance(exc, stability.Stop):
            try:
                quarantine(STORAGE / self.packet["job"], self.windows, self.stage, self.cursor)
            except Exception as diagnostic:
                # The original stop remains the failure reported by the supervisor.
                print(f"stage=diagnosis unavailable={type(diagnostic).__name__}", flush=True)

    def _log(self, section, **result):
        if section == "update":
            torch.cuda.current_stream().synchronize()
            self.model_s = time.monotonic() - self.started
            result.update(
                features=self.keys,
                model_s=self.model_s,
                query_stats=self.query_stats,
                **a100.memory(),
            )
            check_peak(self.shape, result)
        elif section == "synthetic":
            history = self.monitor.marker["synthetic"]
            baseline = fmean((history[0] if history else result)["scores"].values())
            step = sum(w.step for w in self.windows.values())
            print(logs.validation(self.stage, step, result, baseline), flush=True)
            if not self.recipe.PRODUCTION:
                # The historical HTML meter consumes this event as well.
                note = dict(scores=result["scores"], alerts=result["alerts"])
                print(
                    f"stage={self.stage} cursor={self.cursor} section=synthetic "
                    f"event={json.dumps(note, allow_nan=False)}",
                    flush=True,
                )
        elif section == "review_pending":
            print(
                f"stage=validation source=development phase={self.stage} step={result['step']} "
                f"status=queued location=offline exit={result['complete']} "
                f"sha256={result['sha256']}",
                flush=True,
            )
        else:
            print(
                f"stage={self.stage} cursor={self.cursor} section={section} "
                f"event={json.dumps(result, allow_nan=False)[:450]}",
                flush=True,
            )
        super()._log(section, **result)

    def add(self, batch, *, source, **kwargs):
        self.shape = tuple(batch.values.shape)
        self.keys, self.query_stats = self.pages.pending.pop(source.gid)
        if len(self.keys) != len(batch.values):
            raise ValueError("missing feature identifiers")
        torch.cuda.reset_peak_memory_stats()
        self.started = time.monotonic()
        if "pressure" in self.packet.get("adaptive", {}):
            kwargs["report_tables"] = True
        result = super().add(batch, source=source, **kwargs)
        applied = sum(w.tables for w in self.windows.values())
        suffix = progress(self.stage, self.cursor, applied, self.recipe)
        current = logs.current(self.windows, result, self.monitor.marker["synthetic"])
        if self.recipe.BOUNDED and result["stepped"]:
            suffix += f" applied_lr={current['lr']}"
        return dict(
            **result,
            model_s=self.model_s,
            progress_suffix=suffix,
            progress=current,
            compact_log=self.recipe.PRODUCTION,
        )

    def boundary(self, expected, *, end=False):
        super().boundary(expected, end=True)
        if not self.recipe.PRODUCTION:
            publish(self.root, STORAGE / self.stage)
        if ask_host(dict(op="commit", cursor=self.cursor), self.packet["stop_at"]) != self.cursor:
            raise ValueError("missing committed checkpoint")
        if self.committed is not None:
            self.committed(self.cursor)
        print(
            f"stage=checkpoint stage_name={self.stage} committed={self.cursor}"
            + progress(self.stage, self.cursor, self.cursor, self.recipe),
            flush=True,
        )


def metrics(rows, series, profile=plan.PROFILE):
    """Use measured optimizer time including synchronization, excluding checks and saves."""
    active = sum(r["model_s"] for r in rows)
    wait = sum(r["wait_s"] for r in rows)
    queue = sum(r["input_s"] for r in rows)
    raw = variable_gpu.summarize(
        rows,
        rows[0]["finished"] - rows[0]["train_s"] - rows[0]["wait_s"],
        case=series.cases[0],
        groups=series.groups,
        profile=profile,
    )
    work = raw["flops"] / demand.PEAK
    if profile == "paper":
        # Time writing checkpoints must never make the learner wait gate pass.
        raw.update(
            segment_wait_fraction=raw["wait_fraction"],
            wait_fraction=wait / (active + wait),
            wait_passed=wait / (active + wait) < 0.05,
        )
    return dict(
        **raw,
        model_s=active,
        wait=wait / (active + wait),
        queue_s=queue,
        queue_fraction=queue / (active + wait),
        input_events_100ms=sum(r["input_s"] >= 0.1 for r in rows),
        max_input_s=max(r["input_s"] for r in rows),
        learner_mfu=work / (active + wait),
        compute_mfu=work / active,
        reserved_gib=max(r.get("reserved_gib", 0) for r in rows),
    )
