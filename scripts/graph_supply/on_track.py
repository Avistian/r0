"""Paired training monitor. Only synthetic questions and a snapshot handoff live here."""

import hashlib
import json
import os
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import torch

from . import fixed_probe, review_rules, stability

VERSION = "paired-validation-v1/" + review_rules.VERSION + "/" + fixed_probe.SEAL
HEADS = {True: "classification", False: "regression"}


def fingerprint(states):
    h = hashlib.sha256()
    for name in HEADS.values():
        for key, tensor in sorted(states[name].items()):
            h.update(f"{name}/{key}/{tuple(tensor.shape)}/{tensor.dtype}/".encode())
            h.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def file_digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("invalid review snapshot")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _commit(path, content):
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        new = Path(work) / path.name
        with new.open("xb") as f:
            if path.suffix == ".pt":
                torch.save(content, f)
            else:
                f.write(json.dumps(content, sort_keys=True, allow_nan=False).encode())
            f.flush()
            os.fsync(f.fileno())
        new.replace(path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _path(root, step):
    return root / f"review-{int(step):09}.pt"


def retained(history):
    return {r["step"] for r in history[-3:]} | {review_rules.trajectory(history)["best_step"]}


def verify(marker, stage, step, *, final_states=None, states=None, confirmations=None):
    """Check all due clocks before resuming or copying either specialist."""
    if marker.get("version") != VERSION or marker["stage"] != stage:
        raise ValueError("wrong validation identity")
    history = marker["history"]
    if (
        len(history) != 1 + step // review_rules.EVERY
        or review_rules.trajectory(history, stage=stage, confirmations=confirmations)["stop"]
    ):
        raise stability.Stop("incomplete or failed development checks")
    review_rules.validate(history[0]["entry"], stage)
    if (
        states is not None
        and history[-1]["step"] == step
        and history[-1]["weights"] != fingerprint(states)
    ):
        raise stability.Stop("fast review of different weights")
    last = marker.get("final")
    verify_synthetic(marker, step, bool(last))
    if last:
        decision = review_rules.boundary(history[0]["entry"], last["result"], stage)
        if decision["stop"] or last["step"] != step:
            raise stability.Stop("failed stage review")
        if states is not None and last["weights"] != fingerprint(states):
            raise stability.Stop("full review of different weights")
    if final_states is not None and (not last or last["weights"] != fingerprint(final_states)):
        raise stability.Stop("missing full review of these weights")


def verify_synthetic(marker, step, last):
    """Both validation modes share the same frozen panel and clock."""
    regular = list(range(0, step + 1, fixed_probe.EVERY))
    if last and regular[-1] != step:
        regular.append(step)
    if [r["step"] for r in marker["synthetic"]] != regular:
        raise ValueError("missing scheduled synthetic validation")
    for r in marker["synthetic"]:
        if (
            r["panel"] != fixed_probe.SEAL
            or set(r["scores"]) != set(fixed_probe.TASKS)
            or any(not -1 <= v <= 1 for v in r["scores"].values())
        ):
            raise ValueError("invalid synthetic history")
        baseline = marker["synthetic"][0]["scores"]
        if any(v < baseline[k] - fixed_probe.TOLERANCE for k, v in r["scores"].items()):
            raise stability.Stop("failed synthetic validation in history")


class Monitor:
    """The reviewer receives a frozen copy, never a training model, optimizer or RNG."""

    def __init__(self, root, stage, reviewer, emit, *, parent=None, step=0):
        self.root = root / "reviews"
        self.root.mkdir(exist_ok=True)
        self.index = self.root / "index.json"
        if not callable(reviewer) or self.root.is_symlink() or self.index.is_symlink():
            raise ValueError("invalid local review handoff")
        self.stage = stage
        self.review = reviewer
        self.emit = emit
        self.marker = dict(version=VERSION, stage=stage, history=[], synthetic=[])
        self.retained = []
        if parent is not None:
            marker = parent.get("validation", {})
            verify(marker, stage, step)
            self.marker = marker
            releases = json.loads(self.index.read_text())
            self.retained = releases["history"]
            if (
                self.retained[: len(marker["history"])] != marker["history"]
                or review_rules.trajectory(self.retained)["stop"]
                or releases.get("rejected")
                or releases.get("decision") != review_rules.trajectory(self.retained)
            ):
                raise stability.Stop("divergent or stopped validation history")
            active = retained(self.retained)
            for record in self.retained:
                if (
                    record["step"] in active
                    and file_digest(_path(self.root, record["step"])) != record["sha256"]
                ):
                    raise ValueError("changed retained development snapshot")
        elif any(self.root.iterdir()):
            raise ValueError("unexpected previous validation files")

    def snapshot(self, step, heads, weights):
        path = _path(self.root, step)
        _commit(
            path,
            dict(
                configs={HEADS[k]: asdict(net.config) for k, net in heads.items()},
                states={HEADS[k]: net.state_dict() for k, net in heads.items()},
                stage=self.stage,
                step=step,
                weights=weights,
            ),
        )
        return path, file_digest(path)

    def evaluate(self, path, sha, scope):
        started = time.monotonic()
        result = self.review(path, sha, scope)
        if (
            set(result) != {"sha256", "scores"}
            or result["sha256"] != sha
            or file_digest(path) != sha
        ):
            raise ValueError("mismatched local review")
        scores = result["scores"]
        review_rules.validate(scores, scope)
        self.emit(
            "development",
            scope=scope,
            seconds=time.monotonic() - started,
            sha256=sha,
            scores=scores,
        )
        return scores

    def synthetic(self, step, heads, windows):
        report = fixed_probe.assess(heads)
        scores = fixed_probe.verify(report)
        history = self.marker["synthetic"]
        alerts = fixed_probe.alarms(report, history[0]["scores"]) if history else []
        self.emit("synthetic", scores=scores, alerts=alerts, **report)
        if alerts:
            raise stability.Stop("retention regression on frozen panel")
        history.append(dict(step=step, panel=report["panel"], scores=scores))
        for key, w in windows.items():
            w.trainer.validated_tables = w.tables
            if step == 0:
                w.trainer.reference = {
                    k: v for k, v in scores.items() if (k != "regression") == key
                }

    def fast(self, step, heads, weights):
        history = self.marker["history"]
        if len(history) < len(self.retained):
            # A crash can leave reviewed weights beyond the last recoverable batch.
            old = self.retained[len(history)]
            if (old["step"], old["weights"]) != (step, weights):
                raise ValueError("replayed development weights changed")
            history.append(old)
            return
        path, sha = self.snapshot(step, heads, weights)
        record = dict(step=step, sha256=sha, weights=weights, fast=self.evaluate(path, sha, "fast"))
        if not step:
            record["entry"] = self.evaluate(path, sha, self.stage)
        history.append(record)
        gate = review_rules.trajectory(history)
        self.emit("development_gate", **gate)
        _commit(self.index, dict(history=history, decision=gate))
        self.retained = list(history)
        keep = retained(history)
        for previous in history:
            old = _path(self.root, previous["step"])
            if previous["step"] not in keep and old.exists():
                if file_digest(old) != previous["sha256"]:
                    raise ValueError("changed expired review snapshot")
                old.unlink()
        if gate["stop"]:
            raise stability.Stop("development loss increased twice")

    def check(self, windows, *, final=False):
        step = sum(w.step for w in windows.values())
        if self.marker.get("final"):
            raise stability.Stop("stage already reviewed")
        do_probe = step % fixed_probe.EVERY == 0
        do_fast = step % review_rules.EVERY == 0
        if not (do_probe or do_fast or final):
            return False
        heads = {k: w.trainer.net for k, w in windows.items()}
        if (do_probe or final) and (
            not self.marker["synthetic"] or self.marker["synthetic"][-1]["step"] != step
        ):
            self.synthetic(step, heads, windows)
        if do_fast or final:
            weights = fingerprint({HEADS[k]: net.state_dict() for k, net in heads.items()})
            history = self.marker["history"]
            if do_fast and (not history or history[-1]["step"] != step):
                self.fast(step, heads, weights)
            if final:
                if do_fast:
                    last = history[-1]
                    if last["weights"] != weights:
                        raise ValueError("weights changed after review")
                    result = self.evaluate(_path(self.root, step), last["sha256"], self.stage)
                else:
                    path, sha = self.snapshot(step, heads, weights)
                    result = self.evaluate(path, sha, self.stage)
                    path.unlink()
                choice = review_rules.boundary(history[0]["entry"], result, self.stage)
                self.emit("stage_gate", decision=choice)
                if choice["stop"]:
                    _commit(self.index, dict(history=history, rejected=choice))
                    raise stability.Stop("full development loss worsened")
                self.marker["final"] = dict(step=step, weights=weights, result=result)
        return True
