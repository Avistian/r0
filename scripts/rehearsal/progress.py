"""Readable metrics on the same clocks and FLOP counter as the saved trace."""

import time
from collections import deque
from contextlib import contextmanager
from statistics import fmean
from threading import Event, Thread

from graph_supply import demand, variable_gpu


class Heartbeat:
    """Report durable progress while compilation, a check or an empty queue blocks updates."""

    def __init__(self, packet, start):
        self.tag = f"stage=heartbeat phase={packet['stage']} job={packet['job']}"
        self.cursor = packet["cursor"]
        self.start = start
        self.deadline = packet["stop_at"]

    def committed(self, cursor):
        if cursor < self.cursor:
            raise ValueError("decreasing committed cursor")
        self.cursor = cursor

    def line(self, now):
        return (
            f"{self.tag} elapsed_s={now - self.start:.0f} "
            f"remaining_s={max(0, self.deadline - now):.0f} committed_cursor={self.cursor}"
        )


@contextmanager
def heartbeat(packet):
    """Run in the learner child, independently of the provider or generator supervisor."""
    beat = Heartbeat(packet, time.monotonic())
    done = Event()

    def display():
        while not done.wait(30):
            print(beat.line(time.monotonic()), flush=True)

    thread = Thread(target=display, daemon=True)
    thread.start()
    try:
        yield beat.committed
    finally:
        done.set()
        thread.join(timeout=1)


def host(stage, row):
    def gib(key):
        size = row[key]
        return "na" if size is None else f"{size / 2**30:.2f}"

    return (
        f"stage=host_memory phase={stage} microbatch={row['step']} "
        f"current_gib={gib('current')} peak_gib={gib('peak')} "
        f"pss_gib={gib('pss')} limit_gib={gib('limit')}"
    )


def _details(buckets):
    for task in ("binary", "multiclass", "regression"):
        keys = ("r2",) if task == "regression" else ("auc", "accuracy")
        for key in keys:
            values = [b[key] for b in buckets if b.get("task") == task and b.get(key) is not None]
            name = key if key == "r2" else f"{task}_{key}"
            yield f"{name}={fmean(values):.5f}" if values else f"{name}=na"


def validation(stage, step, result, baseline):
    scores = result["scores"]
    buckets = result["buckets"]
    mean = fmean(scores.values())
    long = fmean(b["skill"] for b in buckets if b["rows"] == 60000)
    tasks = " ".join(f"{k}_skill={v:.5f}" for k, v in scores.items())
    return (
        f"stage=validation source=synthetic phase={stage} step={step} "
        f"tables={sum(b['count'] for b in buckets)} skill={mean:.5f} "
        f"delta={mean - baseline:+.5f} {tasks} skill_60k={long:.5f} "
        f"{' '.join(_details(buckets))} "
        f"alert={','.join(result['alerts']) or 'none'} seconds={result['seconds']:.2f}"
    )


def current(windows, row, history):
    head = windows[row["classification"]]
    return dict(
        step=sum(w.step for w in windows.values()),
        lr=head.trainer.optimizer.param_groups[0]["lr"] if row["stepped"] else None,
        skill=fmean(history[-1]["scores"].values()),
        skill_step=history[-1]["step"],
    )


class Head:
    """Track only applied rates. Weight the last 50 microbatch means by table count."""

    def __init__(self):
        self.samples = deque(maxlen=50)
        self.lr = self.norm = "na"

    def update(self, row):
        self.samples.append((row["loss"], row["count"]))
        if row["stepped"]:
            self.lr = f"{row['progress']['lr']:.6g}"
            self.norm = f"{row['grad_norm']:.3f}"

    def render(self, name, objective):
        loss = "na"
        if self.samples:
            n = sum(b for _, b in self.samples)
            loss = f"{sum(x * b for x, b in self.samples) / n:.5f}"
        return f"{name}_{objective}={loss} {name}_lr={self.lr} {name}_grad={self.norm}"


class Performance:
    """Segment wait includes staging and transfer. Active time excludes reviews and saves."""

    def __init__(self, series, profile):
        self.series = series
        self.profile = profile
        self.case = series.cases[0]
        self.heads = {True: Head(), False: Head()}
        self.count = self.flops = self.stalls = 0
        self.model = self.wait = self.queue = self.peak = self.reserved = 0.0
        self.last = self.start = None

    def update(self, row):
        now = row["finished"]
        if self.start is None:
            self.start = now - row["train_s"] - row["wait_s"]
        elapsed = now - self.start
        self.count += row["count"]
        self.heads[row["classification"]].update(row)
        self.model += row["model_s"]
        self.wait += row["wait_s"]
        self.queue += row["input_s"]
        self.stalls += row["input_s"] >= 0.1
        self.peak = max(self.peak, row["peak_gib"])
        self.reserved = max(self.reserved, row["reserved_gib"])
        self.flops += variable_gpu.batch_flops(row, self.case, self.series.groups, self.profile)
        alerts = [k for k in ("loss_spike", "gradient_spike") if row.get(k)]
        if row["input_s"] >= 1:
            alerts.append("stall")
        total = self.series.total
        if not alerts and self.last is not None and now - self.last < 15 and self.count < total:
            return None
        self.last = now
        active = self.model + self.wait
        work = 100 * self.flops / demand.PEAK
        rate = self.count / elapsed
        item = row["progress"]
        when = f"phase={self.case.stage} step={item['step']}"
        return (
            f"stage=performance {when}"
            f"{row['progress_suffix']} segment_tables={self.count}/{total} "
            f"tables_per_second={rate:.2f} eta_segment_s={(total - self.count) / rate:.0f} "
            f"last_synthetic_skill={item['skill']:.5f} skill_step={item['skill_step']}\n"
            f"stage=loss {when} shape={row['rows']}x{row['width']} batch={row['count']} "
            f"head={'class' if row['classification'] else 'reg'} loss={row['loss']:.5f} "
            f"{self.heads[True].render('class', 'ce')} "
            f"{self.heads[False].render('reg', 'pinball')} "
            f"alert={','.join(alerts) or 'none'}\n"
            f"stage=utilization {when} "
            f"learner_mfu_pct={work / active:.3f} compute_mfu_pct={work / self.model:.3f} "
            f"segment_mfu_pct={work / elapsed:.3f} wait_pct={100 * self.wait / active:.2f} "
            f"wait_passed={self.wait / active < 0.05} "
            f"queue_pct={100 * self.queue / active:.2f} input_s={row['input_s']:.3f} "
            f"stalls_100ms={self.stalls} peak_gib={self.peak:.2f} reserved_gib={self.reserved:.2f}"
        )
