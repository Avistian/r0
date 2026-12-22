"""Local stream reader. Only verified training group IDs determine specialist losses."""

import argparse
import json
import math
import re
import statistics
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from string import Template

from . import budget, dynamics, trend

OFFSETS = dict(A=0, B=900000, C=970000) if budget.RISING else dict(A=0, B=981200, C=997600)
TOTAL = 1_000_000


def index(root):
    """Run on the operator computer before starting a training segment."""
    from graph_supply import session_inventory, stability

    from . import plan

    result = {}
    offset = 0
    for stage in OFFSETS:
        rows = json.loads((root / (stage + ".json")).read_bytes())
        inv = session_inventory.Inventory(rows)
        inv.require_stage(plan.Layout())
        totals = [0, 0]
        steps = [inv.max_steps(k, plan.TARGET[stage]) for k in (False, True)]
        windows = []
        for w, record in zip(plan.selected(stage), rows, strict=True):
            c = plan.case(w)
            role = c.role
            groups = c.series()
            if w.identity(groups, **plan.POLICY) != record["shape_sha256"]:
                raise ValueError("unapproved shape inventory")
            meta = []
            windows.append(dict(start=offset, values=totals.copy(), batches=meta))
            for g in groups:
                k = int(bool(role(g.slots[0])[1]))
                if any(bool(role(t)[1]) != k for t in g.slots):
                    raise ValueError("mixed head in batch")
                meta.append((k, g.rows, g.width, len(g.slots)))
                totals[k] += len(g.slots)
            offset += c.count
        if totals != [inv.goal(k) for k in (False, True)]:
            raise ValueError("different stage counts")
        peak = 0.0008 if stage == "A" else stability.STAGES[stage][1]
        if budget.RISING:
            peak = plan.clock.PEAK[stage]
            steps = totals.copy()
        result[stage] = dict(peak=peak, windows=windows, steps=steps, goals=totals)
    if offset != TOTAL:
        raise ValueError("incomplete inventory")
    return result


def line(label, value):
    return f'<div class="line">{label} <b>{value}</b></div>'


def pretty(number):
    if number is None:
        return "—"
    return f"{number:.4f}" if abs(number) < 100 else f"{number:.3g}"


class Meter:
    def __init__(self, stage, first, details):
        self.stage = stage
        start = next(i for i, w in enumerate(details["windows"]) if w["start"] == first)
        self.groups = [item for w in details["windows"][start:] for item in w["batches"]]
        self.steps = details["steps"]
        self.goals = details["goals"]
        self.peak = details["peak"]
        self.shown = details["windows"][start]["values"].copy()
        self.pending = [0, 0]
        self.total = self.saved = self.applied = self.last = first
        self.sample = [deque(maxlen=50) for _ in range(2)]
        self.maximum = [None, None]
        self.grad = [None, None]
        self.applied_lr = [None, None]
        self.gpu = 0.0
        self.seen = set()
        self.notices = set()
        self.status = "Waiting for first batch"

    def rate(self, k):
        if not self.shown[k]:
            return None
        if budget.RISING:
            from .next_run.schedule import rate

            return rate(self.stage, self.shown[k], self.goals[k])
        return dynamics.rate(self.shown[k], self.goals[k], self.steps[k], self.peak)

    def batch(self, vals, total, applied):
        gid = int(vals["gid"])
        if gid in self.seen or not 0 <= gid < len(self.groups):
            raise ValueError("repeated or unknown group")
        k, n, f, b = self.groups[gid]
        dims = [int(vals[s]) for s in ("rows", "width", "batch")]
        if dims != [n, f, b] or total - self.last != b:
            raise ValueError("mismatched group")
        self.seen.add(gid)
        self.pending[k] += b
        self.last = total
        self.gpu = max(self.gpu, float(vals["peak_gib"]))
        loss = float(vals["loss"])
        if not math.isfinite(loss):
            raise ValueError("invalid batch loss")
        self.sample[k].append(loss)
        self.maximum[k] = max(self.maximum[k] or loss, loss)
        if vals["grad_norm"] != "None":
            self.shown[k] += self.pending[k]
            self.pending[k] = 0
            self.grad[k] = float(vals["grad_norm"])
            if "applied_lr" in vals:
                self.applied_lr[k] = float(vals["applied_lr"])
        if total - sum(self.pending) != applied:
            raise ValueError("wrong applied count")

    def reviewing(self, msg):
        progress = re.fullmatch(
            r"stage=validation scope=(fast|[ABC]) datasets=(\d+) seconds=(\d+(?:\.\d+)?)",
            msg.strip(),
        )
        if progress:
            scope, count, elapsed = progress.groups()
            size = 9 if scope == "fast" else 48
            if not (0 < int(count) <= size and math.isfinite(float(elapsed))):
                return False
            self.status = (
                f"Local review · {scope} · {int(count)}/{size} datasets · {float(elapsed):.0f} s"
            )
            return True

        # The final synthetic event occurs only after boundary() checks both
        # optimizer totals. The last console batch notice follows the review.
        expected = sum(self.goals)
        prefix = f"stage={self.stage} cursor={expected} section=synthetic event="
        if msg.startswith(prefix) and len(self.seen) == len(self.groups) - 1:
            match = re.match(r'\{"scores": (\{[^}]+\})', msg[len(prefix) :])
            missing = next(i for i in range(len(self.groups)) if i not in self.seen)
            total = OFFSETS[self.stage] + expected
            if match and self.last + self.groups[missing][-1] == total and self.total <= total:
                scores = json.loads(match[1])
                if set(scores) == set(trend.TASKS) and all(map(math.isfinite, scores.values())):
                    self.total = self.applied = total
                    self.status = "Optimizer finished · exit review pending"
                    return True
        return False

    def note(self, msg):
        if msg.startswith("stage=training group=") or msg.startswith("stage=checkpoint "):
            # The log stream can replay a block after reconnecting. Ignore only
            # notices already validated in this segment, including their counters.
            notice = msg.rstrip("\r\n")
            if notice in self.notices:
                return False
            vals = dict(s.split("=", 1) for s in msg.split() if "=" in s)
            if "processed_tables" not in vals or "optimizer_tables" not in vals:
                raise ValueError("use the audited training report for logs without counters")
            total, goal = map(int, vals["processed_tables"].split("/"))
            applied = int(vals["optimizer_tables"])
            if not (self.total <= total <= goal == TOTAL and self.applied <= applied <= total):
                raise ValueError("inconsistent table clock")
            if msg.startswith("stage=checkpoint "):
                # The last group's console update follows the durable save notice.
                if (
                    vals["stage_name"] != self.stage
                    or applied != total
                    or int(vals["committed"]) + OFFSETS[self.stage] != total
                ):
                    raise ValueError("invalid save")
                self.saved = total
            else:
                self.batch(vals, total, applied)
            self.notices.add(notice)
            self.total, self.applied = total, applied
            self.status = "Checkpoint saved" if total == self.saved else "Training"
            return total == self.saved
        if self.reviewing(msg):
            return True
        if msg.startswith(("stage=local_review ", "stage=validation requesting=")):
            self.status = "Checking development data locally"
        elif msg.startswith("stage=return exit="):
            self.status = "Retrieving results" if "exit=0 " in msg else "Worker stopped"
        elif msg.startswith("stage=download verified_cursor="):
            cursor = int(msg.split("verified_cursor=")[1].split()[0])
            if cursor + OFFSETS[self.stage] != self.saved:
                raise ValueError("different downloaded checkpoint")
            self.status = "Checkpoint downloaded"
            if "development=offline" in msg.split():
                self.status += " · separate review pending"
        elif " section=halt " in msg:
            self.status = "Worker stopped"
        else:
            return False
        return True

    def training(self):
        if self.last != self.total:
            return ""
        chunks = [
            "<h2>Training by task</h2><p>Each median covers up to 50 recent "
            "microbatches for this specialist in this segment. Compare each task "
            "with its own history.</p>"
        ]
        for k, title in [(1, "Classification · cross-entropy"), (0, "Regression · pinball")]:
            items = self.sample[k]
            rate = self.rate(k)
            chunks.append(f"<section><h3>{title}</h3>")
            chunks.append(line("Latest loss", pretty(items[-1] if items else None)))
            if items:
                chunks.append(
                    line(f"Median of last {len(items)} batches", pretty(statistics.median(items)))
                )
            chunks.append(line("Highest in this segment", pretty(self.maximum[k])))
            chunks.append(line("Latest gradient norm", pretty(self.grad[k])))
            chunks.append(line("Scheduled Muon learning rate", f"{rate:.7f}" if rate else "—"))
            if self.applied_lr[k] is not None:
                chunks.append(line("Last applied learning rate", f"{self.applied_lr[k]:.7g}"))
            chunks.append(line("Applied this stage", f"{self.shown[k]:,} / {self.goals[k]:,}"))
            chunks.append("</section>")
        if self.gpu:
            chunks.append(f"<p>Peak allocation this segment <b>{self.gpu:.2f} GiB</b></p>")
        return "".join(chunks)


def skill(root, total):
    """The log line may truncate the bucket list. Require a complete scores object."""
    pattern = re.compile(
        r'^stage=([ABC]) cursor=(\d+) section=synthetic event=\{"scores": '
        r'(\{[^}]+\}), "alerts": \[\]'
    )
    last = None
    for reservation in root.glob("*/reservation.json"):
        log = root / "jobs" / (reservation.parent.name + ".log")
        if not log.is_file():
            continue
        for msg in log.read_text().splitlines():
            if match := pattern.match(msg):
                stage, cursor, values = match.groups()
                count = OFFSETS[stage] + int(cursor)
                if count <= total and (last is None or (count, stage) > last[:2]):
                    last = (count, stage, json.loads(values))
    if not last:
        return ""
    t, stage, values = last
    metrics = "".join(line(k.capitalize(), pretty(float(values[k]))) for k in trend.TASKS)
    return (
        f"<section><h3>Synthetic skill · {t:,} tables · {stage}</h3>{metrics}"
        "<small>256 fixed synthetic problems. Zero matches the context constant. "
        "Higher is better.</small></section>"
    )


def panels(root, total, control=None):
    rows = [(0, root / "initial")]
    for folder in (root / "curve").glob("[ABC]-???????"):
        t = OFFSETS[folder.name[0]] + int(folder.name[2:])
        if (folder / "A.json").is_file() and t <= total:
            rows.append((t, folder))
    rows.sort()
    t, folder = rows[-1]
    result = json.loads((folder / "A.json").read_bytes())
    scores = result["scores"]
    by = scores["by_task"]
    lines = [
        "<h2>Latest validation</h2><section>",
        f"<h3>Development · {t:,} tables</h3>",
        "<p>48 datasets · two splits · up to 4,096 context labels</p>",
    ]
    for title, value in [
        ("Regression R²", by["regression"]["r2"]),
        ("Relative loss · lower is better", scores["loss"]),
        ("Binary log loss", by["binary"]["log_loss"]),
        ("Multiclass log loss", by["multiclass"]["log_loss"]),
        ("Binary normalized accuracy", by["binary"]["normalized_accuracy"]),
        ("Multiclass normalized accuracy", by["multiclass"]["normalized_accuracy"]),
    ]:
        lines.append(line(title, pretty(float(value))))
    for tables, p in reversed(rows):
        if not (p / "roc.json").is_file():
            continue
        roc = json.loads((p / "roc.json").read_bytes())
        if roc["sha256"] != json.loads((p / "A.json").read_bytes())["sha256"]:
            raise ValueError("unmatched AUC snapshot")
        lines.append(f"<h3>ROC AUC · {tables:,} tables</h3>")
        for k, title in (("binary", "Binary"), ("multiclass", "Multiclass · macro one vs rest")):
            name = f"{title} · {int(roc[k]['datasets'])} datasets"
            lines.append(line(name, pretty(float(roc[k]["auc"]))))
        break
    lines.append("</section>")
    if control:
        lines.append(trend.matched(rows, control))
    lines.extend([trend.render(rows), skill(root, total)])
    return "".join(lines)


def render(root, meter, *, static=False, control=None):
    template = Path(__file__).resolve().parents[2] / "docs/verification/rehearsal/live.html.in"
    return Template(template.read_text()).substitute(
        stage=meter.stage,
        status=meter.status + (" · Rising" if budget.RISING else " · Control"),
        refresh="" if static else '<meta http-equiv="refresh" content="12">',
        processed=f"{meter.total:,}",
        fraction=f"{meter.total / 10000:.3f}",
        applied=f"{meter.applied:,}",
        saved=f"{meter.saved:,}",
        remaining=f"{TOTAL - meter.total:,}",
        validation=panels(root, meter.total, control),
        training=meter.training(),
        timestamp=datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
        note="Saved reading. See the verified curve for the readiness decision."
        if static
        else "Refreshes every 12 seconds. The count pauses during saves and checks.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--index", action="store_true", help="verify the shape index ahead of time")
    parser.add_argument("--stage", choices=OFFSETS)
    parser.add_argument("--start", type=int, help="initial global count, including earlier stages")
    parser.add_argument("--out", type=Path, help="operator display directory")
    parser.add_argument("--control-root", type=Path, help="local-only comparison for rising")
    parser.add_argument("--static", action="store_true", help="save a reading from an existing log")
    args = parser.parse_args()
    cache = args.root / "shape_index.json"
    if args.index:
        with cache.open("x") as f:
            json.dump(index(args.root), f)
        return
    if not args.stage or args.start is None or not args.out:
        parser.error("supply --stage, --start and --out to read a stream")
    m = Meter(args.stage, args.start, json.loads(cache.read_bytes())[args.stage])
    if args.control_root and not budget.RISING:
        parser.error("only the rising arm can name a control")
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "Progress.html"

    def write():
        tmp = out.with_suffix(".pending")
        page = render(args.root, m, static=args.static, control=args.control_root)
        if args.control_root and not (args.out / "Development.html").exists():
            page = page.replace('href="Development.html"', 'href="../Development.html"').replace(
                "Explore the verified development curve", "Explore the control’s development curve"
            )
        tmp.write_text(page)
        tmp.replace(out)
        return time.monotonic()

    if args.static:
        for msg in sys.stdin:
            m.note(msg)
        write()
        return
    stamp = 0.0
    failed = False
    for msg in sys.stdin:
        print(msg, end="", flush=True)
        if failed:
            continue
        try:
            if m.note(msg) or time.monotonic() - stamp > 3:
                stamp = write()
        except Exception as exc:
            # Always drain stdout from the operator, even if a local display fails.
            print(f"progress_display_error={type(exc).__name__}", file=sys.stderr, flush=True)
            failed = True
    if not failed:
        write()


if __name__ == "__main__":
    main()
