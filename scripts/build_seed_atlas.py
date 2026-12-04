"""Fixed-seed generator seed atlas: per-seed metrics, a static HTML page and a compact summary.

Usage:
  python3 scripts/run_check.py python scripts/build_seed_atlas.py \\
    --out docs/evidence/seed-atlas/v1 --base-ref origin/main

For every task type, family and seed, `sample_recipe` selects a `broad-v1` recipe, which
is recorded before `generate_task` runs on CPU; `inspect_task` and NumPy then measure the
task. Failures are recorded and never retried. Writes atlas.html, atlas.json and
diff.json under --out (gitignored) and the compact aggregate summary at --summary-out
(committed). See docs/verification/seed-atlas/README.md.
"""

import argparse
import importlib.util
import json
import math
import platform
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch

from r0.modules.explorer import inspect_task
from r0.modules.priors import LinearRecipe, generate_task, sample_recipe

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = "docs/verification/seed-atlas/summary.json"
ATLAS_ID = "seed-atlas-v1"
SCHEMA_VERSION = 1
MAX_SUMMARY_BYTES = 20 * 1024
FAMILIES = (
    "linear",
    "grouped",
    "polynomial",
    "quadratic",
    "rff",
    "periodic",
    "radial",
    "sinusoidal",
)
SHAPE = dict(rows=128, context_rows=96, features=8, signal_features=8, active_features=4)
CONTROLS: dict[str, dict[str, Any]] = {
    "regression": dict(SHAPE, noise_ratio=0.5),
    "binary": dict(SHAPE, noise_ratio=0.0, task_type="binary", classes=2),
}
NOTES = {
    "seeds": "seed = seed_base + i and task_id = i for i in 0..n-1",
    "target_variance": "inspect_task target.std squared: population variance over all rows",
    "feature_correlation": "mean absolute off-diagonal Pearson correlation over all rows; "
    "zero-variance columns skipped",
    "feature_target_correlation": "mean absolute Pearson correlation of each feature with the "
    "target; classification uses the integer label",
    "class_balance": "observed_counts / total_rows for every declared class, including zeros",
    "stats": "std uses ddof=1; quantiles use numpy linear interpolation; values rounded to "
    "6 significant digits in this summary",
    "failures": "n_failed counts refusals (sample_recipe) and generation or inspection "
    "failures; failed seeds are not resampled",
}
Generate = Callable[..., Any]


def _sibling(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


atlas_report = _sibling("seed_atlas_report")


@dataclass(frozen=True)
class AtlasRequest:
    atlas_id: str = ATLAS_ID
    profile: str = "broad-v1"
    families: tuple[str, ...] = FAMILIES
    task_types: tuple[str, ...] = ("regression", "binary")
    n: int = 50
    seed_base: int = 100000
    timeout_seconds: float = 120.0

    def describe(self) -> dict[str, Any]:
        """The request as it reads back from JSON, so in-memory and loaded requests compare."""
        described = {
            **asdict(self),
            "controls": {name: CONTROLS[name] for name in self.task_types},
            "device": "cpu",
        }
        return json.loads(json.dumps(described))


FROZEN = AtlasRequest()


class TaskTimeout(Exception):
    pass


@contextmanager
def deadline(seconds: float) -> Iterator[None]:
    if seconds <= 0 or threading.current_thread() is not threading.main_thread():
        yield
        return

    def expire(signum: int, frame: object) -> None:
        raise TaskTimeout(f"exceeded the {seconds:g} s per-task timeout")

    previous = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def correlations(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    varying = [j for j in range(x.shape[1]) if np.ptp(x[:, j]) > 0]
    feature = target = None
    if len(varying) >= 2:
        matrix = np.corrcoef(x[:, varying], rowvar=False)
        off_diagonal = matrix[~np.eye(len(varying), dtype=bool)]
        feature = finite(float(np.abs(off_diagonal).mean()))
    if varying and np.ptp(y) > 0:
        target = finite(float(np.mean([abs(np.corrcoef(x[:, j], y)[0, 1]) for j in varying])))
    return feature, target


def task_metrics(task: Any) -> dict[str, Any]:
    view = inspect_task(task)
    x = np.asarray(task.inputs.detach().cpu().numpy(), dtype=np.float64)
    y = np.asarray(task.targets.detach().cpu().numpy(), dtype=np.float64)
    total = int(view["total_rows"])
    balance = None
    if view["classification"] is not None:
        balance = [count / total for count in view["classification"]["observed_counts"]]
    std = view["target"]["std"]
    feature, target = correlations(x, y)
    return {
        "rows": total,
        "features": len(view["features"]),
        "class_balance": balance,
        "majority_class_share": None if balance is None else max(balance),
        "mean_abs_feature_correlation": feature,
        "mean_abs_feature_target_correlation": target,
        "target_variance": None if std is None else finite(std * std),
    }


def run_atlas(request: AtlasRequest, *, generate: Generate = generate_task) -> list[dict[str, Any]]:
    """One record per (task type, family, seed). `generate` is the generation hook."""
    if request.atlas_id == ATLAS_ID and request != FROZEN:
        raise ValueError(f"{ATLAS_ID} is frozen; changing the request requires a new atlas id")
    records: list[dict[str, Any]] = []
    for task_type in request.task_types:
        controls = LinearRecipe(**CONTROLS[task_type])
        for family in request.families:
            for i in range(request.n):
                seed = request.seed_base + i
                record: dict[str, Any] = dict(
                    task_type=task_type,
                    family=family,
                    seed=seed,
                    task_id=i,
                    recipe=None,
                    status="ok",
                    stage=None,
                    error=None,
                    metrics=None,
                )
                records.append(record)
                started = time.perf_counter()
                stage = "sample_recipe"
                try:
                    recipe = sample_recipe(
                        family, task=controls, seed=seed, task_id=i, profile=request.profile
                    )
                    record["recipe"] = json.loads(json.dumps(asdict(recipe), allow_nan=False))
                    with deadline(request.timeout_seconds):
                        stage = "generate_task"
                        task = generate(recipe, seed=seed, task_id=i)
                        stage = "inspect"
                        record["metrics"] = task_metrics(task)
                except Exception as error:
                    record.update(
                        status="refused" if stage == "sample_recipe" else "failed",
                        stage=stage,
                        error=f"{type(error).__name__}: {error}",
                    )
                record["seconds"] = round(time.perf_counter() - started, 3)
    return records


def environment() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
    }


def git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def summarize(request: AtlasRequest, records: list[dict[str, Any]], head: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "atlas_id": request.atlas_id,
        "git_head": head,
        "environment": environment(),
        "request": request.describe(),
        "notes": NOTES,
        "stats_order": list(atlas_report.STATS),
        "groups": [atlas_report.group_summary(g) for g in atlas_report.groups(records)],
    }


def load_base(
    ref: str | None, path: Path | None, summary_path: str = SUMMARY
) -> tuple[dict[str, Any] | None, str | None]:
    """The base summary and where it came from; None when no base was requested or found."""
    if path is not None:
        return json.loads(path.read_text()), str(path)
    if ref is None:
        return None, None
    known = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
        cwd=ROOT,
        capture_output=True,
    )
    if known.returncode:
        raise ValueError(f"unknown base ref {ref!r}")
    shown = subprocess.run(
        ["git", "show", f"{ref}:{summary_path}"], cwd=ROOT, capture_output=True, text=True
    )
    source = f"{ref}:{summary_path}"
    return (json.loads(shown.stdout) if shown.returncode == 0 else None), source


def build(
    request: AtlasRequest,
    *,
    out: Path,
    summary_out: Path,
    base_ref: str | None = None,
    base_summary: Path | None = None,
    generate: Generate = generate_task,
) -> dict[str, Any]:
    started = time.perf_counter()
    base, source = load_base(base_ref, base_summary)
    records = run_atlas(request, generate=generate)
    summary = summarize(request, records, git_head())
    text = atlas_report.render_summary(summary)
    if len(text.encode()) > MAX_SUMMARY_BYTES:
        raise ValueError(f"compact summary is {len(text.encode())} bytes, over the cap")
    diff = atlas_report.compare(base, source, summary)
    report = {
        "schema_version": SCHEMA_VERSION,
        "atlas_id": request.atlas_id,
        "git_head": summary["git_head"],
        "environment": summary["environment"],
        "request": summary["request"],
        "wall_seconds": round(time.perf_counter() - started, 3),
        "records": records,
        "groups": summary["groups"],
    }
    out.mkdir(parents=True, exist_ok=True)
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(text)
    (out / "atlas.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    (out / "diff.json").write_text(json.dumps(diff, indent=1, allow_nan=False) + "\n")
    (out / "atlas.html").write_text(atlas_report.render_html(report, summary, diff))
    return {"summary": summary, "report": report, "diff": diff, "summary_text": text}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "docs/evidence/seed-atlas/v1")
    parser.add_argument("--summary-out", type=Path, default=ROOT / SUMMARY)
    base = parser.add_mutually_exclusive_group()
    base.add_argument("--base-ref")
    base.add_argument("--base-summary", type=Path)
    parser.add_argument("--atlas-id", default=FROZEN.atlas_id)
    parser.add_argument("--profile", default=FROZEN.profile)
    parser.add_argument("--families", nargs="+", default=list(FROZEN.families))
    parser.add_argument("--task-types", nargs="+", default=list(FROZEN.task_types))
    parser.add_argument("--n", type=int, default=FROZEN.n)
    parser.add_argument("--seed-base", type=int, default=FROZEN.seed_base)
    parser.add_argument("--timeout-seconds", type=float, default=FROZEN.timeout_seconds)
    parser.add_argument(
        "--fail-on-diff",
        action="store_true",
        help="exit 1 if any compared mean moved by more than 5 standard errors of the difference",
    )
    args = parser.parse_args()
    if not args.n > 0 or any(t not in CONTROLS for t in args.task_types):
        parser.error(f"n must be positive and task types in {sorted(CONTROLS)}")
    torch.set_num_threads(1)
    request = AtlasRequest(
        atlas_id=args.atlas_id,
        profile=args.profile,
        families=tuple(args.families),
        task_types=tuple(args.task_types),
        n=args.n,
        seed_base=args.seed_base,
        timeout_seconds=args.timeout_seconds,
    )
    result = build(
        request,
        out=args.out,
        summary_out=args.summary_out,
        base_ref=args.base_ref,
        base_summary=args.base_summary,
    )
    for group in result["summary"]["groups"]:
        print(
            f"{group['task_type']:>10} {group['family']:>10}: "
            f"{group['n_succeeded']}/{group['n_requested']} succeeded, {group['n_failed']} failed"
        )
    print(f"wall time {result['report']['wall_seconds']:.1f} s")
    print(f"summary {args.summary_out} ({len(result['summary_text'].encode())} bytes)")
    print(f"html {args.out / 'atlas.html'}; diff {result['diff']['status']}")
    moved = [
        (g["task_type"], g["family"], m)
        for g in result["diff"]["groups"]
        for m, c in g["metrics"].items()
        if c.get("mean", {}).get("beyond_5_se")
    ]
    if moved:
        print(f"means beyond 5 SE: {moved}")
    return 1 if args.fail_on_diff and moved else 0


if __name__ == "__main__":
    sys.exit(main())
