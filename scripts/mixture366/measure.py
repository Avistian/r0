"""One audit row per address. Probe labels and real benchmarks stay outside training."""

import argparse
import hashlib
import json
import multiprocessing as mp
import resource
import time
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from r0.modules.generation import TrainingMixture, mixture_numeric


def descriptors(x, n):
    # All support statistics are feature-only, computed on context.
    x = x[:n]
    z = mixture_numeric(x, n)
    width = z.shape[1]
    ev = np.maximum(np.linalg.eigvalsh(z.T @ z / n), 0)
    share = ev / max(ev.sum(), 1e-12)
    unique = np.array([len(np.unique(c[np.isfinite(c)])) for c in x.T])
    return dict(
        width=width,
        rank=float(np.exp(-np.sum(share * np.log(share + 1e-15))) / width),
        categorical=float(np.mean(unique <= 10)),
        unique=float(np.median(unique / n)),
        missing=float(np.isnan(x).mean()),
        tail=float(np.mean(np.abs(z) > 3)),
        skew=float(np.median(abs(np.mean(z**3, axis=0)))),
        corr=float(np.mean(np.abs(np.triu(z.T @ z / n, 1)))),
    )


def scores(x, y, n, clf):
    if np.unique(y[:n]).size < 2:
        return {key: 0.0 for key in ("gbdt", "trees", "linear", "nearest")}
    z = mixture_numeric(x, n)
    models = dict(
        gbdt=(LGBMClassifier if clf else LGBMRegressor)(
            n_estimators=24,
            num_leaves=12,
            n_jobs=1,
            verbosity=-1,
            random_state=0,
            force_col_wise=True,
        ),
        trees=(ExtraTreesClassifier if clf else ExtraTreesRegressor)(
            n_estimators=16, n_jobs=1, random_state=0
        ),
        linear=RidgeClassifier() if clf else Ridge(),
        nearest=(KNeighborsClassifier if clf else KNeighborsRegressor)(n_neighbors=9, n_jobs=1),
    )
    test = y[n:]
    baseline = np.bincount(y[:n]).argmax() if clf else np.mean(y[:n])

    def error(pred):
        return float(np.mean(test != pred) if clf else np.mean((test - pred) ** 2))

    base = error(baseline)
    result = {}
    for name, model in models.items():
        prediction = model.fit(z[:n], y[:n]).predict(z[n:])
        result[name] = 1 - error(prediction) / base if base > 0 else 0.0
    return result


def raw(root, profile, i):
    upstream = profile in ("reference", "anchor") or (
        profile == "diverse"
        and TrainingMixture(profile).proposal(i).family == "graph/source-i2-tabiclv2"
    )
    plan = TrainingMixture(
        "reference" if profile in ("anchor", "i2") else profile,
        core="official" if upstream or profile == "diverse" else "reconstructed",
    )
    index = i + ({"anchor": 2400, "diverse": 1200}.get(profile, 0) if upstream else 0)
    source = root / ("native" if upstream else profile) / f"{index:05d}"
    info = json.loads(source.with_suffix(".json").read_bytes())
    if "error" in info:
        return info, None
    with np.load(source.with_suffix(".npz"), allow_pickle=False) as data:
        x, y = data["x"], data["y"]
        if upstream:
            if (
                info["index"] != index
                or hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest() != info["sha256"]
            ):
                raise ValueError("native digest mismatch")
            info.update(family="official/graph-scm", context=614, rows=1024)
        else:
            if info["family"] != plan.proposal(i).family:
                raise ValueError("mixture drift")
        cats = (
            ()
            if upstream
            else tuple(
                int(np.nanmax(c)) + 1 if k in ("categorical", "ordinal", "binary") else 0
                for k, c in zip(data["types"], x.T, strict=True)
            )
        )
        try:
            table = plan.observe(i, x, y, None if upstream else data["probs"], cats)
        except ValueError as exc:
            if "overflow" not in str(exc):
                raise
            info.update(error=f"observation: {exc}")
            return info, None
    return info, table


def measure(job):
    root, profile, i = job
    start = time.monotonic()
    info, table = raw(root, profile, i)
    info.update(
        profile=profile,
        address=i,
        task="regression" if i % 3 == 0 else "classification",
        accepted=False,
        delivered=False,
    )
    if table is not None:
        info.update(
            reason=table.reason,
            accepted=table.accepted,
            pvalue=table.pvalue,
            identity=table.identity,
            ceiling=table.ceiling,
            raw_ceiling=table.original_ceiling,
            classes=len(np.unique(table.y)) if table.classification else 0,
            features=descriptors(table.x, table.context),
        )
        if table.accepted:
            episode = table.episode()
            info.update(delivered=True, queries=len(episode.queries))
        info["postprocess_s"] = time.monotonic() - start
        info["scores"] = scores(table.x, table.y, table.context, table.classification)
        info["audit_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return info


if __name__ == "__main__":
    import warnings

    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("profiles", nargs="+")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    with mp.get_context("fork").Pool(args.workers) as pool:
        for name in args.profiles:
            ids = range(0, 240, 3) if name == "i2" else range(1152 if name == "control" else 1200)
            with (args.root / f"{name}.jsonl").open("x") as out:
                for j, record in enumerate(
                    pool.imap(measure, ((args.root, name, i) for i in ids)), 1
                ):
                    print(json.dumps(record, allow_nan=False), file=out, flush=True)
                    if j % 100 == 0:
                        print(name, j, flush=True)
