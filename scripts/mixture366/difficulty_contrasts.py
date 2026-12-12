"""Preserve all columns on the clean-target arm, and isolate coverage changes."""

import argparse
import json
from pathlib import Path

from confirm import digest
from difficulty_draw import DISCOVERY, FRESH
from difficulty_search import compose, load
from open_profiles import metadata, review
from portfolio import ledger
from robust_report import metrics, save


def summarize(root, prior, paths):
    folded = {}
    for seed in (*DISCOVERY, *FRESH):
        folder = root / "crossed"
        raw = folder / f"{seed}.jsonl"
        report = json.loads((folder / f"{seed}.json").read_bytes())
        if digest(raw) != report["sha256"]:
            raise ValueError("unverified contrast")
        anchor, baseline, pools = load(root, prior, seed)
        old = compose(pools, "0000000")
        both = compose(pools, "2222222")
        features = []
        noise = []
        intact = []
        for a, b, (x, y, mode) in zip(old, both, ledger(raw), strict=True):
            if any(r["address"] != a["address"] or r["sha256"] != a["sha256"] for r in (b, x, y)):
                raise ValueError("unpaired")
            if x["features"] != b["features"] or y["features"] != a["features"]:
                raise ValueError("feature mismatch")
            features.append(x)
            noise.append(y)
            intact.append(a if mode == "narrow" else x)
        panel = dict(
            native=baseline, incumbent=old, features=features, noise=noise, both=both, intact=intact
        )
        checks = metrics(panel, anchor)
        for key in report["metrics"]:
            if checks[key] != report["metrics"][key]:
                raise ValueError("changed denominator or metric")
        profiles = review(metadata(paths), panel)
        folded[seed] = {
            name: {group: item["profiles"][name]["mean_five"] for group, item in profiles.items()}
            for name in panel
        }
        save(folder / f"intact-{seed}.json", checks["intact"])
    save(root / "contrasts.json", dict(files={p.name: digest(p) for p in paths}, coverage=folded))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("paths", type=Path, nargs=3)
    args = p.parse_args()
    summarize(args.root, args.prior, args.paths)
