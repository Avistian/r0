"""Non-vacuous query-label mutation against each retained source and observation."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
from cases import sequence

from r0.modules import generation as g
from r0.modules import priors as p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = json.loads((args.raw / "results.json").read_text())
    sources = {}
    result = []
    for r in records:
        folder = args.raw / f"{r['index']:04d}-{r['family']}-{r['profile']}-{r['seed']}"
        if (folder / "source.zip").exists():
            sources[r["family"], r["seed"]] = next(g.load_group(folder / "source.zip"))
        if r["status"] != "COMMITTED":
            continue
        source = sources[r["family"], r["seed"]]
        observed = next(g.load_group(folder / "manual.zip"))
        labels = source.targets.clone()
        labels[source.query_indices] = (
            (labels[source.query_indices] + 1) % len(source.classes)
            if source.classes
            else labels[source.query_indices] + 123.0
        )
        changed = int((labels != source.targets).sum())
        assert changed == len(source.query_indices)
        plan, exclusion = sequence(r["profile"], source.task_type)
        assert exclusion is None
        assert plan is not None
        altered = p.observe_sequence(replace(source, targets=labels), plan, seed=103)
        torch.testing.assert_close(altered.inputs, observed.inputs, rtol=0, atol=0, equal_nan=True)
        result.append(
            {
                "index": r["index"],
                "changed_query_labels": changed,
                "context_unchanged": True,
                "inputs_unchanged": True,
            }
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"status": "PASS", "cases": result}, indent=2) + "\n")


if __name__ == "__main__":
    main()
