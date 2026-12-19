"""Single-view inference with released weights on the two synthetic development panels."""

import argparse
import json
import sys
from pathlib import Path

import torch
from context_study import read
from mixture367 import tabicl_panel as panel
from mixture367 import tabicl_specialists
from mixture367 import tabicl_stress as stress
from mixture367.mixture_schedule import digest
from official_reference import no_network
from paper_panels import linked

from r0.modules import model

DOC = Path(__file__).parent


def score(net, part, fingerprint):
    noisy = part == "stress"
    if noisy:
        rows = []
        for key in stress.schedule():
            rows.append(stress.measure(net, key))
            if len(rows) % len(stress.WIDTHS) == 0:
                print(f"task={key[0]} family={key[1]} tables={len(rows)}/168", flush=True)
        result = dict(version=stress.VERSION, scores=stress.summarize(rows))
    else:
        rows = panel.measure(net)
        result = dict(version=panel.VERSION, summary=panel.summarize(rows))
    return dict(
        diagnostic_only=True,
        released_through_r0=True,
        fingerprint=fingerprint,
        panel_sha256=digest([r["identity"] for r in rows]),
        rows=rows,
        **result,
    )


def frozen(root):
    from check_released_path import load

    roles = []
    pin = read(DOC / "released-path.json")["model"]
    for role in ("classifier", "regressor"):
        net, actual = load(root / "official", role)
        if any(actual[k] != pin[role][k] for k in ("fingerprint", "parameters")):
            raise ValueError("unexpected released predictor")
        roles.append(net)
    net = tabicl_specialists.Specialists(*roles).eval()
    expected = read(DOC / "retention-study.json")["reports"]["released"]["fingerprint"]
    if model.weight_fingerprint(net) != expected or any(p.requires_grad for p in net.parameters()):
        raise ValueError("expected prechecked frozen weights")
    return net, expected


def main(args):
    sys.addaudithook(no_network)
    torch.set_num_threads(1)
    net, expected = frozen(args.root)
    for part in args.parts:
        name = "tree-stress" if part == "stress" else "paper-v2-10000-a-panel"
        result = score(net, part, expected)
        linked(result, expected, part, read(args.root / f"{name}.json"))
        if model.weight_fingerprint(net) != expected:
            raise ValueError("parameters changed during evaluation")
        with (args.root / f"released-{part}.json").open("x") as stream:
            json.dump(result, stream, allow_nan=False)
        print(f"verified {part} {result['panel_sha256']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--parts", nargs="+", required=True, choices=["panel", "stress"])
    main(parser.parse_args())
