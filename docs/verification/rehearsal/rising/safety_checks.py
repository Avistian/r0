"""Reproduce the CPU gradient and pilot-input checks cited in the safety lesson."""

import argparse
import gzip
import json
import math
from pathlib import Path

import torch
from graph_supply import learner, on_track
from safety_lesson import RESULTS, verify

THIRD = RESULTS[2][0]
THIRD_STOP = "cd6f2c61852857503d03b60557e90ec62605608fa0b049c612263e2a8dd23a55"
EARLY_THIRD = "5294f5376011b3db893f49c0b5c1e4facda6b8302463a5cacc31049790f8b700"
FIRST_STOP = "97349a9044c173b7ba30a6d2a1b366b54d63793260d8655647de6f77a1459238"
SECOND_STOP = "0afd401a000157a4904593eff061e12f395c32ab881b98525ad8dcb6e9500567"
INITIAL = "42d3bd477dbf75e51cb1be9d29d826d5e19d75c120cf673e533d50fefad5b315"
EARLY_CONTROL = "5c0fb76d49351468f5537020c0a47c80a2f4a3f3cae2bb3487be4ced382f5fbf"
EARLY_RISING = "7adc61f6a1133c742843645af630c2c7f0ac150be4573f6514ea0a67316fb022"


def pilot(folder, sha):
    verify(folder / "result.json", sha)
    result = json.loads((folder / "result.json").read_bytes())
    for name in ("trace.jsonl.gz", "events.jsonl"):
        verify(folder / name, result["files"][folder.name + "/" + name])
    features = {}
    for e in map(json.loads, (folder / "events.jsonl").read_bytes().splitlines()):
        if e["section"] == "update":
            for key, x in zip(e["addresses"], e["features"], strict=True):
                if key in features:
                    raise ValueError("duplicate address")
                features[key] = x
    rows = {}
    with gzip.open(folder / "trace.jsonl.gz", "rb") as f:
        header = json.loads(next(f))
        for r in map(json.loads, f):
            if r["section"] != "attempt" or r.get("status") != "accepted":
                continue
            key, slot = r["address"], r["slot"]
            if slot in rows:
                raise ValueError("duplicate slot")
            rows[slot] = (
                r["group"],
                r["classes"],
                r["rows"],
                r["width"],
                key,
                r["attempt"],
                features.pop(key),
            )
    if features or len(rows) != 10000 or len({v[-1] for v in rows.values()}) != 10000:
        raise ValueError("unmatched pilot")
    return header["instruction_set"], rows


def compare(first, third):
    cpu, a = first
    other, b = third
    if a.keys() != b.keys() or any(v[:4] != b[i][:4] for i, v in a.items()):
        raise ValueError("changed task mix or shapes")
    changed = [i for i, v in a.items() if v[4] != b[i][4]]
    return dict(
        hosts=[cpu, other],
        positions=len(a),
        same_address=len(a) - len(changed),
        changed_with_overflow=sum(max(a[i][5], b[i][5]) >= 16 for i in changed),
        same_bytes=sum(v[-1] == b[i][-1] for i, v in a.items()),
    )


def problems():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(173021)
        out = []
        for _ in range(16):
            x = torch.randn(16, 128, 6).clamp_(-3, 3)
            y = (x * torch.randn(16, 1, 6)).sum(-1) / math.sqrt(6) + torch.randn(16, 128) * 0.5
            y = (y - y[:, :96].mean(dim=1, keepdim=True)) / y[:, :96].std(dim=1, keepdim=True)
            out.append(learner.Tensors(x, y[:, :96].contiguous(), y[:, 96:].contiguous()))
        return out


def reader_for(path, sha):
    verify(path, sha)
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if raw["weights"] != on_track.fingerprint(raw["states"]):
        raise ValueError("changed diagnostic snapshot")
    baseline = raw["states"]["regression"]
    reader = learner.Training(False, device=torch.device("cpu"), profile="medium")
    reader.net.use_fp32_query_scaling()
    reader.net.eval()
    reader.net.load_state_dict(baseline, strict=True)
    return reader, baseline


def reversed_targets(batches, path, sha):
    """Hold X, weights and split fixed. Reverse both support and query y."""
    reader, baseline = reader_for(path, sha)

    def gradient(direction):
        reader.net.zero_grad(set_to_none=True)
        for b in batches:
            q = learner.Tensors(b.values, b.support * direction, b.labels * direction)
            (reader.objective(q) / len(batches)).backward()
        return {k: p.grad.detach() for k, p in reader.net.named_parameters() if p.grad is not None}

    a, b = gradient(1), gradient(-1)
    if a.keys() != b.keys() or any(
        not torch.equal(p, baseline[k]) for k, p in reader.net.state_dict().items()
    ):
        raise ValueError("unmatched diagnostic")
    lengths = {k: t.square().sum().item() for k, t in a.items()}
    norm = math.sqrt(sum(lengths.values()))
    opposite = math.sqrt(sum(t.square().sum().item() for t in b.values()))
    dot = sum((t * b[k]).sum().item() for k, t in a.items())
    largest = sorted(lengths, key=lengths.get, reverse=True)[:5]
    return dict(
        norm=norm,
        reversed=opposite,
        cosine=dot / (norm * opposite),
        paired=math.sqrt(norm**2 + opposite**2 + 2 * dot) / 2,
        top_shares={k: lengths[k] / norm**2 for k in largest},
    )


def gradients(batches, path, sha):
    reader, baseline = reader_for(path, sha)
    result = {}
    for i, b in enumerate(batches, 1):
        reader.objective(b).backward()
        if i in (1, 4, 16):
            result[16 * i] = math.sqrt(
                sum(
                    float((p.grad.float() ** 2).sum()) / i**2
                    for p in reader.net.parameters()
                    if p.grad is not None
                )
            )
    if any(not torch.equal(p, baseline[k]) for k, p in reader.net.state_dict().items()):
        raise ValueError("changed frozen state")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("first", "second", "third", "control", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    a = parser.parse_args()
    torch.set_num_threads(3)
    latest = pilot(a.third / "rise-a-010-v3", THIRD)
    result = dict(
        first=compare(pilot(a.first / "rise-a-010", RESULTS[0][0]), latest),
        second=compare(pilot(a.second / "rise-a-010-v2", RESULTS[1][0]), latest),
    )
    print(result, flush=True)
    batches = problems()
    for name, path, digest in [
        ("init", a.second / "initial/init.pt", INITIAL),
        ("control90", a.control / "curve/A-0090000/init.pt", EARLY_CONTROL),
        ("pre2", a.second / "curve/A-0090000/init.pt", EARLY_RISING),
        ("stop1", a.first / "rise-a-130/stopped.pt", FIRST_STOP),
        ("stop2", a.second / "rise-a-130-v2/stopped.pt", SECOND_STOP),
        ("pre3", a.third / "curve/A-0090000/init.pt", EARLY_THIRD),
        ("stop3", a.third / "rise-a-130-v3/stopped.pt", THIRD_STOP),
    ]:
        result[name] = gradients(batches, path, digest)
        print(name, result[name], flush=True)
        if name in ("pre3", "stop3"):
            result[name + "_sign"] = reversed_targets(batches[:3], path, digest)
            print(name, result[name + "_sign"], flush=True)
    with a.out.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
