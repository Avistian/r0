"""Re-measure the frozen synthetic bank using randomness derived from labeled rows only."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import contrast_probes as probes
import matched_bank as bank
import matched_freeze as freeze
import matched_supply as supply
import matched_table as table
import numpy as np
import walkthrough_inputs as inputs
from official_reference import no_network


def selection_key(x, y, categories, classes):
    """Do not accept an episode ID, an archive digest, or any rows beyond the context."""
    if (
        x.ndim != 2
        or len(x) != inputs.CONTEXT
        or y.shape != (inputs.CONTEXT,)
        or not 0 <= categories <= x.shape[1]
        or classes < 0
        or np.isinf(x).any()
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid labeled context")
    h = hashlib.sha256(b"r0-367-context-draw-v1")
    h.update(freeze.compact([*x.shape, categories, classes]))
    for part in (x, y):
        values = np.array(part, dtype="<f8", order="C", copy=True)
        values[values == 0] = 0
        values[np.isnan(values)] = np.nan
        h.update(values.tobytes())
    return h.hexdigest()


def observation(measured, probe, row, key):
    """Keep content digests for verification and use a separate key for sampling."""
    if measured["source_sha256"] != key or any(
        measured[k] != row[k] for k in ("identity", "sha256")
    ):
        raise ValueError("different observation or sampling key")
    quality = supply.signal(measured, probe)
    return dict(measured, quality=quality, selection_sha256=key, source_sha256=row["source_sha256"])


def base_observation(folder, row):
    key = selection_key(*inputs.support(folder, row)[:4])
    # The frozen measurement API uses this field to seed both sets of probe indices.
    # Only the probe calls see this adapter. Restore the actual provenance on output.
    sampling = dict(row, source_sha256=key)
    return observation(
        inputs.measure(folder, sampling), probes.probe(folder, sampling, {}), row, key
    )


def changed(folder, home, row, base, policy):
    payload = (folder / "ready" / (row["identity"] + ".npz")).read_bytes()
    masked = table.transform(payload, row, corruption=policy)
    key = base["selection_sha256"]
    result = bank.candidate(home, dict(row, source_sha256=key), masked, None, corruption=policy)
    if "rejected" in result:
        return result
    physical = dict(result, source_sha256=row["source_sha256"])
    return observation(result["observed"], result["probe"], physical, key)


def redraw(root, home, source):
    area = "trim" if source.kept else "bank"
    folder = root / area / source.arm
    row = dict(
        identity=source.identity,
        sha256=source.obs["sha256"],
        source_sha256=source.key,
        active=source.width,
        task_type=source.obs["effective"],
    )
    base = base_observation(folder, row)
    stable = (
        "classes",
        "categorical",
        "distinct",
        "window_min",
        "minority",
        "support_missing",
        "effective",
    )
    if bank.exclusion(base) or any(base[k] != source.obs[k] for k in stable):
        raise ValueError("fixed synthetic context changed")
    result = dict(base=base)
    if source.arm in bank.AUGMENT and not base["support_missing"]:
        policy = bank.variant(base["selection_sha256"], bank.MAX_MASK)
        if policy:
            result["variant"] = changed(folder, home, row, base, policy)
    return result


class ContextOption(supply.Option):
    """The original index retains the payload identity. The design reads only this key."""

    __slots__ = ()

    @property
    def key(self):
        return self.obs["selection_sha256"]


def restore(original, record):
    raw = record["base"]

    def make(item, corruption):
        if (
            item["source_sha256"] != original.key
            or item["selection_sha256"] != raw["selection_sha256"]
            or item["classes"] != original.k
            or item["features"]["width"] != original.width
            or item["categorical"] != original.obs["categorical"]
            or bank.exclusion(item)
        ):
            raise ValueError("changed synthetic selection record")
        return ContextOption(
            original.arm,
            original.slot,
            original.original,
            item,
            item["quality"],
            corruption,
            original.kept,
        )

    if original.identity != raw["identity"] or raw["sha256"] != original.obs["sha256"]:
        raise ValueError("unmatched physical identity")
    base = make(raw, None)
    variant = None
    policy = bank.variant(base.key, bank.MAX_MASK)
    expected = original.arm in bank.AUGMENT and not raw["support_missing"] and policy is not None
    if ("variant" in record) != expected:
        raise ValueError("unexpected context masking assignment")
    if expected and "rejected" not in record["variant"]:
        if not record["variant"]["support_missing"]:
            raise ValueError("expected missing values")
        variant = make(record["variant"], policy)
    return supply.Source(base, variant)


def checked_bank(root, pool, arm, seal):
    declared = freeze.read_seal(root / "frozen", seal)["inputs"]["inputs"][arm]
    proof, candidates = supply.load_arm(root, pool, arm)
    if proof != declared or len(candidates) != declared["eligible"]:
        raise ValueError("different unmasked physical bank")
    return [s.base for s in candidates]


def header(arm, seal, size):
    return dict(arm=arm, seal=seal, size=size, program=table.sha(Path(__file__).read_bytes()))


def read(path, info, sources):
    raw = path.read_bytes()
    meta, *records = map(json.loads, raw.splitlines())
    if not raw.endswith(b"\n") or info != meta or len(records) > len(sources):
        raise ValueError("invalid or incompatible context measurements")
    return [restore(s, r) for s, r in zip(sources, records, strict=False)]


def run(root, pool, arm, seal, out):
    sources = checked_bank(root, pool, arm, seal)
    home = out / arm
    (home / "ready").mkdir(parents=True, exist_ok=True)
    file = home / "rows.jsonl"
    info = header(arm, seal, len(sources))
    if not file.exists():
        with file.open("xb") as f:
            f.write(freeze.compact(info) + b"\n")
    start = len(read(file, info, sources))
    # A partial file has no trusted receipt yet. Recompute the completed
    # prefix, including all probe outputs, before accepting any of its rows.
    verified = hashlib.sha256()
    with file.open("rb") as saved:
        verified.update(freeze.compact(info) + b"\n")
        saved.readline()
        for source in sources[:start]:
            expected = freeze.compact(redraw(root, home, source)) + b"\n"
            if saved.readline() != expected:
                raise ValueError("different cached context measurement")
            verified.update(expected)
    t = time.monotonic()
    with file.open("ab") as f:
        for i, source in enumerate(sources[start:], start + 1):
            record = redraw(root, home, source)
            restore(source, record)
            line = freeze.compact(record) + b"\n"
            f.write(line)
            verified.update(line)
            f.flush()
            if i == start + 1 or i % 100 == 0 or i == len(sources):
                print(
                    f"arm={arm} contexts={i}/{len(sources)} elapsed={time.monotonic() - t:.1f}",
                    flush=True,
                )
    if len(read(file, info, sources)) != len(sources):
        raise ValueError("missing context measurements")
    if table.sha(file.read_bytes()) != verified.hexdigest():
        raise ValueError("context measurements changed during publication")
    freeze.write_new(home / "receipt.json", dict(info, sha256=verified.hexdigest()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--seal", required=True)
    p.add_argument("--arm", choices=supply.ARMS, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    sys.addaudithook(no_network)
    run(args.root, args.pool, args.arm, args.seal, args.out)
