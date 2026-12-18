"""Join synthetic provenance to the first two probe splits. Hide all other outcomes."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass

import contrast_probes as contrast
import matched_bank as bank
import matched_table as table
import matched_trim as trim
import matched_width as wide
from mixture367 import typed_schedule

ARMS = (*bank.ARMS, "wide")


def owner(key, names):
    if len(names) == 1:
        return names[0]
    if sorted(names) != ["history", "nine-wide"]:
        raise ValueError("unexpected physical overlap")
    h = table.sha(b"owner-367-v1" + bytes.fromhex(key))
    return sorted(names)[int(h[:8], 16) % 2]


def signal(obs, probe):
    bank.agree(obs, probe)
    if probe["categories"] != obs["categorical"]:
        raise ValueError("different categorical count")
    if probe["primary"] != contrast.aggregate(probe["samples"]):
        raise ValueError("different primary difficulty")
    return dict(probe["primary"], targets=probe["targets"])


@dataclass(frozen=True, slots=True, eq=False)
class Option:
    arm: str
    slot: int | None
    original: str
    obs: dict
    quality: dict
    corruption: list | None
    kept: tuple[int, ...] = ()

    @property
    def key(self):
        return self.obs["source_sha256"]

    @property
    def identity(self):
        return self.obs["identity"]

    @property
    def origin(self):
        return "supplement" if self.arm == "wide" else self.arm

    @property
    def k(self):
        return self.obs["classes"]

    @property
    def width(self):
        return self.obs["features"]["width"]

    @property
    def typed(self):
        return self.obs["categorical"] > 0

    @property
    def imbalanced(self):
        return self.k == 2 and self.obs["minority"] <= 612

    @property
    def low_levels(self):
        return self.k == 0 and self.quality["targets"] <= 2

    def index(self, slot, role, version):
        return dict(
            **{name: self.obs[name] for name in typed_schedule.KEYS},
            active=self.width,
            task_type=self.obs["effective"],
            classes=self.k,
            vocabulary="declared",
            origin=self.origin,
            role=role,
            blend=version,
            slot=slot,
        )


@dataclass(frozen=True, slots=True)
class Source:
    base: Option
    changed: Option | None

    def choose(self, percent):
        if self.changed is not None and bank.variant(self.base.key, percent):
            return self.changed
        return self.base


def option(arm, record, item, probe):
    obs = item["observed"]
    if (
        item["source_sha256"] != record["key"]
        or any(item[k] != obs[k] for k in typed_schedule.KEYS)
        or bank.exclusion(obs)
        or item["classes"] != obs["classes"]
        or item["task_type"] != obs["effective"]
        or item["active"] != obs["features"]["width"]
    ):
        raise ValueError("unexpected accepted candidate")
    if "probe" in item:
        quality = signal(obs, item["probe"])
    else:
        if item["corruption"] or probe is None:
            raise ValueError("missing probe")
        original = dict(obs, identity=record["original"], sha256=record["raw"])
        quality = signal(original, probe)
    return Option(
        arm,
        record.get("slot"),
        record["original"],
        obs,
        quality,
        item["corruption"],
        tuple(record.get("trim", ())),
    )


def validated(record, arm, probe):
    base = option(arm, record, record["base"], probe)
    second = record.get("variant")
    extra = None
    if second and "rejected" not in second:
        extra = option(arm, record, second, None)
        if (
            arm not in bank.AUGMENT
            or not extra.corruption
            or tuple(extra.corruption) != bank.variant(base.key, bank.MAX_MASK)
            or extra.k != base.k
            or extra.obs["minority"] != base.obs["minority"]
            or extra.typed != base.typed
            or extra.width != base.width
            or not extra.obs["support_missing"]
            or base.obs["support_missing"]
        ):
            raise ValueError("unexpected paired observation")
    return Source(base, extra)


def load_arm(root, pool, arm):
    location = root / "bank" / arm
    header, rows = wide.catalog(root) if arm == "wide" else bank.catalog(root, pool, arm)
    raw = (location / "items.jsonl").read_bytes()
    actual, *records = map(json.loads, raw.splitlines())
    proof = (location / "receipt.json").read_bytes()
    if (
        header != actual
        or not raw.endswith(b"\n")
        or len(records) != len(rows)
        or bank.digest(location, header, records) != json.loads(proof)
    ):
        raise ValueError(f"{arm} candidate manifest changed")
    result = dict(bank=table.sha(proof), positions=len(records))
    if arm in trim.ARMS:
        result["trim"] = trim.merge(root, arm, proof, records)
    probes = {}
    if arm not in (*bank.EXTRA, "wide"):
        _, meta, original = contrast.plan(root, pool, arm)
        found, checksum = contrast.load(root / f"probes-{arm}.jsonl", meta, original)
        result["probes"] = checksum
        probes = {r["identity"]: r for r in found}
    accepted = []
    for r, (_, row, _) in zip(records, rows, strict=True):
        if (
            r["original"] != row["identity"]
            or r["raw"] != row["sha256"]
            or r["key"] != row["source_sha256"]
            or (arm == "fresh" and r["slot"] != row["slot"])
            or ("rejected" in r) == ("base" in r)
        ):
            raise ValueError("unmatched provenance")
        if "base" in r:
            accepted.append(validated(r, arm, probes.get(r["original"])))
    result.update(eligible=len(accepted), variants=sum(r.changed is not None for r in accepted))
    return result, accepted


def collect(root, pool, exclude):
    by_key = defaultdict(list)
    proof = {}
    for arm in ARMS:
        receipt, candidates = load_arm(root, pool, arm)
        proof[arm] = receipt
        for candidate in candidates:
            by_key[candidate.base.key].append(candidate)
    used = set(exclude)
    chosen = []
    counts = Counter()
    for key, group in sorted(by_key.items()):
        selected = owner(key, [item.base.arm for item in group])
        item = next(candidate for candidate in group if candidate.base.arm == selected)
        fields = {key, item.base.identity, item.base.obs["sha256"]}
        if item.changed:
            fields.update((item.changed.identity, item.changed.obs["sha256"]))
        if (
            len(fields) != (5 if item.changed else 3)
            or fields & used
            or item.base.original in exclude
        ):
            raise ValueError("repeated source or overlap with the reference")
        used.update(fields)
        counts[selected] += 1
        chosen.append(item)
    return dict(inputs=proof, owned=counts), chosen
