"""Read an independently pinned, predictor-only benchmark pack, entirely offline."""

import csv
import hashlib
import re
from pathlib import Path

import numpy as np

CONTEXT = 614

ROOT = Path(__file__).resolve().parents[2] / "docs/verification/issue366/benchmark-audit"
SCOPE = "cbc762b00f38e28eb4113c0a774f64730e30183c04c03d4c57a07154c5f1e7dd"
COLUMNS = ("dataset", "origin", "version", "source_sha256", "sha256", "nominal", "clearance")
EXCLUDED = {23, 44, 1480, 1510}
ALIASES = (
    "cmc",
    "contraceptive",
    "wdbc",
    "breastcancerwisconsindiagnostic",
    "spambase",
    "abalone",
    "drybean",
    "fliroral",
    "ilpd",
    "indianliver",
)


def verify(path, expected):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected regular file {path.name}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"unexpected digest for {path.name}")


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def catalogs():
    path = ROOT / "scope.csv"
    verify(path, SCOPE)
    scope = {}
    for row in csv_rows(path):
        for key in ("dataset", "rows", "predictors"):
            row[key] = int(row[key])
        scope[row["dataset"]] = row
    return scope


def status(row, supplied):
    did = row["dataset"]
    item = supplied.get(did)
    name = re.sub("[^a-z0-9]", "", item["origin"].lower()) if item else ""
    if (
        did in EXCLUDED
        or any(alias in name for alias in ALIASES)
        or (item and item["clearance"] == "excluded")
    ):
        return "EXCLUDED"
    if row["rows"] < CONTEXT:
        return "SHORT"
    return "SUPPLIED" if item else "MISSING"


class NoContext(ValueError):
    """An empirical context cannot represent every predictor."""


def features(root, row, item):
    path = root / f"{row['dataset']}.npy"
    verify(path, item["sha256"])
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    if x.shape != (row["rows"], row["predictors"]) or x.dtype != np.float64:
        raise ValueError("unexpected predictor shape or dtype")
    nominal = tuple(map(int, item["nominal"].split()))
    if sorted(set(nominal)) != list(nominal) or any(j not in range(x.shape[1]) for j in nominal):
        raise ValueError("invalid nominal columns")
    for start in range(0, len(x), 1024):
        chunk = x[start : start + 1024]
        if np.isinf(chunk).any():
            raise ValueError("infinite predictors")
        levels = chunk[:, nominal]
        if np.any(np.isfinite(levels) & ((levels < 0) | (levels != np.floor(levels)))):
            raise ValueError("invalid nominal codes")
    from extra_real import SEEDS
    from local_extension import view
    from measure import descriptors

    draws = []
    for seed in SEEDS:
        idx = np.random.default_rng([seed, row["dataset"]]).choice(len(x), CONTEXT, replace=False)
        sample = view(x, idx, nominal)
        if not np.isfinite(sample).any(axis=0).all():
            raise NoContext
        draws.append(descriptors(sample, CONTEXT))
    return draws


def declarations(manifest, pin):
    verify(manifest, pin)
    scope = catalogs()
    supplied = {}
    with manifest.open(newline="") as stream:
        if next(csv.reader(stream), []) != list(COLUMNS):
            raise ValueError("invalid manifest header")
    for item in csv_rows(manifest):
        did = int(item["dataset"])
        if (
            tuple(item) != COLUMNS
            or did not in scope
            or did in supplied
            or not item["origin"].strip()
            or not item["version"].strip()
            or item["clearance"] not in {"excluded", "public-features-only"}
        ):
            raise ValueError("invalid source declaration")
        supplied[did] = item
    inventory = []
    hashes = set()
    for did, row in scope.items():
        state = status(row, supplied)
        inventory.append(dict(**row, status=state))
        if state == "SUPPLIED":
            for key in ("source_sha256", "sha256"):
                value = supplied[did][key]
                if not re.fullmatch("[0-9a-f]{64}", value) or value in hashes:
                    raise ValueError("invalid or reused benchmark digest")
                hashes.add(value)
    return inventory, supplied


def inputs(root, pin):
    inventory, supplied = declarations(root / "manifest.csv", pin)
    tables = {}
    for row in inventory:
        if row["status"] == "SUPPLIED":
            did = row["dataset"]
            try:
                draws = features(root, row, supplied[did])
            except NoContext:
                row["status"] = "NO_CONTEXT"
                continue
            tables.setdefault(row["task"], {})[did] = draws
            row["status"] = "MEASURED"
    return inventory, tables
