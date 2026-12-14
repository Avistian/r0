"""Stage the pinned #367 TabArena selection panel. Only the operator fetches or uploads."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DESCRIPTORS = ROOT / "docs/verification/issue366/search/robust/tabarena.csv"
SHA256 = "47cf502c2ba141e790eb60e886c135d364d7a2492c2acb6b1c21e5f31f026bb0"
EXCLUDED = {46912: "Bioresponse", 46933: "hiva_agnostic", 46953: "QSAR-TID-11"}
VOLUME = "r0-tabarena-v01"
ENVIRONMENT = "r0-367"
VERSION = "tabarena-selection-v01-stage-v1"
RECEIPT = "manifest.sha256.json"
CHECKSUMS = "manifest.sha256"


def panel():
    raw = DESCRIPTORS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("TabArena descriptor SHA-256 mismatch")
    rows = [
        {key: int(value) for key, value in row.items()}
        for row in csv.DictReader(raw.decode().splitlines())
    ]
    if {r["did"] for r in rows if r["predictors"] > 256} != EXCLUDED.keys():
        raise ValueError("unexpected TabArena wide-table exclusions")
    result = {r["did"]: r for r in rows if r["did"] not in EXCLUDED}
    if len(result) != 48:
        raise ValueError("expected 48 selection tables")
    return result


class OpenML:
    """Compare the public description with the separately fetched sklearn result."""

    def describe(self, did):
        from urllib.request import urlopen

        with urlopen(f"https://www.openml.org/api/v1/json/data/{did}", timeout=60) as response:
            return json.load(response)["data_set_description"]

    def fetch(self, did):
        from sklearn.datasets import fetch_openml

        return fetch_openml(data_id=did, as_frame=True, cache=False)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parquet(spec, fetcher, path):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    did = spec["did"]
    card = fetcher.describe(did)
    label = card.get("default_target_attribute")
    name = card.get("name")
    version = card.get("version")
    if str(card.get("id")) != str(did) or not name or not label or not version:
        raise ValueError(f"{did}: incomplete OpenML identity")
    dataset = fetcher.fetch(did)
    for field in ("id", "name", "version", "default_target_attribute"):
        if str(dataset.details.get(field)) != str(card[field]):
            raise ValueError(f"{did} {name}: changed {field}")
    x, y = dataset.data, dataset.target
    if not isinstance(y, pd.Series) or y.name != label or not y.index.equals(x.index):
        raise ValueError(f"{did} {name}: unexpected target")
    if x.shape != (spec["rows"], spec["predictors"]):
        raise ValueError(f"{did} {name}: unexpected shape {x.shape}")
    if not x.columns.is_unique or "target" in x or label in x or y.isna().any():
        raise ValueError(f"{did} {name}: duplicate columns or missing target")
    if spec["classes"]:
        y = y.astype("string")
        if y.nunique() != spec["classes"]:
            raise ValueError(f"{did} {name}: unexpected class count")
    elif not pd.api.types.is_numeric_dtype(y.dtype) or pd.api.types.is_bool_dtype(y.dtype):
        raise ValueError(f"{did} {name}: expected a regression target")

    def column(series):
        if pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(
            series.dtype
        ):
            return pa.array(series, from_pandas=True)
        return pa.array(series.astype(object).astype("string"), type=pa.string(), from_pandas=True)

    table = pa.table({**{col: column(x[col]) for col in x}, "target": column(y)})
    pq.write_table(table, path)
    return dict(**spec, name=name, target=label, version=str(version), sha256=digest(path))


def manifests(folder, files):
    record = dict(version=VERSION, descriptor_sha256=SHA256, files=files)
    receipt = folder / RECEIPT
    receipt.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    hashes = {name: data["sha256"] for name, data in files.items()}
    hashes[RECEIPT] = digest(receipt)
    (folder / CHECKSUMS).write_text(
        "".join(f"{sha}  {name}\n" for name, sha in sorted(hashes.items()))
    )
    hashes[CHECKSUMS] = digest(folder / CHECKSUMS)
    return hashes


def prepare(out, ids, specs, fetcher, force):
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / RECEIPT
    files = {}
    if receipt.exists():
        record = json.loads(receipt.read_bytes())
        if record["version"] != VERSION or record["descriptor_sha256"] != SHA256:
            raise ValueError("unexpected local manifest version or descriptor")
        files = record["files"]
        if files.keys() - {f"{i}.parquet" for i in specs}:
            raise ValueError("unexpected local manifest entries")
    with TemporaryDirectory(dir=out) as scratch:
        temp = Path(scratch)
        if receipt.exists():
            manifests(temp, files)
            for name in (RECEIPT, CHECKSUMS):
                if not (out / name).exists() or digest(out / name) != digest(temp / name):
                    raise ValueError(f"changed local {name}")
        for did in ids:
            filename = f"{did}.parquet"
            path = out / filename
            previous = files.get(filename)
            if path.exists():
                if previous and previous["sha256"] == digest(path):
                    print(f"LOCAL VERIFIED {filename}")
                    continue
                if not force:
                    raise ValueError(
                        f"{filename} local hash mismatch or untracked file, use --force"
                    )
                print(f"REPLACING LOCAL {filename}")
            print(f"FETCHING {filename}", flush=True)
            row = parquet(specs[did], fetcher, temp / filename)
            if previous and row != previous and not force:
                raise ValueError(f"{filename} changed on refetch, use --force")
            (temp / filename).replace(path)
            files[filename] = row
            manifests(temp, files)
            for name in (RECEIPT, CHECKSUMS):
                (temp / name).replace(out / name)
            print(f"STAGED {filename} {row['sha256']}")
    return {f"{i}.parquet": files[f"{i}.parquet"] for i in ids}


class ModalVolume:
    """Only operator-approved uploads open a handle to the staging Volume."""

    def __init__(self):
        import modal

        self.volume = modal.Volume.from_name(
            VOLUME, environment_name=ENVIRONMENT, create_if_missing=True
        )

    def download(self, name, dest):
        with dest.open("wb") as stream:
            for chunk in self.volume.read_file("/" + name):
                stream.write(chunk)

    def put(self, path, force):
        with self.volume.batch_upload(force=force) as batch:
            batch.put_file(path, "/" + path.name)


def upload(out, selected, uploader, force):
    with TemporaryDirectory() as scratch:
        temp = Path(scratch)
        # A subset upload describes only its selected tables, even from a full local folder.
        hashes = manifests(temp, selected)
        pending = {}
        for name, sha in hashes.items():
            dest = temp / "download"
            try:
                uploader.download(name, dest)
            except FileNotFoundError:
                pending[name] = False
                continue
            if digest(dest) != sha:
                if not force:
                    raise ValueError(f"{name} remote hash mismatch, use --force to replace it")
                pending[name] = True
        # Check all conflicts before writing. Publish table files before the manifests.
        for name, sha in hashes.items():
            if name in pending:
                path = (out if name in selected else temp) / name
                if digest(path) != sha:
                    raise ValueError(f"{name} local file changed during upload")
                print(f"{'REPLACING REMOTE' if pending[name] else 'UPLOADING'} {name}")
                uploader.put(path, pending[name])
                uploader.download(name, dest)
                if digest(dest) != sha:
                    raise ValueError(f"{name} download hash mismatch")
            print(f"REMOTE VERIFIED {name} {sha}")


def main(argv=None, *, fetcher=None, uploader=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/tabarena-v01"))
    parser.add_argument("--only", help="comma-separated OpenML dataset IDs")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-upload", action="store_true")
    parser.add_argument("--force", action="store_true", help="replace conflicting files")
    args = parser.parse_args(argv)
    specs = panel()
    ids = list(specs) if args.only is None else [int(v) for v in args.only.split(",")]
    if len(set(ids)) != len(ids) or set(ids) - specs.keys():
        raise ValueError("--only requires unique IDs from the 48-table panel")
    print(f"{ENVIRONMENT}/{VOLUME}  descriptor SHA-256 {SHA256}")
    if args.dry_run:
        for did in ids:
            row = specs[did]
            print(
                f"{did} rows={row['rows']} predictors={row['predictors']} "
                f"classes={row['classes']} -> {args.out / f'{did}.parquet'}"
            )
        print(f"DRY RUN {len(ids)} tables. No downloads, writes or uploads.")
        return 0
    if not args.skip_upload and os.environ.get("I_APPROVED_PAID_RUN") != "yes":
        raise ValueError("upload requires I_APPROVED_PAID_RUN=yes")
    selected = prepare(args.out, ids, specs, fetcher or OpenML(), args.force)
    if not args.skip_upload:
        upload(args.out, selected, uploader or ModalVolume(), args.force)
    print(f"VERIFIED {len(ids)} tables ({'local' if args.skip_upload else 'local and remote'})")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(f"staging failed: {exc}") from exc
