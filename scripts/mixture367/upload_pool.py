"""Plan or explicitly upload one pinned #367 arm to an isolated Modal volume."""

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

PINS = Path(__file__).resolve().parents[2] / "docs/verification/issue367/assembly/supply/pins.json"
ARMS = ("native", "history", "nine-wide", "equal-weight")
ENVIRONMENT = "r0-367"
SAMPLE_SIZE = 100


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Progress:
    """Report completed files, never work merely queued with the SDK."""

    def __init__(self, label, sizes, enabled):
        self.label = label
        self.sizes = sizes
        self.enabled = enabled
        self.terminal = sys.stderr.isatty()
        self.start = time.monotonic()
        self.last = self.start
        self.percent = -1
        self.width = 0
        self.count = self.done = 0
        self.advance(())

    def advance(self, names):
        if not self.enabled:
            return
        self.count += len(names)
        self.done += sum(self.sizes[name] for name in names)
        total = len(self.sizes)
        percent = self.count * 100 // total
        now = time.monotonic()
        if self.percent >= 0 and self.count < total:
            if self.terminal:
                if now - self.last < 0.2:
                    return
            elif percent // 5 == self.percent // 5 and now - self.last < 15:
                return
        self.last, self.percent = now, percent
        filled = percent * 14 // 100
        bar = "#" * filled + "-" * (14 - filled)
        mib = self.done / 2**20
        elapsed = max(now - self.start, 0.001)
        eta = "--:--"
        if self.count:
            minutes, seconds = divmod(round(elapsed * (total - self.count) / self.count), 60)
            eta = f"{minutes:02}:{seconds:02}"
        line = (
            f"{self.label:<7} [{bar}] {percent:3}% {self.count}/{total} "
            f"{mib:.0f} MiB {mib / elapsed:.1f} MiB/s ETA {eta}"
        )
        if self.terminal:
            line = line.ljust(self.width)
            self.width = len(line)
        print(
            line,
            file=sys.stderr,
            end="\r" if self.terminal and self.count < total else "\n",
            flush=True,
        )


def inventory(root, arm, pin, seed, *, progress=False):
    ready = root / "ready"
    if root.is_symlink() or ready.is_symlink() or not ready.is_dir():
        raise ValueError("invalid pool root or ready directory")
    publication = root / "published.json"
    ledger = root / "selection.jsonl"
    files = {}
    for path in (publication, ledger, *sorted(ready.rglob("*"))):
        name = f"pool/{path.relative_to(root).as_posix()}"
        if path.is_symlink() or not name.isprintable() or "\\" in name:
            raise ValueError("unsafe pool path")
        if path.is_dir() and path not in (publication, ledger):
            continue
        if not path.is_file():
            raise ValueError("expected regular pool file")
        files[name] = path

    hashing = Progress(
        "Hashing", {name: path.stat().st_size for name, path in files.items()}, progress
    )
    raw = publication.read_bytes()
    if not pin or hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("published.json differs from pin")
    packet = json.loads(raw)
    schedule = ready / "schedule.json"
    if (
        packet["version"] != "pilot-367-schedule-v1"
        or packet["status"] != "READY"
        or packet["arm"] != arm
        or packet["seed"] != seed
        or packet["ledger"] != sha(ledger)
        or not schedule.is_file()
    ):
        raise ValueError("pool arm, seed, ledger or schedule mismatch")

    schedule_raw = schedule.read_bytes()
    if hashlib.sha256(schedule_raw).hexdigest() != packet["schedule"]:
        raise ValueError("pool schedule digest mismatch")
    digests = {
        "pool/published.json": pin,
        "pool/selection.jsonl": packet["ledger"],
        "pool/ready/schedule.json": packet["schedule"],
    }
    for name, path in files.items():
        if name not in digests:
            digests[name] = sha(path)
        hashing.advance((name,))
    tasks = json.loads(schedule_raw)["tasks"]
    if not tasks:
        raise ValueError("empty pool schedule")
    payloads = set()
    for task in tasks:
        identity = task["identity"]
        name = f"pool/ready/{identity}.npz"
        if (
            not re.fullmatch("[0-9a-f]{64}", identity)
            or name not in files
            or files[name].stat().st_size != task["size"]
            or digests[name] != task["sha256"]
        ):
            raise ValueError("pool payload differs from pinned schedule")
        payloads.add(name)
    return files, digests, payloads


class ModalVolume:
    def __init__(self, name):
        import modal

        self.volume = modal.Volume.from_name(
            name, create_if_missing=True, environment_name=ENVIRONMENT, version=2
        )

    def upload(self, files):
        with self.volume.batch_upload(force=False) as batch:
            for name, path in files.items():
                batch.put_file(path, "/" + name)

    def download(self, name):
        return self.volume.read_file("/" + name)


def main(argv=None, *, pins=PINS, uploader=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--no-progress", action="store_true", help="Suppress progress on stderr")
    parser.add_argument(
        "--verify",
        choices=("sample", "full"),
        default="sample",
        help=f"Check metadata and up to {SAMPLE_SIZE} payloads (default), or every file",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--s2", action="store_true", help="use a separate tie-break volume")
    parser.add_argument("--s2-sha256", help="approved S2 published.json digest")
    args = parser.parse_args(argv)
    if args.s2 != (args.s2_sha256 is not None):
        parser.error("--s2 and --s2-sha256 must be supplied together")
    if args.execute and args.s2 and os.getenv("I_APPROVED_S2") != "yes":
        raise PermissionError("S2 upload requires I_APPROVED_S2=yes")
    if args.execute and os.getenv("I_APPROVED_PAID_RUN") != "yes":
        raise PermissionError("upload requires I_APPROVED_PAID_RUN=yes")
    volume = f"r0-367-pool-{args.arm}"
    if args.s2:
        volume += "-s2"
        pin = args.s2_sha256
    else:
        pin = json.loads(pins.read_bytes()).get(args.arm)
    progress = args.execute and not args.no_progress
    files, digests, payloads = inventory(
        args.pool, args.arm, pin, 36702 if args.s2 else 36701, progress=progress
    )
    manifest = "".join(f"{digest}  {name}\n" for name, digest in digests.items())
    if not args.execute:
        print(f"DRY RUN {ENVIRONMENT} {volume}")
        print(manifest, end="")
        return

    if uploader is None:
        if pins != PINS:
            raise ValueError("real uploads require repository pins")
        uploader = ModalVolume(volume)
    with TemporaryDirectory() as temp:
        path = Path(temp) / "manifest.sha256"
        path.write_bytes(manifest.encode())
        files["pool/manifest.sha256"] = path
        digests["pool/manifest.sha256"] = sha(path)
        sizes = {name: path.stat().st_size for name, path in files.items()}
        uploading = Progress("Upload", sizes, progress)
        # put_file only queues work. The batch context must exit successfully
        # before any files in it can be counted. Publish the receipt last.
        publication = files.pop("pool/published.json")
        files["pool/published.json"] = publication
        for names in batched(files, 64):
            uploader.upload({name: files[name] for name in names})
            uploading.advance(names)
    checks = list(digests)
    summary = f"{len(files)} files"
    if args.verify == "sample" and len(payloads) > SAMPLE_SIZE:
        checks = [name for name in digests if name not in payloads]
        checks.extend(random.Random(pin).sample(sorted(payloads), SAMPLE_SIZE))
        summary = (
            f"{len(checks)}/{len(files)} files (sampled {SAMPLE_SIZE}/{len(payloads)} payloads)"
        )
    verifying = Progress("Verify", {name: sizes[name] for name in checks}, progress)
    for name in checks:
        expected = digests[name]
        downloaded = hashlib.sha256()
        for block in uploader.download(name):
            downloaded.update(block)
        if downloaded.hexdigest() != expected:
            raise ValueError(f"download hash mismatch for {name}")
        verifying.advance((name,))
    print(f"VERIFIED {ENVIRONMENT} {volume} {summary}")


if __name__ == "__main__":
    main()
