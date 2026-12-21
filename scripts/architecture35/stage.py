"""Upload the authenticated synthetic ranks once, outside any paid GPU call."""

import argparse
import hashlib
import io
import json
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import continuation, frozen

CHUNK = 64 << 20
SIZE = 6117769216


def encode(source, chunk=CHUNK):
    with source.open("rb") as stream:
        index = 0
        while raw := stream.read(chunk):
            yield f"part-{index:04}.z", zlib.compress(raw, 1)
            index += 1


def decode(parts, target, size, digest, chunk=CHUNK):
    """Bound decompression and verify the whole file before exposing it to training."""
    tmp = target.with_suffix(".partial")
    checksum = hashlib.sha256()

    def part(i):
        expected = min(size - i * chunk, chunk)
        path = parts / f"part-{i:04}.z"
        if path.stat().st_size > 2 * chunk:
            raise ValueError("oversized training chunk")
        unit = zlib.decompressobj()
        try:
            raw = unit.decompress(path.read_bytes(), expected + 1)
        except zlib.error as exc:
            raise ValueError("corrupt training chunk") from exc
        if len(raw) != expected or not unit.eof or unit.unused_data:
            raise ValueError("unexpected training chunk length")
        return raw

    count = (size + chunk - 1) // chunk
    with tmp.open("xb") as file, ThreadPoolExecutor(max_workers=4) as readers:
        for i in range(0, count, 8):
            for raw in readers.map(part, range(i, min(count, i + 8))):
                checksum.update(raw)
                file.write(raw)
            print(f"stage=cache parts={min(count, i + 8)}/{count}", flush=True)
    if checksum.hexdigest() != digest:
        raise ValueError("wrong reconstructed training cache")
    tmp.replace(target)


def upload(volume, source):
    size = 0
    count = (source.stat().st_size + CHUNK - 1) // CHUNK
    for i, (name, data) in enumerate(encode(source), 1):
        for attempt in range(4):
            try:
                # The volume is fresh and private. A lost acknowledgement can be replayed.
                with volume.batch_upload(force=True) as batch:
                    batch.put_file(io.BytesIO(data), name, mode=0o444)
                break
            except Exception:
                if attempt == 3:
                    raise
                print(f"stage=upload retry={attempt + 1} part={i}", flush=True)
                time.sleep(2**attempt)
        size += len(data)
        print(f"stage=upload parts={i}/{count} bytes={size}", flush=True)
    return size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--extend", action="store_true")
    args = parser.parse_args()
    meta = frozen.verify(args.cache, extend=args.extend)
    source = args.cache / "ranks.bin"
    expected_size = continuation.SIZE if args.extend else SIZE
    if source.stat().st_size != expected_size or frozen.sha(source) != meta["data"]:
        raise ValueError("unapproved training cache")
    if not args.upload:
        print("stage=verified")
        return
    if args.receipt.exists():
        raise ValueError("use a fresh staging receipt")
    if args.extend:
        from . import watch

        watch.preflight()
    import modal
    from mixture367.modal_reference import personal_account

    personal_account("pszar92")
    with modal.Volume.ephemeral(environment_name="r0-367") as volume:
        size = upload(volume, source)
        with args.receipt.open("x") as file:
            json.dump(dict(volume=volume.object_id, data=meta["data"], bytes=size), file)
        input("stage=ready Press Enter to release this temporary volume after the last run.\n")


if __name__ == "__main__":
    main()
