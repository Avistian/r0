"""Identify a scheduled segment independently of a charged execution attempt."""

import json
from pathlib import Path


def request(selection, calls, index, revision, source, *, failed=None, restart=None):
    if type(index) is not int or not 0 <= index < len(calls):
        raise ValueError("invalid main segment index")
    call = calls[index]
    name = f"pretrain-{selection['total'] // 1_000_000}-{index:04d}"
    if restart is not None and index == 0:
        name += "-q2"
    attempt = 1 if failed is None else failed["attempt"] + 1
    return dict(
        arm="pretrain",
        campaign=selection,
        revision=revision,
        source=source,
        job=name if attempt == 1 else f"{name}-a{attempt}",
        attempt=attempt,
        retry_of=None if failed is None else failed["job"],
        cores=64,
        **({"restart": restart} if restart is not None else {}),
        **{k: call[k] for k in ("stage", "cursor", "first", "tables", "windows", "timeout")},
    )


def interrupted(root, record, name):
    """Only a named, terminal interruption can yield a fresh local preview."""
    packet = record["packet"]
    if root is None or packet["job"] != name:
        raise ValueError("different interrupted job")
    job = root / packet["job"]

    def read(key):
        path = job / f"{key}.json"
        if job.is_symlink() or path.is_symlink() or not path.is_file():
            raise ValueError("unresolved interruption")
        return json.loads(path.read_bytes())

    result = read("result")
    if (
        read("reservation") != record
        or type(result.get("exit_code")) is not int
        or result["exit_code"] not in (-9, -15)
        or result["app"] != read("app")["id"]
        or result["call"] != read("call")["id"]
        or any(Path(p).name in ("stopped.json", "stopped.pt") for p in result["files"])
        or any((job / file).exists() for file in ("stopped.json", "stopped.pt", "audit.json"))
    ):
        raise ValueError("no confirmed interruption or training halted for investigation")
    return packet


def sequence(selection, calls, index, rows, *, root=None, retry_of=None):
    """The funding history counts all attempts. Only a verified segment can advance."""
    booked = []

    def replace(name):
        if name is None:
            return None
        if not booked:
            raise ValueError("missing interrupted reservation")
        return interrupted(root, booked.pop(), name)

    for record in rows:
        packet = record["packet"]
        previous = replace(packet["retry_of"])
        expected = request(
            selection,
            calls,
            len(booked),
            packet["revision"],
            packet["source"],
            failed=previous,
            restart=packet.get("restart"),
        )
        if any(packet[k] != v for k, v in expected.items()):
            raise ValueError("different reserved sequence")
        booked.append(record)
    failed = replace(retry_of)
    if index != len(booked):
        raise ValueError("unexpected reservation sequence")
    return booked, failed
