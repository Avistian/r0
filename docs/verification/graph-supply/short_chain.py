"""Exercise twelve real but shortened Stage A windows and a mid-chain restart.

Use the version that generated the measured and screened layout. Only the
first pass counts toward delivery. The second pass has one fewer producer.
"""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from graph_supply import curriculum, graph, relay
from graph_supply_audit import relay_replay
from height_cost import check, write

SIZE = 200
SPLIT = 6
COUNT = 12


def sources():
    cases = []
    for i in range(COUNT):
        window = curriculum.Window(i, "A", i * SIZE, SIZE, 3670001 + i)
        base = window.case(recipe="C128M6", balanced=True, measured=True, screened=True)
        cases.append(replace(base, workers=2, pages=8))
    return tuple(cases)


def events(path):
    return [json.loads(row) for row in (path / "events.jsonl").read_bytes().splitlines()]


def suffix(rows, groups):
    for row in rows:
        if row["section"] == "grant":
            if row["segment"] >= SPLIT:
                yield dict(row, segment=row["segment"] - SPLIT)
        elif row["section"] == "update" and row["gid"] >= groups:
            yield dict(row, gid=row["gid"] - groups)


def checked(path):
    series = relay.Series(sources())
    rows = events(path)
    tape = series.replay(rows)
    check(series.total == COUNT * SIZE, "unexpected size")
    return series, rows, tape


def summarize(series, rows, tape):
    for i, win in enumerate(tape.windows):
        attempts = [r for r in rows if r["section"] == "attempt" and series.index(r["gid"]) == i]
        extra = [r for r in rows if r["section"] == "extra-attempt" and series.index(r["gid"]) == i]
        values = [(gid, win.expected(gid)) for gid in win.order]
        digest = hashlib.sha256(json.dumps(values).encode()).hexdigest()
        accepted = sum(r["status"] == "accepted" for r in attempts)
        check(accepted == SIZE, "incomplete window")
        yield dict(
            window=i,
            seed=win.case.seed,
            offset=win.case.offset,
            groups=len(values),
            cursor=(i + 1) * SIZE,
            tables=accepted,
            refused=len(attempts) - SIZE,
            extra=len(extra),
            grants=len(win.grants),
            ordered_sha256=digest,
        )


def run(upstream, root, *, repeat):
    graph.install(upstream)
    if not repeat:
        root.mkdir()
        relay_replay.inspect(sources(), out=root)
        write(root, "first-windows", list(summarize(*checked(root))))
        return
    series, rows, tape = checked(root)
    base = series.ends[SPLIT - 1]
    sub = tuple(replace(c, workers=1) for c in series.cases[SPLIT:])
    restart = relay.Series(sub).replay(suffix(rows, base))
    expected = tape.windows[SPLIT:]
    check(len(expected) == len(sub), "invalid split")
    folder = root / "regenerated"
    folder.mkdir()
    second = relay_replay.inspect(sub, replay=restart, out=folder)
    for a, b in zip(expected, second.windows, strict=True):
        check(
            a.order == b.order
            and a.grants == b.grants
            and all(a.expected(g) == b.expected(g) for g in a.order),
            "input replay mismatch",
        )
    saved = list(summarize(series, rows, tape))[SPLIT:]
    replayed = list(summarize(relay.Series(sub), events(folder), second))
    for before, after in zip(saved, replayed, strict=True):
        for key in (
            "seed",
            "offset",
            "groups",
            "tables",
            "grants",
            "ordered_sha256",
            "refused",
            "extra",
        ):
            check(before[key] == after[key], "changed replay " + key)
    write(root, "repeated-windows", replayed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--repeat", action="store_true")
    run(**vars(p.parse_args()))
