"""Cross-check every resident benchmark before using measured timings for a forecast."""

from graph_supply import sizes


def results(phase, groups, clock):
    cases = sizes.cases(phase)
    warm = {w["name"]: w for w in groups["warmup"]}
    samples = groups["shape"]
    if len(warm) != len(groups["warmup"]) or len(samples) != len(cases):
        raise ValueError("incomplete variable shape receipt")
    for c, r in zip(cases, samples, strict=True):
        if (
            r["name"] != c.name
            or r["rows"] != c.rows
            or r["features"] != c.width
            or r["batch_size"] != c.batch_size
        ):
            raise ValueError("shape mismatch")
        rec = dict(
            name=c.name,
            rows=c.rows,
            width=c.width,
            classification=c.classification,
            batch=c.batch_size,
            status=r["status"],
            peak_gib=r["peak_gib"],
            updates=None,
            seconds=None,
            tables_s=None,
            mfu=None,
            flops=None,
        )
        initial = warm.pop(c.name, None)
        if r["status"] == "complete":
            if (
                not initial
                or initial["step"] != 1
                or initial["count"] != c.batch_size
                or initial["classification"] != c.classification
                or len(r["updates"]) != c.steps
                or any(t["classification"] != c.classification for t in r["updates"])
            ):
                raise ValueError("bad update count or head")
            clock(
                r["updates"],
                r,
                c.rows,
                first=2,
                pooled=True,
                batch_size=c.batch_size,
                width=c.width,
            )
            rec.update(
                updates=c.steps,
                seconds=r["seconds"],
                tables_s=r["tables_per_second"],
                mfu=r["mfu"],
                flops=r["flops"],
            )
        elif r["status"] != "oom":
            raise ValueError("unrecognized shape receipt")
        yield rec
    if warm:
        raise ValueError("unmatched shape warmup")
