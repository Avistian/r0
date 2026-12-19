"""Join every full-width Equal-weight attempt with its final delivery outcome."""

import statistics
from collections import Counter, defaultdict


def summarize(events):
    used = set()
    by_family = defaultdict(list)
    for row in events:
        if row["section"] == "batch":
            for slot in row["slots"]:
                key = row["trial"], slot
                if key in used:
                    raise ValueError("duplicate batch slot")
                used.add(key)
        elif row["section"] == "attempt" and row["group"] == "equal":
            if row["rows"] != 4096:
                raise ValueError("Equal-weight outside the first stage")
            by_family[row["family"]].append(row)
    summary = []
    for family, rows in sorted(by_family.items()):
        admitted = [r for r in rows if r["status"] == "accepted"]
        delivered = [r for r in admitted if (r["trial"], r["slot"]) in used]
        wall = [r["worker_wall"] for r in rows]
        raw = [r["raw_s"] for r in rows if "raw_s" in r]
        failures = Counter(
            r.get("reason", r["status"]).split(" ")[0] for r in rows if r["status"] != "accepted"
        )
        summary.append(
            dict(
                family=family,
                rows=4096,
                width=512,
                attempts=len(rows),
                generated=len(raw),
                admitted=len(admitted),
                delivered=len(delivered),
                median_raw_s=statistics.median(raw) if raw else None,
                median_wall_s=statistics.median(wall),
                p95_wall_s=sorted(wall)[int(0.95 * (len(wall) - 1))],
                cpu_wall_per_delivered_s=sum(wall) / len(delivered) if delivered else None,
                median_active=statistics.median(r["active"] for r in delivered)
                if delivered
                else None,
                all_active=sum(r["active"] == 512 for r in delivered),
                worker_peak_kib=max(r.get("peak_kib", 0) for r in rows),
                top_rejection=failures.most_common(1)[0][0] if failures else None,
            )
        )
    return summary
