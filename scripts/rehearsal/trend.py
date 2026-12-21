"""Read the latest like-for-like losses on the operator host, including delayed reviews."""

import json
import math
from itertools import pairwise

TASKS = ("binary", "multiclass", "regression")


def history(rows):
    if any(t >= u for (t, _), (u, _) in pairwise(rows)):
        raise ValueError("unexpected checkpoint order")
    panel = None
    for t, folder in rows:
        scores = json.loads((folder / "A.json").read_bytes())["scores"]
        key = (
            scores["scope"],
            scores["datasets"],
            scores["context_cap"],
            scores["splits"],
            scores["queries"],
        )
        panel = panel or scores["panel"]
        if not panel or key != ("A", 48, 4096, 2, 128) or scores["panel"] != panel:
            raise ValueError("different validation panel")
        losses = [scores["by_task"][task]["relative_loss"] for task in TASKS]
        if not all(math.isfinite(x) and x >= 0 for x in losses) or not math.isclose(
            sum(losses) / 3, scores["loss"]
        ):
            raise ValueError("unexpected task losses")
        yield t, (scores["loss"], *losses)


def render(rows):
    """Report signed changes over known points. Do not interpolate a missing checkpoint."""
    points = list(history(rows))
    if len(points) < 2:
        return "<p>Change in relative loss pending another matched checkpoint.</p>"
    body = []
    for t, values in points[-6:]:
        numbers = "".join(f"<td>{x:.4f}</td>" for x in values)
        body.append(f"<tr><th scope='row'>{t:,}</th>{numbers}</tr>")
    before, after = points[-2:]
    delta = "".join(
        f"<td>{b - a:+.4f}</td>" for a, b in zip(before[1], after[1], strict=True)
    ).replace("-", "−")
    return f"""<section>
<h3>Recent validation loss</h3>
<p>Lower is better. Each task compares the model with a constant prediction from its context.
The mean gives each task equal weight.</p>
<div style="overflow:auto"><table style="width:100%;text-align:right;font-size:.88em;
font-variant-numeric:tabular-nums;border-spacing:.65em .3em">
<thead><tr><th>Tables</th><th>Mean</th><th>Binary</th>
<th>Multiclass</th><th>Regression</th></tr></thead>
<tbody>{"".join(body)}</tbody>
<tfoot><tr><th>Change</th>{delta}</tr></tfoot></table></div>
<small>Change from {before[0]:,} to {after[0]:,} tables. Negative means improvement.
Local validation can finish out of order. Only scored checkpoints appear here.</small>
</section>"""


def matched(rows, control):
    """Compare the latest shared total, even if the two runs are in different stages."""
    paths = {0: control / "initial"}
    offsets = {"A": 0, "B": 981200, "C": 997600}
    for path in (control / "curve").glob("[ABC]-???????"):
        t = offsets[path.name[0]] + int(path.name[2:])
        if (path / "A.json").is_file():
            if t in paths:
                raise ValueError("duplicate control score")
            paths[t] = path
    first = json.loads((paths[0] / "A.json").read_bytes())
    init = json.loads((rows[0][1] / "A.json").read_bytes())
    if not first.get("weights") or first["weights"] != init.get("weights") or rows[0][0] != 0:
        raise ValueError("different initial weights")
    if first["scores"]["panel"] != init["scores"]["panel"]:
        raise ValueError("different baseline panel")
    newer = dict(history(rows))
    old = dict(history([(t, paths[t]) for t in sorted(paths) if t in newer]))
    total = max(old)
    if not total:
        return "<p>Control comparison pending a shared training checkpoint.</p>"
    body = []
    for label, x, y in zip(
        ("Mean", "Binary", "Multiclass", "Regression"), old[total], newer[total], strict=True
    ):
        delta = f"{y - x:+.5f}".replace("-", "−")
        body.append(
            f"<tr><th scope='row'>{label}</th><td>{x:.5f}</td><td>{y:.5f}</td><td>{delta}</td></tr>"
        )
    return f"""<section>
<h3>Matched results · {total:,} tables each</h3>
<p>Relative loss with up to 4,096 context labels. A negative change favors the rising run.</p>
<div style="overflow:auto"><table style="width:100%;text-align:right;font-size:.88em;
font-variant-numeric:tabular-nums;border-spacing:.65em .3em">
<thead><tr><th>Task</th><th>Control</th><th>Rising</th><th>Change</th></tr></thead>
<tbody>{"".join(body)}</tbody></table></div>
<small>Only checkpoints at identical training counts enter this comparison.</small></section>"""
