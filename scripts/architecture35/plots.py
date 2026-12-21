"""Small, dependency-free SVGs from the anonymous, dataset-balanced bin masses."""

import math
from html import escape

ARMS = {
    "tabicl": ("A   Control", "#1D497F"),
    "axial": ("B   Interleaved", "#CB5216"),
    "latent-row": ("C1   Latent rows", "#007968"),
    "induced-icl": ("C2   Compressed context", "#8750A1"),
}


def text(x, y, label, size=14, *, anchor="start", bold=False):
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}"'
        f' font-weight="{650 if bold else 400}">{escape(str(label))}</text>'
    )


def frame(title, note, *, arms=ARMS):
    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="486" viewBox="0 0 1024 486" '
        'font-family="DejaVu Sans, sans-serif" fill="#213446" role="img">',
        f"<title>{escape(title)}</title><desc>{escape(note)}</desc>",
        '<rect width="1024" height="486" rx="14" fill="#F8FAFC"/>',
        text(32, 38, title, 23, bold=True),
        text(32, 64, note),
    ]
    for x, name in zip((34, 228, 440, 681)[: len(arms)], arms, strict=True):
        label, color = ARMS[name]
        items.extend(
            [
                f'<rect x="{x}" y="84" width="16" height="16" rx="3" fill="{color}"/>',
                text(x + 24, 97, label, 15, bold=True),
            ]
        )
    return items


def calibration(curves):
    arms = {a: v for a, v in ARMS.items() if a in curves}
    items = frame(
        "Calibration on the development panel",
        "Each dot represents one confidence bin. Larger dots carry more weight. "
        "The diagonal marks perfect calibration.",
        arms=arms,
    )
    for task, left in (("binary", 77), ("multiclass", 576)):
        items.append(text(left, 137, task.capitalize(), 17, bold=True))
        items.append(text(left + 383, 137, "Observed accuracy ↑", 13, anchor="end"))
        for j in range(6):
            x, y = left + 77 * j, 421 - 52 * j
            items.extend(
                [
                    f'<path d="M{x} 161V421M{left} {y}h385" fill="none" stroke="#D8DFE8"/>',
                    text(x, 442, f"{j * 20}%", 12, anchor="middle"),
                    text(left - 10, y + 4, f"{j * 20}%", 12, anchor="end"),
                ]
            )
        items.extend(
            [
                f'<path d="M{left} 421l385 -260" stroke="#74859B" stroke-dasharray="6 4"/>',
                text(left + 192, 470, "Mean confidence", anchor="middle"),
            ]
        )
        dots = []
        for arm, (_, color) in arms.items():
            data = curves[arm][task]
            mass = sum(d["mass"] for d in data if d)
            if len(data) != 10 or not math.isclose(mass, 1):
                raise ValueError("invalid calibration probability mass")
            for point in data:
                if not point:
                    continue
                m, c, a = point["mass"], point["confidence"], point["accuracy"]
                if not (0 < m <= 1.000001 and 0 <= c <= 1.000001 and 0 <= a <= 1.000001):
                    raise ValueError("invalid calibration probability")
                x, y, r = left + 385 * c, 421 - 260 * a, 2.4 + 9 * math.sqrt(m)
                dots.append(
                    (
                        m,
                        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{color}" '
                        f'fill-opacity=".57" stroke="{color}" stroke-width="1.3"/>',
                    )
                )
        items.extend(dot for _, dot in sorted(dots, reverse=True))
    return "\n".join([*items, "</svg>", ""])


def residuals(curves):
    arms = {a: v for a, v in ARMS.items() if a in curves}
    items = frame(
        "Where the regression errors fall",
        "Residual equals prediction minus target, divided by the query target standard deviation. "
        "Bars show mass in each bin.",
        arms=arms,
    )
    values = {a: curves[a]["regression"] for a in arms}
    for v in values.values():
        if len(v) != 12 or not math.isclose(sum(v), 1) or min(v) < 0:
            raise ValueError("invalid residual probability mass")
    top = math.ceil(10 * max(max(v) for v in values.values())) / 10
    for j in range(5):
        y = 407 - 65 * j
        items.extend(
            [
                f'<path d="M66 {y}h912" stroke="#D8DFE8"/>',
                text(58, y + 4, f"{top * j / 4:.1%}", 12, anchor="end"),
            ]
        )
    for i, edge in enumerate(
        ("−∞", "−3", "−2", "−1", "−0.5", "−0.25", "0", "0.25", "0.5", "1", "2", "3", "+∞")
    ):
        x = 66 + 76 * i
        items.extend(
            [f'<path d="M{x} 407v6" stroke="#74859B"/>', text(x, 434, edge, 13, anchor="middle")]
        )
    items.append('<g id="bins">')
    for i in range(12):
        for j, (arm, (_, color)) in enumerate(arms.items()):
            x = 66 + i * 76 + 10 + j * 14
            h = 260 * values[arm][i] / top
            items.append(
                f'<rect x="{x}" y="{407 - h:.2f}" width="12" height="{h:.2f}" fill="{color}"/>'
            )
    items.extend(
        [
            "</g>",
            text(520, 465, "Standardized residual bin boundaries", anchor="middle"),
            "</svg>",
            "",
        ]
    )
    return "\n".join(items)


def effects(decision, *, steps=5000):
    """Keep the average and each task on one Skill scale with paired percentile intervals."""
    data = []
    arms = [a for a in ARMS if a in decision["cells"]]
    for group, task in enumerate(("overall", "binary", "multiclass", "regression")):
        for i, arm in enumerate(arms[1:]):
            effect = decision["cells"][arm]["vs_control"]
            if group:
                delta, interval = effect["by_task"][task], effect["task_ci95"][task]
            else:
                delta, interval = effect["overall"], effect["ci95"]
            lo, hi = interval
            if not (math.isfinite(delta) and -math.inf < lo <= hi < math.inf):
                raise ValueError("invalid paired interval")
            data.append((task, arm, 157 + group * 76 + 22 * i, delta, lo, hi))

    values = [x for row in data for x in row[-3:]]
    low, high = min(-1, math.floor(100 * min(values))), max(1, math.ceil(100 * max(values)))
    stride = math.ceil((high - low) / 6)
    left = math.floor(low / stride) * stride
    right = math.ceil(high / stride) * stride

    def position(value):
        return round(211 + 485 * (100 * value - left) / (right - left), 1)

    items = frame(
        f"Skill difference from the control after {steps:,} updates",
        "Dots show paired means. Lines show 95% intervals from resampling datasets. "
        "Values to the right of zero favor the challenger.",
        arms=arms,
    )
    items.extend(
        [
            text(32, 130, "Task", bold=True),
            text(152, 130, "Arm", bold=True),
            text(796, 130, "Mean", anchor="end", bold=True),
            text(990, 130, "95% interval", anchor="end", bold=True),
        ]
    )
    for i in range(left, right + 1, stride):
        value = i / 100
        x = position(value)
        items.extend(
            [
                f'<path d="M{x} 144V442" stroke="#D8DFE8"/>',
                text(x, 464, f"{value:+.2f}" if i else "0", 12, anchor="middle", bold=not i),
            ]
        )
    items.append(f'<path d="M{position(0)} 144V442" stroke="#1D497F" stroke-width="1.6"/>')
    items.append('<g id="contrasts">')
    for task, arm, y, delta, lo, hi in data:
        label, color = ARMS[arm]
        if arm == "axial":
            items.extend(
                [
                    f'<path d="M32 {y - 16}H990" stroke="#D8DFE8"/>',
                    text(32, y + 27, task.capitalize(), bold=True),
                ]
            )
        items.extend(
            [
                f"<g><title>{task} · {label}</title>",
                text(168, y + 5, label.split()[0], anchor="middle", bold=True),
                f'<path d="M{position(lo)} {y}H{position(hi)}" stroke="{color}" '
                'stroke-width="3" stroke-linecap="round"/>',
                f'<circle cx="{position(delta)}" cy="{y}" r="5" fill="{color}"/>',
                text(796, y + 5, f"{delta:+.4f}", anchor="end", bold=True),
                text(990, y + 5, f"[{lo:+.4f}, {hi:+.4f}]", anchor="end"),
                "</g>",
            ]
        )
    return "\n".join([*items, "</g>", "</svg>", ""])


def render(out, curves):
    for name, plot in (("calibration", calibration), ("residuals", residuals)):
        (out / f"{name}.svg").write_text(plot(curves))


def intervention(original, repaired):
    """Compare final models on the same 24 diagnostic tables, excluding the older control."""
    keys = [(a, s) for a in ARMS for s in (36701, 36702)]

    def paired(rows):
        results = {}
        for r in rows:
            if r["task"] != "regression" or r["arm"] == "historical":
                continue
            key = r["arm"], int(r["seed"])
            values = float(r["error"]), float(r["shuffled_error"])
            if (
                key in results
                or int(r["tables"]) != 24
                or not all(0 <= x < math.inf for x in values)
            ):
                raise ValueError("invalid intervention table")
            results[key] = values
        if set(results) != set(keys):
            raise ValueError("incomplete intervention")
        return results

    panels = paired(original), paired(repaired)
    upper = max(1, math.ceil(4 * max(max(v) for p in panels for v in p.values())) / 4)
    items = frame(
        "Do predictions depend on context labels?",
        "Mean RMSE on the same 24 synthetic regression tables. The colored dot uses the "
        "correct labels. The ring uses shuffled labels.",
    )
    items.extend([text(32, 138, "Arm", bold=True), text(91, 138, "Seed", bold=True)])
    for i, (arm, seed) in enumerate(keys):
        y = 174 + i * 35
        if i % 2 == 0:
            items.append(f'<path d="M32 {y - 17}H987" stroke="#D8DFE8"/>')
        items.extend([text(32, y + 5, ARMS[arm][0].split()[0], bold=True), text(89, y + 5, seed)])
    titles = ("AdamW  ·  7,500 updates", "Muon  ·  5,000 updates")
    for start, label in zip((180, 600), titles, strict=True):
        items.extend(
            [
                text(start, 138, label, 16, bold=True),
                text(start + 377, 138, "RMSE", 13, anchor="end"),
            ]
        )
        for j in range(5):
            x = start + 75 * j
            items.extend(
                [
                    f'<path d="M{x} 157V437" stroke="#D8DFE8"/>',
                    text(x, 456, f"{upper * j / 4:.2f}", 12, anchor="middle"),
                ]
            )
    items.append('<g id="effects">')
    for start, panel in zip((180, 600), panels, strict=True):
        for i, key in enumerate(keys):
            y = 174 + i * 35
            _, color = ARMS[key[0]]
            real, shuffled = panel[key]
            x = start + 300 * real / upper
            end = start + 300 * shuffled / upper
            items.extend(
                [
                    f"<g><title>{key[0]} {key[1]} · {real:.6f} / {shuffled:.6f}</title>",
                    f'<path d="M{x:.1f} {y}H{end:.1f}" stroke="{color}" stroke-width="2.5"/>',
                    f'<circle cx="{end:.1f}" cy="{y}" r="8" fill="#F8FAFC" '
                    'stroke="#556475" stroke-width="2"/>',
                    f'<circle cx="{x:.1f}" cy="{y}" r="5" fill="{color}"/>',
                    text(start + 377, y + 5, f"{real:.3f}", 14, anchor="end", bold=True),
                    "</g>",
                ]
            )
    return "\n".join([*items, "</g>", "</svg>", ""])
