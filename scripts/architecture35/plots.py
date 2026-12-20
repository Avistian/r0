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


def frame(title, note):
    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="486" viewBox="0 0 1024 486" '
        'font-family="DejaVu Sans, sans-serif" fill="#213446" role="img">',
        f"<title>{escape(title)}</title><desc>{escape(note)}</desc>",
        '<rect width="1024" height="486" rx="14" fill="#F8FAFC"/>',
        text(32, 38, title, 23, bold=True),
        text(32, 64, note),
    ]
    for x, (label, color) in zip((34, 228, 440, 681), ARMS.values(), strict=True):
        items.extend(
            [
                f'<rect x="{x}" y="84" width="16" height="16" rx="3" fill="{color}"/>',
                text(x + 24, 97, label, 15, bold=True),
            ]
        )
    return items


def calibration(curves):
    items = frame(
        "Calibration on the development panel",
        "Each dot represents one confidence bin. Larger dots carry more weight. "
        "The diagonal marks perfect calibration.",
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
        for arm, (_, color) in ARMS.items():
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
    items = frame(
        "Where the regression errors fall",
        "Residual equals prediction minus target, divided by the query target standard deviation. "
        "Bars show mass in each bin.",
    )
    values = {a: curves[a]["regression"] for a in ARMS}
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
        for j, (arm, (_, color)) in enumerate(ARMS.items()):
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


def render(out, curves):
    for name, plot in (("calibration", calibration), ("residuals", residuals)):
        (out / f"{name}.svg").write_text(plot(curves))
