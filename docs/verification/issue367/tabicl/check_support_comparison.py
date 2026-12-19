"""Exercise the fixed anchor, paired resampling and rejected panel changes on invented losses."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import support_comparison as compare


def require(condition):
    if not condition:
        raise AssertionError("incorrect comparison on the synthetic fixture")


def refuse(message, function, *args):
    try:
        function(*args)
    except ValueError as exc:
        require(message in str(exc))
    else:
        raise AssertionError(f"accepted invalid {message}")


def fixture():
    # Deliberately change the local constants and introduce large pure-noise losses.
    constants = np.tile([0.6, 0.5, 0.45, 0.4], (168, 1))
    records = {"constants": constants}
    for group, labels in compare.PAIRS.items():
        for i, label in enumerate(labels):
            skill = np.zeros_like(constants)
            if group == "varied":
                # Both the draw effect and the seed effect must cancel under paired resampling.
                for j, (_, _, k) in enumerate(compare.KEYS):
                    skill[j, 1] = (k - 3.5) * 0.01
                    skill[j, 3] = skill[j, 1] + (0.1 if i == 0 else 0.3)
            if group == "released":
                skill[:, :] = 0.4
            if group == "fixed":
                skill[:, 3] = 0.05
            loss = 0.5 * (1 - skill) / (1 + skill)
            loss[[k[1] == "null" for k in compare.KEYS], 3] = 1.5
            records[label] = loss
    return records


def numerical():
    records = fixture()
    report = compare.summarize(records)
    main = report["paired"]["familiar"]
    require(np.allclose(main["seed"], [0.05, 0.25]))
    require(np.allclose([main["mean"], *main["interval95"]], 0.15))
    require(np.allclose(list(main["task"].values()), 0.15))
    require(np.allclose(list(main["mechanism"].values()), 0.15))
    require(np.allclose(main["advantage"], [0, 0, 0, 0.15]))
    require(np.allclose(report["scores"]["fixed"]["signal"], [0, 0, 0, 0.05]))
    require(np.allclose(report["scores"]["varied"]["gap"], [0.4, 0.4, 0.4, 0.2]))
    require(np.allclose(report["scores"]["fixed"]["null_loss"]["binary"], [0.5] * 3 + [1.5]))
    require(np.allclose(report["scores"]["varied"]["null_skill"][-1], -0.5))
    # Alter one mechanism within a single task. Vary only the zero draw in both seeds.
    for label in compare.PAIRS["fixed"]:
        records[label][0, 3] = 0.5
    main = compare.summarize(records)["paired"]["familiar"]
    require(np.isclose(main["mean"], 0.15 + 0.05 / 144))
    require(np.isclose(main["task"]["binary"], 0.15 + 0.05 / 48))
    require(np.isclose(main["mechanism"]["tree"], 0.15 + 0.05 / 24))
    # An eight-draw resample of this cell hits draw zero between 0 and 3 times centrally.
    require(np.allclose(main["interval95"], [0.15, 0.15 + 0.15 / 144]))
    records.pop(compare.PAIRS["new-varied"][1])
    refuse("incomplete", compare.summarize, records)


def files(folder):
    rows = fixture()["constants"]
    path = folder / "constants.csv"
    compare.write_errors(path, rows)
    digest = compare.sha(path)
    require(np.array_equal(rows, compare.read_errors(path, digest)))
    data = list(csv.reader(path.read_text().splitlines()))
    path.write_text(path.read_text() + "\n")
    refuse("changed", compare.read_errors, path, digest)
    for change, message in (
        (lambda r: r.pop(), "keys"),
        (lambda r: r.__setitem__(1, r[2]), "keys"),
        (lambda r: r[1].__setitem__(4, "0"), "loss"),
        (lambda r: r[1].__setitem__(4, "NaN"), "loss"),
        (lambda r: r[1].__setitem__(3, "-1"), "loss"),
        (lambda r: r[1].__setitem__(6, "3.0"), "loss"),
        (lambda r: r[0].reverse(), "columns"),
    ):
        altered = [row.copy() for row in data]
        change(altered)
        with path.open("w", newline="") as stream:
            csv.writer(stream).writerows(altered)
        refuse(message, compare.read_errors, path, compare.sha(path))


if __name__ == "__main__":
    numerical()
    with TemporaryDirectory() as tmp:
        files(Path(tmp))
    print(json.dumps({"paired": "pass", "resampling": "pass", "mutations": 8}))
