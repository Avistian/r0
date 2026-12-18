"""Build the offline student exercises from the complete paired error matrix."""

import argparse
import hashlib
import json
from pathlib import Path

import course_replay as replay

TEMPLATE = Path(__file__).parent / "course" / "workshop.py.in"


def notebook(program):
    cells = []
    for i, block in enumerate(program.split("# %%")[1:], 1):
        marker, text = block.rstrip().split("\n", 1)
        cell = dict(id=f"lesson-{i:02}", metadata={})
        if marker.strip() == "[markdown]":
            lines = text.splitlines()
            if any(not line.startswith("#") for line in lines):
                raise ValueError("unexpected prose line")
            value = "\n".join(line[1:].removeprefix(" ") for line in lines)
            cell.update(cell_type="markdown", source=value)
        elif not marker:
            compile(text, "workshop", "exec")
            cell.update(cell_type="code", source=text, outputs=[], execution_count=None)
        else:
            raise ValueError("unknown exercise block")
        cells.append(cell)
    return dict(
        nbformat=4,
        nbformat_minor=5,
        metadata=dict(
            kernelspec=dict(display_name="Python 3", name="python3", language="python"),
            language_info=dict(name="python"),
        ),
        cells=cells,
    )


def build(raw, expected, target):
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected:
        raise ValueError("the dataset error digest differs")
    names, *_ = replay.errors(raw)
    if tuple(names) != replay.NAMES:
        raise ValueError("the exercise requires all six recipes")
    program = (
        TEMPLATE.read_text(encoding="utf-8")
        .replace("__DIGEST__", digest)
        .replace("__NAMES__", repr(names))
        .replace("__LABELS__", repr(replay.LABELS))
    )
    document = json.dumps(notebook(program), ensure_ascii=False, indent=1) + "\n"
    materials = {
        "workshop.ipynb": document.encode(),
        "workshop.py": program.encode(),
        "course_replay.py": Path(replay.__file__).read_bytes(),
        "errors.csv": raw,
    }
    target.mkdir()
    for name, data in materials.items():
        with (target / name).open("xb") as file:
            file.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--errors", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.errors.read_bytes(), args.sha256, args.out)
