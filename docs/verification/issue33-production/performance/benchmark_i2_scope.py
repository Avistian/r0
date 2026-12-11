"""Paired public I2 census case; before removes only the eight new outer scopes."""

import argparse
import hashlib
import importlib
import json
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

TARGETS = (
    ("i2_typed_batch_geometry", "sample_i2_typed_batch"),
    ("i2_typed_batch_decoding", "i2_typed_batch_from_dict"),
    ("i2_batch_geometry", "sample_i2_batch_geometry"),
    ("i2_batch_output", "i2_batch_from_dict"),
    ("i2_converted_geometry", "sample_i2_converted_geometry"),
    ("i2_converted_output", "i2_converted_from_dict"),
    ("i2_geometry", "sample_i2_geometry"),
    ("i2_geometry", "SampledI2Geometry.validate_custody"),
)


def disable_new_scopes() -> list[str]:
    removed: list[str] = []
    for module_name, attribute in TARGETS:
        module = importlib.import_module("r0.modules.priors.lib." + module_name)
        owner: Any = module
        parts = attribute.split(".")
        for part in parts[:-1]:
            owner = getattr(owner, part)
        wrapped = getattr(owner, parts[-1])
        underlying = wrapped.__wrapped__
        assert wrapped.__code__.co_filename.endswith("/record_cost_scope.py")
        if len(parts) > 1:
            setattr(owner, parts[-1], underlying)
        else:
            # Public exports and by-value imports must resolve to the baseline
            # function too, without disturbing pre-existing graph scope wrappers.
            for loaded in tuple(sys.modules.values()):
                if not loaded.__name__.startswith("r0.modules"):
                    continue
                for name, value in tuple(vars(loaded).items()):
                    if value is wrapped:
                        setattr(loaded, name, underlying)
        removed.append(module_name + "." + attribute)
    return removed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("before", "after"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[4]
    driver = runpy.run_path(str(root / "scripts/bench_family_speed.py"))
    # Load all generator exports before replacing their exact wrapper references.
    importlib.import_module("r0.modules.generation")
    removed = disable_new_scopes() if args.variant == "before" else []
    result = driver["worker"](
        dict(
            family="graph/source-i2",
            rows=1024,
            features=64,
            seed=173,
            limits="production",
            hash_only=False,
            rss_bytes=4096 * 1024**2,
        )
    )
    digest = hashlib.sha256()
    for path in sorted((root / "src").rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
    result.update(
        variant=args.variant,
        disabled_scope_entrypoints=removed,
        python_source_tree_sha256=digest.hexdigest(),
        source_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        benchmark_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(args.variant, result["stage_seconds"]["generation_validation"], result["source_task_id"])


if __name__ == "__main__":
    main()
