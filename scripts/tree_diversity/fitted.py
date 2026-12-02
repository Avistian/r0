"""Read retained 90-cell native-backend packets without generating or fitting again."""

import argparse
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from metrics import entropy
from numpy.typing import NDArray


def walk(tree: dict[str, Any], row: NDArray[np.float32], strict: bool) -> list[int]:
    visited = [0]
    while tree["left"][visited[-1]] != -1:
        if len(visited) > len(tree["left"]):
            raise ValueError("cyclic retained tree")
        n = visited[-1]
        x = float(row[tree["features"][n]])
        threshold = tree["thresholds"][n]
        left = x < threshold if strict else x <= threshold
        visited.append(tree["left"][n] if left else tree["right"][n])
    return visited


def tree_report(tree: dict[str, Any], inputs: list[list[float]], strict: bool) -> dict[str, Any]:
    rows = np.array(inputs, dtype=np.float32)
    if rows.ndim != 2 or not len(rows) or not np.isfinite(rows).all():
        raise ValueError("requires finite nonempty retained fit rows")
    paths = [walk(tree, row, strict) for row in rows]
    depths = {0: 0}
    for node in range(len(tree["left"])):
        if node not in depths:
            raise ValueError("unreachable or unordered retained tree")
        for side in ("left", "right"):
            child = tree[side][node]
            if child != -1:
                if child <= node or child in depths:
                    raise ValueError("retained tree must have unique ordered children")
                depths[child] = depths[node] + 1
    leaves = [i for i, n in enumerate(tree["left"]) if n == -1]
    counts = Counter(path[-1] for path in paths)
    split_ids = [i for i, n in enumerate(tree["left"]) if n != -1]
    boundary: list[dict[str, Any]] = []
    for n in split_ids:
        reaching = [i for i, path in enumerate(paths) if n in path]
        if not reaching:
            boundary.append(dict(node=n, status="NO_REACHING_ROW"))
            continue
        threshold = tree["thresholds"][n]
        rounded = np.float32(threshold)
        # Representable neighbors on the actual two sides of each backend rule.
        lower = (
            np.nextafter(rounded, np.float32(-np.inf))
            if (float(rounded) >= threshold if strict else float(rounded) > threshold)
            else rounded
        )
        upper = (
            rounded
            if (float(rounded) >= threshold if strict else float(rounded) > threshold)
            else np.nextafter(rounded, np.float32(np.inf))
        )
        pair = np.repeat(rows[reaching[0] : reaching[0] + 1], 2, axis=0)
        pair[:, tree["features"][n]] = [lower, upper]
        walks = [walk(tree, row, strict) for row in pair]
        eligible = all(n in path for path in walks)
        boundary.append(
            dict(
                node=n,
                status="ELIGIBLE" if eligible else "ANCESTOR_CONSTRAINT",
                inputs=pair.tolist(),
                paths=walks,
                crossed=eligible and walks[0][-1] != walks[1][-1],
            )
        )
    eligible = [r for r in boundary if r["status"] == "ELIGIBLE"]
    return dict(
        realized_depth=max(depths.values()),
        leaf_count=len(leaves),
        empty_leaves=sum(counts[i] == 0 for i in leaves),
        leaf_counts={str(i): counts[i] for i in leaves},
        leaf_entropy_bits=entropy([counts[i] for i in leaves]),
        path_entropy_bits=entropy([counts[i] for i in leaves]),
        split_feature_counts=dict(Counter(tree["features"][i] for i in split_ids)),
        boundary_requested=len(split_ids),
        boundary_eligible=len(eligible),
        boundary_crossed=sum(bool(r["crossed"]) for r in eligible),
        rows=len(rows),
        paths=paths,
        boundary=boundary,
    )


def read_bound(root: Path, relative: str, hashes: dict[str, str]) -> Any:
    path = root / relative
    if path.stat().st_size > 8 * 1024**2:
        raise ValueError("retained JSON exceeds 8 MiB report admission")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != hashes[relative]:
        raise ValueError("retained source hash differs")
    return json.loads(raw)


def main(source: Path, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=False)
    hashes = json.loads((source / "hashes.json").read_text())
    manifest = [
        "--".join(c)
        for c in itertools.product(
            ("dt", "extra_trees", "rf", "gbdt", "xgboost"),
            ("regression", "binary", "multiclass"),
            ("continuous", "mixed-coded"),
            ("full", "shared-bootstrap", "independent-bootstrap"),
        )
    ]
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    results: list[dict[str, Any]] = [dict(case=name, status="PENDING") for name in manifest]
    for i, name in enumerate(manifest):
        try:
            graph = read_bound(source, f"{name}/frozen-graph.json", hashes)
            original = read_bound(source, f"{name}/result.json", hashes)
            if original["status"] != "PASS":
                raise ValueError("source packet did not pass its native verification")
            trees: list[dict[str, Any]] = []
            for sibling, fit in enumerate(graph["fits"]):
                function = fit["function"]
                strict = name.startswith("xgboost--")
                groups = (
                    [function["trees"]] if strict else [o["trees"] for o in function["outputs"]]
                )
                for output, group in enumerate(groups):
                    for member, tree in enumerate(group):
                        trees.append(
                            dict(
                                sibling=sibling,
                                output=output,
                                member=member,
                                requested_depth=fit["plan"]["depth"],
                                **tree_report(tree, fit["inputs"], strict),
                            )
                        )
            result = dict(case=name, status="REPORTED", trees=trees, original_result=original)
            (out / f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            results[i] = dict(
                case=name,
                status="REPORTED",
                trees=len(trees),
                requested_boundaries=sum(t["boundary_requested"] for t in trees),
                eligible_boundaries=sum(t["boundary_eligible"] for t in trees),
                crossed_boundaries=sum(t["boundary_crossed"] for t in trees),
                empty_leaves=sum(t["empty_leaves"] for t in trees),
            )
        except Exception as error:
            results[i] = dict(case=name, status="FAILED", error=f"{type(error).__name__}: {error}")
        (out / "progress.json").write_text(json.dumps(results, indent=2) + "\n")
    summary: dict[str, Any] = dict(
        requested=len(manifest),
        reported=sum(r["status"] == "REPORTED" for r in results),
        failed=sum(r["status"] == "FAILED" for r in results),
        source_hash_manifest_sha256=hashlib.sha256(
            (source / "hashes.json").read_bytes()
        ).hexdigest(),
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope="Retained fit-row occupancy; unseen-query occupancy and new native checks NOT_RUN",
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    return int(summary["failed"] > 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(main(args.source, args.out))
