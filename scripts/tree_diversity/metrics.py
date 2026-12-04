"""Independent scalar path statistics for bounded frozen recursive forests."""

import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict
from typing import Any

import numpy as np
from numpy.typing import NDArray

from r0.modules import priors as p


def entropy(counts: list[int]) -> float | None:
    total = sum(counts)
    return -sum((n / total) * math.log2(n / total) for n in counts if n) if total else None


def path(tree: p.RecursiveTree, row: NDArray[np.float64]) -> list[int]:
    visited = [0]
    while tree.nodes[visited[-1]].left != -1:
        node = tree.nodes[visited[-1]]
        visited.append(node.left if row[node.feature] <= node.threshold else node.right)
    return visited


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def measure(forest: p.RecursiveForest, rows: NDArray[np.float64]) -> dict[str, Any]:
    if forest.output_width != 1 or forest.classes and forest.tie_break != "smallest":
        raise ValueError("report requires scalar regression or smallest-label voting")
    records: list[dict[str, Any]] = []
    values: list[list[Any]] = []
    all_paths: list[list[list[int]]] = []
    for tree in forest.trees:
        paths = [path(tree, row) for row in rows]
        all_paths.append(paths)
        leaves = [i for i, n in enumerate(tree.nodes) if n.left == -1]
        counts = Counter(v[-1] for v in paths)
        outputs = [
            tree.nodes[v[-1]].label if forest.classes else tree.nodes[v[-1]].value[0] for v in paths
        ]
        values.append(outputs)
        splits = [(i, n) for i, n in enumerate(tree.nodes) if n.left != -1]
        boundary_probes: list[dict[str, Any]] = []
        for index, node in splits:
            reaching = [j for j, v in enumerate(paths) if index in v]
            if not reaching:
                boundary_probes.append(dict(node=index, status="NO_REACHING_ROW"))
                continue
            pair = np.repeat(rows[reaching[0] : reaching[0] + 1], 2, axis=0)
            pair[:, node.feature] = [
                np.nextafter(node.threshold, -np.inf),
                np.nextafter(node.threshold, np.inf),
            ]
            walked = [path(tree, row) for row in pair]
            eligible = all(index in v for v in walked)
            boundary_probes.append(
                dict(
                    node=index,
                    status="ELIGIBLE" if eligible else "ANCESTOR_CONSTRAINT",
                    inputs=pair.tolist(),
                    paths=walked,
                    crossed=eligible and walked[0][-1] != walked[1][-1],
                )
            )
        eligible = [r for r in boundary_probes if r["status"] == "ELIGIBLE"]
        leaf_counts = [counts[i] for i in leaves]
        records.append(
            dict(
                realized_depth=max(n.depth for n in tree.nodes),
                leaf_count=len(leaves),
                split_feature_counts=dict(Counter(n.feature for _, n in splits)),
                occupied_leaves=sum(n > 0 for n in leaf_counts),
                empty_leaves=sum(n == 0 for n in leaf_counts),
                leaf_counts=dict(zip(leaves, leaf_counts, strict=True)),
                leaf_entropy_bits=entropy(leaf_counts),
                path_entropy_bits=entropy(leaf_counts),
                boundary_requested=len(splits),
                boundary_eligible=len(eligible),
                boundary_crossed=sum(bool(r["crossed"]) for r in eligible),
                boundary_probes=boundary_probes,
                mechanism_sha256=fingerprint(asdict(tree)),
                function_probe_sha256=fingerprint(outputs),
            )
        )
    # Compare literal traversal to the public inspector without using it for statistics.
    public = p.inspect_recursive_forest(forest, rows)
    paths_match = all(
        list(public[r][t]) == all_paths[t][r]
        for r in range(len(rows))
        for t in range(len(forest.trees))
    )
    pairs: list[dict[str, Any]] = []
    for left in range(len(values)):
        for right in range(left + 1, len(values)):
            a: NDArray[np.float64] = np.asarray(values[left], dtype=np.float64)
            b: NDArray[np.float64] = np.asarray(values[right], dtype=np.float64)
            equal_count = sum(
                1 for av, bv in zip(values[left], values[right], strict=True) if av == bv
            )
            pairs.append(
                dict(
                    left=left,
                    right=right,
                    class_label_disagreement=1.0 - equal_count / len(rows)
                    if forest.classes
                    else None,
                    regression_correlation=float(np.corrcoef(a, b)[0, 1])
                    if not forest.classes and a.std() and b.std()
                    else None,
                    equal_output_fraction=equal_count / len(rows),
                    exact_mechanism_duplicate=records[left]["mechanism_sha256"]
                    == records[right]["mechanism_sha256"],
                    equal_function_probe_signature=records[left]["function_probe_sha256"]
                    == records[right]["function_probe_sha256"],
                )
            )
    expected = (
        np.mean(values, axis=0)[:, None]
        if not forest.classes
        else np.array(
            [
                min(Counter(row), key=lambda k: (-Counter(row)[k], k))
                for row in zip(*values, strict=True)
            ]
        )
    )
    actual = p.evaluate_recursive_forest(forest, rows)
    return dict(
        trees=records,
        pairs=pairs,
        inputs=rows.tolist(),
        paths=all_paths,
        member_outputs=values,
        paths_match=paths_match,
        outputs_match=bool(np.allclose(actual, expected, rtol=0, atol=1e-14)),
        class_counts=dict(Counter(map(int, actual))) if forest.classes else None,
    )
