"""Single shared-output sklearn forest with retained bootstrap/OOB evidence.

Frozen replay validates routing and OOB aggregation, not optimality of learned
splits. sklearn 1.9.1 is the operational backend qualified by this adapter.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.fitted_tree_evaluation import evaluate_fitted_split_table
from r0.modules.priors.lib.fitted_tree_records import FittedSplitTable


@dataclass(frozen=True, slots=True)
class TabICLFilterForest:
    trees: tuple[FittedSplitTable, ...]
    seeds: tuple[int, ...]
    bootstrap_rows: tuple[tuple[int, ...], ...]
    oob: tuple[tuple[float, ...], ...]
    backend_version: str
    version: str = "tabicl-filter-forest-sklearn-v1"

    def validate(self, inputs: NDArray[np.float64], outputs: NDArray[np.float32]) -> None:
        if (
            self.version != "tabicl-filter-forest-sklearn-v1"
            or self.backend_version != "1.9.1"
            or type(self.trees) is not tuple
            or len(self.trees) != 25
            or type(self.seeds) is not tuple
            or type(self.bootstrap_rows) is not tuple
        ):
            raise ValueError("invalid filter forest backend contract")
        expected_seeds = tuple(map(int, np.random.RandomState(1).randint(2**31 - 1, size=25)))
        if self.seeds != expected_seeds or any(type(s) is not int for s in self.seeds):
            raise ValueError("filter forest seeds differ")
        rows, width = outputs.shape
        expected_bags = tuple(
            tuple(map(int, np.random.RandomState(s).randint(0, rows, rows))) for s in expected_seeds
        )
        if not exact_frozen_equal(self.bootstrap_rows, expected_bags):
            raise ValueError("filter bootstrap rows differ")
        total = np.zeros((rows, width), dtype=np.float64)
        counts = np.zeros(rows, dtype=np.int64)
        values = torch.tensor(inputs, dtype=torch.float32)
        if not torch.isfinite(values).all():
            raise ValueError("filter float32 input overflow")
        for table, bag in zip(self.trees, expected_bags, strict=True):
            if type(table) is not FittedSplitTable:
                raise ValueError("filter requires frozen split tables")
            table.__post_init__()
            if (
                table.max_depth > 6
                or len(table.values[0]) != width
                or any(f >= inputs.shape[1] for f in table.features)
            ):
                raise ValueError("filter tree geometry differs")
            mask = np.bincount(np.asarray(bag), minlength=rows) == 0
            prediction = evaluate_fitted_split_table(table, values).numpy()
            total[mask] += prediction[mask]
            counts[mask] += 1
        # sklearn 1.9.1 uses zero predictions when no tree excluded a row, not NaN.
        total /= np.maximum(counts, 1)[:, None]
        expected_oob = tuple(tuple(map(float, row)) for row in total)
        if not exact_frozen_equal(self.oob, expected_oob):
            raise ValueError("filter OOB predictions differ from frozen forest replay")


def fit_filter_forest(
    inputs: NDArray[np.float64], outputs: NDArray[np.float32]
) -> TabICLFilterForest:
    import sklearn  # pyright: ignore[reportMissingTypeStubs]
    from sklearn.ensemble import ExtraTreesRegressor  # pyright: ignore[reportMissingTypeStubs]

    if sklearn.__version__ != "1.9.1":
        raise ValueError("filter backend requires qualified sklearn 1.9.1")
    model: Any = ExtraTreesRegressor(
        n_estimators=25, bootstrap=True, oob_score=True, n_jobs=1, random_state=1, max_depth=6
    )
    model.fit(inputs, outputs[:, 0] if outputs.shape[1] == 1 else outputs)
    trees: list[FittedSplitTable] = []
    for estimator in model.estimators_:
        tree = estimator.tree_
        trees.append(
            FittedSplitTable(
                tuple(map(int, tree.feature)),
                tuple(map(float, tree.threshold)),
                tuple(map(int, tree.children_left)),
                tuple(map(int, tree.children_right)),
                tuple(tuple(map(float, row.reshape(-1))) for row in tree.value),
            )
        )
    oob = np.asarray(model.oob_prediction_, dtype=np.float64).reshape(len(inputs), -1)
    if not np.isfinite(oob).all():
        raise ValueError("nonfinite backend OOB outcome unsupported; no retry")
    result = TabICLFilterForest(
        tuple(trees),
        tuple(int(t.random_state) for t in model.estimators_),
        tuple(tuple(map(int, bag)) for bag in model.estimators_samples_),
        tuple(tuple(map(float, row)) for row in oob),
        sklearn.__version__,
    )
    result.validate(inputs, outputs)
    return result
