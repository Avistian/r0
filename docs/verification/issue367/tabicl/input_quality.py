"""Audit the observable values and labels of a compact #367 synthetic training episode."""

import hashlib

import numpy as np


def audit(row, metadata, kinds, values, tags, counts):
    c = 3072
    labels = metadata["context_targets"]
    targets = metadata["query_targets"]
    classes = metadata["classes"]
    y = np.asarray(labels + targets, dtype=np.int64 if classes else np.float64)
    categorical = np.asarray(kinds) == "categorical"
    n = len(kinds)
    if (
        metadata["context_count"] != c
        or n != row["active"]
        or not 1 <= n <= 512
        or len(labels) != c
        or len(targets) != 1024
        or len(set(metadata["row_ids"])) != 4096
        or metadata["task_type"] != row["task_type"]
        or len(classes) != len(set(classes))
        or (classes and not set(labels + targets) <= set(classes))
        or bool(classes) == (row["task_type"] == "regression")
        or not np.isfinite(y).all()
        or not np.isfinite(values).all()
        or values.shape != tags.shape
        or not ((tags == 0) | (tags == np.where(categorical, 3, 1))).all()
    ):
        raise ValueError("invalid training episode")
    # Recover the source codes before compact string interning.
    x = values.copy()
    if categorical.any():
        strings = np.asarray(metadata["strings"], dtype=np.int64)
        ids = values[tags == 3]
        if (ids < 0).any() or (ids >= len(strings)).any() or (ids != np.floor(ids)).any():
            raise ValueError("invalid categorical code")
        x[tags == 3] = strings[ids.astype(int)]
    x[tags == 0] = np.nan
    # Native stores the upstream FP32 digest. Equal-weight hashes the generated float64
    # table. History and Nine-wide store pre-transform hashes, not the delivered arrays.
    if row["arm"] in ("native", "equal-weight"):
        dtype = np.float32 if row["arm"] == "native" else np.float64
        raw = x.astype(dtype).tobytes() + y.astype(np.int64 if classes else dtype).tobytes()
        if hashlib.sha256(raw).hexdigest() != row["source_sha256"]:
            raise ValueError(f"source reconstruction failed for {row['identity']}")
        counts["matched_source_values"] += 1
    observed = set(labels)
    if classes:
        vocab = set(classes) if row["arm"] == "equal-weight" else observed
        counts["binary" if len(vocab) == 2 else "multiclass"] += 1
        counts["class_representatives_beyond_96"] += int(set(labels[:96]) != observed)
        counts["new_query_class_32"] += int(bool(set(targets[:32]) - observed))
        counts["new_query_class_1024"] += int(bool(set(targets) - observed))
        counts["invalid_vocabulary_32"] += int(bool(set(targets[:32]) - vocab))
        counts["invalid_vocabulary_1024"] += int(bool(set(targets) - vocab))
        counts["single_label_queries_32"] += int(len(set(targets[:32])) == 1)
    else:
        counts["regression"] += 1
        counts["constant_regression_context_96"] += int(len(set(labels[:96])) == 1)
    counts["constant_context_target"] += int(len(observed) == 1)
    counts["direct_numeric_label_copy"] += int(np.any((x[:, ~categorical] == y[:, None]).all(0)))
    # Numeric low cardinality is observable. It cannot establish nominal semantics.
    z = np.sort(x[:c, ~categorical], axis=0)
    distinct = np.isfinite(z[0]).astype(int) + ((z[1:] != z[:-1]) & np.isfinite(z[1:])).sum(0)
    low = (distinct >= 2) & (distinct <= 16)
    counts["numeric_2_to_16"] += int(low.sum())
    counts["tables_numeric_2_to_16"] += int(low.any())
    counts["numeric_constant_or_empty"] += int((distinct <= 1).sum())
    counts["wide_above_64"] += int(n > 64)
    counts["wide_above_256"] += int(n > 256)
