"""Read feature-only views from public files already present in offline caches."""

import csv
import gzip
from datetime import datetime

import numpy as np
from confirm import digest
from extra_real import CONTEXT, SEEDS
from measure import descriptors
from report import TASKS

# Name, task, row count, width, independent seed component and SHA-256.
SOURCES = {
    "kr-vs-kp": (
        0,
        3196,
        36,
        3,
        "c63fdf8861761f1ca70509f7d2d169a7cc053988c7b7c09c09a6db6124e208be",
    ),
    "titanic": (
        0,
        1309,
        7,
        40945,
        "516e961f519876e5f89b339a0364a08dd64160ac3a4d76d5ec62955bfd6d6ce5",
    ),
    "digits": (
        0,
        1797,
        64,
        100001,
        "09f66e6debdee2cd2b5ae59e0d6abbb73fc2b0e0185d2e1957e9ebb51e23aa22",
    ),
    "gapminder": (
        1,
        1704,
        7,
        100002,
        "fa7af7b739ac5a4cdf47e32a085ce74e351bbf5d2ae33890a298b1904afd0dfd",
    ),
    "parking": (
        1,
        35717,
        3,
        100003,
        "f1e28b9c697769a1a05cd20148241b60b1a73fee4907611163efc6fd9d12770a",
    ),
    "ogbn-arxiv": (
        0,
        90941,
        128,
        100004,
        "60a844c7aff2f129335d34da2f6b9271bd1cac03aff8c70c229e6f0d13624718",
    ),
}
TRAIN_SHA = "84983391900af45194e5db8d977ec9e01d4eda96e20328f3d7575fdd45c6797c"


def matrix(records, categorical):
    values = np.asarray(records, dtype=str)
    cols = []
    for j, c in enumerate(values.T):
        missing = c == "?"
        arr = np.full(len(c), np.nan)
        observed = c[~missing]
        arr[~missing] = (
            np.unique(observed, return_inverse=True)[1]
            if j in categorical
            else observed.astype(float)
        )
        cols.append(arr)
    return np.column_stack(cols)


def arff_columns(stream, names, indices, quotechar):
    fields = []
    for line in stream:
        if line.lower().startswith("@attribute"):
            fields.append(line.split()[1].strip("'"))
        elif line.lower().startswith("@data"):
            break
    if fields != names:
        raise ValueError("unexpected ARFF schema")
    for row in csv.reader(stream, quotechar=quotechar, escapechar="\\"):
        if not row or row[0].startswith("%"):
            continue
        if len(row) != len(fields):
            raise ValueError("uneven ARFF rows")
        yield [row[j] for j in indices]


def titanic(stream):
    names = (
        "pclass survived name sex age sibsp parch ticket fare cabin embarked boat body home.dest"
    )
    return matrix(list(arff_columns(stream, names.split(), [0, 3, 4, 5, 6, 8, 10], '"')), {1, 6})


def chess(stream):
    names = (
        "bkblk bknwy bkon8 bkona bkspr bkxbq bkxcr bkxwp blxwp bxqsq cntxt dsopp dwipd "
        "hdchk katri mulch qxmsq r2ar8 reskd reskr rimmx rkxwp rxmsq simpl skach skewr skrxp "
        "spcop stlmt thrsk wkcti wkna8 wknck wkovl wkpos wtoeg class"
    )
    return matrix(list(arff_columns(stream, names.split(), range(36), "'")), set(range(36)))


def gapminder(stream):
    data = csv.reader(stream)
    names = (
        "country continent year lifeExp pop gdpPercap iso_alpha iso_num centroid_lon centroid_lat"
    )
    if next(data) != names.split():
        raise ValueError("unexpected Gapminder schema")
    return matrix([[row[i] for i in [0, 1, 2, 4, 5, 8, 9]] for row in data], {0, 1})


def parking(stream):
    data = csv.reader(stream)
    if next(data) != ["SystemCodeNumber", "Capacity", "Occupancy", "LastUpdated"]:
        raise ValueError("unexpected parking schema")
    rows = []
    for row in data:
        t = datetime.strptime(row[3], "%Y-%m-%d %H:%M:%S")
        rows.append([row[0], row[1], (t - datetime(2016, 1, 1)).total_seconds()])
    return matrix(rows, {0})


def papers(path, train):
    if digest(train) != TRAIN_SHA:
        raise ValueError("changed year split")
    ids = np.loadtxt(train, dtype=np.int64)
    if len(set(ids)) != 90941 or ids.min() < 0 or ids.max() >= 169343:
        raise ValueError("unexpected paper indices")
    x = np.loadtxt(path, delimiter=",")
    if x.shape != (169343, 128):
        raise ValueError("unexpected paper matrix")
    return x[ids]


def view(x, ids, categorical):
    # Recode lexical ranks in each sampled context. Unseen levels must not create gaps.
    sample = x[ids].copy()
    for j in categorical:
        keep = np.isfinite(sample[:, j])
        sample[keep, j] = np.unique(sample[keep, j], return_inverse=True)[1]
    return sample


def inputs(sklearn_data, plotly_data, lab_data):
    openml = sklearn_data / "tests/data/openml"
    ogb = lab_data / "l112/official/ogbn_arxiv"
    paths = {
        "kr-vs-kp": openml / "id_3/data-v1-dl-3.arff.gz",
        "titanic": openml / "id_40945/data-v1-dl-16826755.arff.gz",
        "digits": sklearn_data / "data/digits.csv.gz",
        "gapminder": plotly_data / "gapminder.csv.gz",
        "parking": lab_data / "cache/l068-release/tabpfn/datasets/data/parking_birmingham.csv",
        "ogbn-arxiv": ogb / "raw/node-feat.csv.gz",
    }
    tables = {t: {} for t in TASKS}
    for name, (task, n, width, key, sha) in SOURCES.items():
        path = paths[name]
        if digest(path) != sha:
            raise ValueError(f"unrecognized {name} source")
        if name == "ogbn-arxiv":
            x = papers(path, ogb / "split/time/train.csv.gz")
        elif name == "digits":
            x = np.loadtxt(path, delimiter=",", usecols=range(64))
        else:
            reader = {
                "kr-vs-kp": chess,
                "titanic": titanic,
                "parking": parking,
                "gapminder": gapminder,
            }[name]
            with (gzip.open if path.suffix == ".gz" else open)(
                path, "rt", encoding="utf-8"
            ) as stream:
                x = reader(stream)
        if x.shape != (n, width) or np.isinf(x).any() or np.isnan(x).all(axis=0).any():
            raise ValueError(f"invalid {name} feature matrix")
        categorical = {
            "kr-vs-kp": range(36),
            "titanic": (1, 6),
            "gapminder": (0, 1),
            "parking": (0,),
        }.get(name, ())
        tables[TASKS[task]][name] = [
            descriptors(
                view(
                    x,
                    np.random.default_rng([s, key]).choice(n, CONTEXT, replace=False),
                    categorical,
                ),
                CONTEXT,
            )
            for s in SEEDS
        ]
    return tables
