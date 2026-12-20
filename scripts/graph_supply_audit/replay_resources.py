"""Audit the recorded pool allocation before replaying a trace on different resources."""

import csv
from dataclasses import replace

from graph_supply import relay, variable_pool


def reference_series(series, trace):
    """Use the original resource columns from the adjacent CPU summary."""
    path = trace.with_name("cpu-supply.csv")
    if not path.is_file():
        raise ValueError("missing reference pool summary")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    cases = []
    position = 0
    for index, (case, end, row) in enumerate(zip(series.cases, series.ends, rows, strict=True)):
        expected = dict(
            index=index,
            seed=case.seed,
            offset=case.offset,
            groups=end - position,
            tables=case.count,
        )
        if any(row.get(k) != str(v) for k, v in expected.items()):
            raise ValueError("reference summary disagrees with the source windows")
        cases.append(replace(case, workers=int(row["workers"]), pages=int(row["pages"])))
        position = end
    original = relay.Series(cases)
    variable_pool.check_resources(original.cases[0], series=original)
    if original.groups != series.groups:
        raise ValueError("different source shape inventory")
    return original
