"""Float64 buffers for a single forward pass over a frozen causal graph."""


def evaluation_bytes(
    *,
    rows: int,
    total: int,
    fan_in: int,
    features: int,
    outputs: int,
    function_work: int,
    roots: int,
    pipeline_work: int,
    target_calibration: bool = False,
) -> int:
    return (
        8
        * rows
        * (
            6 * total
            + 2 * fan_in
            + 2 * features
            + (8 if target_calibration else 4) * outputs
            + function_work
            + 40 * roots
            + pipeline_work
            + 4
        )
    )
