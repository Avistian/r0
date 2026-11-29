"""Independent center/embedding draws; no empirical center selection or refitting."""

import numpy as np

from r0.modules.priors.lib.joint_point_realization import frozen_matrix
from r0.modules.priors.lib.prototype_converter_prior import PrototypeConverterPrior
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger, recorded_draw
from r0.modules.priors.lib.weight_geometry import Matrix


def prototype_vectors(
    prior: PrototypeConverterPrior,
    count: int,
    *,
    owner: tuple[str, ...],
    rng: np.random.Generator,
    capture: RawDrawLedger,
) -> tuple[Matrix, Matrix]:
    result: list[Matrix] = []
    for role, law, mean, scale in (
        ("prototype-centers", prior.center_law, prior.center_mean, prior.center_scale),
        ("prototype-embeddings", prior.embedding_law, prior.embedding_mean, prior.embedding_scale),
    ):
        raw = recorded_draw(
            rng,
            capture,
            owner=owner,
            role=role,
            distribution="uniform" if law == "laplace" else law,
            shape=(count, prior.width),
            parameters=(("low", -0.5), ("high", 0.5))
            if law == "laplace"
            else (("low", -1.0), ("high", 1.0))
            if law == "uniform"
            else (("df", prior.student_df),)
            if law == "student_t"
            else (),
        )
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            values = -np.sign(raw) * np.log1p(-2 * np.abs(raw)) if law == "laplace" else raw
            values = mean + scale * values
        if not np.isfinite(values).all():
            raise ValueError("nonfinite prototype vector realization; no clipping or retry")
        result.append(frozen_matrix(values))
    return result[0], result[1]
