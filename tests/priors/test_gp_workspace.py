"""Large exact GP generation keeps elementwise covariance workspace bounded."""

import tracemalloc

from r0.modules.priors import (
    GaussianProcessRecipe,
    LinearRecipe,
    StationaryKernel,
    generate_task,
)


def test_exact_gp_covariance_workspace_preserves_full_size_draw() -> None:
    recipe = GaussianProcessRecipe(
        task=LinearRecipe(
            rows=1024, context_rows=512, features=3, signal_features=3, active_features=3
        ),
        calibration_rows=32,
        kernels=(StationaryKernel(kind="matern52", length_scale=0.2),),
    )
    tracemalloc.start()
    try:
        task = generate_task(recipe, seed=173, task_id=0)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert tuple(task.inputs.shape) == (1024, 3)
    # Includes the full exact eigensolve/root and generated task, not imports.
    assert peak < 80 * 2**20
    assert task.episode() == generate_task(recipe, seed=173, task_id=0).episode()


def test_large_gp_preserves_numerical_refusal_instead_of_skipping_blocks() -> None:
    import pytest

    from r0.modules.priors import SpectralKernel

    recipe = GaussianProcessRecipe(
        task=LinearRecipe(rows=256, context_rows=128),
        calibration_rows=32,
        kernels=(SpectralKernel(frequencies=(1e100,) * 4),),
    )
    with pytest.raises(ValueError, match="spectral phase exceeds the declared numerical limit"):
        generate_task(recipe, seed=173, task_id=0)
