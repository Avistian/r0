"""Public reconstructed I2 draws must validate every archive with bounded traversal work."""

import cProfile

from r0.modules.generation import TrainingMixture


def test_reconstructed_i2_keeps_independent_custody_and_reuses_immutable_costs() -> None:
    plan = TrainingMixture("reference", rows=128, context=80)
    profile = cProfile.Profile(builtins=False)
    with profile:
        task = plan.proposal(21).raw()
    assert task.inputs.shape == (128, 16)
    assert len(task.context_indices) == 80

    def calls(module: str, function: str) -> int:
        return sum(
            stat.callcount
            for stat in profile.getstats()
            if not isinstance(stat.code, str)
            and stat.code.co_filename.endswith(module)
            and stat.code.co_name == function
        )

    assert calls("i2_geometry.py", "validate_custody") == 3
    assert calls("i2_materialized_decoding.py", "materialized_joint_graph_from_dict") == 4
    # The same public draw took 153,329 visits with a separate scope per graph stage.
    assert calls("joint_function_admission.py", "visit") < 30_000
    # Scalar traversal of narrow matrices required 88,393 visits.
    assert calls("function_metadata.py", "visit") < 75_000
    # Builtin finite floats do not need a Python callback for each scalar.
    assert calls("activation_sampling.py", "finite_number") < 38_000
    # Rectangular custody comparisons should not dispatch once per row.
    assert calls("numeric_row_equality.py", "numeric_row_equal") < 12_500
