# P1 graph, root and code option audit

This checks the 38 `REQUIRED_28` P1 records in
[the retained inventory](research/0028-source-options-01.json) against implementation
base `104fa3d` and the activation-scope assertions added with this document.
It is an author audit of existing contracts, not a fresh upstream extraction,
independent review or claim of whole-paper reproduction. The eight
`P1.boundary` records belong to the separate #30 integration audit.

`SCOPED` means the named executable behavior exists, with the qualifications
below. It does not prove every composition, source RNG equivalence or campaign
coverage. `UNDERSPECIFIED` means the source description cannot uniquely determine
an implementation; an explicit r0 alternative does not establish fidelity.
Test files below are under `tests/priors/`; entry points are exported by
`r0.modules.priors`.

| Inventory IDs | Status and implementation | Direct checks and qualifications |
| --- | --- | --- |
| P1.graph.01 | SCOPED: `sample_network`, individual/block sparse families, frozen layered DAG | `test_structural_networks.py`: named mask scaling and standalone replay. Other architecture families are extensions. |
| P1.graph.02–.04 | SCOPED: `NetworkObservationRequest` selects observed nodes and internal/final targets | `test_network_observations.py::test_literal_policy_indices` checks literal NumPy indices for both named P1 policies. Policies remain distinct. |
| P1.graph.05 | SCOPED: unselected source channels remain hidden in the retained source network | `test_network_observation_recipe.py::test_literal_channel_selection_task_archive_and_trace` checks selected data against propagated channels, archive and trace. This is not deletion of hidden mechanisms. |
| P1.graph.06–.09 | SCOPED: block/unrestricted selection and preserved/permuted feature order | The literal policy-index matrix covers all combinations. The pinned profile may overlap a final target and feature; overlap is retained explicitly rather than filtered. |
| P1.net.01–.10 | SCOPED: standalone BNN, masks, importance, shared/per-node noise statistics, TNLU architecture/weight/noise laws and Beta dropout | [Ten-record network audit](issue-28-p1-network-option-audit.md) gives each entry point, literal check and source qualification. Its historical additional SciPy experiment is not relabeled as a fresh run. |
| P1.root.01–.02 | SCOPED: Gaussian and named unbounded Zipf root coordinates | `test_source_root_laws.py::test_root_channel_equations_and_raw_replay` and `test_source_root_profiles.py::test_forced_coordinate_variety_and_frozen_gaussian_lifecycle`. Clipped source Zipf remains a separate law. |
| P1.root.03 | UNDERSPECIFIED: multivariate-distribution roots | The inventory explicitly says not to equate this paper term with code multinomial roots. [Root-law contract](issue-28-source-root-laws.md) preserves the limitation; available covariance/prototype reconstructions cannot close source fidelity. |
| P1.code.01 | SCOPED: activation-before-affine and separate innovation placement | `test_structural_networks.py::test_activation_placement_has_literal_distinct_equations` and `test_network_innovations.py::test_fixed_innovation_response_numpy` verify distinct equations. Their composition must retain the source placement; default settings alone do not imply the source prior. |
| P1.code.02–.04 | SCOPED: unit-uniform, presampled Gaussian statistics, standard Gaussian roots | `test_source_root_profiles.py`: forced coordinate variety, conditional NumPy oracle and forced modes. Frozen model parameters and row draws have separate lifecycles. |
| P1.code.05–.06 | SCOPED: categorical roots and clipped Zipf, including retained selection laws | Conditional-law oracle verifies vocabulary weights and exponent `2 + 2U`, clip 10. `test_source_root_batch.py::test_batch_reference_exact_equations_and_custody` checks batch normalization. Independent calibration is a separately named adaptation, never silently substituted. |
| P1.code.07–.10 | SCOPED: individual/block scaling, first-layer individual exemption and uniform affine biases | `test_structural_networks.py::test_p1_named_mask_scaling_and_first_layer` checks both exponents and profiles, realized mask arithmetic and bias bounds. Source profiles draw biases uniformly within inverse-square-root fan-in bounds; generic Gaussian bias defaults are different. |
| P1.code.11–.12 | SCOPED: `NetworkSamplingRequest.homogeneous` shares an activation or samples per layer | `test_network_activation_scope.py::test_activation_scope_literal_forward_and_archive` checks both scopes with and without output activation, literal NumPy forward values and reconstruction. Mixed mode permits repeated choices; it does not force all layers to differ. |
| P1.code.13 | SCOPED: `NetworkInnovationRequest.channel_scale="half-normal"` | `test_network_innovations.py::test_sampled_noise_statistics_replay_and_rollback` retains sampled channel statistics. Shared base scale and per-channel multipliers are distinct controls. |
| P1.code.14 | SCOPED: multiple selected target channels | `test_network_observations.py::test_multiple_internal_classification_outputs` and multiclass overlap alias check. This does not close the separate downstream threshold-adapter inventory. |
| P1.code.15 | SCOPED: pinned unrestricted index range excludes the final flattened position | Literal policy-index oracle uses `permutation(n - 1)` for the pinned profile; paper reconstruction has its own candidate range. |
| P1.code.16 | INTENTIONAL DEVIATION: reject nonfinite generation rather than fabricate sentinel tasks | Required by the inventory notes. `test_source_root_laws.py::test_root_late_overflow_rolls_back_with_or_without_capture` verifies failure and rollback. No fake-valid zero-feature, target-minus-100 task is an implementation obligation. |

## Evidence and remaining work

Fresh focused results are retained under gitignored
`docs/evidence/issue-28-p1-current-audit/`. They cover the nine named test files,
including the new activation-scope forward calculation. The focused run passed all **201 cases** (exit code 0). This is not a full-suite
result or an independent reviewer verdict.

The source profiles expose options; they do not establish a single exact upstream
joint distribution over every option. Undisclosed sampling laws, source-specific
compositions, the eight #30 boundary records, and broad campaign qualification
still require separate accounting. Neither this audit nor the earlier ten-record
network audit closes #28. Variable-width and nonsequential observations already
exist under `r0-propagated-block-v1`; they are not missing P1 implementation work.
