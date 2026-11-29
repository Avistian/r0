# TabICLv2 graph, node and numerical-converter audit

This maps 24 of the 127 `REQUIRED_28` TabICLv2 inventory entries: six graph,
thirteen node, and five numerical-converter records. It does not close the
remaining function, matrix, root, categorical-converter or activation entries.
Implementation baseline is `3e479cb`; the additional hidden-channel tests and
five-engine Cauchy oracle expansion accompany this audit.

The pinned [graph source](https://github.com/soda-inria/tabicl/blob/9530bd65a7b806f6ad4f9f4335af745577e9d3cc/src/tabicl/prior/graph_lib/_graph.py)
and [node-function source](https://github.com/soda-inria/tabicl/blob/9530bd65a7b806f6ad4f9f4335af745577e9d3cc/src/tabicl/prior/graph_lib/_node_function.py)
were read again. Source NumPy/Torch draws and r0's injected NumPy streams are
not claimed to produce identical bits. Existing [sampling-law research](research/0028-node-pipeline-sampling-laws.md)
and [historical alias analysis](research/0028-wrapper-source-laws.md) retain
further distinctions between source behavior and reconstructed alternatives.

| Inventory ID | Implementation and verified contract |
| --- | --- |
| `I2.graph.01` | `CauchyGraph` admits only earlier-index parents; it retains even unused diagonal/backward proposals rather than discarding their RNG history. |
| `I2.graph.02` | `sample_cauchy_graph` retains one global standard-Cauchy draw plus an explicit offset. |
| `I2.graph.03` | Separate receiver/source Cauchy vectors enter each forward edge's logistic probability; five-engine scalar oracles verify equations and generator tails. |
| `I2.graph.04` | `JointWidthPrior` / `sample_joint_widths` retain log/floor latent-width choices and add converter reservations; source-default bounds are 1 through 31 latent channels. |
| `I2.graph.05` | `allocate_observation_channels` allocates disjoint half-open spans for feature/target captures while retaining additional latent channels. |
| `I2.graph.06` | All latent channels propagate through structural functions. The new literal example holds observed inputs fixed while a hidden Gaussian coordinate changes the target; cutting its coefficient removes that variation without changing observed inputs. |
| `I2.node.01` | `ObservationChannelLayout` and converter plans reserve the actual categorical/numerical widths before latent channels are added. |
| `I2.node.02` | `JointPipelinePrior.channel_importance` fits standardization, samples polynomial or uniform channel weights, and normalizes their RMS; supplied-row and independent-population fits remain separate APIs. |
| `I2.node.03` | `calibrate_l2_normalization` retains one whole-node factor based on the RMS row length, including its epsilon. It is not coordinate-wise standardization or a division by channel count. |
| `I2.node.04` | `node_importance` multiplies the final propagated state. Its named sampled parameter and later-pass redraw are retained. |
| `I2.node.05` | Optional Gaussian structural noise is added after capture and before whole-node importance. Captured columns exclude that later noise, while descendants consume the resulting state. |
| `I2.node.06` | `ParentCompositionPrior(mode="concat")` transforms the concatenation of ordered parent slices. |
| `I2.node.07` | `mode="aggregate"` retains separately fitted functions for individual parent slices before reduction. |
| `I2.node.08` | `FrozenParentFunction(aggregation="sum")` sums transformed members. |
| `I2.node.09` | `aggregation="product"` multiplies transformed members; dependence-aware moment certificates remain enforced. |
| `I2.node.10` | `aggregation="max"` takes the elementwise maximum. |
| `I2.node.11` | `aggregation="logsumexp"` uses the stable elementwise log-sum-exp reduction. |
| `I2.node.12` | The explicit concat-only selector rejects an unused aggregation override. |
| `I2.node.13` | The explicit aggregation-only selector retains its selected reduction and owned child plans. |
| `I2.converter.01` | `JointNumericalConverterPrior` includes identity, including an explicit target-warp prohibition that consumes no converter choice for that target. |
| `I2.converter.02` | Kumaraswamy conversion with `historical-tuple` transforms propagated state while capturing the original numerical value. |
| `I2.converter.03` | Fitted activation conversion supports the same explicit historical tuple contract. |
| `I2.converter.02.graph` | `historical-graph` captures the warped Kumaraswamy value and propagates it, representing the historical alias consequence by value. |
| `I2.converter.03.graph` | Fitted activation conversion also exposes the graph-alias contract separately from tuple intent. |

The separate `readout-only` converter is an explicit corrected alternative;
it does not overwrite either historical contract. Numeric transforms do not
silently replace categorical emission mechanisms.

## Lifecycles and evidence

An authored pipeline alone is insufficient proof of source fitting behavior.
The implementation also has independently fitted sampled pipelines, actual-batch
fitting, and [continued graph passes](issue-28-batch-continuation.md). Later passes
retain fitted transforms while refreshing the declared channel-weight, noise and
importance draws. These lifecycles remain separately named and archived.

The focused run passed 136 cases covering Cauchy topology, latent-width planning, channel
allocation, pipeline span ownership, literal pipeline ordering, sampled and
actual-batch fits, redraw, parent composition, and both numerical converter
families. New tests demonstrate hidden-channel uncertainty at widths two and
four and compare all five Cauchy engines with separate scalar equations. The
counterfactual hidden-channel cut is checked explicitly rather than inferred
from a nonzero variance alone. Raw logs are ignored under
`docs/evidence/issue-28-i2-graph-node-audit/`.

This table maps the listed operations to concrete implementation contracts;
it does not establish exact upstream RNG equivalence, the entire source prior,
every combination, production resource limits, or completed full-suite acceptance.
UI/workbench delivery is deferred to #126. Generator archives, resume, Colab
instructions and the other inventory groups remain in the authorized scope.
