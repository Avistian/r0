# P2 mechanism and readout audit

This audit maps the remaining P2 vector, direct-tree and readout records to
executable implementations at `f1fc145c067648d279d7629dff88f0a078ca0a3d`.
The inventory records are in `research/0028-source-options-01.json` and refer
to the TabPFN-v2 Methods. Availability of a mechanism is distinct from an exact
reproduction of the paper's undisclosed mixture weights and hyperparameters.

| Inventory item | Executable path and evidence | Qualification |
| --- | --- | --- |
| `P2.edge.01`, vector-valued nodes | `FunctionalCausalNode` has explicit input/output widths; `NativeVectorNode` groups logical variables into vector states. The readout census constructs two or three variables at every node and retains the exact sampled widths. | Native logical variables and encoded categorical widths are distinct. The native-vector constructor does not imply the paper used its full domain catalog. |
| `P2.edge.06`, directly sampled decision trees | `sample_recursive_forest` retains split indices, interval quantiles, termination decisions and Gaussian regression leaves. `sample_tree_extension` exposes hard/pruned trees with sampled thresholds and constant/model leaves. `materialize_joint_tree` separately samples oblivious-tree coordinates, population-derived thresholds and Gaussian vector leaves. | These are explicit tree laws, not aliases for fitted-on-noise CART/XGBoost. Oblivious, interval-recursive and oblique tree priors are distinct reconstructions/extensions; no single one is asserted to be the undisclosed exact P2 tree prior. |
| `P2.readout.01`, random feature-node readout | `sample_native_topology_geometry` retains an actual permutation; the first feature-count entries choose distinct feature nodes. `materialize_joint_observations` separately supports with-replacement group assignments and optional eligible-node subsampling. | The two placement laws remain distinct. Group assignments can share a node while channel allocation keeps readouts separate. |
| `P2.readout.02`, continuous target-node readout | Native geometry selects the last permutation entry as the target node, independently of its topological position. A continuous target role uses that node's declared variable; archived generation and traces preserve its reference. | Root targets and weak/disconnected tasks are retained. No solvability filter or target-last-in-the-DAG restriction is silently added. |
| `P2.readout.03`, categorical target-node readout | The same random placement supports binary and multiclass native target roles. Converted graph requests support named categorical captures, including the independently sampled prototype/embedding path. | Native argmax/softmax/threshold emissions and converted nearest-prototype/softmax emissions are separately declared laws. The census uses argmax and does not establish every law's empirical coverage. |

## Retained verification

Run the standalone census against a new output directory:

```sh
python scripts/run_check.py python scripts/verify_p2_readouts.py --out docs/evidence/p2-readouts
```

The retained run in `docs/evidence/issue-28-p2-readout-census-final/` passed 15 cases:
five NumPy engines crossed with regression, binary and four-class targets.
Independent NumPy draws determine the expected log-width quantiles and complete
node permutation. The checks compare those values with both the construction
receipt and runtime readouts, retain full construction JSON before generation,
retain the verifier SHA-256, save/reopen each archive, compare inputs/targets/scores/context/query indices
exactly, and inspect repeated selected rows through generation traces.

The census uses the existing verification allowance of 100 million retained
numbers and 16 GiB estimated working bytes. An earlier smaller allowance was
rejected by conservative support admission before sampling; that rejection is
retained under the `v2` packet. These declared limits are not measured memory
usage or production-safe Colab settings. The first draft also used a topology
request unsupported by that constructor, and a later draft collided with the
archive's JSON completion-marker filename; their failed logs remain retained.
The final census writes construction records to a distinct suffix.

The current focused run passed 110 cases across:

- `test_joint_tree_realization.py`: literal thresholds, Gaussian leaves and
  forward evaluation; input/receipt tampering and failure rollback.
- `test_tree_extension_sampling.py`: independent draw-order oracles, hard/soft
  and pruned shapes, archive replay and rollback.
- `test_joint_observation_plans.py`: all five engines, both eligible-node
  policies, independent permutation/assignment oracles and retained RNG custody.
- `test_sampled_geometry_graph.py`: regression/classification observations,
  complete replay, traces, resplits and construction corruption.
- `test_typed_topology_custody.py`: four graph families, five-engine archives,
  typed target roles, admission before restoration and five-stream rollback.

These are focused component and composition checks. The current full check is
separate and pending. This census does not measure useful training diversity,
throughput, predictive quality, or 100M-task feasibility.

## Other P2 requirements

The [topology audit](issue-28-p2-topology-audit.md) maps all five graph records.
[Explicit Xavier laws](issue-28-xavier-networks.md), [Gamma category counts](issue-28-gamma-cardinality.md),
[independent prototypes](issue-28-independent-prototypes.md), and
[per-edge innovations](issue-28-edge-innovations.md) map the remaining edge records.
The [root audit](issue-28-root-option-audit.md) maps all four P2 root records,
with its original evidence scope and reconstruction qualifications intact.
This connects every required P2 inventory item to an implementation contract;
it is not an exact checkpoint reproduction or whole-issue completion claim.
