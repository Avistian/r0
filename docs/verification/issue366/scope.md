# Source and composition scope · 366 v1

The [manifest](manifest.json) pins the r0 base, generator implementation hashes,
external commit, archive checksum, recipes, seed partitions and the digest of
the expanded source matrix. Rebuild sources.jsonl with freeze.py. Its 723 keys
join the existing [option and scope tables](../../research/issue-28-30-semantic-coverage/)
by scope_group. Each row retains its source locator, disposition, evidence,
public interfaces, fidelity boundary, remaining work and owner. Historical status
describes the scoped component. The separate fields for mixture composition,
joint law, Explorer and downstream use start unqualified. The rows below describe
the bounded v1 additions. No full-source law is inferred from a similar name.

| Evidence layer | Distribution, dependencies and implementation | Qualification |
|---|---|---|
| [Source register](../../research/0028-source-option-inventory.md) and [newer sources](../../research/0028-newer-source-check.md) | TabPFN v1/v2/2.5/3/3.5, TabICL v1/v2, Mitra/v2, LimiX/v2, Kumo, Lattice, TabForestPFN, PFN, O'Prior, TAFFY, TabAbax, TabFM and specification anchors | Preserve source-specific scope and undisclosed entries, including TabPFN-3 and LimiX. Unpinned commits and missing conditional laws remain UNKNOWN. |
| [Graph integration](../../research/0028-joint-graph-integration.md), [sampling](../../research/0028-node-pipeline-sampling-laws.md), [Kumo](../../research/0028-kumo-products.md) | Source-specific parent, root, innovation and observation contracts in linked scopes | Kumo concentration mismatch and Lattice assembly or multi-target gap remain open under #36. |
| [External dataset](https://github.com/soda-inria/tabicl/blob/0dbff3ec8fc68c123c87af77b0ea8b25cd2d23f3/src/tabicl/prior/_dataset.py) | PriorDataset graph_scm per table, CPU, both tasks, independent address panels, graph filter on, external ET deferred | Official source execution with authored envelope and context-only gate. No claim of checkpoint recipe or GPU parity. |
| Reconstructed graph/source-i2-tabiclv2 | MixtureProposal.component and raw, r0 geometry, 2–32 nodes with graph screening and row-matched calibration | Partial reconstruction. Regression probe only. Resource limits bind. Classification execution on this reconstruction NOT_RUN in this audit. |
| Compact and diverse | TrainingMixture.proposal, observe and draw. One permutation per task/width stratum per block, shared weights, table-specific latent anchors and missingness regime. See manifest and family ledger | Authored extension. Both tasks. New profiles have no Explorer binding. Missing source probability arrays keep native labels. |
| [Outer mixtures](../../research/0028-outer-mixture-contracts.md) | All 48 existing component definitions remain available. No clipping, silent retry or fallback after an address fails. | Historical named-source claims unchanged. Training usefulness NOT_MEASURED. |

## Independent checks

- The class-count estimand is the request probability of each count 2 through
  10 conditional on each width. Seed 36691 has 9,000 classification draws per width.
  For 36 cells the two-sided Hoeffding union bound at 95% is .02011, assuming
  independent pseudorandom draws. Maximum deviation .006 plus this bound is
  below the .03 tolerance. Seed 36692 checks exact Cartesian allocation counts
  per task × width × family without using the permutation procedure as oracle.
  These checks concern outer requests only. No simultaneous equivalence claim
  for realized labels, graph internals, tails or missingness follows.
- Unfixed process hash order changed all five initial upstream replays.
  PYTHONHASHSEED=0 restored 10/10 across worker counts. The earlier unpinned bank
  is excluded. On 60 matched context tensors the external should_filter decision
  agreed with r0. Both checks use the archive in the manifest.
- The [cards](cards.json) exercise the production request path, not a mock.
  Requesting a native core without external input fails explicitly at draw.
  An over-budget graph refuses at control address 32. The fifth and sixth
  mixture tests cover rejection, temperature and invalid probabilities.

| Conditional or higher-order combination | Review path | Scope |
|---|---|---|
| Graph ancestry, root sharing, parent aggregation, topology and noise | test_topology_target_reference, test_typed_topology_graph, test_joint_root_plans, test_joint_root_realization, test_parent_composition | Finite public witnesses, including budget rejection. Full joint source law UNKNOWN. |
| Fitted population vs direct partitions and ordered views | test_fitted_tree_contract, test_direct_forest_task, test_ordered_direct_forest_inspection | Fixed mechanism semantics on retained examples |
| Categorical conversion, observation order, context calibration | test_categorical_converters, test_batch_categorical_fit, test_joint_observation_plans, test_mixtures366 | Context mutation and bounded converter cases. Crossed graph parent × categorical state feedback remains unqualified. |
| Shape × task × resource | families.csv, shapes.csv, generated cells.csv and observations.json | 536 observed request cells across four profiles. Topology, interaction order, nuisance counts, subgroup size and latent signal/noise are not recoverable for every external draw. |

The focused runs listed in [run.md](run.md) passed 114 and 76 cases. They
include tests of existing contracts. They cannot establish arbitrary composition.

[Original #348 audit](https://github.com/Avistian/r0/issues/348) retained 132/144
census tasks and 208/226 overall. Two saved tasks failed graph inspection.
Full I2 and network hyperprior were each 0/3 in that census. The
[#349 repair](https://github.com/Avistian/r0/issues/349#issuecomment-7438398233)
saved 212/226 with 14 explicit refusals and zero inspection errors. Neither
the repair nor these bounded mixtures clear unrestricted admission.
