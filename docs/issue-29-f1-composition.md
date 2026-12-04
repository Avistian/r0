# Finite forest and named synthetic companion composition

This saved/online witness supplies the concrete F1.boundary.06 composition fixture:
a bounded TabForest component plus a named synthetic MLP companion, using the
existing categorical source selector. It verifies the composition interface with
explicit authored weights. It is not a reconstruction of the complete original
TabPFN synthetic generator or its outer mixture law.

The [pinned F1 paper](https://arxiv.org/html/2405.13396v1) combines forest-generated
and TabPFN-generated synthetic data. Our companion is named
`p1-tnlu-weight-mlp-companion-r0-v1`: a fresh dense tanh network with the existing
P1-paper TNLU weight-scale law, fixed depth2 and integer-uniform hidden width3..6.
Architecture, activation, task adapter and operational bounds are authored choices;
source-profile equivalence remains NOT_VERIFIED. No TabPFN model is loaded, and no
TabPFN predictions, probabilities, embeddings or real data become training targets.

The forest companion is named `tabforest-bounded-companion-r0-v1`:128 rows,96 context
rows,4 features,2 classes,depth2,32 independent fitting rows and no categorical
feature conversion. Both components use the existing fresh-source admission path.
Each table receives a newly sampled mechanism; the neural construction explicitly
uses `per_task_construction`.

Both integer weights are1. These are **authored equal probabilities**, not asserted
source weights or exact finite quotas. The frozen manifest declares12 global task
IDs before generation, episode seed87 and selector seed29. All12 complete: the
observed split happens to be6 forest and6 neural datasets. This count is an
observation, not a resampling target.

## Retained evidence

[Manifest](examples/f1-composition/manifest.json),
[ordered selections](examples/f1-composition/selections.json) and
[summary](examples/f1-composition/summary.json) retain the exact controls and results.
The driver independently reconstructs each integer selector ticket and its literal
1:1 branch choice, loads every saved dataset, compares inputs/targets/source IDs
and selection receipts with a two-worker online stream, and reopens the offline
run with zero new attempts. All12 requested IDs have successful terminal records;
there are no omitted failures or silent rerolls. The online demonstration records
inspection skips, so the trained counter is0.

```sh
python scripts/run_check.py python scripts/verify_f1_outer_composition.py \
  --out /tmp/f1-composition-witness-new
```

The complete local packet `/tmp/issue29-f1-composition` includes the archives and
run manifests. The summary retains the observed driver hash and the published hash after an
import-whitespace-only formatting fix; `observed-driver.py` remains in the packet.
The numerical run was not repeated for formatting. Numeric
engine correctness remains supported by the separate native-tree and neural-law
audits; this fixture establishes finite selector/composition/archive/online behavior.
A complete source-profile claim, source mixture weights, hosted execution,
production throughput and downstream training benefit remain UNKNOWN,
NOT_VERIFIED or NOT_MEASURED as applicable.
