# Literal readout and authored-edit controls

This bounded numerical packet exercises `R0.extension.09`, `.10`, and `.23`–`.25`
through public `CausalRecipe`, generation, decoding, archive and online APIs.
The root H is Gaussian. Two noiseless descendants are X=2H+1 and Y=3H−2.
The observed feature and target are distinct channels in every case.

| Case | Public recipe change | Independently derived target from observed x |
| --- | --- | --- |
| Effect-to-cause | Observe X, predict H | 0.5x−0.5 |
| Common hidden cause | Observe X, predict Y; H remains hidden | 1.5x−3.5 |
| Mechanism edit | Replace X with 4H+1, still predict Y | 0.75x−2.75 |
| Acyclic graph edit | Reparent Y to X, so Y=3X−2 | 3x−2 |
| Readout edit | Observe H, predict Y | 3x−2 |

Every case emits two actual 32-row regression tasks with nonconstant inputs.
The largest absolute scalar-oracle error is 4.45e-16. Every saved task matches its
online counterpart and its publicly decoded/replayed recipe. Resume emits
zero new tasks. A forward/cyclic edge edit is refused. No optimizer is run.
The [retained report](examples/readout-edits/report.json) records per-case errors
and the executed driver hash.

```sh
python3 scripts/run_check.py python scripts/readout_edit_walkthrough.py \
  --out /tmp/r0-readout-edit-example
```

This verifies these literal affine cases, not every nonlinear, categorical,
calibrated or graph-edit combination. Mechanism/graph/readout edits create new
authored recipes; they are not hard/soft causal interventions. Shared exogenous
randomness across separately edited recipes is not claimed. Existing linked
mechanism-editor lifecycle checks remain separate evidence; this packet is
headless numerical and saved/online verification, not a fresh UI walkthrough.

A limited independent read-only review checked the five scalar equations,
readout/edit distinctions, exact requirement IDs and driver/report hash agreement.
It did not rerun the numerical campaign.
