# Fresh native-vector quality retries

`source_quality_request` now accepts a `sampled-native-vector` construction.
Each attempt samples its own addressed construction and preserves the existing
quality policy, attempt accounting, explicit exhaustion and error behavior.
This closes a runtime composition gap; it does not add a paper-specific joint
prior or establish downstream training benefit.

The vector layout can contain continuous, binary and categorical logical
variables within one node. Learned functions consume their encoded state widths;
visible features retain their logical-variable schema. Parent compositions use
the existing child/joint/reducer ownership rules.

`native_vector_graph_from_dict_frozen` and `generate_frozen_native_vector` replay
planning, domain draws and ancestor calibration populations, resolve already
fitted functions from owned retained raw draws, and require equality of the
complete construction envelope. They do not invoke function fitting. The legacy
sampling and full-replay APIs remain available with unchanged archive versions.
Request/initial-stream binding and output identity checks are also enforced by
the quality archive replay path.

## Reproduction and bounded evidence

```sh
python scripts/inspect_native_vector_quality.py \
  --config configs/generation/quality-native-vector-cpu.json \
  --output /tmp/native-vector-quality
```

The [receipt](research/native-vector-quality/receipt.json) binds the script,
source files, config and saved archive. Seed 202, construction seed 8, retry seed
73, task 0 produce one accepted 32-row, two-feature multiclass task with three
classes. Saved and online tensors/records agree, the unacknowledged cursor
replays the same task, saved resume performs zero new attempts, and training
acknowledgments remain zero. The OP policy disables the signal filter and class
match requirement explicitly; acceptance here is not a learnability result.

The first public lifecycle test failed at unsupported-topology admission before
implementation. An initial fixture accidentally expected a constant learned
feature to survive OP pruning; the final fixture observes only the two varying
root variables. Neither failed log is treated as numerical source-law evidence.
The focused public cases cover all eight function families, a two-parent
weighted composition, archive readout tampering and cursor/request mismatch.
A separate old-head/new-working-tree comparison binds nine legacy emissions;
its receipt records whether complete recipe, mechanism and tensor hashes match.

This is scoped composition evidence, not all combinations of every domain,
parent aggregation, observation or quality policy. Backend failures still abort
with retained evidence; no new backend-exception redraw rule is introduced.
General observed-feature posterior recomputation and private source laws remain
unimplemented/undisclosed as previously qualified. No model pretraining or
scientific benefit measurement ran.
