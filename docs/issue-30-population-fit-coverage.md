# Fresh population fits in coverage campaigns

`CoveragePlan(require_fresh=True)` accepts the existing `population-fitted` and
`sampled-population-fitted` constructions. Both constructors derive fitting streams
from construction seed, episode seed and global task ID. The latter also samples
parameter laws on its own stream. Fixed parameter settings therefore still create
fresh fitted models; they do not imply a single frozen model reused across IDs.

Admission decodes the actual skeleton, fitting plans/priors and population law
without fitting a model. At least one selected fit must reach an observed or target
readout through the graph's parent links. Unused fits do not establish source
freshness. A mixed classifier whose geometric target law can only produce class
zero also cannot establish freshness, even though its input or backend RNG changes.
Unknown lifecycles, mismatched rows, invalid node selections, plan geometry and
frozen node pipelines are rejected. Caller limits apply to decoded controls.

This is a necessary structural and sampling-law check, not proof of identifiable
or sufficiently diverse outputs. For example, downstream zero weights may erase
a fitted signal, or legitimate random draws may be weak or constant. Failed tasks
retain their strata and do not silently transfer quota. `require_fresh=False`
remains the explicit route for fixed or unqualified sources.

## A saved neural/forest mixture

`configs/generation/mlp-population-forest-mixture-cpu.json` is a small CPU example
with exact finite quotas:

| Component | Tasks | Fitting lifecycle |
| --- | ---: | --- |
| Dense neural function | 14 | Per-task sampled weights/activations |
| RF/ExtraTrees | 2 | Actual support rows only |
| RF/ExtraTrees | 2 | Actual whole-batch reference |
| RF/ExtraTrees | 2 | Independent synthetic fitting table |

The forest components use `PopulationForestSamplingParameterPrior` and vary family,
estimator count, bootstrap fraction and feature controls. The neural component
uses the existing per-task Xavier network construction. Each task has 32 rows,
16 context rows and one observed input; the forest independent table uses 16 rows.
The forest fit receipts retain full selected fitting tables, parameter draws,
backend settings and exported functions. Whole-batch reference fits include query
rows by design; they are explicitly distinct from support-only fitting.

Load, plan and run with the same public API used by the campaign notebook:

```python
from pathlib import Path
from r0.modules import generation as g

plan = g.coverage_plan_from_json(
    Path("configs/generation/mlp-population-forest-mixture-cpu.json").read_text()
)
out = Path("population-mixture-run")
report = g.planned_coverage(plan)
for index in range(report["shards"]):
    result = g.run_coverage_shard(plan, index, out)
    if result.returncode:
        raise RuntimeError(result.stderr)
print(g.inspect_coverage(plan, out))
```

The example has ten shards of two tasks. Run the same loop and keep the same
manifest/output to resume; committed archives are checked and skipped. Retain the
output on durable storage when using Colab. Filesystem locking still requires the
single-coordinator discipline described in the campaign guide.

The 7:1:1:1 weights have zero minimum floors, yielding a 70/30 neural/forest split
at total 20. Changing the total uses largest-remainder integer allocation; small
totals need not have exactly that ratio or every component represented. Positive
floors deliberately change the resulting mixture. Allocation is deterministic,
not an IID Bernoulli selector, and tag quotas are not measured output diversity.

## Source and evidence boundaries

This example makes the existing numerical families usable together. It does **not**
close `I1.boundary.01`: the TabICL source-shaped tree uses XGBoost and its own
architecture, while this example uses RF/ExtraTrees and an r0 neural prior. Neither
`F1.boundary.06` nor `M2.outer.06` is established by relabelling these components.
Their complete source-qualified recipes remain pending. No TabPFN model prediction,
probability, embedding or other real-data-derived target enters this example.

The focused campaign check inspects all saved functions and fitting tables,
per-lifecycle identities, exact committed quotas, immutable archive hashes after
resume, and zero unresolved failures. Distinct functions in this finite example
are not evidence of population-wide functional diversity. Planning 100M IDs is
supported; throughput, storage and dataset quality at that scale remain unqualified.
