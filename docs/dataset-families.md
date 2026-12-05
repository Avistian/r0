# Composable dataset families

A family specifies distributions and compatible component contracts. A generated
recipe is one frozen realization of that family. The construction example catalog
is a collection of assemblies, not the definition or measure of coverage.

The shared `generation.dataset_family_request` interface binds sampled task
geometry into existing samplers. Explorer previews, `run_generation`, and
`OnlineDatasetStream` execute that same request. Nothing samples only in JavaScript.

```python
from r0.modules import generation as g, priors as p

components = g.dataset_family_components()
mechanism = components["graph/parents-tabiclv2"]["mechanism"]
source = mechanism["construction"]["controls"]["source"]
source["function_prior"]["functions"] = "lin,quad,tree"
source["composition"]["aggregation"] = "sum"

request = g.dataset_family_request(
    task=p.LinearRecipe(task_type="multiclass", classes=4),
    shape=p.TabICLShapeOptions(
        min_features=2,
        max_features=12,
        min_seq_len=32,
        max_seq_len=129,
        min_train_size=0.25,
        max_train_size=0.75,
    ),
    mechanism=mechanism,
    seed=27,
    count=100,
)
```

This composes Cauchy topology, named latent widths, root and node-function priors,
TabICLv2 parent composition, and dataset shape. It does not claim whole-TabICLv2
prior equivalence. Bounds, source law identifiers, sharing scopes, and r0 adaptations
remain visible in the controls. Node count stays fixed in this assembly;
`graph/source-i2` uses the existing I2 node-count hyperprior and proposal mechanism.

## Composition layers

- **Within a task:** analytic expressions, graph topology, roots, matrix/function
  priors, parent composition, numerical pipelines, converted categorical readouts,
  network architecture/weight/hyperpriors, trees and ensembles retain their existing APIs.
- **After structural generation:** an optional `observation` in the mechanism
  object accepts the existing observation request schemas, including sampled and
  ordered observations. Existing column and fit-scope admission still applies.
- **Across tasks:** pass family requests to `categorical_source_request` to use the
  existing explicit weighted selector. Task types can differ between components.
  Mixture proportions are authored controls, not inferred paper defaults.

`dataset_family_components()` supplies editable starting controls, not an allowlist.
A mechanism has exactly one of `sampling`, `construction`, or `recipe`, plus an
optional `observation`. Construction blueprints contain `controls` as an object
and a `seed`; resolution serializes this to the existing `GraphConstruction` API.
Any compatible existing constructor can be used without registering a new preset.

Dimension bindings are JSON objects:

| Binding | Result |
|---|---|
| `{"$dimension":"task"}` | Complete realized task envelope |
| `features`, `rows`, `context_rows`, `split` | Corresponding task value |
| `outputs` | Multiclass score width, otherwise one |
| `classes`, `classification-cap`, `prediction-kind` | Class count, at-least-two backend class cap, and regression/classification kind |
| `{"$dimension":"task-choice","regression":[],"classification":["label"]}` | Explicit source-contract branch by task kind |
| `feature-indices` | Every realized feature index |
| `target-vocabulary` | One label per requested class, or empty for regression |
| `{"$dimension":"feature-columns","node":0}` | Full feature-channel readout of that node |
| `{"$dimension":"target-columns","node":2}` | Full target-score readout of that node |
| `{"$dimension":"repeat-features","pattern":[[],["a","b"]]}` | Explicit cyclic numeric/categorical layout at the realized width |

The repeated pattern is a deterministic layout, not an invented category law.
Task geometry currently makes every generated feature active in the task envelope;
graph observation placement and causal relevance remain owned by the graph prior.

## Sampling and replay

Shape draws reuse the pinned TabICL implementation, including its rounding,
logarithmic options and group semantics. The default logical group/batch size is
one, so each task gets its own shape. An explicit `TabICLAddressing` can share
shape across logical groups. This is r0 addressing, not upstream bitwise replay.
Equal feature bounds specify a fixed width with `log_n_features=False`.
`min_seq_len=None` fixes rows at `max_seq_len`; a nonempty row interval is
exclusive at its upper bound. Fractional context controls must be floats.

Every generated task retains `family_sampling`: the complete family policy,
addressed shape draw, construction seed, and outer observation request. Existing
mechanism receipts remain alongside it. `dataset_family_from_record` verifies and
recovers the original family for replay. Changing a draw or policy invalidates
request matching. Saved and online generation use the same task identities.

No clipping, fallback mechanism, or implicit retry is added. A source draw that
exceeds explicit resource caps is refused. In particular, the full I2 and network
hyperprior catalogs can exceed the small local limits. Fixing controls or changing
bounds is an explicit new family definition, not an invisible repair.

## Explorer

Composable families are the first generator group. Rows, features and prediction
task remain editable. Size ranges draw new dimensions on each task; editing the
ordinary size controls switches to fixed dimensions. The full blueprint stays
editable, with direct graph controls for function catalogs, parent composition,
roots and preference scope. “How it works” automatically builds the generation
trace from retained parameters.

Compatible existing construction examples are lifted into the same family path:
explicit/Cauchy single-node readouts, sampled geometry, sampled networks and
network hyperpriors, source-root / prototype / innovation wrappers, and converted
graphs with bindable target cardinality. Root and prototype seeds in lifted families
follow the per-task construction stream; explicit laws and lifecycle labels remain.
Their declared mechanism priors are preserved. Other retained matrices, native
state layouts and fitted population lifecycles are **not automatically resized**:
their source controls remain available, and they require explicit compatible
bindings. This is an explicit remaining integration boundary, not evidence that
those underlying mechanisms are absent.

## Paper coverage

See [paper-to-component coverage](research/2026-12-05-paper-component-coverage.md)
and the existing semantic requirement ledger. TabPFN-3, TabICLv2, Mitra/Mitra-v2,
LimiX, Kumo Tabular and Lattice map to mechanisms, parameter laws and supported
compositions. Undisclosed laws, adaptations, unverified combinations and Lattice's
multi-output task gap remain explicit. A preset count proves none of these.
Performance superiority and pretraining mixture quality are **NOT_MEASURED**.

For outer mixtures, each component is a request template with `count=1` and
`start=0`; the outer request supplies the run interval. Typed sources own their
target semantics. Unsupported generic noise/separation overrides are refused or
unavailable rather than silently applied as an extra observation layer.


## Observation and mixture inspection

Ordered observation stages retain their authored order and source custody through
family generation, saving and replay. Missing-value traces restore and verify the
source graph, then show retained source inputs, probabilities, masks and observed
inputs (`null` for missing cells). Those final nodes describe observation replay,
not extra structural causal edges. Request inspection authenticates the complete
family/construction receipts before normalizing an inspection-only source copy.
The saved task is not rewritten.

Categorical mixtures now admit up to 256 components, sufficient for all 48 starting
assemblies × three task types in one flat request. Existing integer weights and
task-addressed selection laws are unchanged. Nested mixtures remain unsupported;
resource admission still applies independently to the selected source. The frozen
#348 candidate files retain their original three-way external schedule as historical
audit evidence, not as the current selector limit.
