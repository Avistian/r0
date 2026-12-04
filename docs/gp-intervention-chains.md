# Nested policies on retained GP-root sources

`sample_gp_intervention_chain(parent, request, basis=...)` appends one typed
policy to a complete GP-root source or an existing GP chain. Sources may be
plain, independently calibrated, or query-derived GP-root DAGs. Their complete
source/fitting lineage is retained. Functional, native, native-vector and
converted runtimes use their existing typed addresses and parameter laws.

The `gp-intervention-chain-r0-v1` envelope is contextual: its policy receipts
must be replayed with their source and preceding steps. It does not relax the
original single-policy or ordinary-chain archive contracts.

## Sampling basis and cumulative execution

- `basis="origin"` samples bounds/parameter groups using the original authored
  graph and original GP roots.
- `basis="current"` uses the actual parent equations, prior clamps and current
  GP population. A hard clamp followed by a soft equation edit remains clamped.
- Both choices apply the new operation to the immediate parent. Origin basis
  does not reset earlier changes. Later hard writes replace matching channel,
  native-variable or converter-capture locations; soft edits preserve clamps
  and other parameter paths.
- Matched steps keep the parent's actual GP population, including a population
  introduced by an earlier fresh step. Fresh steps retain their realized roots
  under the existing GP intervention population namespace. Repeating an explicit
  population key intentionally reuses those roots.
- Source references use every original row. Independent references retain their
  own finite GP draw and may use a different row count when the coordinate law
  permits it. They execute the chosen basis with its clamps. Independent
  reference identities cannot collide with retained sources, fits, runtime
  populations or earlier independent references.

Target calibration always comes from the complete original source. Neither
policy reference evaluation nor current/query generation refits it. Execution
preserves original row positions, split controls and source seed/task identity.

## Append, generate and save

Start with a retained source from [GP-root interventions](issue-28-gp-root-interventions.md).
For the functional two-column root example, the following appends a hard policy
and then resamples that root's matrix while retaining the hard clamp:

```python
from dataclasses import asdict, replace

import numpy as np

from r0.modules import generation as g
from r0.modules import priors as p


def append_example(source, output_dir):
    original = source if isinstance(source, p.GPRootDAGRecipe) else source.original
    request = p.TypedInterventionPolicyRequest(
        original.base,
        (1,),
        (p.InterventionPolicyLocation(0, channels=(0, 1)),),
        eligibility=(0,),
        count=1,
        mode="matched",
        bounds_lifecycle="source-reference-population",
        reference_rows=original.task.rows,
        reference_seed=original.source.seed,
        reference_task_id=original.source.task_id,
    )

    def append(parent, controls):
        return p.sample_gp_intervention_chain(
            parent,
            controls,
            basis="current",
            selection_rng=np.random.default_rng(1),
            value_rng=np.random.default_rng(2),
            calibration_rng=np.random.default_rng(3),
        )

    first = append(source, request)
    chain = append(
        first,
        replace(
            request,
            kind="soft",
            locations=(),
            parameter_laws=(
                p.InterventionParameterLaw(0, ("matrix",), "choice-r0", choices=(8.0,)),
            ),
        ),
    )
    run = g.request_from_dict(
        {
            "recipe": asdict(chain),
            "seed": original.source.seed,
            "start": original.source.task_id,
            "count": 1,
            "group_size": 1,
            "max_seconds": 30,
            "max_bytes": 8 * 1024**2,
        }
    )
    return chain, g.run_generation(run, output_dir)
```

Saved JSON/ZIP records use the existing recipe decoder and group loader. Replay
checks the whole source, parent links, basis, bounds, roots and stream receipts.
Changing seed/task identifiers is refused. Generate a new source/query when a
new dataset identity is wanted. A failed append leaves all three caller RNGs
unchanged. Chains are limited to sixteen steps and admitted under the source,
caller, raw-record and guarded runner limits.

This backend slice is CPU-only. Row-owned forest sources and non-GP wrappers
remain unsupported here. Nested GP explorer controls and GP-bound chain traces
are separate follow-ups; ordinary chain traces must not be used without the GP
roots. Tests establish generation/replay semantics, not training usefulness.

## Explorer

Generate or open a plain GP-root dataset, independently calibrated source, or
fixed-fit query source. In Compare, expand the nested policy panel, prepare
settings, choose the original source or actual current parent as the sampling
basis, and append. Every append retains the immediate parent and the complete
original source. Replay, exact JSON download, reopening saved data and reset to
that source preserve its identity. Geometry and generic Next are disabled for
retained chains; choose another generator to create a different dataset.

How it works displays separate original, immediate-parent and current traces.
These execute the actual GP roots and cumulative surgery, with the original
fixed target calibration and row order. Earlier hard clamps remain active after
soft changes. Duplicate requested row indices remain duplicates. A fresh keyed
population is shown under its own population identity, while the origin trace
continues to show the original population. Inspection validates the complete
task against replay before rendering.

The constructor picker preserves authored JSON float tokens using the existing
lossless editor helpers. This browser path requires `JSON.rawJSON` and JSON parse
source support; it does not claim support for older browsers. Row-population,
observation-wrapped and sampled graph chain origins remain unsupported.

Browser evidence is retained in `docs/evidence/issue-126-gp-chains/`. The before
failure records the discovered constructor float-token loss; the after record
and screenshot show the corrected real browser flow. These are local workflow
checks, not downstream model or scientific performance evidence.
