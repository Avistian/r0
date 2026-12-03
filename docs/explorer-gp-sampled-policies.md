# Sample and replay GP-root intervention policies

Generate a **GP root DAG** preset, then open **Edit & compare** and select
**Prepare causal intervention**. The policy panel uses **Typed r0 addresses /
retained construction** for GP sources. It preserves the complete GP source;
the graph shown by the controls defines the intervention addresses.

1. Select the node and numerical channels, native variable or named converter
   capture. For numerical channels, choose propagated state, readout, or both.
2. Expand **Sample an intervention policy**. Choose a policy kind and hard-bound
   reference, then **Prepare policy settings**.
3. Use **Add selected address or parameter law to policy draft**. For soft
   policies, specify the parameter path and declared numerical law. Review the
   eligibility, count, population key and three stream seeds in **Policy settings**.
4. Select **Sample, verify and save policy comparison**. The source stays active.
   **Inspect before / after traces** follows retained original-row identities.
   **Download replayable causal pair** exports both sides and their comparison.
5. **Open causal comparison** restores a saved pair. The existing **Open sampled
   policy result as active dataset for Next / replay** button also accepts GP
   policies, but GP results support fixed-identity replay only: **Next** and nested
   editing are disabled. **Generate dataset** replays the unchanged policy archive.
   Reopen its source to sample another policy.

**Original complete population extrema** uses the entire retained GP population,
including its exact seed, task identity and row count. **Independent frozen
calibration (r0)** draws a separate reference population for numeric bounds.
Those reference bounds are separate from target calibration. Existing independent
target fitting remains frozen; query labels are not used to refit it.

**Matched original exogenous draws** retains original units. **Fresh population
draws** creates another keyed GP population; matching row numbers do not imply
the same units. Hard bounds, selected addresses, categorical probabilities, raw
draws and RNG snapshots are retained. Soft laws perturb declared parameters and
do not refit a source family.

The public backend supports functional, native, native-vector and converted
graphs, including plain, independently calibrated and query-derived GP sources.
Requests still obey its type, geometry, identity and resource restrictions.
Unsupported addresses, identity collisions and insufficient budgets fail without
replacing the active source or last successful comparison. Nested policy chains
remain unavailable; finite environment mixtures are a different operation.

See [the public API guide](issue-28-gp-sampled-policies.md) and
[local evidence](evidence/issue-126-gp-policy/README.md).
The browser walkthrough covers a functional source and both reference choices;
the broader runtime/source matrix has separate API/session tests. Interactive
Colab qualification was not run for this increment.
