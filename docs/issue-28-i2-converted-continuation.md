# Typed I2 proposal continuation

`I2ConvertedGeometryRequest` combines the existing proposal request with a
`ConvertedGraphRequest`. After an accepted proposal, categorical plans determine
actual channel widths before mechanism planning. Topology, observed variables and
the named preference scope continue from that proposal. Rejected proposals retain
their history and never produce a fabricated replacement task.

The versioned outer record binds its seed/task identity. The enclosed typed record
cannot be replayed as a standalone independently sampled converted graph. Archive
reopening decodes frozen roots, functions, parent members, embeddings and categorical
post-functions. It checks owned raw draws, exact ancestor calibration populations,
converter algebra and final RNG states. It does not refit those retained functions.
Independent ancestor-population evaluation and deterministic converter algebra are
recomputed intentionally. The old ordinary converted sampler keeps its bytes.

## Run saved or online

```sh
r0 generate --config configs/generation/i2-converted-cpu.json --out /tmp/i2-converted
```

This explicit example uses fitted discretization functions, one categorical and
one continuous feature, and a binary captured target. The same parsed `RunRequest`
works with `generation.OnlineDatasetStream`; focused tests compare saved/online
recipe bytes and values, acknowledge zero trained tasks, and verify resume creates
no duplicate. CLI observation: 1/1 completed in0.72s; resume attempted0.

## Retained bounded evidence

[Receipt](research/i2-converted-continuation/receipt.json) binds seven mode-specific
archives and executed source hashes. Four RNG seeds are8,2,5,6; task seed19/ID23;
complete fixture controls are `controls(mode)` in
`tests/priors/test_i2_converted_geometry.py`. It records:

- Neighbor center selection: retained calibration rows indexed by the sampled
  permutation; independent NumPy Lp nearest-center categories. Center error0 and
  category mismatches0 across four neighbor modes and both categorical variables.
- Softmax: `factor * (x - mean) / scale + bias`, normalized with logit-max subtraction,
  then inverse-CDF sampling at explicit uniforms. Probability error<=1.12e-16 and
  category mismatches0 across three modes and both variables.
- Zero training. Archive hashes are transport bindings, separate from the formulas.

The numerical packet preceded one qualification-string line wrap; the receipt
retains its executed hash and the final hash with an equal-Python-AST check.
Ten focused cases cover all seven modes with function materializers faulted during
reopening, a fitted parent composition, calibration/converter/raw tampering,
wrong-identity rejection, original-row inspection, online/archive/resume and
exhaustion. A separate read-only review found no concrete blocker in the inspected
frozen-custody paths; it was not an independent execution or every-kernel audit.

## Source qualification

This closes the missing accepted-proposal assembly for the existing categorical
modes (I2.category.01–07), standardized softmax logits (I2.category.18), and
typed span reservation (I2.node.01), together with
the I2.graph.01–06 proposal machinery. Those are scoped integration claims, not
blanket semantic completion of every option in those rows. The supplied converter
modes, calibration lifecycle, width limits and priors remain explicitly authored.
Prototype converters and innovation-extended pipelines use existing components;
this packet does not independently verify every such combination. Actual typed
batch/later-pass integration remains separate from this independent-population
request. Complete source/checkpoint equivalence and downstream usefulness are not
established by these examples.
