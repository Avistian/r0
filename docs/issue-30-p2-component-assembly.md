# Runnable P2 component composition

This named fixture joins already implemented P2-related components in actual
saved datasets. It fills the missing runnable composition witness; it does not
recover the complete TabPFN-v2 prior or its undisclosed joint hyperparameters.
The [primary Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/)
distinguish graph sampling, computational edge mappings, initialization data and
post-processing. Existing component audits remain authoritative about their
reconstruction and source-law limits.

The fixture combines:

- A sampled four-node growing-redirection tree with explicit probability0.3.
- Square vector maps using a Xavier-normal dense neural network, a directly
  sampled one-split tree and nearest-prototype discretization. All three are
  present at different non-root nodes, rather than aliased to one family.
- Gaussian innovations of standard deviation0.1 after each non-root mapping.
  This tree has one parent per non-root, so node addition is also per-edge noise.
- A retained random permutation selecting two distinct feature nodes and one
  target node; continuous, binary and three-class target variants are supported.
- Four explicit root policies: normal, uniform, once-per-root normal/uniform
  selection at probability0.5, or a separately sampled four-prototype frozen bank
  with normalized multinomial weights.

Topology size/probability, assignments of the three mechanism families, parameter
scales, activation, class vocabulary and prototype lifetime are authored controls.
The one-split tree is not claimed to be the undisclosed complete P2 tree prior.
The prototype branch reuses an independently frozen bank; it is not the separate
actual-batch prototype lifecycle. These distinctions stay visible in the receipt.
No quantization, warping or missingness postprocessor is silently inferred from
this structural profile; their individual contracts and open bindings remain
separate.

```sh
r0 generate --config configs/generation/p2-components-regression.json --out /tmp/p2-regression
r0 generate --config configs/generation/p2-components-binary.json --out /tmp/p2-binary
r0 generate --config configs/generation/p2-components-multiclass.json --out /tmp/p2-multiclass
r0 generate --config configs/generation/p2-components-prototype.json --out /tmp/p2-prototype
```

The configs freeze realized equations and native domains. Run
`scripts/p2_component_assembly.py --out /tmp/p2-component-proof` through
`scripts/run_check.py python` to reconstruct all12 configurations (three target
types × four root policies). The retained
[receipt](examples/p2-component-assembly/report.json) records12 actual archive,
online, frozen-recipe replay and zero-new-task resume matches. It includes parent
sets, feature/target references, function types and selected root-coordinate laws.
Classification probabilities are independently recomputed with NumPy softmax;
maximum error is below1e-13. Existing Xavier, structural tree/discretization,
source-root, prototype and native emission numerical proofs establish their
individual scopes; this receipt verifies their finite composition and transport.

Root targets and weak or absent classes are retained. The source branch weights,
Gamma density conversion, log-size rounding, target adapters and complete
post-processing distribution are not established by this fixture. It is not a
fresh-per-task full prior, useful-difficulty acceptance, hosted throughput proof
or foundation-model training result. No production implementation changes were
needed to construct these examples.
