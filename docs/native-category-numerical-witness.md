# Native categorical and converter numerical witness

Existing tests already cover these public interfaces. This packet adds retained,
independently calculated examples for `NativeCausalRecipe`, `NativeVectorRecipe`
and all seven `ConvertedCausalRecipe` converter modes; it is not a new generator
implementation or a claim that previous categorical tests were missing.

```sh
python3 scripts/run_check.py python scripts/inspect_native_categories.py \
  /tmp/native-categories-fresh
```

The output must be fresh. The script uses public constructors, generation,
inspection, archives, interventions and online streams. The
[summary](research/native-category-numerics/summary.json) binds the executed
script, five relevant runtime source files and NumPy/PyTorch versions. The
[semantic map](research/native-category-numerics/semantic-claims.json) links exact
inventory IDs to narrow verified capabilities, always leaving `row_complete=false`.
No full source assembly, random-parameter sampling law or downstream benefit is
established by these conditional calculations.

## Independent equations

The oracle uses NumPy calculations on retained primitive root, exogenous and
emission-uniform draws. It does not call the runtime evaluator to calculate the
expected category probabilities, representations, or descendant targets. Primitive
draw distribution correctness remains a separate obligation. In particular,
correct conditional inverse-CDF use does not itself prove a uniform RNG law.

The scalar native graph has Gaussian root `x`, binary state `b=1[x>=0]` and a
continuous child `10+10b`. A category with logits `[-x,0,x]` is emitted by its
retained uniform; its one-hot state selects one of three authored target-logit
vectors. The oracle independently checks both categories and target probabilities,
integer target transport and fixed vocabulary `red/green/blue`. A deliberately
wrong numeric-code descendant representation differs by 10.

The joint native vector exposes continuous, binary and categorical siblings. Its
child is `y=x+10b+c`, where `c` is the category index but the runtime function
receives ordered one-hot blocks. The sibling binary output is `1[y>=0]`. A
separate target readout checks all three categorical probabilities and inverse-CDF
labels. Clamping only `c` to category 2 preserves the other siblings and changes
the target by exactly `2-c`; interpreting that clamp as a display-only edit is
observably wrong. The altered pair is saved and replayed.

For converters, independent root arithmetic produces `[x,-x]`. Nearest-center
modes choose between `[-2,-3]` and `[4,5]` by Euclidean distance. Softmax modes use
nontrivial frozen parameters:

```text
logits = 1.3 * (values - [0.2,-0.4]) / [0.5,2] + [0.3,-0.1]
p = exp(logits - max(logits)) / sum(exp(logits - max(logits)))
category = inverse_CDF(p, retained_uniform)
```

The descendant state is respectively the original vector (`id`), selected center
(`disc`), center transformed by diagonal `[2,3]` (`func`), or repeated integer code
(`int`). Nonzero innovation and node importance must follow this conversion:

```text
state = 2 * (representation + 0.2 * retained_exogenous)
y = 2*state[0] + state[1]
```

Every mode is checked against those equations. Omitting importance gives a
nonzero numerical discrepancy in every case. Capture-only category edits set the
displayed category without changing descendants. Representation-and-capture cuts
retain innovation and importance where the replacement representation is unique.
Final-state cuts to `[3,4]` force target 10 while preserving the original category
capture. This distinguishes structural state, pre-noise representation and typed
readout rather than treating every intervention as the same operation.

## Boundaries and transport

A zero-score fixture retains upper-interval threshold equality, first-index
argmax ties and the full declared vocabulary despite absent emitted categories.
Duplicate vocabulary, nonfinite converter input, emission uniform 1 and unknown
vector intervention categories are explicitly refused.

Nine numerical cases preserve task or matched-pair archives. Online generation is
compared exactly with direct generation for one instance of each of the three
public families, including recipe/mechanism JSON, episode representation and all
six tensor fields. All three stream items are acknowledged with
`used_for_training=False`. Seven converter pair checks refuse a deliberately
wrong after-task source identity. These are scoped transport checks, separate
from the numerical equations; not every online converter composition is tested.

Receipts retain expected values, probabilities, relevant primitive draws and
counterfactual discrepancies. Raw archives are under the reproduction output;
only compact numerical JSON is committed. Focused existing tests and repository
static checks accompany the executed witness. No training occurs.

Still unverified here: sampled domain/cardinality/frequency laws, frequency-weighted
native emission, generalized noisy native-vector equations, prototype embedding
sampling, random converter calibration, historical nonfinite-logit replacement,
GPU/lower-precision behavior, all graph/envelope compositions, and exact paper
assemblies. Existing proofs may cover parts of these; this packet does not adopt
them without inspection. The nine cases cannot justify calling every generator
correct or closing the full inventory rows.
