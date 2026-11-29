# Common-stream tree ensembles

`tree-ensemble` construction accepts optional `coupling`, serialized from
`generation.TreeEnsembleCoupling(probability=0.75)`. It composes with authored
members/weights or the existing sampled size/template/weight prior. This is an
explicit r0 dependence model, not a reproduction claim about a paper's forest.

After member selection, a separate PCG64 stream draws one uniform per realized
member. A member uses the common construction stream when its uniform is below
`probability`; otherwise it uses its existing slot-specific independent stream.
Every common-stream member starts a fresh generator at the same shared state;
members do not advance a single mutable generator in sequence. The coupling
namespace is separate from size, template selection and weight sampling.

Identical templates selected for the common stream produce identical mechanisms,
including topology, splits and model leaves. Different templates receive common
random numbers but can consume them differently, so the probability is not a
specified Pearson correlation between their predictions. It is the probability
of choosing the shared construction stream. The option deliberately permits
duplicate members as a dependence stress case. It does not count those members
as independently sampled source tasks.

At probability zero, member streams and compiled equations match the old
independent construction exactly. At probability one, all members use the common
stream. Omitting coupling preserves the old request and receipt formats. Explicit
coupling uses a v3 construction receipt containing the complete plan, realized
shared/independent flags and every member's original initial/final RNG snapshots.
The full receipt is reconstructed during request matching; changing a flag is
rejected. Invalid probabilities, task/root incompatibility and existing node
admission remain checked. Coupling neither retries nor silently removes members.

Use [coupled-tree-ensemble-cpu.json](../configs/generation/coupled-tree-ensemble-cpu.json)
for a bounded CLI example. Focused tests independently reconstruct selection flags
and each member stream, check the endpoint behavior, prove size/selection/weights
are unchanged, and exercise saved archive loading and zero-generation resume.
RED/GREEN and CLI evidence is ignored under
`docs/evidence/issue-29-coupled-ensembles/`.

This adds one correlated ensemble family. Distinct probability leaves now also support [grouped latent-logit correlation](issue-29-probability-forests.md), alongside standalone probability pooling and vote policies. Structure-only coupling, shared bootstrap/fitting populations and the complete source-specific forest audit remain open in #29. These requirements are not replaced by common-stream coupling.
