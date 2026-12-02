# Sampled latent network widths with source-style readouts

P1 source-style observation policies require equal widths across every layer. The
existing fixed-output hyperprior appended a target-sized output to its sampled
hidden widths, so it could not compose a general sampled P1 width with those
policies. This change adds an explicit latent source and a versioned shared-output
hyperprior; existing standalone request versions and saved identities remain intact.

`NetworkSharedOutputHyperpriorRequest` samples total affine-block count and exactly
one width. That width supplies every block, including the final block. A one-block
network still draws its width. The request requires `width_scope="shared"`,
`depth_semantics="total-blocks"`, and template `widths=(1,)` as a declared placeholder.
The placeholder never supplies an emitted latent layer width. Operational caps
reject out-of-range draws without clipping, rerolling or changing the scalar law.

`LatentNetworkSource` retains the full sampled network and root with ordinary
noise-free regression controls for row counts/input geometry. It imposes no class
count on latent channels. Its internal functional scaffold has one provisional
channel-zero target solely for existing structural admission; `generate_task`
refuses both the unwrapped latent source and latent-source innovations. The outer
`NetworkObservationRecipe` selects actual observed/target channels, owns the
learner-visible schema and target adapter, and never uses scaffold labels.

The public guarded construction topology `network-latent-hyperprior` accepts the
same task/root/hyperprior fields as `network-hyperprior`, but requires the new
request version and returns a latent source. Existing source-root, sampled
innovation and observation constructors compose around it. Per-task observation
construction requires an underlying sampled network constructor, so an authored
fixed network cannot acquire a fresh-mechanism claim merely through readout
resampling. Numeric root/selection seeds keep their existing lifecycles. The explicit
`"construction"` value opts into the addressed construction seed for root and
readout sampling; per-task regeneration and resume retain that address.

```text
shared-width hyperprior → latent network source
  → optional source-root profile → optional sampled innovations
  → source observation selection → visible task/schema
```

This removes an integration restriction, not a source disclosure gap. P1 scalar
laws, source mask profiles, root profiles and noise-placement variants remain
separate explicit choices. An authored zero noise mean or fixed activation is
still an adaptation where its source distribution is undisclosed. No complete
P1/PFN/TabICL prior or selected checkpoint recipe is claimed.

The focused checks use an independent NumPy width draw and exact total-depth
geometry, check the single-layer case and three-stream rollback, and verify that
legacy fixed-output single-layer requests consume no new width draws. Public
online/archive checks retain the outer regression target/schema and two distinct
per-task sampled functions. A 128-channel latent example passes through nonzero
innovations and P1 internal readouts with zero invented classes; it requires
explicitly larger resource admission. Both unwrapped emission routes refuse.
Broader existing network/construction tests and the fast suite accompany this
change. Full source-law assembly/configuration evidence is a separate follow-up.
