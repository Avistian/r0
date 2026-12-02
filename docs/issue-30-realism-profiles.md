# Explicit LOW, MILD and HARD realism profiles

`RealismProfile`, `RealismProfiles`, `RealismLayout` and
`realize_realism_profile` compile OP.observation.49's named profile concept into
ordinary replayable observation sequences. Every numeric range and layout control
is required from the caller. The source does not disclose LOW/MILD/HARD bounds;
the checked-in examples are explicitly authored adaptations, not recovered defaults
or empirically established difficulty classes.

Each profile declares six ranges: missing rate, Student-noise scale, shared latent
confounding strength, shortcut fraction, shortcut strength and query shift. A bundle
requires LOW support contained in MILD, contained in HARD for every coordinate.
The named labels describe allowed parameter supports; they do not prove that each
sampled HARD task is harder than each LOW task.

For an explicit seed and synthetic batch index, six independent uniforms sample
these ranges. Independent Bernoulli draws select reserved shortcut columns; the
fraction is a probability, not a feature quota. A zero draw remains valid. The
compiler emits existing stages in this declared order:

```text
support moments -> Student noise -> shared latent confounding
                -> synthetic support shortcuts -> query affine shifts -> MCAR mask
```

Zero-strength optional stages are omitted. The caller declares source-effect and
disjoint shortcut-column pools, Student degrees of freedom, shortcut query multiplier
and noise scale. No numeric control is fitted using a learner or query probe.
Shortcut columns retain their explicitly synthetic original-label conditioning;
normalization and observation fits otherwise use context only. Profiles containing
target confounding currently require regression tasks. This does not claim an
unknown categorical target-confounding law or the full O’Prior family mixture.

The returned receipt contains exact profile/layout, draw coordinates, all uniforms,
selected columns, concrete sequence, RNG snapshots and a content identity.
`validate_realism_realization` regenerates it and refuses altered records. Compiled
sequences use the existing `OrderedObservationRequest.from_sequence` path. Retain the
profile receipt alongside the concrete request: archives retain the concrete staged
controls and source custody; they do not silently acquire a new hyperprior envelope.

The walkthrough and three runnable configs are intentionally small:

```bash
python3 scripts/run_check.py python scripts/realism_profile_walkthrough.py --out /tmp/realism-demo
python3 scripts/run_check.py r0 generate --config configs/generation/realism-low-cpu.json --out /tmp/realism-low
```

[MILD](../configs/generation/realism-mild-cpu.json) and
[HARD](../configs/generation/realism-hard-cpu.json) use the same source/layout with
nested authored bounds. The [retained report](examples/realism-profiles/report.json)
and per-profile receipts record three real archive/online/resume cases. Focused
checks additionally force every module on, independently reconstruct the range
interpolation, preserve a zero profile, and reject changed receipts or nonnested
supports. Masked values remain masked; no validity repair or resampling filters are
added. Difficulty ordering, training consumption and downstream gains are not measured.
