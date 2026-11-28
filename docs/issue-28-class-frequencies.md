# Retained class-frequency priors and frozen quantile conversion

[TabAbax v1 §3.3](https://arxiv.org/html/2611.00562v1#S3.SS3) identifies a Dirichlet
prior for class frequencies. It does not specify the concentration settings or
the coupling between these frequencies and a signal. Additional distributions
are unnamed. `ClassFrequencyPrior` therefore requires explicit concentrations;
the quantile conversion below is a named r0 reconstruction. It does not claim to
reproduce the undisclosed full TabAbax generator or its rejection policy.

```python
import json
from dataclasses import asdict
import numpy as np
from r0.modules import priors as p

prior = p.ClassFrequencyPrior((0.5, 1.0, 3.0))
calibration = np.linspace(-3.0, 3.0, 128)
fit = p.fit_class_frequencies(prior, calibration, rng=np.random.default_rng(31))
saved = json.dumps(asdict(fit))
restored = p.class_frequency_fit_from_dict(json.loads(saved))
labels = p.apply_class_frequencies(restored, np.array([-4.0, 0.0, 4.0]))
assert labels.shape == (3,)
```

Symmetric or asymmetric positive concentration vectors define 2–1024 declared
classes. One retained Gamma draw per class is normalized into a Dirichlet mass
vector. Max scaling avoids overflow in the sum. Underflowed or invalid masses
reject without retries, clipping or probability floors. Caller RNG state commits
only after fitting and metadata admission succeed.

The caller supplies the scalar calibration population. Linear empirical quantiles
at cumulative mass levels define frozen thresholds. Later queries never refit
thresholds or change the sampled masses. Ties map to the higher class; repeated
thresholds and missing classes are retained. Constant calibration can consequently
emit only one class. No counts, labels, or categories are injected to repair it.
The sampled masses are **not a guarantee of finite-sample class frequencies**;
query-distribution shift and ties can change observed proportions substantially.

The fit retains its full calibration population/digest, prior, thresholds, masses,
raw draws, initial/final RNG snapshots and declared limits. JSON decoding admits
metadata and row/class bounds before RNG restoration, regenerates the complete
fit and rejects altered records. Queries admit row/working-memory bounds and
require finite float64 scalar values. Numerical overflow in quantile interpolation
rejects and rolls back the draw, rather than retaining an infinite cutpoint.

This is currently a public fitting/conversion component. Dataset recipe,
archive-producer and endogenous categorical-node integration remain outstanding;
existing native categorical targets are not silently relabelled. It does not
close all of `A1.structure.09`, the unnamed frequency catalog, or the broader
#30 target/difficulty requirements. Valid weak and absent-class cases stay valid.

Focused evidence is gitignored under `docs/evidence/issue-28-class-frequency/`.
It covers independent Gamma/quantile arithmetic across five RNG engines, saved
replay, fixed-query prefix behavior, exact ties, missing classes, pre-RNG malformed
geometry, underflow and late-failure rollback. Full-suite and hosted Colab
qualification remain separate.
