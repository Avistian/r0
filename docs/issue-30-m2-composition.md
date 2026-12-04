# Finite seven-role MITRA-v2 composition

The named outer selector from PR154 now has a retained runnable caller-profile
fixture covering all seven roles. It uses the disclosed Table2 weights
35:35:6:6:6:6:6 and independently reconstructs addressed integer tickets. The
first addressed task ID selecting each role is generated and retained. This
stratification verifies every branch; seven outputs are not an empirical estimate
of the source mixture frequencies.

The Base SCM has a Gaussian root and two frozen tanh-network descendants. The
Hybrid SCM replaces the first descendant with an explicit one-split tree. The
four fitted tree roles use their actual DT, ExtraTrees, GBDT and RF backends;
the direct forest uses independently sampled recursive splits. These tiny
caller-authored profiles are **not source-equivalent Base/Hybrid SCM priors**.
Fixed mechanisms, architecture, root/noise laws, fitting rows and tree settings
are declared in the request. `require_fresh=False` is explicit because the two
SCM profiles are frozen. Other roles still construct their selected mechanisms.

```sh
python3 scripts/run_check.py python scripts/m2_composition_walkthrough.py \
  --out /tmp/m2-composition-new
```

The script emits a complete public JSON request, seven immutable archive roots
and the [retained report](examples/m2-composition/report.json). Each task has
exact saved/online input, target and recipe identity; its realized recipe
replays without refitting and resume attempts zero new tasks. Planning and
selection do not fit backends. Existing PR154 tests explicitly forbid fitting
during retained replay; this walkthrough reuses that public lifecycle.

This closes a finite composition evidence gap, not full source-prior fidelity,
training usefulness or a scaling proof. Component profile declarations remain
`caller-declared-unverified`. Training is `NOT_RUN`; full source profile
reproduction is `NOT_VERIFIED`. The initial author attempt used an unsupported
node activation keyword and failed before generation; the retained fixture uses
the existing sampled frozen-network API.
