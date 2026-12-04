# Finite equal SCM/BNN composition

`P1.boundary.01` specifies an equal table mixture of SCM and BNN sources. This
packet exercises that 1:1 outer law through `categorical_source_request` with
actual distinct source constructors, saved archives and online consumption.
It does not replace the paper's unspecified joint distribution with a claim of
full source equivalence.

The BNN role uses fresh dense standalone networks with the named P1 weight law,
tanh, two hidden blocks plus an output block, and caller-bounded widths 3–6.
The SCM role starts from the published P1 source-readout config: fresh sparse
latent networks, P1 root/innovation components, an internal target, and block
feature selection. Its authored bound is two **total** shared latent blocks of
width 6. These depth conventions differ; the roles are not renamed copies.
Both roles emit sixteen-row, two-feature regression tasks for this finite check.

The shared outer admission limits match both component profiles. The configured
4 GiB working budget is a conservative admitted maximum, not observed memory use
or a measured minimum. The outer composition deliberately supplies operational
limits to child requests; setting only child headers would not satisfy the
profile-limit guard.

The retained [result](examples/p1-equal-mixture/summary.json) contains 12 completed
and saved tasks, 12 online matches, 6 selections of each role, no failed/pending
attempts, and zero new resume tasks or training updates. An independently
constructed integer-ticket stream checks the 1:1 selection for every fixed ID.
The [selection table](examples/p1-equal-mixture/selections.json) retains identities.
Finite 6/6 is an observed outcome, not a balancing guarantee for arbitrary runs.

Two engineering preflights are also retained in
[the failure table](examples/p1-equal-mixture/preflight-failures.json).
The first authored SCM candidate used a broad MLP catalog and encountered an
uncertified second moment and a nonfinite signed-power activation. The final
profile uses the named bounded P1 internal-readout composition instead. The next
preflight exposed inconsistent outer/child admission limits, corrected by
explicit common limits. These are configuration changes, not filtered rerolls
under an unchanged source distribution. They are separate from the frozen
usefulness experiment.

```sh
python3 scripts/run_check.py python scripts/verify_p1_equal_mixture.py \
  --out /tmp/r0-p1-equal-mixture
```

The driver writes the full request before generation. Raw archives and manifests
from the retained run are local artifacts; the compact result and choices are
committed. Source/profile reproduction and downstream model benefit remain
separate claims. A limited independent read-only review checked the two role
paths, exact limit forwarding, and receipt/hash agreement; it did not rerun the
numerical work.
