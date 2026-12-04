# Support-rank class boundaries

`SupportRankClassPrior` adds an explicit versioned alternative inside the existing
`ClassFrequencyRecipe`. It addresses OP.observation.37's rank-class capability
without introducing another task envelope. **Support-quantile conversion was
already implemented** by `ClassFrequencyRecipe(population="support")`; the earlier
cross-family draft description of that wrapper as independent-calibration-only
was incorrect and is corrected in PR187.

Both priors draw declared Dirichlet masses. The legacy prior uses linear empirical
quantiles. The new rank prior instead sorts the original context labels and uses
support order statistic `ceil(n * cumulative_mass) - 1` (zero-indexed, minimum 0)
as each boundary. New query labels never refit boundaries. Values equal to a
boundary map to the higher class; repeated boundaries, absent classes and constant
support are retained. The recipe rejects population scope for the rank prior.

The rank prior and fit have separate version identifiers; legacy serialized fields
and random draws remain unchanged. The source targets, fit rows, complete calibration,
raw mass draws, boundaries, class vocabulary and original source recipe are retained
by the existing wrapper. The fresh-source construction path also accepts this prior.
One-hot probabilities describe realized labels, not true conditional probabilities.

This is an authored inverse-empirical-CDF policy, not a claim that O’Prior disclosed
these rank/tie rules or Dirichlet concentrations. Label permutation remains a
separate option. No finite-sample class-balancing repair or weak-task rejection is
added. This adaptation completes the executable support-rank component; full paper
profile equivalence remains unverified.

Run `scripts/support_rank_walkthrough.py --out /tmp/support-rank-demo` through
`scripts/run_check.py python`. The retained [receipt](examples/support-rank-classes/report.json)
contains independent scalar order-statistic boundaries and emitted labels for two
real archived/online tasks, exact context-fit indices and zero-new-task resume.
Focused tests distinguish rank boundaries from interpolated quantiles, preserve
constant support, reject population scope and tampered fit versions, and exercise
legacy frequency datasets. No downstream training claim is made.
