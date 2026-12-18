# Does the chosen recipe survive a new draw from the same synthetic bank?

This is a follow-up to the [six-condition comparison](matched-plan.md).
We designed it after seeing some development scores, including both
runs of the original challenger. This is a robustness check on a used
development panel. It cannot confer independent test status or add a
seventh entry to the ranking.

## What changed

We found an indirect dependency in how we constructed that comparison.
The difficulty probes saw only labeled context. We seeded random choices
from a digest of the *whole synthetic table*, which also covered the
reserved features and synthetic query labels. Changing a reserved value
could therefore change a difficulty split or the priority assigned to
a source. We found no evidence that the hash favored a particular answer.
It still failed the stricter independence requirement in the plan.

Keep the admitted parent bank and its declared provenance fixed. Repeat
the selection with randomness derived from features and labels in the
3,072 labeled rows, categorical column count, shape and class count.
Use [context-only draws](context_draw.py) for difficulty, added masks,
priority and tie breaks. For a graph presented in two older sources, use
both presentations' context digests to [assign its owner](context_grid.py).
Continue using physical file and source hashes for provenance, deduplication
and integrity. Keep the graph generator, upstream admission tests,
validation sets, 72 policies and coverage weights fixed. This checks how
we select from one bank. It does not create independent parent graphs.

## Read the result in three steps

1. Compare the synthetic grid leaders, the original challenger's new
   eligibility and rank, and the number of repeated sources, files and
   positions. Record these even if the replay disagrees.
2. Take the policy carried forward under the original decision rule.
   If a mixed policy leads, reproduce **that same policy** on the
   context-only draw. Keep the original search settings even if a different
   policy tops the second synthetic grid. Require its original eligibility
   checks. Skip training if the draw is identical, the policy fails admission,
   or the original control or all-graph condition carries forward.
3. For an eligible changed draw, check the exact inputs, order and task
   counts for both seeds before starting. Use the same architecture,
   10,000 updates, validation checkpoints and 48 development datasets.
   Keep the first six comparisons fixed. Report paired gains against the
   original control and against the original draw, by task and by seed.
   Use 10,000 paired, task-stratified dataset resamples and descriptive 95%
   intervals. Report a repeated direction only if both new seeds improve
   over their corresponding control and no task mean loses more than .02.
   A repeated sign alone cannot establish superiority over the alternatives.

Keep one pair at most. Each submission must pass the same financial
guards, including its complete reservation, and the first attempt must
leave room to complete both seeds. Report any incomplete pair separately.
Neither the comparison nor its repeat uses the protected reporting panel.
