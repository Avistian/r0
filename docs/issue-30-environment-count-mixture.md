# Task-addressed environment-count mixture

`EnvironmentMixtureRecipe` adds the disclosed discrete TAFFY count/operator law to
the explicit finite assembly: half of tasks have only the base environment;
otherwise D is uniform on {2,3,4}, and each of the D−1 additional environments
independently chooses uniformly among label, covariate, conditional, hard and soft
operators. Choices use task-addressed PCG64 streams; every count, operator index
and initial/final RNG snapshot is retained. The source does not prescribe r0's
stream addressing or bit generator.

Callers supply the five operators in that order. Weight-plan hyperparameters,
hard/soft intervention recipes and the base mechanism are explicit. This closes
the known discrete mixture component of `TA.boundary.05`; it does not invent the
source's undisclosed parameter hyperpriors or claim the entire TAFFY generator.
In particular, hard/soft parameter values are fixed by their supplied recipes;
repeated selections obtain fresh populations, not freshly sampled intervention
functions. Callers vary the base/operator recipes when they need mechanism diversity.

Both context and query retain the assembly's balanced per-environment quotas,
including explicit remainder allocation. Weighting still samples with replacement.
A source/KL/resource failure remains a failed task with its task identity; this
implementation does not silently redraw a different environment to make it pass.
The wrapper reserves worst-case three-repeat compositions before selection.
Environment IDs remain privileged metadata, not learner features.

```bash
python scripts/run_check.py python scripts/environment_mixture_walkthrough.py \
  --out /tmp/r0-environment-mixture-example
```

The fixed 24-task walkthrough covers every environment count and all five operator
choices across all three task types. An independent NumPy draw oracle checks the
count/operator sequence; saved/online tensors, retained records, bounded inspection
and zero-work archive resume agree. It is a deterministic implementation witness,
not a statistical estimate that 24 tasks prove the mixture probabilities. Receipt:
`docs/examples/environment-mixture/report.json`. No learner updates occur.

Source: [TAFFY Appendix A.2/Table 3](https://arxiv.org/html/2610.07559v1).
