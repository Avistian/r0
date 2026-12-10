# CI Fourier replay mismatch investigation

The historical failure remains unresolved as a numerical cause. No production
numerical code or tolerance has been changed. A passing rerun does not establish a
repair of that intermittent failure.

## Retained failure

[CI run 48548814740](https://github.com/Avistian/r0/actions/runs/48548814740)
failed the RFF case in `test_configured_run_saves_exact_recipe_and_resumes`:
63/64 scores differed, maximum absolute difference 1.1600807203748786e-8,
maximum relative difference 4.6251903386623565e-8, against rtol 1e-10 and atol 1e-12.
Recipe, mechanism, inputs, labels, and context/query index assertions passed.

## Diagnosis performed

- Original failing case and all family/Fourier tests: passed locally (22 cases).
- 100 saved Fourier tasks from two workers: exact parent/worker score equality;
  independent scalar `math.cos`/`math.fsum` reconstruction agrees within 2.34e-15.
  This passed locally and on x86 CI. These are fresh synthetic diagnostic tasks,
  not training or a repetition of the Colab acceptance experiment.
- The 66 preceding tests in the failed shard: passed locally and in
  [x86 CI run 48557692048](https://github.com/Avistian/r0/actions/runs/48557692048).
  A per-test probe found no change to the fixed Fourier task's score tensor.
- Full-suite collection, sorted preceding tests and the original family tests:
  [x86 CI run 48558696825](https://github.com/Avistian/r0/actions/runs/48558696825)
  passed with the same per-test drift probe. The diagnostic source is retained in
  commit `aa95b6ad` for reproduction. Temporary instrumentation and its workflow
  were removed from the final branch.

The probes did not distinguish a numerical-kernel variation from another
intermittent effect. They do not justify weakening the tolerance. The original
assertion now reports both execution records, mechanism, inputs and score tensors
on failure so a recurrence can be compared with an independent scalar calculation.

The separate walkthrough documentation formatting failure introduced during this
investigation was corrected with Ruff. The Drive procedure passed in two local
processes (32 then 64 updates, same budget/run identities, new attempt identity and
unchanged checkpoint hashes). The user has not performed the hosted reconnect;
that evidence remains NOT_RUN.
