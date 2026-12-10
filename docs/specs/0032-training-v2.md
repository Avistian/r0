# Approved training experiment v2 for issue 32

Status: ACCEPTED by the user on 2026-12-10: “sure lets do this experiment”.
Implementation is authorized; hosted execution remains user-started. The original
Colab result remains FAIL and the 5% gate is unchanged.

## What the archive establishes

The supplied archive is identified in [archive analysis](../verification/issue32/archive-analysis.md).
Its saved binary predictions reproduce the failure. All three seeds learn relative
to initialization, but median improvement over the context-free prior is 4.216%.
Seed 3202 already achieves 15.87% with this architecture and fixed context size.
That demonstrates feasibility for one seed; it does not establish reliable learning
or remove the separately documented exact-posterior representation limitations.

[Saved-model diagnostics](../verification/issue32/binary-gradient-diagnosis.json) use the original model
weights and exact archived held-out episodes on CPU, without optimizer updates.
Binary probabilities match saved GPU outputs within 2.39e-7. Weight fingerprints
were unchanged. This is post-hoc CPU analysis, not a fresh GPU acceptance run.

| Seed | Binary/multiclass gradient cosine | Binary/mixed gradient cosine | Training query class-1 rate |
| --- | ---: | ---: | ---: |
| 3201 | 0.931 | 0.973 | 49.03% |
| 3202 | 0.524 | 0.767 | 50.81% |
| 3203 | 0.649 | 0.921 | 48.97% |

Gradients are averages over all 256 archived episodes per task type, using the
actual training losses and equal task weights. These are raw gradients, not Adam
update directions. Positive cosines do not establish conflict at the final models;
they cannot rule out interference earlier in training. Class frequencies are
reconstructed from the declared deterministic binary streams, not newly trained
models. Aggregate frequencies and the last 25 updates do not explain the strong
opposite final biases. The last 10 updates have different frequencies; their
causal influence cannot be inferred without an earlier model trajectory.

The retained learning checkpoints are duplicate step-800 snapshots. Earlier model
states cannot be recovered from this archive. The retention correction preserves
distinct boundaries for future runs but cannot restore discarded history.

## One controlled candidate

Hypothesis: late stochastic updates at constant learning rate prevent stable final
probability estimates. This is not yet a demonstrated cause.

Implement a separately named v2 packet, with the original v1 packet still available:

- Change only the optimizer schedule: retain LR 0.001 for the first half of each
  stage, then linearly decay to 0.0001 at its final update. For a stage of N updates,
  let H=floor(N/2); updates t<=H use 0.001, and t>H use
  0.001 - 0.0009*(t-H)/(N-H). Each stage has its declared local update count.
- Preserve architecture, AdamW settings, task weights, laws, held-out episodes,
  seeds 3201/3202/3203, losses, final-checkpoint selection and all acceptance gates.
- Preserve the 3,000-physical-update, 30-minute, 8-GiB, one-GPU aggregate limits.
  Nominal work remains 2,911 updates. Diagnostic computation also consumes wall time.
- For each 800-update learning stage, retain held-out per-type losses and binary
  probabilities grouped by context count at initialization and updates 100, 200,
  300, 400, 500, 600, 700 and 800. These are development diagnostics; repeated
  use of these held-out tasks is not independent benchmark confirmation.
- Evaluate acceptance only at update 800. No best-checkpoint selection, retries,
  threshold relaxation, extra updates or budget extension if the packet fails.
- Apply the same stage-relative schedule to recovery, so its 40/100 interruption
  exercises the transition into cooldown at update 51. Compare logged actual LR
  and optimizer state at every subsequent step under the original tolerances.

The only learning intervention is the schedule; extra measurement exposes the
trajectory without steering the run. Before execution, implement an explicitly
versioned profile, actual-LR logging and deterministic schedule/recovery checks,
then repin the notebook. This additive specification is the approved revision;
it does not replace the original v1 protocol or its failed result. It does not
authorize an agent-launched paid run; hosted execution remains user-started.

The accepted specification states: “Revised experiments need an explicit
specification revision and new run identity.”
