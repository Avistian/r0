# Generate online in Colab and resume

Start with [the broad online notebook](../notebooks/generation-online-coverage.ipynb).
It pins generator source `79715ee3503f664bebf9f1a9532270306fe05b09` and uses the
same generator and requests as local/offline generation.

1. Run the pinned setup cell in a fresh Colab runtime.
2. Mount Drive and retain the same output directory after reconnecting.
3. Run the demonstration cell. It generates and inspects two candidates, saves
   their acknowledged state and checks replay of the next unacknowledged dataset.
4. Rerun that cell to continue the next two candidates. After three runs, all six
   demonstration candidates are accounted for; further runs generate none.

The demonstration covers analytic linear, fresh I1 tree and I2 graph-proposal
sources. It explicitly skips inspected candidates and performs **no training**.
Those generation and resume cells passed locally, including switching from two
workers to one. Hosted installation, real Colab reset recovery and Drive durability
have not been exercised by this verification.

## Connect the full campaign to training

The notebook also constructs V11's **100M candidate-ID plan with 1,612 strata**,
without iterating it. Use that plan in your training process with
`OnlineCoverageStream(plan, workers=1)` and a new checkpoint/output directory.
Each yielded item identifies its stratum, global candidate ID and source acceptance.
Train only according to your explicit acceptance policy, then acknowledge the
candidate after its update succeeds. Known exhausted candidates cannot be
acknowledged as trained; `None` means source acceptance is unassessed.

Persist the exact plan and save stream state together with the corresponding
model, optimizer, scheduler, scaler and training RNG states. Publish only a complete
checkpoint. Restore them together after interruption. Prefetched and yielded-but-
unacknowledged candidates replay; a stream-only checkpoint does not recover model
updates. Keep rank/world-size fixed across resume unless you deliberately implement
repartitioning. Worker count may change.

Run one coordinator for a given output/checkpoint directory. A local lock or atomic
rename is not a guarantee of distributed Drive durability. Keep the previous complete
training checkpoint until the new one can be read and validated.

## Scale from measurements

100M is a candidate budget, not proof of 100M accepted training datasets. Track
attempted, source-accepted, exhausted, unassessed, skipped and trained counts
separately. Retain failure evidence and inspect failed regimes; do not silently
exclude difficult families to achieve a completion count.

Start with bounded representative runs across the intended families and shapes.
Measure accepted-dataset throughput and peak concurrent memory on the actual
Colab hardware. Include generation, validation and consumption costs. Increase
workers only after measuring memory; per-table allowances multiply with concurrent
producers. Online consumers enforce their own time and total resource limits.
No validated several-hour estimate for 100M datasets is available.

V11 supplies explicit family/shape quotas and substantial source/beyond-paper
variety. Its weights are authored r0 allocation choices. Stratum counts and small
pilots do not prove all method interactions, exhaustive paper fidelity or downstream
quality. See [V11 details](generation-campaign-v11.md),
[stream/checkpoint semantics](generation-online-coverage.md), and
[the completion audit](generator-completion-audit.md) for remaining qualifications.

For disk-based generation and archived source inspection, use
[the source-stream notebook](../notebooks/generation-source-streams.ipynb).
Keeping a small fixed archived validation set can complement online training;
online mode does not require storing all 100M tables.
