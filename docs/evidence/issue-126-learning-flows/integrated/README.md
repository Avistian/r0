# Sampler and lessons integration

Source `050cfce502256dae072add1e53d52397913bdfec` combines the earlier
qualified through325 source with PR326 sampled batch policies, PR327 upstream
trace highlighting, and PR328 generated learning examples.

- 22 focused sampler, matched-batch and lesson cases passed.
- Fresh pointer/keyboard lesson browser: four exercises, learner query labels
  withheld, diagnostic download, unchanged active dataset, zero JS exceptions.
- Fresh pointer/keyboard ancestry browser: exact six-node linear target ancestry,
  split excluded, zero input ancestors, immediate-view restoration, unchanged
  identity, regeneration reset, zero JS exceptions.

The full combined `make check` for this head and later diagnostics remains
pending. Previous through325 timings do not qualify these additional changes.
Hosted Colab and downstream training benefit remain unmeasured.
