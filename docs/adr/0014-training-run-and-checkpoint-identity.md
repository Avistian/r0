# Training identity survives interruptions; checkpoints commit complete updates

Accepted on 2026-12-10 with the confirmed issue 32 specification. A training run spans
execution attempts, while a changed scientific configuration starts a new run.
Local records are authoritative and W&B records each attempt separately under the
run identity, so tracking outages and restarts do not erase or double-count history.

A resumable checkpoint commits model, optimizer, RNG, stream positions and counters
at a completed optimizer update. Model-only saves and independently saved stream
positions cannot establish recovery. Replayed work consumes execution budget even
when it does not advance restored committed progress. Working checkpoints live
locally or on Drive; designated published checkpoints follow ADR 0009's Releases
policy. See [the single issue 32 specification](../specs/0032-training.md) for the
accepted guarantees, limits and verification requirements.
