# Retained Modal diagnostic evidence

See [the report](../2026-12-05-modal-generation-profile.md) for scope and interpretation.

Each partition includes the original compressed event log and complete request
schedule, readable CSV matrix shards, status/concurrency summary, environment,
completion timing, submission identity and payload hash manifest. Decompress
`events.jsonl.gz` for CPU profile top self/cumulative entries, operator events,
exact table hashes and full errors. The summary is produced by
`scripts/profile_generation/summarize.py`; original NOT_RUN and failure events
are preserved. Raw generated archives and `.prof` files remain under the local
`outputs/gpu-profile-modal*/evidence/` directories; their returned archive hashes
are in the published receipts. They are not embedded in this compact packet.

The first partition's `agreement-details.json` is a post-hoc comparison of all
saved buffers for failed CPU/CUDA pairs, without regenerating tasks. Target-label
agreement does not turn a failed floating-point threshold into a pass.

The material tree-graph divergence additionally includes the exact CPU/CUDA
case-96 ZIP archives and their receipts in `part2/`. They can be loaded on CPU
with `generation.load_group` to independently inspect the differing buffers.
