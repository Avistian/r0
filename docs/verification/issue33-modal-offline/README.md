# Offline packet smoke

Observed `OFFLINE_PACKET_PASS` at source
`6550402337d1f84e68aad56784bbe3e352139e80`. The public manifest/model admission,
local Git source copy, packet digest and launcher/source/policy checks passed.
The Modal SDK was not imported. Generation, image build, provider functions,
Volumes and A100 execution were **NOT_RUN**.

The retained inputs are a tiny 20-dataset linear fixture, not a production
60,000-row workload. All prices are test values, **not quotes or recommendations**.
The resource/cost calculation is only an offline fixture admission check.

- [Exact run input](run.json), [resource input](resources.json),
  [fixture prices](pricing.json)
- [Frozen plan](plan.json), [observed receipt](verification.json)
- [Executed commands](smoke.sh.txt)

The original temporary root was `/tmp/r0-modal-offline-j6279hvb`. The commands
used the clean committed checkout at `/home/avist/Projects/r0-modal-qualification`
and the existing `/home/avist/Projects/r0/.venv` interpreter. Input creation used
the committed test helper `write_valid_packet`; exact generated inputs are
retained above. The initial helper's synthetic plan was replaced by the real CLI
plan under `frozen/`, whose digest is in the receipt. No launch command was run.

For reproduction, use a clean checkout of that source revision and copy the
retained run/resources/pricing inputs to a fresh temporary directory. Adjust only
local paths in the retained commands. A later source revision correctly produces
a different packet identity; do not compare that digest as identical evidence.

Author checks at this source: 20 focused offline tests passed; Ruff and normal
commit hooks (including Pyright and import boundaries) passed. Independent
requirements and lifecycle reviews accepted the documented offline scope.
Those checks do not establish native provider acceptance or GPU throughput.
