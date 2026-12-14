# Test the #367 stop command and stage one pool

**NOT MEASURED** — live stoppage, billing, upload time and cloud integrity.
Only Piotr runs these commands. Run from the repository root with the Modal
CLI and Python client available. No agent should execute the drill or upload.

## Set a budget and limit access

The approved ceiling for the probe and four first-seed runs together is
**USD 65**. In [Usage & Billing](https://modal.com/docs/guide/budgets),
set the workspace budget before enabling any compute. Check other workspace
usage first. Track this pilot's costs separately across billing cycles.
An optional environment budget in Workspace Management → Environments covers
compute only on eligible plans. Account for storage and transfers too.

**PROPOSED** drill procedure. In each shell define the guard below. Only after
approval, set `I_APPROVED_PAID_RUN=yes` in the shell environment and uncomment
each change individually. Keep the second shell ready to stop the drill.

```bash
approved() { [ "${I_APPROVED_PAID_RUN:-}" = yes ] || { echo "Approval required" >&2; return 1; }; }

# As an administrator, create the environment once.
# approved && modal environment create r0-367

# In a private, unrecorded terminal, create a service user with a seven-day expiry.
# approved && modal workspace service-users create r0-367-run --expires-in 604800

# Grant it access only in the pilot environment.
# approved && modal workspace service-users set-role r0-367-run r0-367 contributor
```

The [environment CLI](https://modal.com/docs/cli/latest/environment) documents
environment creation. The [workspace CLI](https://modal.com/docs/cli/latest/workspace)
documents service user creation, expiry in seconds, role assignment and deletion.
Creation displays credentials once. Follow the [service user guide](https://modal.com/docs/guide/service-users)
to supply `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` to the operator shell.
Keep values out of files, history, logs and chat. Disable shell tracing.

## Demonstrate the kill switch

**PROPOSED** settings are one CPU, no GPU, a 300-second sleep and a 360-second
function timeout. In the first shell use [modal run](https://modal.com/docs/cli/latest/run).
Wait for the start message. The drill can incur charges.

```bash
# approved && modal run -e r0-367 scripts/modal_brakes/brake_test.py
```

In the second shell use [modal app list and stop](https://modal.com/docs/cli/latest/app).
Match the running app named `r0-367-brake-test` to this launch and replace
`<APP_ID>` with its exact ID. Confirm the stop in both terminals before
moving on. A completed sleep or a timeout leaves the stop command unverified.

```bash
# Find the running drill.
modal app list -e r0-367
# Stop only the matched app.
# approved && modal app stop <APP_ID> -y -e r0-367
# Check the matched app has stopped.
modal app list -e r0-367
```

## Verify and upload one pool

**PROPOSED** staging procedure. Set `POOLS` to the local S1 directory.
Use `native`, `history`, `nine-wide` or `equal-weight`. Revised split is excluded.
**MEASURED** overlap reported in #367 was 9,879 of 10,000 selected tables with Nine-wide.

```bash
arm=native
# Print the local manifest and destination. This is the default mode.
python scripts/mixture367/upload_pool.py --arm "$arm" --pool "$POOLS/$arm/pool" --dry-run
# After approval, upload the entire pool and verify a sample by default.
# approved && python scripts/mixture367/upload_pool.py --arm "$arm" --pool "$POOLS/$arm/pool" --execute
```

**PROPOSED** default `--verify sample` hashes every local file and uploads the
whole pool. It reads back the manifest, publication, ledger, schedule, any
extra files and up to 100 distinct scheduled payloads. The publication pin
seeds the sample so repeated checks cover the same files. The Verify bar
counts only the files chosen for readback. The final `VERIFIED` line reports
the sampled count whenever some payloads were skipped.

An unsampled transfer error may surface only when the trainer validates the
payload, after paid work begins. Append `--verify full` to the upload command
to read back every file before training. Choose the mode before starting
the upload. Do not upload again to verify an existing volume.

The existing `paid pool native "$POOLS" --execute` call shows three progress
bars on stderr. **Hashing** checks local files. **Upload** advances after
Modal confirms each batch of up to 64 files. **Verify** advances after each
download matches the local SHA-256. Percentages count files. MiB and MiB/s
show completed file sizes and average throughput, including any deduplication.
ETA estimates remaining minutes and seconds from the completed file count.

A slow batch can leave the upload bar stationary. An interruption can leave
completed batches on the volume. The publication goes in the last batch.
Wait for `VERIFIED` before using the pool. Logs get periodic lines instead
of a redrawn bar. Append `--no-progress` to suppress them.

The helper checks the S1 publication against [pins.json](../../docs/verification/issue367/assembly/supply/pins.json)
and validates the ledger, schedule and scheduled payloads before transfer.
It uploads only `pool/published.json`, `pool/selection.jsonl`, the files in
`pool/ready/` and their `pool/manifest.sha256` to `r0-367-pool-<arm>` in
`r0-367`. Keep the source immutable throughout. Existing files are never
force-replaced. Proceed only after `VERIFIED`. On failure, inspect the volume
before retrying and keep it out of training.

An S2 tie-break requires separate approval. Use the reviewed seed-36702
publication digest and the S2 directory. The destination ends in `-s2`.
Execution also requires `I_APPROVED_S2=yes`.

```bash
# Check the separately pinned S2 pool locally.
python scripts/mixture367/upload_pool.py --arm "$arm" --pool "$S2_POOLS/$arm/pool" --s2 --s2-sha256 "$S2_PIN"
# Upload only after both approvals.
# approved && python scripts/mixture367/upload_pool.py --arm "$arm" --pool "$S2_POOLS/$arm/pool" --s2 --s2-sha256 "$S2_PIN" --execute
```

## Revoke access

After the approved work, return to the administrator shell to
[delete the service user](https://modal.com/docs/cli/latest/workspace).
Clear its environment variables from each operator shell.

```bash
# approved && modal workspace service-users delete r0-367-run
unset MODAL_TOKEN_ID MODAL_TOKEN_SECRET I_APPROVED_PAID_RUN I_APPROVED_S2
```
