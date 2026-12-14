# Stage the TabArena selection panel

Only Piotr runs the fetch and upload commands. Use a fresh folder outside
the training pools. The local steps use the project's Python environment.
The upload also needs the Modal client, operator credentials and the
`r0-367` environment. Models consume the resulting evaluation volume through
a read-only mount. No training step reads these real tables.

**MEASURED from the pinned CSV** — 51 IDs, with 48 retained after dropping
Bioresponse, hiva_agnostic and QSAR-TID-11. The CSV pins dataset IDs, rows,
predictor counts and class counts. It omits names, target names and versions.
At first fetch the script compares those fields in the OpenML description and
the separately fetched scikit-learn response for each pinned ID. Both use
OpenML, so initial names and targets have no independent offline pin.
The script records them alongside each file's hash. Stop if a check fails
and investigate the named table. Do not substitute another dataset.

**PROPOSED operator sequence** — from the repository root, run each command
only after the preceding step succeeds.

```bash
export TABLES="$HOME/r0-data/tabarena-v01"

# Print the 48 planned paths and shapes. No file writes or network calls.
python scripts/stage_tabarena_panel.py --out "$TABLES" --dry-run

# Fetch one small classification table and one small regression table locally.
python scripts/stage_tabarena_panel.py --out "$TABLES" --only 46913,46954 --skip-upload

# Verify those files and stage the rest locally. Expect VERIFIED 48 tables (local).
python scripts/stage_tabarena_panel.py --out "$TABLES" --skip-upload

# Check every Parquet file and the JSON receipt against the local checksum list.
(cd "$TABLES" && sha256sum -c manifest.sha256)

# After approval, uncomment both lines. The script creates the volume if absent,
# uploads the panel and reads each remote file back for a SHA-256 comparison.
# [ "${I_APPROVED_PAID_RUN:-}" = yes ] || exit 1
# python scripts/stage_tabarena_panel.py --out "$TABLES"
```

The last step targets `r0-tabarena-v01` in `r0-367`. Expect
`VERIFIED 48 tables (local and remote)`. Review the names and hashes in
`manifest.sha256.json`. The two manifests travel with the Parquet files.
The local checksum command works from a downloaded copy as well.

Reruns skip matching local files and matching remote uploads. A different
file stops the run before remote writes. Use `--force` only after reviewing
the difference and approving replacement. The script names each replaced
file. Keep the two-table check local, since a subset upload would publish a
different manifest from the full panel.

**NOT MEASURED** — live OpenML responses, real table hashes, storage size,
Modal upload and readback, and model scores.
