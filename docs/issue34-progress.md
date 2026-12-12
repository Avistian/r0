## Watch training progress

For `mode = "train"`, put `log_every = 10` in the TOML `[training]`
section or set the corresponding JSON integer. The default is ten updates.
Set it to 1 to watch each step. The worker flushes at multiples of that
interval and at the configured last step. Resuming keeps the absolute step
number and starts a fresh averaging window. For example, a five-step run
with `log_every = 2` prints steps 2, 4 and 5.

```bash
python3 scripts/run_check.py r0 train --config "$CONFIG" --out "$OUT" >report.json
```

Progress appears on stderr while stdout remains JSON. The latest line
shows mean window loss, current learning rate and gradient norm, cumulative
tasks, window throughput and the attempt prefix. To watch from another
terminal, run `tail -F "$OUT"/worker-*.log`. The CLI's `--quiet` hides the
live stream and report. Worker logs and per-step traces remain on disk.
This cadence is independent of W&B summary delivery.

For future A100 qualification packets, use the integer field
`training.log_every` before freezing the run. The supervisor mirrors numeric
training lines to the live job log prefixed by stage name. The complete raw
stream stays in the stage log. Generation and staging have no optimizer steps.
Packets frozen before this change retain the original logging behavior.
