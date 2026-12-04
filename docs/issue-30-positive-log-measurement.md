# Literal positive-domain log measurement

`MeasurementStage("log", columns)` now binds a natural logarithm to the existing
ordered measurement/observation API. This supplies the literal log component of
`L2.boundary.04`; the existing signed-log1p map remains a separate adaptation.
Every selected value must be finite and strictly positive. Zero and negative
values refuse without clipping, shifting, absolute value or survivor redraw.
A failure rolls back the complete measurement transaction, including earlier
noise draws. The deterministic stage consumes no random numbers.

The caller supplies columns and a positive-domain source or an explicit preceding
map. The example uses `exp` followed by `log`; that construction is an authored
finite witness, not a disclosed LimiX mixture or positive-input hyperprior.

Seven new public checks cover scalar `math.log`, the smallest positive binary64
value, invalid domains/nonfinite inputs, RNG rollback, and observation archive
replay. Forty-one existing measurement cases also pass. Before implementation,
two public cases failed because the stage did not exist.

The [retained report](examples/positive-log/report.json) records two actual tasks,
literal scalar errors, exact saved/online identity and zero new resume attempts:

```sh
python scripts/positive_log_walkthrough.py --out /tmp/positive-log-new
```

[The public config](../configs/generation/positive-log-cpu.json) uses the same
request. Targets remain unchanged, and the original source is recoverable from
observation truth. No training or full source-prior equivalence is claimed.
