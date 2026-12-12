# Width trials at 1,200 draws

The [balanced schedule](../README.md) cleared both coverage floors on
all 24 development references for 132 of 288 settings. The two ranks
files list all settings. For each task take the smaller of the primary
and tenth percentile coverage. Subtract the task floor and take the
smaller margin across tasks on each reference. Rank by passing count,
minimum margin, mean margin and policy tuple, all descending. The
winner had a minimum margin of 0.970 percentage points.

**HOLD on the first six reserved references.** The [decision](balanced-decision-14.json)
records all three paired inventories. Synthetic checks, source, upstream
timing, shares and volume passed. The mean advantage in metadata hits
was zero for both CC18 and TabArena. On the local feature audit the
mean differences against native were −0.47 classification and −0.05
regression table equivalents. California gained 11.5 hits per 100
subsamples and house prices lost 16.5. The full decision in that early
file is incomplete.

## Paired development evidence

Each schedule delivered 1,008 tables in each of 12 inventories.
At least 818 of 824 classification proposals passed ExtraTrees and
at most seven were weak. Both delivered 12 wide, 3–7 narrow and three
masked tables. Measured upstream medians were below 0.237 seconds.
These timings exclude routing, filters, replay and the reconstructed
I2 implementation.

| Mean feature or metadata matches | Balanced | Concentrated | Native |
| --- | ---: | ---: | ---: |
| Local classification / 17 | 10.8446 | 10.8325 | 10.8075 |
| Local regression / 3 | 0.9246 | 0.9237 | 0.8375 |
| CC18 classification / 72 | 41.14 | 45.06 | 41.00 |
| TabArena classification / 38 | 28.99 | 31.93 | 29.00 |
| TabArena regression / 13 | 11.00 | 11.00 | 11.00 |
| OpenML classification / 394 | 223.38 | 233.18 | 222.00 |
| OpenML regression / 103 | 75.00 | 75.00 | 75.00 |
| BeyondArena classification / 98 | 30.07 | 35.94 | 30.00 |
| BeyondArena regression / 44 | 20.00 | 20.00 | 20.00 |

The [concentrated follow-up](../concentrated.md) changes the wide
schedule. The small local classification gain could reverse on fresh
inventories. Both schedules still miss Sberbank housing entirely.
The median gain from pairwise features on 1,536 classification and
768 regression deliveries was 4.00 and 1.20 percentage points for
balanced, 4.00 and 1.18 for concentrated. The probe measures synthetic
interactions. Real feature matches and metadata matches measure support.
None of these establish a downstream model advantage.

To reproduce the concentrated interaction audit, use the commands in
[the balanced replay](../run.md) with the concentrated confirmation
outputs. Use the flag below on both report and interaction commands,
replacing the balanced flag. Use blocks 0–11 for locked development
and 24–47 for reserved comparisons.

```bash
python "$S/history_interactions.py" --concentrated --locked-development "$O" "$W" 0
# Run the remaining development blocks before aggregation.
python "$S/history_report.py" --concentrated --locked-development "$O" "$O/concentrated-locked-report"
```
