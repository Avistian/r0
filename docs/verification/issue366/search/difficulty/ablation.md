# Does the input change or the target change explain the weak draws?

**Selecting columns before generating targets removes most of the excess
weak tasks.** This is a retrospective comparison on all six previously
inspected synthetic panels. No new confirmation or change of fallback.
All conditions use the same seven-family schedule. The four-column branch
is a promising candidate for a fresh comparison.

## Pairing

First cross the unchanged and strongly perturbed inputs with unchanged
and noisy targets. These are incumbent, features, noise and both.
Use the exact original table when the inputs are unchanged. Reconstruct
both endpoints from raw inputs before scoring the two crossed conditions
when the features differ. Check the original identities and the paired
descriptor vectors. This yielded 158 narrow, 310 masked and 229 quantized
classification tasks among 4,800. The other 4,103 retain the original
features.

In the 158 narrow classification slots, generating a target and then
randomly retaining 1–4 columns raised weak draws from 0 to 26. Masking
and quantization each stayed at one weak draw in their respective groups.
Keeping the same narrow columns and generating the target from them
instead reduced the 26 to three. Using up to four columns ranked by
distinct context values reduced it to zero. This last comparison changes
both width and selection policy, so it cannot isolate either effect.

* **intact** masks and quantizes with unchanged targets but skips narrowing.
* **same** computes the original family response from the same 1–4
  exposed columns in narrow slots. All other slots retain the incumbent.
* **four** computes the response from up to four columns with the most
  distinct context values. Ties use a deterministic permutation. The
  non-core response in these slots depends only on the visible inputs and
  independent randomness.
* **combined** suffixes restore masking and quantization elsewhere.
  Neither visible-input variant adds label noise.

## Six-panel comparison

Each panel contains 1,200 attempts. The pass count requires the primary
synthetic gates at permutation 366, without the additional lower-tenth
rule. Feature coverage ranges span the six panels. The last two columns
are classification dataset counts averaged over panels and 100 matched
subsamples, using the [same five-example metadata definitions](README.md).
They are descriptive only. No raw benchmark rows enter this ablation.

| Policy | Weak / 4,800 | ET / 4,800 | Clf min–max % | Reg min–max % | Pass panels / 6 | OpenML mean / 394 | TabArena mean / 38 |
|---|---:|---:|---:|---:|---:|---:|---:|
| native | 1258 | 3315 | 86.27–89.40 | 83.67–92.65 | 0 | 222.0 | 29.0 |
| incumbent | 33 | 4786 | 84.48–88.38 | 83.00–90.79 | 5 | 223.4 | 29.0 |
| features | 59 | 4741 | 82.67–86.27 | 82.67–87.17 | 3 | 272.7 | 29.0 |
| noise | 121 | 4625 | 82.45–88.73 | 83.00–90.79 | 4 | 223.3 | 29.0 |
| both | 150 | 4559 | 81.35–86.18 | 82.67–88.16 | 2 | 273.7 | 29.0 |
| intact | 33 | 4786 | 82.85–87.27 | 82.33–88.49 | 4 | 232.8 | 29.0 |
| same | 36 | 4785 | 83.94–88.18 | 83.33–89.14 | 4 | 262.0 | 29.1 |
| same_combined | 36 | 4785 | 82.31–87.09 | 82.67–86.84 | 2 | 272.8 | 29.1 |
| four | 33 | 4786 | 83.57–88.38 | 83.00–89.14 | 4 | 262.0 | 29.0 |
| four_combined | 33 | 4786 | 81.95–87.45 | 82.33–86.84 | 4 | 272.8 | 29.0 |

The four-column condition increases mean OpenML profile support from
223.4 to 262.0 with the same aggregate weak and ET counts. This comes
with a lower minimum classification coverage and four primary passes
against five. TabArena coverage barely moves. All four original metrics
matter for deciding whether this improves the training distribution.

[Per-panel benchmark counts](profiles.json) · [Crossed records](crossed/) ·
[Visible-input records](visible/)

The crossed and visible results reuse some previously measured rows.
Worker seconds combine different measurement scopes and exclude parts
of the reconstruction. Do not rank cost using those fields. An initial
four-column draft ranked standard deviations after unit standardization,
which mostly orders numerical roundoff. It was excluded before the
distinct-value run and retained locally for diagnosis.

After the [difficulty run](run.md), with the same environment and paths,
run the following in a fresh output namespace within D.

```bash
python "$S/difficulty_factorial.py" "$D" "$B"
python "$S/difficulty_contrasts.py" "$D" "$B" "$CLS" "$REG" "$ARENA"
python "$S/difficulty_visible.py" "$D" "$B"
python "$S/difficulty_profiles.py" "$D" "$B" "$CLS" "$REG" "$ARENA"
```
