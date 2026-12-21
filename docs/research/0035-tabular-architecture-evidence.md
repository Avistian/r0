# Issue 35 · Which attention changes are worth testing in r0?

**Test interleaving first.** Later column passes can use cross-feature information
before pooling. Keep depth fixed and test the two compression axes separately.
This review preceded the measurements on 20 December 2026. See the
[frozen-mixture screen](../verification/issue35/README.md) for what we
implemented, the training repair and the measured results.

## What information crosses each axis?

Column attention mixes examples per feature. Row attention mixes features per
example. TabICL then performs in-context learning (ICL) on row vectors.
Isolation depends on which rows supply keys and values (KV) at every stage.

| Primary evidence | Information flow and parameter sharing |
|---|---|
| [TabICL §3.2–3.4, Eqs. 1–6](https://arxiv.org/pdf/2502.05564#page=4) | One shared column network summarizes labeled rows. All cells read them to generate cell-specific affine maps. Four summary tokens (CLS) pool each row. Labels enter at ICL. |
| [TabICLv2 §3, Fig. 2](https://arxiv.org/html/2602.11139v2#S3), [§§A.2–A.4, Table A.1](https://arxiv.org/html/2602.11139v2#A1.SS2) | One linear map embeds cyclic triples (0,1,3). Context labels enter before column attention and after pooling. Three induced blocks produce cell states directly. Three rotary row blocks pool four CLS before 12 ICL blocks read context. QASSMax scales projected queries elementwise by a learned function of log key count and a bounded query gate on inducing reads and ICL. Separate models emit ten logits or 999 quantiles. [Released embedding path](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/embedding.py#L308-L371) and [inducing mask](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/layers.py#L573-L597) restrict summaries to context by default. The optional `embed_with_test` permits query exchange. |
| [Mitra Fig. 2](https://arxiv.org/pdf/2510.21204#page=5), [§B.3.1](https://arxiv.org/pdf/2510.21204#page=26), [Mitra-v2 Table 1, §2.1](https://arxiv.org/pdf/2609.04540#page=4) | Both retain cells through 12 dual-axis layers of width 512 with four heads. V2 keeps the classifier and replaces scalar regression with 1,000 bins. [AutoGluon 1.6.0](https://github.com/autogluon/autogluon/blob/1.6.0/tabular/src/autogluon/tabular/models/mitra/_internal/models/tab2d.py#L127-L170) packs a separate target slot, masked for queries. [Its layer](https://github.com/autogluon/autogluon/blob/1.6.0/tabular/src/autogluon/tabular/models/mitra/_internal/models/tab2d.py#L353-L540) shares sample attention across slots and receivers with context-only KV. Separate feature attention mixes slots per row. Each axis has its own feed-forward network. |
| [NVIDIA Kumo Tabular §2, Fig. 3, Table 1](https://arxiv.org/pdf/2611.23001#page=3), [release](https://docs.nvidia.com/sdgm/structured-data-models/models/kumo-tabular) | Single-table models use type-specific Fourier maps, a missingness embedding added after imputation and early/late labels. [Distinct blocks per stage](https://github.com/NVIDIA/structured-data-models/blob/8eb475d52b12b24e8db31427916b6ee59f6ba358/sdm/models/kumo/tabular/row_embedding.py#L66-L106) alternate induced column → rotary row attention four times in S and six in M/L. Only context writes summaries. Four CLS skip column passes. Test-GQA shares two KV heads among 8/16 query heads in M/L, cutting ICL cache 4×/8×. Context self-attention remains dense. |
| [LimiX §§2.1–2.3, Fig. 3](https://arxiv.org/pdf/2509.03505#page=4), [LimiX-2 §§2.1–2.3, Fig. 2 and §3.1](https://arxiv.org/pdf/2609.17488#page=4) | LimiX-16M projects low-rank column codes and runs two feature passes per sample pass in each of 12 blocks. [V1 source](https://github.com/limix-ldm/LimiX/blob/2fb28fb727859f3f3e558e6632c068491e9097b8/ldm_limix/model/v1_0/layer.py#L700-L737) constructs separate modules per pass and [restricts sample KV to context](https://github.com/limix-ldm/LimiX/blob/2fb28fb727859f3f3e558e6632c068491e9097b8/ldm_limix/model/v1_0/layer.py#L907-L969). LimiX-2 separates target projections and feed-forward weights from those shared across features. In each of 24 blocks four target slots join for context-only sample attention and split for feature attention. Targets read only features. Features read both. |
| [TabFM §3.1, Table 1, Eq. 7](https://arxiv.org/pdf/2609.37959#page=4) and [TabAbax §3.1, Fig. 3](https://arxiv.org/pdf/2611.00562#page=5) | Both use two untied column–row stages before pooling. TabFM (400M) uses three blocks per axis per stage, 256 inducing points, eight CLS and 24 ICL layers. Only context supplies column summaries and ICL keys. TabAbax uses 16 Fourier frequencies per scalar, a missing embedding and 12 ICL layers. §3.1 leaves its inducing mask unspecified. |
| [TabDPT §§3.1, 3.3–3.4, Eq. 1](https://arxiv.org/pdf/2410.18164#page=3) | One row transformer serves two task heads. At inference each query retrieves its own nearest labeled rows. Only retrieved context supplies KV. Its real-data pretraining falls outside [r0's synthetic-only contract](../requirements.md). |

[KumoRFM, stages 1–3 of the architecture](https://docs.nvidia.com/sdgm/research/concepts-models/kumorfm-paper)
and [KumoRFM-2 §3, Fig. 3](https://arxiv.org/pdf/2604.12596#page=5) encode
rows and propagate information along primary–foreign key links. Weight sharing
with Kumo Tabular is undisclosed in these sources. Mask claims above concern
fixed inputs. [Preprocessing and caches](0031-query-isolation-source-audit.md) need independent checks.

## What the comparisons establish

- [Kumo §7, Fig. 6](https://arxiv.org/pdf/2611.23001#page=12) reports its largest architectural gain from interleaving on 36 TabArena classification datasets. This cumulative step follows QK normalization, SSMax and BF16. The first six rows use three seeds at 100k steps. The prior change also adds missing-aware embeddings. [TabICLv2 §7, Fig. 10](https://arxiv.org/html/2602.11139v2#S7) finds strong prior interaction on 60 validation datasets with at most 2,048 training examples. Neither estimates an r0 regression gain.
- [Mitra §4.3, Table 3](https://arxiv.org/pdf/2510.21204#page=7) tests the mixed prior on row-only Mitra 1D. [V2 Table 1](https://arxiv.org/pdf/2609.04540#page=4) raises maximum support from 512 to 5,120 and changes priors and optimizer. [§3.1](https://arxiv.org/pdf/2609.04540#page=10) uses fine-tuning and eight-fold bagging, with prediction caps of 16,384 binary or 32,768 multiclass/regression rows. [LimiX §3](https://arxiv.org/pdf/2509.03505#page=5) trains on masked cells. Its [optional retrieval ensemble (§5)](https://arxiv.org/pdf/2509.03505#page=8) scores all context before a second pass on a query-specific subset.
- [TabICLv2 §4.1](https://arxiv.org/html/2602.11139v2#S4.SS1) pretrains up to 60k total rows. [Figs. H.1–H.2](https://arxiv.org/html/2602.11139v2#A8.SS2) time one H100 forward on 1M × 500, 80% context, at 115 s with CPU offload or 450 s with disk. [Kumo §5](https://arxiv.org/pdf/2611.23001#page=8) defaults to 8/8/16 estimators capped individually at 200k context rows and 500 columns. [§8, Fig. 8](https://arxiv.org/pdf/2611.23001#page=15) times 1,000 queries after fitting on an H100. These timings cover different work.

## Five clean-room comparisons

Use the [paper-size r0 control](../verification/issue367/tabicl/README.md)
at `1f1f175e225f` with [rank encoding, v2 shifts (1,2,4)](../../src/r0/modules/model/lib/tabicl.py),
separate task predictors and [QASSMax](../../src/r0/modules/model/lib/tabicl_attention.py).
Replay the [corrected `g35-native-b1-h0-m6` draw](../verification/issue367/tabicl/context-training-results.md)
with matched order, seeds, common initial weights, optimizer, objectives,
splits and query IDs. The 10,000-update control saw 768 labels and 256 queries
per view. The longer contexts below test extrapolation.

| Change and control | Falsifiable check and cost |
|---|---|
| 1. Interleave three untied column → row pairs, keeping CLS out of columns. Compare with three column blocks followed by three row blocks. | Compare interactions against additive controls. Expect equal score counts and more grid movement. Report row-first attention with CLS in columns separately because it changes both order and routing. |
| 2. Pool wide rows through 16 evolving slots including four CLS. Each layer reads those slots plus fixed column outputs. Compare with full feature attention. | Check speed on wide tables and accuracy on multi-feature interactions. Each full row pass costs `N·16·(F+16)` pairs per head. [Perceiver §3.1](https://proceedings.mlr.press/v139/jaegle21a/jaegle21a.pdf#page=4) motivates repeated reads. Keep layer weights independent. |
| 3. Compress ICL once. In layer one, 512 learned slots and every query read all context. Later layers read only updated slots. Compare with dense ICL. | Cost per head starts at `(512+Q)·C`, then `(512+Q)·512` per layer. Stress rare exceptions and minority recall. [Set Transformer §§3.1–3.2, Eqs. 9–11](https://proceedings.mlr.press/v97/lee19d/lee19d.pdf#page=3) motivates learned summaries. |
| 4. Extend 3 with local retrieval. Use eight fixed projection signs on standardized features to index context into 256 buckets. Keep up to 64 rows per bucket by stable context key. Probe the query bucket and flip the smallest-margin bit for a second. Rank ≤128 candidates by Euclidean distance, breaking ties by key. Add ≤16 labeled row vectors to that query’s final KV. | Compare to 3 and a matched random shortlist. Measure neighbor recall, overflow, index and gather time. Use slots alone if empty. LimiX and TabDPT motivate retrieval. These caps are proposed. |
| 5. Add gain-free RMS normalization to projected queries and keys before QASSMax in column aggregation and ICL. Keep the scaling rule fixed. | Compare gradient norms, attention entropy, nonfinite counts and loss across lengths. Extra per-vector reductions. [Kumo Appendix B, Fig. B.1](https://arxiv.org/pdf/2611.23001#page=24) also changes scaling and decay in the release. |

## Finite cost and isolation checks

For `C` labeled rows, `Q` queries, `N=C+Q`, `F` feature groups and `K` inducing
points, [r0's full blocks](../../src/r0/modules/model/lib/tabicl_schedule.py)
give these logical score counts per head. With `C=10,000, Q=256, F=K=128`,
induced columns use `FK(C+N)` = **331.87M**, rows use `N(F+4)²` = **178.70M**,
and ICL uses `NC` = **102.56M**. Dense sample attention at every feature plus
target would require `(F+1)NC` = **13.23B**. A materialized eight-head BF16
ICL score tensor alone would occupy 1.53 GiB. Tiling reduces working memory.
Pruning unused final receivers also reduces computation.

- Probe `C ∈ {768, 10,000, 16,384}`, `F ∈ {16, 128, 512}`. Tile up to 256 query rows. Forbid full score materialization and all-pairs retrieval. Check finite outputs and gradients. Record failures, parameter counts, peak allocated and reserved memory, training throughput, cold preparation and cached latency where available.
- Fit statistics, indices, caches and shared routing on context only. Each query may adapt its own route from its features. Exclude batch size, other queries, query labels and full-table seeds. [Extend the isolation check](../../tests/model/test_tabicl_tables.py#L72-L85) across 1/255/256/257 queries, duplication, reordering, extreme distractors and context permutations. Require identical candidate IDs, unchanged context state after alignment and matching raw outputs within tolerance.
- Report paired Brier loss for binary and multiclass, RMSE for regression, task-balanced skill and label-shuffle controls. Keep the [reporting panel outside selection](../verification/issue367/tabicl/scaling.md). Compare equal-cost results separately from equal-update results.
