# Issue 31: architecture pictures for the decision

Current decision: the user accepted the TabICLv2-derived defaults on 2026-12-10.
See [the accepted contract](../specs/0031-learner.md). The research statuses below
are retained as historical evidence, not the current implementation decision.

These are original explanatory diagrams based on our pinned-source research.
They show **proposed small r0 configurations**, not the released checkpoints.
No architecture is selected and no learner has been implemented.

## Compare the two candidates

![TabICLv2-family and Lattice-family candidates, side by side](0031-architecture-images/candidate-comparison.png)

[Open full-size PNG](0031-architecture-images/candidate-comparison.png) ·
[Zoomable SVG](0031-architecture-images/candidate-comparison.svg)

Read top to bottom. Both start with the same table and end with one prediction
per query. The colored stages show where their computations differ.

| Question | A: TabICLv2 family | B: Lattice family |
| --- | --- | --- |
| How are features represented? | Grouped values with early context-label information | Raw/Fourier values plus context-relative ranks and early labels |
| When do columns and rows interact? | Column blocks first, then row blocks | Column and row blocks alternate, so the second column pass can use earlier within-row interactions |
| How does a row become one vector? | Four learned CLS readout states, concatenated | Two learned CLS readout states in this Lattice-tiny-shaped example |
| What happens during row ICL? | Context attention with QASSMax scaling | Context attention with output gates and learned mixing of earlier layer states; output gating is separate from score scaling |
| Why consider it? | Fewer mechanisms to explain and inspect | More explicit representation and information-routing choices to investigate |
| What has not been established? | CPU cost or learned predictive quality of this reduced model | Whether the extra mechanisms help at this reduced size |

**CLS readouts** are learned summary tokens within each row. **Inducing states**
are a small bank of learned queries that summarize context cells in each feature
group. **ICL** means using labeled context to predict a new row without updating
the weights for that table. **ECDF ranks** describe where a value lies relative
to the context values in its column. Fourier features encode a value using
learned sine/cosine frequencies.

The image uses 8 context rows, 4 query rows and 4 features, with cell width 16,
four inducing states, two cell-attention heads and four ICL heads. Both examples
have two column blocks, two row blocks and two ICL blocks; their ordering differs.
A uses four readouts and row width 64; B uses two and row width 32. They are **not
parameter-matched**, and these dimensions have not been benchmarked or approved.
The Lattice source family also has configuration details not expanded in the
picture, including normalization and feed-forward blocks; consult the source audit
before treating this as an implementation specification.

`K` is the declared class count within a still-undecided cap. `M` is a still-undecided
quantile-grid size. The source models use local ten-class heads plus many-class
handling and 999 regression quantiles; those policies cannot be assumed for r0.
A scalar regression head remains an explicit alternative. Task sharing, missing
values, category policies and absent-class handling remain decisions.

## Follow the information, not only the attention mask

![Context creates shared state; each query reads it independently](0031-architecture-images/information-flow.png)

[Open full-size PNG](0031-architecture-images/information-flow.png) ·
[Zoomable SVG](0031-architecture-images/information-flow.svg)

Arrows between boxes show data flow. The attention legend instead uses
**reader → keys**. Context-fitted state may depend on the declared schema and
context labels, but not on query labels or other query rows. A query may mix its
own features within a row. Reordering or splitting queries must not change its
prediction beyond declared numerical tolerances. This is the intended r0 contract,
not a claim that every upstream preprocessing wrapper has passed that check.

## Where Kumo and Seldon fit

Both provide additional examples of alternating column and row processing before
compression. They do not automatically include Lattice's exact rank, output-gate
and depth-mixing choices. The [modern architecture brief](0031-modern-architecture.md)
and [Lattice/Seldon audit](../research/0031-lattice-seldon.md) keep those distinctions.
This gallery focuses on the two candidates proposed for the next design comparison;
it does not rank the papers by accuracy.

For the authors' full architecture figures and specifications, see
[TabICLv2 §3 / Appendix A](https://arxiv.org/html/2602.11139v1#S3),
[Lattice §2.2](https://arxiv.org/html/2612.02229v1#S2.SS2),
[Kumo §2](https://arxiv.org/html/2611.23001v1#S2), and
[Seldon §3](https://arxiv.org/html/2611.32257v1#S3).
The diagrams here are independently drawn explanatory adaptations, not copied
paper figures or checkpoint reproductions.
