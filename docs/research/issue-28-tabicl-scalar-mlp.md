# TabICL subgroup-bound scalar MLP construction

`sample_tabicl_scalar_mlp` connects a retained `TabICLSubgroup` to a noncausal
MLP population. It consumes the existing group/subgroup laws without drawing a
second architecture hyperprior. With subgroup depth L and width H, its affine
widths are H repeated L times, followed by one scalar output. It binds the
source-specific individual/block structural masks, initialization scale,
dropout, centered innovations, root selection and Gaussian presampling, and
weighted activation options. The first affine has no activation or innovation;
subsequent blocks include both. No sampled dimensions are clipped to resource
limits and no failed construction is retried with a different draw.

The source contract is the inspected TabICL revision
`9530bd65a7b806f6ad4f9f4335af745577e9d3cc`, whose source locations and group laws
are recorded in [the group-prior document](issue-28-tabicl-group-prior.md).
NumPy sampling and draw order remain qualified adaptations of the source's
Torch implementation. They do not promise upstream bitwise equivalence.

The return value retains subgroup provenance, the sampled innovation record,
and the actual-first-table population. Seven explicit construction streams are
transactional together. `tabicl_scalar_mlp_from_dict` validates complete replay
and rejects a population whose settings disagree with its subgroup. Retained
metadata and graph costs are checked together against caller limits.

The outer construction can be emitted with `generate_task`; its `.scores` are
scalar values before classification conversion. JSON and ZIP archives retain
the full subgroup and sampled innovation records. Inspection validates the
outer identity, metadata and tensors before tracing the canonical population. This carrier requires regression
controls and zero adapter noise. This does **not** yet implement TabICL's
causal geometry/readouts, per-task group addressing, or the full MLP/tree mixture.
The [converted MLP wrapper](issue-28-tabicl-converted-mlp.md) supplies retained
finite-table regression/classification conversion for this scalar source. Pass the outer construction to `generate_task` to retain
its group/subgroup provenance; passing `.population` intentionally emits only
the standalone population record.

## Finite first-table standardization

The integrated multi-layer fixture exposed a rejection after nonlinear maps
whose population moments are uncertified. A finite first-table mean and
sample standard deviation define a frozen affine map; they do not assert a
finite population variance. The specifically versioned first-population
standardization therefore preserves its incoming moment order without requiring
a population second-moment certificate. Independent calibration still enforces
its existing moment guard. Finite-value and resource checks remain in place.

Tests cover sampled source geometry, scalar output, retained law agreement,
JSON/ZIP reconstruction, source inspection, provenance/tensor mutation rejection,
wrong-branch rejection, seven-stream rollback on a late
failure, and the distinction between finite-table and independent normalization.
Full-check acceptance of the latest source remains pending. CUDA and hosted
Colab have not been run.
