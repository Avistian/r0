# Compare observation severity

Generate or open a dataset, select **How it works**, expand **Compare observation
severity**, and click **Load retained observation controls**. Ordered observation
tasks load their complete retained pipeline. Other tasks offer a clearly labelled
mask-only alternative on the clean source; earlier transforms are not copied.

Expand **Alternative observation controls** to edit the public JSON controls.
**Replace draft with mask-only controls** explicitly replaces the pipeline with
MCAR, MAR, or an MNAR mechanism. MCAR uses `probability`; logistic mechanisms use
`intercept` and `slope`. MAR also names unmasked driver columns and coefficients.
The initial MAR draft masks x0 using x1, so it requires at least two columns.
MNAR latent requires an existing validated latent driver and provenance.
Unsupported combinations show an error instead of silently changing the draft.

Set the observation seed and original row IDs, then click **Compare observation
alternative**. The clean source, original row identities, and context/query split
are shared. The current dataset and saved archive remain unchanged. Identical
seeds do **not** guarantee identical auxiliary random draws when controls or
pipeline stages differ.

Current and alternative tables show learner-visible inputs and context labels;
query labels are withheld. Clean inputs and targets are behind **Privileged clean
source — diagnostic, not training input**. The JSON download includes that
explicitly labelled diagnostic section; it is not a training dataset.

Missing counts cover all original rows for each final output feature. Finite
changed counts compare nonmissing final values with clean values only where
column identity and feature schema agree. Projection/schema changes make that
comparison unavailable and keep the tables separate. Requested probabilities
are not realized missing rates. Explicit imputation can reduce final missingness;
that does not establish restored information. These are observable distortion
summaries, not measured mutual information or evidence of training benefit.

The comparison is synchronous, with no wall-clock timeout. It admits CPU tables
up to 2,048 rows and 64 features, up to 16 declared stages, and displays up to 16
original rows and 32 columns. It neither samples away rows nor filters datasets.

For an ordered example absent from the preset menu, select the random training
sampler, open **Training sampling settings**, and paste
`configs/generation/ordered-observation-cpu.json` into **Training request JSON**
before generating. See [the explorer guide](explorer-guide.md) for generation,
saving, reopening, and training-loop links.

[Local evidence](evidence/issue-126-observation-compare/README.md) distinguishes
public interface tests from the actual browser walkthrough. No hosted run or
training-benefit benchmark is claimed.
