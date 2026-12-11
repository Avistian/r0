# Second round: preserve validation while reducing Python callback work

A profile after the first optimization round identified matrix value validation
and metadata traversal as remaining costs. For `graph/em`, 1,024 × 64, seed 173,
`matrix_shape` made 652,052 scalar callbacks and metadata accounting made 126,372
recursive visits. The changes target that work without changing any task setting.

- Matrix geometry still checks every entry. Rows of exact builtin floats use lazy
  C-level type and finiteness scans. Mixed types, integers, subclasses and malformed
  values retain the scalar validator. Empty/ragged/non-tuple geometry is rejected
  before value checking exactly as before. No array copies or caches are added;
  the iterators use constant temporary workspace.
- Metadata field names receive exactly the same depth, node, text and byte checks,
  in the original order, without a generic recursive scalar call. Numeric tuple
  membership checks use lazy builtin iteration with identical short-circuit
  behavior. Counts still charge repeated aliases. There is no schema cache.
- Consecutive identical operation paths reuse unchanged open/closed-prefix state.
  The prior event already established that its prefixes are not closed, and no
  state changes between equal paths. Changed paths still execute the original
  closure and reopening checks. Every event retains its type, role and draw checks.

## Correctness evidence

The new public tests first failed on redundant callback counts, then passed. They
cover every position of an 8 × 8 matrix containing one NaN, nonfinite values,
booleans, float subclasses, huge integers, ragged and empty geometry, mixed finite
rows, and operation-path reopening. Existing graph admission, matrix sampling,
replay and raw numeric record tests also pass: 91 focused tests. Scoped Pyright
and Ruff pass. Integrated repository checks remain the parent change's duty.

[The retained diagnostic](record-validation-round2.json) has identical complete
array hashes, recipe hash and source task ID for the before/after graph. Python
calls fell from 6,665,258 to 4,089,217, and metadata visits from 126,372 to 82,308.
Profiled wall time is diagnostic only; paired unprofiled timing belongs to the
integrated benchmark. This does not claim subsecond generation.

[The retained historical diagnostic](check_record_accounting.py.txt) compared the new
walker with the retained implementation at `e0f564bb` for 972 combinations of
numeric/storage/node limits, aliases, deeply nested records, Unicode strings and
unsupported mutable values. It also checks changed mutable children under an
immutable ancestor across scoped-memo calls. Result: exact counts or the same
exception type/message in every case. This diagnostic used private walkers to
compare implementations; its source is retained as historical text, not a
supported executable interface. Public regression checks below exercise the
module entry points.

```bash
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv \
  python3 scripts/run_check.py pytest \
  tests/priors/test_joint_path_validation_cost.py \
  tests/priors/test_graph_field_accounting.py tests/priors/test_matrix_validation_cost.py \
  tests/priors/test_joint_sampling.py tests/priors/test_causal_weights.py \
  tests/priors/test_graph_record_cost.py tests/priors/test_numeric_record_cost.py \
  tests/priors/test_transformed_weights.py tests/priors/test_source_matrix_sampling.py
```
