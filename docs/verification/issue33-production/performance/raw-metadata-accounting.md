# Raw numeric metadata accounting candidate

This candidate keeps full standalone decoding and custody replay. It changes only
how `admit_function_metadata` charges homogeneous numeric rows. It does not cache
mutable payloads, change limits, omit validation, or change generated datasets.

The original walker charges one node and one number per numeric leaf, with 64
estimated bytes per number. A sequence can aggregate those charges only when its
existing array-node guard succeeds, every child depth is valid, and the final
number and storage totals fit. Every item must be the same exact built-in float,
int, or bool type. Type checks use identity, avoiding custom equality callbacks.
Mixed rows, unsupported values, short rows and any near-limit failure follow the
original scalar loop and its error ordering. Temporary iterator space is constant.

## Public verification

The public `frozen_function_from_dict` 64×64 fixture was RED at 4,165 raw-walker
visits against a requirement below 100. It becomes GREEN with 69 visits while
returning the identical frozen matrix. These counts establish eliminated Python
calls, not a measured generation speedup.

`tests/priors/raw_metadata_scalar_oracle/` retains 441 public decoder outcomes
captured with the original module from `660ee482`; its exact source SHA-256 is in
the fixture. Cases cover homogeneous and mixed numeric rows, tuples/lists,
aliases, unsupported values, subclasses, nonfinite values, Unicode, nesting and
depth/node/parameter/storage limits. Full error types and messages must match.
Additional tests mutate a shared row between decodes and put an invalid value in
every row position, proving that values are checked again.

Independent review found a spoofed-container counterexample in the initial
candidate: a custom metaclass could compare equal to `list`, report length eight,
and yield 32 values. Bulk accounting undercharged it. The retained public RED
test rejects that original candidate; the repair requires an exact list or tuple
before aggregation, keeping the original scalar behavior for other objects.

The focused set passes 34 tests after that repair:

```bash
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv PYTHONPATH=src \
python3 scripts/run_check.py pytest -q \
  tests/priors/test_raw_metadata_accounting.py \
  tests/priors/test_graph_record_cost.py \
  tests/priors/test_numeric_record_cost.py \
  tests/priors/test_frozen_functions.py \
  tests/priors/test_i2_typed_batch.py
```

The retained oracle can be independently checked using a baseline checkout at
`660ee482`. Run from this candidate checkout with an interpreter containing the
same dependencies, substituting the baseline source path:

```bash
PYTHONPATH=/path/to/660ee482/src python - <<'PY'
import hashlib
import json
import runpy
from pathlib import Path

suite = runpy.run_path('tests/priors/test_raw_metadata_accounting.py')
source = Path('/path/to/660ee482/src/r0/modules/priors/lib/function_metadata.py')
expected = {}
for path in sorted(Path('tests/priors/raw_metadata_scalar_oracle').glob('*.json')):
    oracle = json.loads(path.read_text())
    assert hashlib.sha256(source.read_bytes()).hexdigest() == oracle['source_sha256']
    assert not expected.keys() & oracle['outcomes'].keys()
    expected.update(oracle['outcomes'])
actual = {
    name: suite['decode_outcome'](payload, limits)
    for name, payload, limits in suite['scalar_cases']()
}
assert actual == expected and len(expected) == 441
print(f'{len(actual)} baseline public decoder outcomes match')
PY
```

This remains a candidate until integrated checks and exact-workload performance
measurements finish. No speedup, subsecond generation, or A100 supply claim is
made from these tests. The schema-conditioned typed I2 seed174 comparison needs
its own before/after timing and output-hash checks.
