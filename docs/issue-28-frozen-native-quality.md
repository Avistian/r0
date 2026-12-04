# Frozen learned native sources in quality retries

The fresh-native quality adapter now supports the complete existing joint function
catalog (`lin`, `quad`, `gp`, `disc`, `tree`, `em`, `mlp`, `prod`) in plain native
and native-parent graph requests. Root function subtrees and parent child/joint/
reducer functions resolve through retained learned records. This closes the
previous three-family adapter restriction in #261; it does not invent a paper's
undisclosed joint hyperprior.

`native_graph_from_dict_frozen` reconstructs named plans and domain draws from four
initial streams. It replays ancestor calibration algebra, compares those samples
to the frozen fit records, and binds function fields to owned raw draws using the
existing converted/I2 resolver. Every function owner must be consumed exactly once;
the final complete envelope, including domain state, raw transcript, calibration
intervals and final streams, must match. Learned function materializers are not
called. Frozen learned outputs are restored, not retrained to prove an optimizer's
result. Independent learned-backend correctness remains its existing contract.

`generate_frozen_native` shares the ordinary sampled-native emission body. The
ordinary decoder and `generate_task` still use their historical complete replay.
Their record versions and successful bytes remain unchanged. Quality requests
bind the declared native request and all initial construction streams to the
addressed attempt seed, then use frozen replay for archive matching.

The retained source interface uses the same limits-only structural Protocol as
#255, while preserving the `FrozenRawSource` dataclass used by typed I2. The
converted resolver's request annotation is generalized; its behavior is unchanged.

Native-vector construction has a separate lifecycle and is not admitted by this
adapter. Nested categorical mixtures of quality wrappers are now refused at
request admission, including `require_fresh=False`: their outer failure sidecar
binding is not implemented. Previously that combination could reach a quality
failure before discovering that the outer request could not bind its evidence.
Use a quality wrapper directly; no failed candidate is silently retried by this
change. Arbitrary backend-error redraw remains a separate explicit limitation.

## Retained fixed control

`configs/generation/quality-native-learned-cpu.json` fixes source seed202, retry
seed73, task0, learned discretization mechanisms, native categorical softmax with
Dirichlet frequencies, and a declared weighted parent composition. Run:

```bash
python scripts/inspect_native_quality.py --output /tmp/fresh-native-quality
```

The receipt at `docs/research/source-quality-native/receipt.json` binds executed
source/config/archive hashes and retains acceptance or exhaustion, class counts,
raw draw counts, saved/online identity, resume and zero training. These are bounded
custody observations, not downstream usefulness or full paper-mixture acceptance.

Eight public cases compare original and frozen emission with materializers faulted
for all five newly admitted catalog families plus a native-parent composition;
they also cover archive tampering, learned-native saved/online replay with the OOB
fitter disabled, and early nested-quality refusal. The generic converted/I2 and
existing native construction tests remain part of regression validation.

The retained packet predates a type-only narrowing and extraction of the private
replay entry point, which preserves the original public sampler signature. Its
executed source hashes are retained unchanged; final regression validation covers
the extracted shared body.
