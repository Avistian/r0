# Explicit GPU-eligible generation and external qualification

This packet prepares supported **bare generator** CPU/CUDA routes. It does not
make every generator wrapper, observation operator, filter or online worker GPU
compatible. The user-authorized Modal T4 run passed all 22 fixed-ID cases on source `03c2c74`,
with Torch `2.15.0+cu132` and CUDA `13.2`. CPU-only refusal checks remain explicit.
The earlier local CUDA-unavailable report is retained as historical evidence.

## Eligibility and execution location

| Route exercised by the packet | Device contract | Qualification |
| --- | --- | --- |
| Linear regression, binary and multiclass | Explicit CPU/CUDA tensors and Torch arithmetic; CPU random streams | CPU replay/archive/resume verified; CUDA parity verified within this finite packet |
| Polynomial, smooth and Fourier | CPU construction/calibration plus device numerical evaluation | Same boundary; not a claim every phase runs on GPU |
| Composite | Device evaluation of configured children | Configured child subset only; CUDA parity verified within this finite packet |
| Frozen functional affine and native softmax | Device frozen-function/emission evaluation | Authored bounded equations, not every activation/backend |
| Frozen network | Construct/freeze on CPU, then device forward evaluation | Actual retained architecture from the public Xavier config |
| Exact GP | CPU population/factorization, then device output transport | CUDA output eligibility is **not GPU GP acceleration** |
| Direct forests, ordered observations, online streams | CPU-only | Explicit CUDA refusal verified; no implicit CPU fallback |
| Fitted sklearn/XGBoost, source filters and other envelopes | Retain their declared CPU contracts | Not promoted by a bare-generator result |

The full `Recipe` union is broader than this finite eligibility packet. Unlisted
routes remain unqualified. A construction envelope may sample or fit on CPU even
when its frozen numerical function later accepts CUDA. Device checks in this
packet inspect actual emitted tensor placement, not merely a requested string.

## Public-API parity, replay and offline resume

Use an environment already prepared by the user, with CUDA-capable Torch for the
GPU run. Pin generator source and dependency lock before execution. The script
never installs packages, requests a GPU or launches a remote job.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python scripts/run_check.py python scripts/qualify_gpu_generation/run.py \
  --device cpu --out /tmp/r0-device-cpu
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python scripts/run_check.py python scripts/qualify_gpu_generation/run.py \
  --device cuda --out /path/to/persistent/r0-device-cuda
```

Each request uses two frozen task IDs. The packet compares CPU/device inputs,
targets, scores, probabilities and split identities; integer labels/splits must
match exactly, float tensors use absolute/relative tolerance `1e-10`. It requires
same-device recipe replay and archive reload to match exactly, then verifies
resume attempts zero new tasks and preserves archive bytes. A numerical mismatch
is a FAILED cell, never a silently relaxed tolerance. Metadata records source
commit, driver hashes, Python/Torch/CUDA versions, GPU name and actual placement.

CPU and CUDA execution metadata intentionally differ; equality is not asserted
between those execution-header strings. These are scoped fixed-ID comparisons,
not a distribution-equivalence theorem or a throughput claim. The generated
archives retain full rows and recipes. Source/task identities and array errors
are in per-case reports; no task is acknowledged as used for training.

If CUDA is absent, the requested CUDA run exits with status 2 and a retained
`NOT_RUN` report before generating the cohort. CPU success never upgrades it.
The [retained CPU summary](research/gpu-generation-eligibility/summary.json) and
[actual unavailable result](research/gpu-generation-eligibility/cuda-not-run.json)
show this distinction. Initial validation used integrated source `03c2c74`;
this script-only PR does not itself include that entire integration.

## User-run hosted interruption and Drive durability

GPU parity and real hosted durability are separate acceptance dimensions.
The following procedure must actually be executed by the user/authorized runner;
none of its expected results is a completed hosted measurement here.

1. In Colab, record the runtime type/GPU name, source commit, dependency lock,
   install log and `environment.json`. Mount the user's chosen Drive location.
2. Save an immutable public generation request there (CPU-only observations and
   online streams must stay CPU). Use a new run directory. Run generation with
   small groups so committed archives appear before the whole request completes.
3. After at least one `data-*.zip` **and its commit JSON** exists, record its SHA256
   and completed IDs, then interrupt the producer. Keep failure/pending logs.
   Do not infer this interruption from a normal completed run's resume result.
4. Restart the hosted runtime, remount Drive, check out the identical source and
   lock, and reload the exact request. Record old archive hashes before resuming.
5. Resume into the same output directory. Verify old committed hashes/IDs remain
   unchanged, pending work is completed once, and a final resume attempts zero new
   tasks. Preserve all launch/reset/resume logs and the full directory manifest.
6. For the existing CPU online path, checkpoint `OnlineStreamState` after an
   explicit non-training acknowledgement, preserve the unacknowledged next ID,
   restart the runtime and verify that ID is replayed. An actual trainer must
   checkpoint model/optimizer and stream state together; that integration is #33.

Use the existing [online/Colab guide](generation-online-colab.md) and its notebooks
for public run/state commands. POSIX rename/fsync locally does not prove Drive
or reset durability. Missing logs remain NOT_RUN; a user-reported result without
retained artifacts must be attributed as such. Actual hosted reset/Drive durability, 100M execution and production throughput remain open qualification
requirements, not waived by preparing this packet.

The supplied `configs/generation/gpu-linear-qualification.json` is a bounded
64-candidate CUDA offline request (2,048 rows × 32 columns, four tasks per group,
256 MiB output cap). On the already configured hosted GPU, these exact commands
start and resume the same request; interrupt only the first invocation after a
committed group exists, then rerun after the actual runtime reset:

```sh
python scripts/run_check.py r0 generate \
  --config configs/generation/gpu-linear-qualification.json \
  --out /content/drive/MyDrive/r0-gpu-interruption
```

The path is a user-selected example, not a destination accessed by this agent.
Keep the config bytes, entire run directory and before/after hashes. This
request's CUDA eligibility is source-inspected; successful CUDA execution is
still NOT_RUN on the current CPU-only environment.

## Executed Modal qualification

[App ap-Z9hZmhS2WcF9vxrP9GaiLn](https://modal.com/apps/pszar92/main/ap-Z9hZmhS2WcF9vxrP9GaiLn)
completed the bounded qualification in 11.596 seconds of measured remote function
execution. All 22 cases passed CPU/CUDA comparison, exact same-device replay,
archive reload, and completed-run resume. No model was trained. The maximum
observed CPU/CUDA absolute tensor error was 1.609823385706477e-15.
The [retained summary](research/gpu-generation-modal/summary.json), environment,
per-case reports, payload hashes and submission receipt identify the exact run.
The complete raw archive is retained locally as
`/tmp/issue30-modal-gpu-corrected-20261203/gpu-evidence.tar.gz` (SHA256 in receipt).

The first app failed during adapter import because a local mount-path environment
variable was absent remotely. It was explicitly stopped and verified stopped
before the single authorized corrected submission. Both app logs are retained;
the failed app log contains eight platform startup/import failures before stop.
Function/case retries were configured to zero, but platform startup restarts did
occur. There were exactly two submissions: the failed submission and the single
authorized corrected submission. The adapter now defaults the remote mount path
to `/opt/r0`, independently checked with a local remote-environment import probe.

Resource limits were one T4, at most two CPU cores, 4 GiB memory and 300 seconds,
with retries disabled. The conservative function compute estimate is below $0.10
using [Modal's published rates](https://modal.com/pricing); image-building charges
are separate. Cumulative actual billed cost remains **NOT_MEASURED**, not zero.
This successful ephemeral Modal run does not establish Colab/Drive reset durability,
100M-candidate throughput, all-generator CUDA support or downstream model quality.
