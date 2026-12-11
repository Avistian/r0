# Source transport correction

The retained user submission reported CPU `FAILED`, `NO_WORKSPACE_CREATED`,
`ValueError: frozen source identity changed`, and no GPU phase. CPU function
duration was 4.313348419 seconds; local build/queue/call wall was 193.791753466
seconds. These are execution observations, not billed-cost measurements.

The original error omitted actual Git status, so the exact remote dirty entry
is **unobserved**. Cached Modal 1.6.3 `modal/mount.py` resolves each uploaded
local path before sending file bytes. Its reviewed SHA256 was
`678646a86af553ffa3e670bbc8f482b9be0ea1cbce6793f40c2fabb04b379835`.
The repository tracks `GLOSSARY.md` as a symlink to `CONTEXT.md`. Replacing only
that link with its target bytes in a local clone reproduced ` T GLOSSARY.md` and
the strict source rejection. This establishes a concrete directory-transport
defect, without claiming inspection of the remote container.

The new transport seals the local clone in a tar archive. It preserves relative
symlinks, executable bits and `.git`, normalizes archive ownership, rejects
absolute/external symlinks and hardlinks, and binds archive bytes/SHA256 into the
packet. The image verifies that digest before extraction. It retains strict
source revision/dirty-file checks and now includes diagnostic revisions/paths.

[The local roundtrip receipt](receipt.json) records the actual failed packet's
source at `0c0bc2419428e6db56677192b2a5ea641a3a856f`: the 180,951,040-byte archive
extracted to the same clean Git revision with the glossary symlink intact.
The test ran locally with `GIT_OPTIONAL_LOCKS=0`, leaving the input packet
unchanged. No SDK import, provider call or paid retry was made.

The exact extraction options were:

```bash
tar --extract --file=source.tar --directory=restored --same-permissions --no-same-owner
```

Public offline regression tests in `tests/workflows/test_modal_a100_source_archive.py`
reproduce the type-change failure, exercise archive roundtrip, reject changed
bytes, and reject unsafe links. Mocked image construction checks one-file upload
and checksum-before-extraction commands. Historical offline packet receipts are
unchanged: they did not test this provider transport behavior.

## Subsequent user-run hosted smoke

The [sanitized local submission receipt](hosted-smoke.json) now reports
**COMPLETED / SMOKE_ONLY** for source `cecb4fc4` and app
`ap-RsHQp0QWbduGeVvgwicN3i`. CPU preparation took 125.249 seconds and the GPU
function took 95.831 seconds; both report artifacts `VERIFIED`. Replay, compact
and rolling training each passed, but only two measured updates were retained:
4.194, 1.508 and 1.534 seconds respectively. All remain insufficient for the
eight-update/sixty-second sustained rule.

Across staging/setup/training, 83 one-second GPU samples had a 0% median device
utilization and maximum used memory of 1,561 MiB. This is not steady-state GPU
occupancy or evidence of maximum throughput. Billing and storage recommendation
remain `NOT_MEASURED`.

This evidence is the user's locally accessible submission receipt. Full Volume
download and independent local snapshot verification remain pending. The frozen
source predates U5a and does not qualify its new compact packing path.
