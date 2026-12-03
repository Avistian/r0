# Historical soft-tree sampler receipts

These four records retain the pre-inspection sampler's original golden SHA256
values from commit `70646cc`. They were recaptured with the unchanged sampler
on aarch64 and verified against those existing digests before changing the test.

The fixture hashes remain exact. Generated requests, topology, leaf models and
RNG snapshots also remain exact. Only compiled gate matrix/bias coefficients
receive a 1e-14 relative tolerance: their temperatures use exp/log, whose final
bits differ across CPU math implementations. Production source IDs, samplers and
strict same-runtime replay validation are unchanged.

GitHub x86 runners produced different full-record digests for the two full soft
cases. A one-ULP exp perturbation reproduced the old failure locally; all four
historical cases pass the new comparison under that perturbation and normally.
