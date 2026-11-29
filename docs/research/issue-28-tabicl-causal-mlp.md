# Latent-cause TabICL MLP tables

`sample_tabicl_causal_mlp` accepts a causal MLP subgroup, scalar task carrier,
conversion options and nine explicit RNG streams. It retains sampled weights,
root laws and actual normalized cause rows, channel noise scales, calibrated
activation pipelines, hidden-state readouts and converted targets. The public
recipe decoder, task generator, ZIP transport and equation inspection retain the
complete outer source record.

The geometry follows the [pinned source implementation](https://github.com/soda-inria/tabicl/blob/9530bd65a7b806f6ad4f9f4335af745577e9d3cc/src/tabicl/prior/_mlp_scm.py):
causes have their own width; all layers have the widened hidden dimension; there
is no extra scalar output layer. Readout selection excludes the first affine
layer. The source's nonclique exclusion of the final channel, contiguous clique
selection, optional feature sorting and terminal-effect choice are preserved.
A clique/effect overlap is retained as an explicit deterministic target equation
and reported in the mechanism card. It is not silently resampled away.

Shared compilation now exposes latent nodes and their output mapping before task
readouts are imposed. Existing standalone/noncausal wrappers retain their
contracts. A retained before/after fixture compares their complete recipe/card
JSON, source/episode IDs and tensor hashes.

The implementation uses NumPy streams and float64 finite tables; it does not
claim Torch/Python RNG or bitwise source identity. It rejects nonfinite outputs
instead of adopting the source's NaN sentinel replacement. GPU execution has not
been verified. Source split repair and retries are not part of this wrapper.
Addressed campaign composition with causal policy and sampled shapes remains
separate integration work; this document does not establish 100M throughput or
complete paper-family coverage.
