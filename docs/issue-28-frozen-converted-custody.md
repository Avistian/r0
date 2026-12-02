# Frozen custody for ordinary converted construction

The explicit APIs `converted_graph_from_dict_frozen` and
`generate_frozen_converted` replay an ordinary `SampledConvertedGraph` without
calling learned function materializers. Existing record bytes, versions and
source/task identities are preserved. The original full-construction decoder
and generator remain available with their existing behavior.

The decoder restores all four original streams, reconstructs the ordinary
category/topology/observation/width/mechanism plans and registry, then resolves
retained function and converter records through the bounded frozen resolver
introduced for typed I2. It validates raw ownership, plan equality, fit/calibration
bindings, finalized-ancestor algebra, converter state, final streams and the
complete resulting envelope. Recomputing deterministic calibration equations is
intentional; refitting learned functions is not.

This explicit seam lets a caller bind a fresh converted source to a retry policy
without refitting previous candidates while validating its archive. It does not
supply a retry policy or alter source-mixture probabilities.

Focused tests cover neighbor_func, softmax_disc and softmax_int with a fitted
discretization mechanism. The original generator's task/metadata/identity is
byte-identical to frozen emission while root/function materializers in both
mechanism and converter modules are faulted. Changed raw ownership and final
stream states refuse. This finite set is not an exhaustive converter/kernel
qualification or proof of a private complete paper prior.
