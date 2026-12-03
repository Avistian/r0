# Explore a nested policy chain

Choose **Causal chain example (linear fork)** and generate its small authored
causal dataset. In **Compare**, open **Optional: build a nested policy chain**
and select **Prepare nested policy settings**.

Choose the sampling basis explicitly. **Original graph** draws parameter values
and hard-value bounds from the original mechanism. **Current parent** includes
all earlier edits and clamps when calculating bounds. Both append their realized
operations to the current parent; original basis does not reset earlier changes.

The JSON draft uses the existing explicit typed policy interface. Edit eligible
nodes, locations, parameter laws and stream seeds there. Hard policies name
locations; soft policies name editable floating-point parameter groups. For a
soft policy, remove `locations`, set `kind` to `soft`, and add `parameter_laws`.
The tiny fork's root function exposes the `matrix` path. Integer indexes and flags
are not editable numerical parameters.

**Append and save policy step** generates inside the bounded worker, saves the
new dataset and displays the ordered steps with their parent identities. Later
matching writes win; a soft edit leaves earlier hard clamps in place. Failure
leaves the active parent unchanged and retains the attempt evidence.

**Replay saved chain** uses its complete retained record. **Download exact chain
record** preserves the original serialized values. The ordinary saved archive
controls can reopen any step. **Reset to original graph** opens and saves the
origin without deleting chain archives. Generic Next is disabled for an active
chain; select a different generator to leave this workflow. In **How it works**,
**Build generation graph** replays the origin, immediate parent and current chain
for the selected original row indices. Prefixes and labels separate their
values; the note identifies the final step's sampling basis. The current trace
uses the cumulative runtime hooks, so earlier hard clamps remain visible after
later soft edits. Saved task identities, metadata and arrays are checked before
returning the trace. The bounded worker enforces time and output limits.

Tree-specific paths, response curves and single-step mechanism editors remain
unavailable for chains. Dataset summaries and ordered receipts remain visible.

The current UI supports ordinary functional, native, native-vector and converted
causal sources on CPU. It rejects GP, population, sampled-graph and observation
wrappers; those require separate adapters. Native addresses name logical
variables; converter addresses distinguish capture from representation. The
first eligible non-target node supplies a conservative default draft. Use a
source with a distinct upstream variable if no such node exists.

See [backend semantics](intervention-chains.md) for precise overlap, population,
reference and calibration rules. These inspection checks establish generation
and replay behavior, not downstream model improvement.
