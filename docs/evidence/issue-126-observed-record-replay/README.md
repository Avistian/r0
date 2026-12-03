# Observed-record Generate custody

Before: the public-session regression expected an `observed-sequence-43c6e3dc…`
episode after Generate, but received the clean-source `b3dc8ef550ade978…` episode.
The ordered affine/clip measurements were discarded.

After: the focused public-session regression passes exact record/episode equality,
literal observed value 3, save/open/regenerate, tampered source-binding refusal,
and previous-session preservation. The real browser walkthrough uses public
requests for setup and clicks the visible Generate button to replay. Editing the
seed is refused without replacing the active observed episode.

Only non-latent ordered observation receipts can be reconstructed from their
record alone here. Legacy, sampled-provenance and latent-driver records explicitly
require their saved archive; Generate no longer silently drops their observation.
The bounded worker can retain a failed or rejected attempt on disk. A regenerated
record is adopted only after full receipt equality. Full integrated checks are
pending; no new tests were added to the fast default manifest.

Follow-up review found that selecting Linear after an observed dataset still
entered the replay guard. The actual browser reproducer is retained in
`family-switch-before.json`. Observed records now display a distinct current-record
picker entry; a new family selection exits replay editing state. This also handles
selecting the same family that was selected before the observed record was shown.
The final browser result covers replay, identity-edit refusal, then Linear Generate.

A second actual-browser regression covered an opened standalone network while the
picker still displayed Linear. Selecting Linear previously left the frozen network
active (`standalone-network-v1` after Generate). Noncatalog/nontraining records that
differ from the selected basic family now also display the retained-record entry.
The after check asserts the actual newly generated recipe is `linear-v1`, not just
that the selector value changed. Catalog and training selection semantics remain
bound to their existing controls.
