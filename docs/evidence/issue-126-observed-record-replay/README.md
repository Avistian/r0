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
