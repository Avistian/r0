# Inspect retained adaptive policy history

Open **Mixture accounting (optional)**, then **Retained adaptive policy history
(optional)**. Paste a complete saved adaptive state into **Retained adaptive
state JSON** and choose **Inspect retained policy history**. This optional view
does not require an active dataset and does not change one that is open.

The first report is **Arithmetic only**: the public parser replays the complete
update history and rejects tampered probabilities, quotas or feedback structure.
It does not prove that retained counters came from real generation. Exact
fraction strings show the probability history. Realized integer quotas appear
separately because minimum allocations and rounding can change quota shares.
Each update shows previous/current quotas and displaced shares.

To authenticate the evidence, enter every previous sealed campaign directory,
in round order, as a JSON list in **Prior sealed source paths JSON (optional)**.
Paths are relative to the Explorer output folder. **Verified sealed sources**
means the public verifier matched each retained feedback item to its already
sealed local artifacts. Missing seals or locks, incomplete source lists, changed
artifacts and paths escaping the output root are refused. No directory is newly
sealed, no policy is installed or advanced, and no dataset is generated.

Committed counts mean saved artifacts. They are distinct from source-accepted
candidates and from training consumption. Terminal failures are runner outcomes;
the denominator is committed plus terminal failed proposals for that stratum and
completed round. Queue state, cache hits, source acceptance and downstream
training benefit are not measured by this state history.

**Download adaptive history and exact state** retains the original state text,
identity, exact probabilities, realized quota history, feedback and evidence
scope. A failed inspection clears the prior download to avoid exporting stale
results as the failed request's evidence.

The view admits at most 8 MiB state JSON, 128 strata and 16 updates. Optional
source verification admits at most 4096 files, 8192 filesystem entries and
64 MiB total file bytes. These are inspection bounds, not a wall-clock guarantee.
See the [Explorer guide](explorer-guide.md) and [mixture accounting guide](explorer-mixture-accounting.md).
