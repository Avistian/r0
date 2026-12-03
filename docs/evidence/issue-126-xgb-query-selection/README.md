# Population XGBoost picker identity and source ownership

Before: on source `15c883059e74d7739cd1686e2fa98d8408a809a8`, visible
support-only → independent-ancestors selection left query identity 71/73 equal
to fitting identity 71/73. Generate failed. The original receipt is `before.json`.
The next browser case exposed a second problem: the old source's capture handler
intercepted Generate after a new family/preset selection (`stale-source-capture.txt`).

After the eight-line picker/handler correction, actual pointer and keyboard checks
cover the colliding transition (query becomes 71/74), preservation of already-distinct
89/97, successful independent generation, frozen-model Next, and switching to a
real `linear-v1` generated task. Original fitting identity stays 71/73. No JavaScript
exceptions. `after.json` records the successful controls; `after.png` shows generation.

Run `scripts/xgb_query_identity_browser.mjs CDP_PORT HTTP_URL OUTPUT_DIRECTORY`
against the current checkout's Explorer server. Root-owned browser ports were not
used. This is a local four-scenario browser check, not full catalog or hosted evidence.
The failed generation artifacts remain in the original local attempt packet.
