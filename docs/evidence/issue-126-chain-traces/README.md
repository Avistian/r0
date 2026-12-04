# Retained chain generation traces

The public `explain_generation(task, original_rows)` interface now checks the
saved chain against full replay, then renders the original source, immediate
parent and current chain. Parent/current traces reuse the cumulative execution
hooks that generated each task. They do not execute only the final folded graph;
hard clamps remain active after soft parameter edits. Each scope has separate
node IDs and task identities. The original source supplies target calibration.

Before the change, the new public trace test failed with `functional graph
record contains unknown fields`. A saved-worker integration test also caught
the missing chain-version admission before that allowlist was updated.

Checks: 97 related prior tests and four saved explorer session tests pass.
Coverage includes hard-then-soft arithmetic, native/native-vector/converted
category clamps, original calibration, original row duplicates/order, task
mutation rejection and observation-wrapper refusal. No new default-suite nodes
are added. Targeted type checks and actual Chromium pointer/keyboard walkthroughs
pass. The latter builds a 56-node three-step functional trace and a 51-node
one-step native trace, verifies the one-step parent is the origin, and reports
zero JavaScript exceptions.

The screenshot/results/hash files describe a source snapshot. Full integrated
checks remain owned by the integration workflow. No GPU, Colab or downstream
training-benefit claim is made. Tree-specific chain paths, response curves and
source-wrapper adapters remain outside this slice.

Reproduce with `node scripts/intervention_chain_explorer_browser.mjs CDP_PORT
HTTP_URL OUTPUT_DIRECTORY` against an independently started local server and
browser. The script uses no cloud services.
