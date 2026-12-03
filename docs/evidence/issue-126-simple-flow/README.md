# Explorer: simple dataset flow

This is the first UI slice of #126, not closure of its full transferred scope.

The initial form exposes generator, rows, features and prediction task. Seed,
context size, active features, class count, noise, recipe JSON and resource limits
remain under optional settings. New datasets are saved automatically by the same
local/Colab session API. Results have Dataset, How it works, and Edit & compare
views; switching views preserves their controls and inspection state.

Changing total rows preserves the context proportion with at least one context
and one query row. Reducing feature count also reduces active features when needed.
Switching basic generator families retains the edited recipe for each family
within the page session. This is not persistence across browser reloads; use the
saved archive or recipe to reopen data.

## Local verification

Run a local explorer and Chromium with a debugging endpoint, then:

```sh
node scripts/simple_explorer_browser.mjs 9231 http://127.0.0.1:8771/ /tmp/explorer-evidence
```

The walkthrough uses visible pointer and keyboard input. It checks generation
of 32 rows and two features, context resizing, switching inspection panels,
creating a saved comparison, restoring a family draft, completing an archive
download and reopening the same saved episode. It records screenshots and checks
browser exceptions. The helper uses CDP evaluation only for observations and
locating controls, not invoking click handlers.

Hosted interactive Colab verification: **PENDING**. Shared HTML and callback code
are not hosted evidence. Broader generator families, advanced source controls and
the entire #126 portfolio require further implementation and checks.
