# Explorer mechanism workbench evidence

Captured on the isolated `feat/explorer-mechanism-workbenches` worktree, based
on `f1e88bfa`, using the actual local server and Chromium pointer/keyboard events.
No mocked responses or browser state mutation were used to drive controls.

```bash
node scripts/detailed_explorer_browser.mjs 9233 http://127.0.0.1:8783/ /tmp/r0-explorer126-isolated-workbench-evidence
```

The walkthrough generated and inspected direct forests (32 row-owned trees),
probability forests (3 trees), fitted forests (4 trees), and a sampled ensemble
(3 retained trees, including soft source replay). It verified the observation
learner table hides query labels, diagnostic download completes, observed trees
are labelled privileged clean source, and context probes preserve episode identity.
No browser runtime exceptions were recorded. Screenshots were visually inspected;
compact soft mass labels avoid the overlap found in the initial browser pass.

The backend on this branch exposes the **fixed-context fallback**, shown explicitly
in the screenshot and diagnostic JSON. This browser run does not demonstrate the
newer repeated learning-curve backend or downstream foundation-model performance.

- [Soft tree mass flow](sampled-tree-ensemble-cpu-trees.png)
- [Probability leaves and empty occupancy](probability-forest-cpu-trees.png)
- [Context-only learner observation table](observations-learner.png)
- [Privileged clean-source trees](observed-clean-source-trees.png)
- [Fixed-context probe fallback](difficulty-diagnostics.png)
- [Browser assertions](browser-check.txt) and [results](results.json)
- [30 focused tests](focused-tests.txt): tree routing/occupancy, observed source
  restoration, receipt corruption, observation visibility, and probe boundaries.

The focused tests ran through `scripts/run_check.py` against the existing r0
virtual environment with CPU thread counts set to one. Integrated repository
checks are coordinated separately by the parent delivery task.
