# Local preparation for the qualified Colab source pin

Notebook revision: `7b1785643b8c4f0f02a71072f1d65f4e5a7aadff`, published integration checkpoint `review/explorer126-through343`. The root verifier qualified that source with all static gates, 4,107 default tests in 270.16 seconds, 12 focused checks and fresh fitted/XGBoost chain browser workflows. That qualification is local, not hosted Colab acceptance.

This change modifies only notebook setup/text, the guide and this evidence. Generator source and `pyproject.toml` remain byte-identical to the pin.

- [Setup audit](setup-audit.json): pins map to already declared project dependencies; all code cells compile; committed outputs are empty. No installation was executed.
- [Notebook walkthrough](linear-walkthrough.json): existing `scripts/colab_notebook_walkthrough.py` ran the actual local smoke, resume, estimate and verify cells. Eight tasks were generated, two archives verified, then resume generated zero and retained all eight completed tasks. Larger-run execution remained disabled. Install, Drive and embedded hosted output cells were skipped by the existing walkthrough.
- [Existing callback checks](callbacks.txt): all seven public notebook callback cases pass. External Colab/IPython APIs are substituted; actual local generation, saved edits and comparisons use the existing shared session.

Commands use the shared repository environment through `scripts/run_check.py`. Ruff notebook lint/format and mandatory commit hooks also apply. No new test interface or default-suite expansion.

Hosted installation, browser interaction, Drive interruption/resume, downloads and CPU/GPU agreement remain **NOT_RUN**. The manual packet is in `docs/colab-explorer.md` and the notebook's final checklist. Local mocks and saved walkthroughs do not satisfy that packet. Training/evaluation smoke targets remain unimplemented; no pass is claimed.
