# Explorer inside a hosted Colab notebook

[The generation notebook](../notebooks/generation.ipynb) installs qualified source
`7b1785643b8c4f0f02a71072f1d65f4e5a7aadff`. This is a published local integration
checkpoint, not a claim that the work is merged into main. Its local qualification
passed all static gates, 4,107 default tests in 270.16 seconds, 12 focused checks,
and fresh fitted/whole-source XGBoost chain browser workflows. Hosted Colab
installation, interaction, Drive resume and CPU/GPU agreement remain **NOT_RUN**.

Setup installs `numpy==2.5.5`, `torch==2.15.0`, `scikit-learn==1.9.1` and
`xgboost-cpu==3.4.1`, using only dependencies already declared in the pinned
`pyproject.toml`. The latter two enable fitted-tree and CPU XGBoost generator
families. The package is installed with `--no-deps` to omit the unrelated evaluation
stack. Python 3.12+ is required. Restart the runtime after installation if any of
these libraries or r0 were already imported; this document does not establish that
installation succeeds on a particular hosted image.

The notebook offers bounded generation, fresh-run measurement and resumable bulk
runs, followed by the embedded shared Explorer. Its CPU/CUDA selector is independent
of the bulk-run cell. Comparisons reuse the base dataset's original generation
device; CPU fitted and fixed-source operations retain their explicit restrictions.

```python
from pathlib import Path
from google.colab import output
from r0.modules.explorer import show_colab_explorer

callback = show_colab_explorer(Path("/content/drive/MyDrive/r0-generation"))
# When replacing the output: output.unregister_callback(callback)
```

The adapter registers a session callback and displays the shared HTML assets in the
executed Colab output. Browser actions call that callback; no local HTTP server is
required. Colab/IPython are supplied by the hosted runtime and are imported only
when the notebook adapter is called. Replacing the output should unregister its
old callback so it releases its dataset. The notebook does this automatically on
cell rerun. After a new runtime starts, execute the setup and explorer cells again.

The transport follows Google's [advanced outputs example](https://colab.research.google.com/notebooks/snippets/advanced_outputs.ipynb)
and public [callback API](https://github.com/googlecolab/colabtools/blob/main/google/colab/output/_js.py).
Callbacks are available to executed, trusted output cells in the current session.

Local tests substitute only the external Colab/IPython APIs. They verify callback
registration, shared markup, structured results and visible errors. They do not
establish hosted interaction, Drive durability, GPU operation or download behavior.
The notebook contains a hosted verification checklist. Those checks remain
**NOT_RUN** until performed in an actual Colab runtime. No standalone hosted website
is part of this request; the requested hosted explorer is embedded in Colab.

The smoke cell retains its fresh timing before the estimate cell runs. A resumed
smoke skips completed tasks and uses that retained timing, clearly labelled as an
earlier measurement. If no timing survived, the estimate stops with instructions
to choose a new seed explicitly; it never regenerates completed tasks silently.
The [local notebook walkthrough](https://github.com/Avistian/r0/blob/5313fd70c163fa02fcf77312574fd0154c6f99fc/docs/evidence/issue-27-colab-explorer/README.md) covers
this cell boundary for linear and composed recipes.

## Create, explore, save and reopen

1. Run setup and choose an output root. Mount Drive for persistence across runtime
   replacement; temporary `/content` storage is not a durable archive.
2. Run the embedded Explorer cell. Choose **Linear** under **Generator** and click
   **Generate dataset**. Each result is saved automatically under the selected root.
3. Inspect **Dataset** and **How it works**. Hidden truth and fitted-source receipts
   are diagnostic data, not learner input. **Download dataset** exports the complete
   dataset, while **Recipe JSON** retains its replay record.
4. Open **Identity, saved location and run measurements** and copy the relative
   archive path and task identifier. Under **Replay or open saved data**, enter both
   and choose **Open saved dataset**. Confirm the same episode identity and values.
5. For random previews, choose **Random — training sampler**. Its default example
   mixture is not a finalized production training distribution. Paste an actual
   training request under **Training sampling settings** to preview that sampler.
6. Try a small **Fitted structural tree: dt** and a CPU XGBoost preset. Inspect retained
   fits; a policy's exported parameter edit does not mean the backend was refitted.
   Use only the replay, Next or nested-policy operations enabled for that source.

The [Explorer guide](explorer-guide.md) covers diverse sampling, observation views,
source-bound comparisons and diagnostic limitations. The [training/dataset guide](diverse-datasets-training.md)
explains saved and online generation. These shared controls reach the same session
through the Colab callback; local callback checks do not replace hosted acceptance.

## Manual hosted packet — NOT_RUN

Record the pinned revision, Python/library versions, hardware and output root, then
retain results for each notebook checklist item: basic generation and row/graph
inspection; binary/multiclass behavior; exact replay and save/reopen; dataset and
chart downloads; fitted-tree/XGBoost generation; eligible GPU generation and honest
unsupported-operation errors; runtime interruption and exact-request Drive resume;
conditional GP views and matched saved comparisons. Keep kernel generation,
browser behavior, Drive durability and CPU/GPU agreement as separate evidence.

Do not infer hosted success from the updated source pin, local tests or empty
committed notebook outputs. Interrupted groups and explicitly retained failures
must remain visible; only the user choosing `retry_failed=True` requests retries.
