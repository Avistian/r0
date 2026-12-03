# Preview random training datasets

Choose **Random — training sampler**, then **Generate dataset**. Each successful
click draws the next global task ID. **Next task** also advances the ID. The seed
and task ID remain available under generation settings; saved recipes replay the
original draw rather than sampling again.

The default is the repository's small `configs/generation/tabicl-source-mix-cpu.json`
example: sampled shapes and a source mixture of MLP/tree mechanisms. It is not a
claim that this is the final production training mixture. No explorer-specific
family weights, acceptance filter or retry loop are added.

To preview your actual run, open **Training sampling settings** and paste its
`RunRequest` JSON. Sampling, source controls and observation settings are retained.
The preview selects one global task ID with the sidebar seed, uses a one-task
output group, and applies the sidebar device/time/output limits. Those are the
only request overrides. Requests unsupported by the existing generator fail
visibly; failed generation attempts are retained by the shared writer.

**Training request JSON** downloads the exact effective preview request. Use it
with the same online stream consumed by a training loop:

```python
from pathlib import Path
from r0.modules.generation import OnlineDatasetStream, load_request

request = load_request(Path("training-request.json"))
with OnlineDatasetStream(request, workers=1) as stream:
    item = next(stream)
    task = item.task  # same values and identities as the explorer preview
    # Inspect only; this does not record a model update.
    stream.acknowledge(item.task_id, used_for_training=False)
```

The downloaded request intentionally contains one task. Increase its count for a
longer stream, preserving source settings and global addressing. Training uses
its own acceptance/consumption protocol; an explorer preview does not qualify a
dataset for training or establish downstream benefit.

The dataset view shows retained source scores and labels. Sources that do not
supply class probabilities show observed counts without invented expected counts.
Download the dataset or reopen the automatically saved archive to inspect the
same values again. Advanced source-mechanism editing is separate from previewing
these training tables.

## Verification

`tests/explorer/test_training_sampler.py` compares the saved preview against the
real `OnlineDatasetStream`, including input/target tensors, split indices and
recipe identity, then reopens the saved archive. It also checks that the default
request matches the repository example and malformed requests retain the active
dataset. The visible pointer/keyboard walkthrough is
`scripts/random_training_explorer_browser.mjs`: two fresh draws, request download,
saved reopening and returning to manual generation. Actual screenshots are in
`evidence/issue-126-random-training/`.

Interactive hosted Colab remains PENDING; these are local and shared-API checks.
