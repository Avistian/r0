# Runnable P1 and original-PFN-order configurations

These configured examples exercise public saved and online generation. They are
qualified component assemblies, not reproductions of complete paper priors or
released checkpoint training mixtures. They depend on the versioned shared-width
latent source described in [the contract](issue-28-shared-output-network.md).

| Configuration | Implemented assembly | Authored or missing source choices |
| --- | --- | --- |
| `configs/generation/p1-source-readout-cpu.json` | P1 paper depth/width/weight and preactivation innovation-scale laws; equal-width latent layers; P1 individual sparsity and beta dropout; standard-Gaussian source roots; block/internal readout; fresh addressed root/readout per task | Fixed tanh, zero noise mean and unit importance; identity root normalization; NumPy numerical runtime; finite width/depth/resource admission. No entire P1 paper prior claim. |
| `configs/generation/pfn-original-order-cpu.json` | Original PFN Gaussian initialization/mask scaling with affine-then-tanh hidden ordering, final identity, original shared dropout | Authored beta parameters, depth two, width four, weight scale0.1 and zero innovations; no undisclosed Table5 selection or full original PFN prior claim. |

Run from the repository with its installed environment:

```sh
r0 generate --config configs/generation/p1-source-readout-cpu.json --out p1-example
r0 generate --config configs/generation/pfn-original-order-cpu.json --out pfn-example
```

The P1 example intentionally retains both frozen candidate IDs: ID0 generates a
valid task and ID1 refuses a sampled width beyond the operational cap64. Its CLI
therefore reports `FAILED_TASKS`; this is expected resource admission, not a
successful two-task corpus. No sampled value is clipped and no seed is rerolled.
The request retains its original unbounded width law. Larger declared caps can
admit additional draws but also increase conservative construction budgets.
The 4GiB working limit is an admission setting, not measured memory consumption.
PFN generates both candidates successfully. Both are tiny CPU examples; neither
establishes production throughput, downstream learnability, or model benefit.

Use the same file for online generation:

```python
from pathlib import Path
from r0.modules.generation import OnlineDatasetStream, load_request

request = load_request(Path("configs/generation/pfn-original-order-cpu.json"))
with OnlineDatasetStream(request, workers=1) as stream:
    for item in stream:
        print(item.task_id, item.task.inputs.shape, item.task.targets.shape)
        stream.acknowledge(item.task_id, used_for_training=False)
```

Substituting the P1 file yields ID0 and then the same explicit width refusal for
ID1. Consumers must retain/report that failure rather than label it trained or
silently replace it. The stream checkpoint remains at its acknowledged prefix.

[The compact receipt](research/p1-pfn-source-configs/receipt.json) binds each exact
configuration and saved archive by SHA256, records all failures and online stream
counts, and reports exact equality of saved versus online recipe bytes, inputs
and targets. Runtime commit604b3f3 produced the observations. P1 took4.435s for the
attempt with peak process RSS421801984bytes; PFN took0.068s with409272320bytes.
These single bounded timings are not comparative performance evidence. Training
was not run. Raw archives and CLI logs are retained locally and can be reproduced
from the frozen requests; the receipt does not embed binary datasets.
