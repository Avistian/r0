# Issue 367 · paired development evidence and E2 planning

These local reports address [#36](https://github.com/Avistian/r0/issues/36) and [#367](https://github.com/Avistian/r0/issues/367). They read pilot records without opening tables, running a learner, modifying a schedule or authorizing execution. Both emit `decision="NOT_ASSESSED"` and `launch_authorized=false`. The locked five-arm decision stays separate.

| Stage | What a reviewer can check here | Remaining evidence |
| --- | --- | --- |
| E0 | CPU fixtures with known signed differences, synthetic refusal and overlap controls | Tiny learner, shortcut controls, restart and full replay |
| E1 | Pairing within the common 4,096-row pilot envelope on the development panel | Baseline provenance and adaptations, measured training and inference, raw paired predictions, separate native-envelope comparison |
| E2 | Whole-slot displacement, fixed query exposure and challenge separation for one declared contrast | Review of mechanism identities and sampling laws, actual ablations, evaluation, resource matching and costs |

No milestone evidence enters these reports. Hold architecture, initialization, optimization, preprocessing, precision, masking, loss and inference policy fixed. A hash binds bytes. It cannot certify that a manifest describes what a worker executed.

## Replay the mechanics

From the checkout in the existing development environment, these fixtures create local simulated records. They exercise the command lines without fetching data. Set `WORK` to a new scratch directory.

```bash
python -m pytest -q tests/comparison/test_paired367.py tests/comparison/test_substitute367.py
WORK=$(mktemp -d)
python - "$WORK" <<'PY'
import json, runpy, sys
from pathlib import Path
for tool in ("paired", "substitute"):
    build = runpy.run_path(f"tests/comparison/test_{tool}367.py")["fixture"]
    root = Path(sys.argv[1]) / tool
    root.mkdir()
    (root / "plan.json").write_text(json.dumps(build(root), indent=2))
PY
for tool in paired substitute; do
    plan="$WORK/$tool/plan.json"
    python "scripts/mixture367/$tool.py" "$plan" \
      --sha256 "$(sha256sum "$plan" | cut -d' ' -f1)" --out "$WORK/$tool/report.json"
done
```

The example hashes are for local replay. Pin a reviewed plan independently before using genuine records. Each input path is relative to the plan's directory. The run references inside a decision packet are relative to that packet. Use fresh output files. An invalid input produces `INVALID` and exit code 2.

## Paired development scores

[paired.py](../../../../scripts/mixture367/paired.py) accepts a JSON plan with the following fields.

- `packet` and `packet_sha256` identify a pilot decision packet. Each available `S1` and `S2` entry for the selected arms supplies `evaluation`, `evaluation_sha256`, `receipt` and `receipt_sha256`. Evaluations use the Step 0d schema. Cost records bind the arm and run ID to a measured amount. Leave approval, pricing and eligibility checks to the decision workflow.
- `control` and `candidate` identify one prespecified contrast, for example native and History. Preserve every attempted contrast separately. This report covers only those two arms.
- `sources` maps each of the 48 decimal dataset IDs to an audited dataset or source-family identifier. Assign related versions, aliases and derivatives to a single family. Identical source bytes must share a family. The six mock clusters in the test are artificial. The tool cannot infer relatedness from dataset names or hashes. Freeze this map before outcomes.
- `seed` is the integer resampling seed. `draws` is the number of descriptive replicates, 100 through 20,000. These are unrelated to the two training seeds.

### Estimand and uncertainty

The comparison checks descriptor, source, split, task, baseline, learner and settings agreement. It recomputes Skill from the three losses. Each row gives candidate minus control. Lower loss and higher Skill favor the candidate. A nonpositive baseline gap leaves its raw loss difference visible and its Skill difference null. No raw RMSE is pooled across datasets. Each matched seed contributes the three task means and their equally weighted mean. S1 and S2 are reported separately. An arm without its same-seed counterpart remains in the run ledger. A missing native S2 cannot be filled with native S1.

The resampling procedure works on paired differences. Within strata defined by the set of scored task types represented in each source family, draw the same number of families with replacement. Keep every member dataset of a selected family together, even across task types. Independently sample whole matched training seeds with replacement once per replicate. Apply that same seed draw to every dataset. Compute task means over the resulting crossed sample and average the three means. The point estimate uses each observed family and matched seed once. Bounds are nearest-rank 2.5th and 97.5th percentiles.

This conditions on the observed mix of family types. Singleton strata cannot show between-family variability. A single paired training seed estimates only source variability conditional on that seed. Even two seeds give limited resolution, especially after adaptive tie screening. The percentiles are descriptive. They cannot establish population superiority, provide multiplicity control or justify another run. An incomplete evaluation retains available pairs and refusal reasons, withholds the interval, and reports `INCOMPLETE`. Interpret those partial means as conditional on observed rows.

In the first [score fixture](../../../../tests/comparison/test_paired367.py), a simple loss of 1, tree loss of 0, control loss of 0.5 and candidate loss of 0.4 give a loss difference of −0.1 and Skill difference of +0.1 on S1. S2 reverses the sign. The crossed point estimate is 0 and the descriptive range is [−0.1, +0.1].

## E2 substitution plan

[substitute.py](../../../../scripts/mixture367/substitute.py) expects the following explicitly reviewed inputs.

- `reference` and `donor` each supply `published`, `published_sha256`, `family`, `mechanism` and `sampling_law`. The last two are hashes of the frozen factor specifications. Use the same hash for the factor held fixed. The published receipt pins `selection.jsonl` and `ready/schedule.json` in its directory. Both schedules must be ready and use the same training seed.
- `component` is exactly one of `topology-functions`, `parent-aggregation`, `root-noise-hyperpriors`, `fitted-direct-trees`, `typed-readout`, `observation-process` or `task-shape`. Set `factor` to `mechanism` or `sampling_law`. Only its declared hash may change. `settings_sha256` identifies the shared protocol. Audit the specification contents separately, including the official versus reconstructed status of both sources.
- `mass` is a string such as `"1/10"` specifying a fraction of all reference slots. Fractional slots are invalid. The [four-slot fixture](../../../../tests/comparison/test_substitute367.py) displaces two graph-augmented slots with two periodic slots. Its 4,096 total query targets stay fixed.
- `challenges` lists records with `role`, `family` and `source_sha256` for three separate synthetic reports. A `familiar` family must remain represented in both arms. A `held_out` family must be absent from training in both arms. An `independent` challenge needs separate authorship review. Challenge hashes must be unique and disjoint from recorded proposal source hashes, including rejected attempts. Audit aliases, prior development exposure and challenge provenance separately.

The planner traverses reference and donor tasks in SHA-256 order of the JSON list [training seed, component, factor, task identity]. Only scheduled tasks qualify. Donor tasks cannot reuse a scheduled reference identity, source or payload. Each replacement preserves task type, class count, active width and shape label. For a task-shape contrast specify a distinct `shape_filter` in each entry, for example `{"shape":"ordinary","active":8}` and `{"shape":"ordinary","active":7}`. Task type, classes, rows and query counts stay fixed. Report the resulting change in feature cells.

A shortage returns `HOLD` and no partial replacement list. A feasible `PLAN_ONLY` report lists exact before/after identities by slot, source block and address, proposed counts, inventory attempts, refusals, preparation time and payload bytes. Every unlisted reference slot stays unchanged. These checks cover receipt and schedule metadata. They do not reopen payloads, demonstrate equal resource budgets, verify semantic isolation of a factor or turn E2 into a training plan.
