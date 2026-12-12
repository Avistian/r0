# Offline reproduction

From the repository root, activate the existing r0 verification environment.
Use a fresh output directory with at least 3 GiB free. The local TabICL checkout
must match the manifest archive alongside it, named upstream.tar.gz. The
upstream-only interpreter needs its existing dependencies including einops and
psutil. No install or download is performed here. The real check reads only
the nine named entries of an existing OpenML cache. Missing files leave that
check incomplete. Keep them out of training and outside the repo.

To inspect the committed evidence with no external data, run

```bash
python scripts/mixture366/view.py docs/verification/issue366 /tmp/r0-366.html
```

Open the file locally. Change the support sample, sort by cost or accepted count,
and expand the replay cards. For the complete CPU run set UP to the existing
checkout and CACHE to the existing openml.org cache directory.

```bash
set -eu
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
S=scripts/mixture366
R=$(mktemp -d)
echo "$R"
python "$S/upstream.py" "$UP" "$R/native" --workers 7
python "$S/upstream.py" "$UP" "$R/repeat1" --workers 2 --count 10
python "$S/produce.py" control "$R/control" --count 1152 --workers 6
python "$S/produce.py" compact "$R/compact" --workers 4
python "$S/produce.py" diverse "$R/diverse" --workers 4
python "$S/produce.py" reference "$R/i2" --stride 3 --count 50 --workers 2
python "$S/produce.py" reference "$R/i2b" --start 150 --stride 3 --count 30 --workers 4
cp "$R"/i2b/* "$R/i2/"
python "$S/measure.py" "$R" control --workers 6
python "$S/measure.py" "$R" compact --workers 6
python "$S/measure.py" "$R" i2 --workers 3
python "$S/measure.py" "$R" reference anchor diverse --workers 7
python "$S/compare.py" "$UP" "$R" > "$R/compare.json"
python "$S/real.py" "$CACHE" > "$R/real.json"
python "$S/report.py" "$R" "$R/report"
python "$S/freeze.py" "$R/report"
python "$S/inspect_bank.py" "$R" "$R/report"
python "$S/view.py" "$R/report" "$R/r0-366.html"
```

For the focused component witnesses, run these two commands in Bash.

```bash
pytest tests/priors/test_{parent_composition,fitted_tree_contract,joint_root_realization,joint_root_plans}.py tests/generation/test_{synthetic_feedback,mixtures366}.py -ra
pytest tests/priors/test_{topology_target_reference,typed_topology_graph,joint_observation_plans,direct_forest_task,ordered_direct_forest_inspection,batch_categorical_fit,categorical_converters}.py -ra
```

The two reconstructed probe blocks retain all initial failures and a supplemental
30 addresses to obtain 50 scorable tables. The per-address alarm is 60 seconds
of wall time. Timings, memory and deadline outcomes vary by host. A refusal
is a terminal event. Check compare.json for nonempty disagreement lists.
The report and freeze commands fail on missing ledgers or inconsistent cards.
Each raw directory contains a JSON attempt receipt and, for materialized draws,
a numeric NPZ. The native bank reserves all 1,200 diverse offsets even though
only 660 enter that mixture. Do not count unused slots as proposed episodes.

For a single r0 draw use TrainingMixture("compact").draw(0) from
r0.modules.generation. Access episode() only on accepted results. For an
external core use the validated bank path in measure.raw with the profile and
address. Never assume that raw reconstruction is native execution. Replaying a
bank tests observed tensor identity. Fresh regeneration is separately checked
on the selected cards and ten upstream draws.
