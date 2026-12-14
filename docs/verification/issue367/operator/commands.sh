#!/usr/bin/env bash
# PROPOSED. Source from repo root in a private Bash shell. Run commented calls one at a time.
# Merge order and Update branch checks are in RUNBOOK.md. No launch on source.
set +x
export PYTHONPATH="$PWD/src"
K=scripts/mixture367
POOLS=${POOLS:-$PWD/outputs/issue367-pilot/s1}
WORK=${WORK:-$PWD/outputs/issue367-review}
TABLES=${TABLES:-$PWD/outputs/tabarena-v01}
ARMS=(native history nine-wide equal-weight)
paid() { [[ ${I_APPROVED_PAID_RUN:-} == yes ]] || { echo "Paid approval required" >&2; return 1; }; "$@"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
pin() { python -c 'import json,sys; print(json.load(open("docs/verification/issue367/assembly/supply/pins.json"))[sys.argv[1]])' "$1"; }
# Verify MEASURED publications and packing audits. Expect eight OK lines.
verify_inputs() {
  local arm
  for arm in "${ARMS[@]}"; do
    printf '%s  %s\n' "$(pin "$arm")" "$POOLS/$arm/pool/published.json" | sha256sum -c - || return 1
  done
  (cd "$POOLS" && sha256sum -c - <<'HASHES'
37df1e85db634967a72e96e96c897ec85e8df8cd24afa94714791fcfbb3de921  native/audit/result.json
6e5ce00f69e0dd3d4af0052e3de4a09db16b1488934800aa7016809345ceb6f6  history/audit/result.json
3a194d88e266c96ec0fbc9e16a104ed8f923b400d1ae3f247b60dc000db3537f  nine-wide/audit/result.json
1546a99c2fc3607df076f9d9de71cf887f5922e269a82e289298d648b292a729  equal-weight/audit/result.json
HASHES
  )
}
# Check local files and create a fresh evidence root.
# verify_inputs && mkdir -p "$WORK"
# Repack native on CPU. Expect PACKED and silent byte equality.
# python "$K/pilot.py" --pool "$POOLS/native/pool" --sha256 "$(pin native)" --out "$WORK/native-audit" && cmp "$WORK/native-audit/result.json" "$POOLS/native/audit/result.json"
# Preview the panel and native probe. Expect 48 IDs and a MODELED cost under USD 2.
# python scripts/stage_tabarena_panel.py --out "$TABLES" --dry-run
# python "$K/modal_probe.py" --dry-run
# Piotr only. Fetch two small tables locally, then all 48. Expect verified Parquet files.
# python scripts/stage_tabarena_panel.py --out "$TABLES" --only 46913,46954 --skip-upload
# python scripts/stage_tabarena_panel.py --out "$TABLES" --skip-upload
# Set the workspace budget first. Create the environment once as admin.
# paid modal environment create r0-367
# Create the service user privately. Credentials display once. Never log them.
# paid modal workspace service-users create r0-367-run --expires-in 604800
# Restrict the role to this environment. Then switch to service credentials.
# paid modal workspace service-users set-role r0-367-run r0-367 contributor
# Start the CPU drill. Expect a sleep message.
# paid modal run -e r0-367 scripts/modal_brakes/brake_test.py
# In another prepared shell find the drill's APP_ID, stop it and check it stopped.
# modal app list -e r0-367
# paid modal app stop "${APP_ID:?verify drill ID}" -y -e r0-367
# modal app list -e r0-367
# Upload the panel. Require all hashes to round-trip.
# paid python scripts/stage_tabarena_panel.py --out "$TABLES"

# PROPOSED default reads back metadata and up to 100 payloads. Append --verify full for all.
# Execute shows Hashing, Upload and Verify. Wait for VERIFIED before training.
pool() { python "$K/upload_pool.py" --arm "$1" --pool "$2/$1/pool" "${@:3}"; }
# Inspect the native manifest, then publish only that pool.
# pool native "$POOLS" --dry-run
# paid pool native "$POOLS" --execute
# Prompt for actual cumulative USD before each submission. Expect logs and measurement.json.
submit() {
  local arm=$1 base=$2 out=$3 spent audit=$2/$1/audit/result.json
  read -rp "Cumulative USD spent so far: " spent || return 1
  paid python "$K/modal_probe.py" --arm "$arm" --pool "$base/$arm/pool" --audit "$audit" \
    --audit-sha256 "$(sha "$audit")" --spent-usd "$spent" --out "$out" --execute-paid-run "${@:4}"
}
# Run only the approved native timing probe. Expect mfu.jsonl and the pilot records.
# paid submit native "$POOLS" "$WORK/probe"
# Read gates. Stop for any failure. The MFU waiver applies to #367 only.
# python "$K/read_probe_gate.py" "$WORK/probe/measurement.json"

# Record provider costs, then bind attempt logs, pool evidence and final scores.
record_cost() {
  local phase=$1 arm=$2 base=$3 out=$4 amount hourly source extra rates=()
  read -rp "Observed USD for this run including retries: " amount || return 1
  if [[ $phase == probe ]]; then
    read -rp "USD/hour: " hourly && read -rp "Rate source: " source && read -rp "Extra USD per run: " extra || return 1
    rates=(--usd-per-hour "$hourly" --rate-source "$source" --extra-usd-per-run "$extra")
  fi
  python "$K/operator_receipt.py" "$out/measurement.json" --observed-usd "$amount" "${rates[@]}" --out "$out/receipt.json" &&
  python "$K/operator_packet.py" --phase "$phase" --arm "$arm" --pools "$base" --root "$WORK"
}
# Expect a new decision report. Inspect it before continuing.
decide() { python "$K/decide.py" "$WORK/$1.json" --out "$WORK/$1-result.json" && cat "$WORK/$1-result.json"; }
# Enter actual costs and price four runs. Require PRICED and separate arm approval.
# record_cost probe native "$POOLS" "$WORK/probe" && decide probe
# Preview each remaining upload, then verify every round trip.
# for arm in history nine-wide equal-weight; do pool "$arm" "$POOLS" --dry-run || break; done
# for arm in history nine-wide equal-weight; do paid pool "$arm" "$POOLS" --execute || break; done

# Score every checkpoint on local CPU. Expect four reports per arm.
score() {
  local arm=$1 out=$2 step paths
  for step in 625 1250 1875 2500; do
    paths=("$out"/training/checkpoints/step-"$(printf '%08d' "$step")"-*)
    [[ ${#paths[@]} == 1 && -d ${paths[0]} ]] || return 1
    python "$K/evaluate_arena.py" --tables "$TABLES" --arm "$arm" --device cpu \
      --checkpoint "${paths[0]}" --out "$out/score-$step.json" || return 1
  done
}
# One approved full run followed by local scoring and cost entry.
screen_arm() {
  local phase=$1 arm=$2 base=$3 out=$WORK/$1/$2
  [[ ${I_APPROVED_ARM_RUNS:-} == yes ]] || return 1
  paid submit "$arm" "$base" "$out" --full-run "${@:4}" &&
  score "$arm" "$out" && record_cost "$phase" "$arm" "$base" "$out"
}
# Execute individually. Expect 2,500 updates each. Stop on any error.
# paid screen_arm S1 native "$POOLS"
# paid screen_arm S1 history "$POOLS"
# paid screen_arm S1 nine-wide "$POOLS"
# paid screen_arm S1 equal-weight "$POOLS"
# Read SELECTED or HOLD. Continue only on S2_NEEDS_SECOND_OK and Piotr's separate OK.
# decide S1

# S2 only. Bind Piotr's approval to this screen and compare against both ceilings.
S2BASE=$WORK/tiebreak
approve_s2() {
  [[ ${I_APPROVED_S2:-} == yes ]] || return 1
  local reference limit
  read -rp "Piotr approval reference: " reference && read -rp "Approved S2 USD: " limit || return 1
  python "$K/modal_probe.py" --dry-run --full-run > "$WORK/full-plan.json" || return 1
  python - "$WORK" "$reference" "$limit" <<'PY'
import json,sys
from decimal import Decimal
from pathlib import Path
w=Path(sys.argv[1])
r=json.loads((w/'S1-result.json').read_bytes())
limit=Decimal(sys.argv[3])
lease=Decimal(json.loads((w/'full-plan.json').read_bytes())['modeled_usd'])
if r.get('reason')!='S2_NEEDS_SECOND_OK' or not sys.argv[2].strip():
    raise SystemExit('Missing tie or approval')
if not limit.is_finite() or not max(lease*len(r['s2_required']),Decimal(str(r['estimated_s2_usd']))) <= limit <= 65-Decimal(str(r['observed_screen_with_probe_usd'])):
    raise SystemExit('S2 outside approved budget')
approval=dict(by='Piotr',reference=sys.argv[2],screen_sha256=r['screen_sha256'],ceiling_usd=float(limit))
with (w/'approval.json').open('x') as out:
    json.dump(approval,out)
print(*r['s2_required'])
PY
}
# Print the exact tie list. Run the next steps once per printed arm.
# approve_s2
# Reuse the pinned source blocks. Prepare a fresh schedule and audit. Expect PACKED and a new SHA.
prepare_s2() {
  local arm=$1 dest=$S2BASE/$1 cap
  [[ ${I_APPROVED_S2:-} == yes && -f $WORK/approval.json ]] || return 1
  cap=$(python - "$WORK" "$POOLS" "$arm" "$dest" "$(pin "$arm")" <<'PY'
import hashlib,json,sys
from pathlib import Path
_,work,base,arm,dest,pin=sys.argv
if arm not in json.loads((Path(work)/'S1-result.json').read_bytes())['s2_required']:
    raise SystemExit('Outside tie band')
d=Path(base)/arm
raw=(d/'pool/published.json').read_bytes()
p=json.loads(raw)
plan=(d/'plan.json').read_bytes()
if hashlib.sha256(raw).hexdigest()!=pin or hashlib.sha256(plan).hexdigest()!=p['plan']:
    raise SystemExit('Source drift')
doc=json.loads(plan)
doc['seed']=36702
for b in doc['blocks']:
    b['path']=str((d/b['path']).resolve(strict=True))
Path(dest).mkdir(parents=True)
(Path(dest)/'plan.json').write_text(json.dumps(doc))
print(p['cap'])
PY
  ) || return 1
  python "$K/assemble.py" "$dest/plan.json" --plan-sha256 "$(sha "$dest/plan.json")" --storage-bytes "$cap" --out "$dest/pool" &&
  python "$K/pilot.py" --pool "$dest/pool" --sha256 "$(sha "$dest/pool/published.json")" --out "$dest/audit" &&
  sha256sum "$dest/pool/published.json"
}
# Enter a tied arm and review the new publication. Confirm its hash independently.
# read -rp "Tied arm: " arm && prepare_s2 "$arm" && read -rp "Approved publication SHA: " S2_PIN
# Upload only the reviewed S2 pool to the separate volume. Expect VERIFIED after the selected readback.
# paid pool "$arm" "$S2BASE" --s2 --s2-sha256 "$S2_PIN" --execute
# Run, score and record the tie-break. Repeat from the arm prompt for each remaining tied arm.
# paid screen_arm S2 "$arm" "$S2BASE" --s2 --s2-sha256 "$S2_PIN"
# Compare means and draw counts. Expect SELECTED or HOLD.
# decide S2
# After reconciling all evidence, revoke the service user as admin.
# paid modal workspace service-users delete r0-367-run
