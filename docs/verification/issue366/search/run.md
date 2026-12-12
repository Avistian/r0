# Reproduce the challenger search

Use the [offline setup](../run.md) with its pinned source, environment and
PYTHONHASHSEED. R denotes the original CPU packet with native addresses 0–3599,
anchor.jsonl and real.json. Use fresh scratch directories. All table generation
is synthetic. No network, hosted services or real labels are needed.

## Protocol

Discovery uses native addresses 0–2399 with one randomly assigned response
family per address and three noise/masking settings per family. That gives
7,200 evaluations, with paired settings on each address. Native regression in
the graph branch is unchanged across settings. Addresses 2400–3599 supply the
discovery anchor. The first 8,192 combinations used six non-core branches
and 0% or 50–60% graph response. The first matched validation panel used
3600–4799 for the anchor, 4800–5999 for baseline and 6000–7199 for finalists
and paired native comparison. Both finalists missed classification coverage.
Compact had no hard regression cases.

The second search tested another 8,192 combinations on the original discovery
panel. It reduced masking and independent-factor weight and allocated 15–25%
native graph response in compact to recover hard regression. Diverse kept the
50–60% requirement. All four finalists were then compared using the same new
anchor 7200–8399, baseline 8400–9599 and paired addresses 9600–10799. Each
12-address stratum preserves task and requested width. The initial incomplete
read of the second bank was discarded and restarted from the complete bank.
No table was replaced on the basis of its score.

Every combination uses the measured [family panels](first/families.json).
Across six random subsamples of 200 classification and 100 regression accepted
draws, approximate candidate support with weighted prefixes of each family
panel, counting the union of covered anchor points. This discovery approximation
uses proposal weights for accepted shares. Final scoring uses actual accepted
shares. Rank by summed threshold shortfalls then minimum support margin plus
0.25 × outside-learnable mass minus 0.05 × seconds per proposal. Timings are
host-dependent. Reuse the committed recipe files for exact plan replay.
The final board uses its separate comparison fields as described
in the [leaderboard](README.md). Local real panels enter reporting only.

## CPU commands

```bash
set -eu
S=scripts/mixture366
D=docs/verification/issue366/search
A=$(mktemp -d)
B=$(mktemp -d)
C=$(mktemp -d)
python "$S/check_search.py"
python "$S/screen.py" "$R" discovery "$A/discovery.jsonl"
cp "$A/discovery.jsonl" "$B/"
cp "$A/discovery.jsonl" "$C/"
python "$S/optimize.py" "$A/discovery.jsonl" "$R/anchor.jsonl" "$A/plans"
python "$S/optimize.py" "$B/discovery.jsonl" "$R/anchor.jsonl" "$B/plans" --narrowed
python "$S/upstream.py" "$UP" "$A/native" --start 3600 --count 3600 --workers 8
python "$S/upstream.py" "$UP" "$B/native" --start 7200 --count 3600 --workers 8
ln -s "$B/native" "$C/native"
ln -s "$A/plans" "$C/plans"
for p in anchor baseline paired; do
  python "$S/screen.py" "$A" "$p" "$A/$p.jsonl"
  python "$S/screen.py" "$B" "$p" "$B/$p.jsonl" --offset 3600
  cp "$B/$p.jsonl" "$C/"
done
for p in diverse compact; do
  python "$S/screen.py" "$A" "$A/plans/$p.json" "$A/$p.jsonl"
  python "$S/screen.py" "$B" "$B/plans/$p.json" "$B/$p.jsonl" --offset 3600
  python "$S/screen.py" "$C" "$C/plans/$p.json" "$C/$p.jsonl" --offset 3600
done
python "$S/confirm.py" "$A" "$R/real.json" "$A/first"
python "$S/confirm.py" "$B" "$R/real.json" "$B/narrow"
python "$S/confirm.py" "$C" "$R/real.json" "$B/repeat" --repeat-offset 3600
for p in diverse compact; do
  cp "$A/plans/$p.json" "$A/first/"
  cp "$A/plans/$p.json" "$B/repeat/"
  cp "$B/plans/$p.json" "$B/narrow/"
done
python "$S/leaderboard.py" "$A/history" "$A/first"
python "$S/leaderboard.py" "$B/current" "$B/repeat" "$B/narrow"
python "$S/sensitivity.py" "$B" "$R/real.json" > "$B/current/sensitivity.json"
```

For the recorded leader the replay root is B. Use C if the first-round
challenger wins a new comparison. The script checks both the exact receipt
file and each raw input. Recomputed timing bytes produce different receipt
hashes, so verify a fresh ledger against its own generated board.

```bash
python "$S/replay_best.py" "$B" "$B/current"
```

To reconstruct just the published board from a fresh clone use

```bash
python scripts/mixture366/leaderboard.py /tmp/new-366-board \
    docs/verification/issue366/search/repeat docs/verification/issue366/search/narrow
```

Reproduce the supplemental, post-selection probe comparison on the common panel.

```bash
python "$S/behavior.py" "$B" "$C" > "$B/current/behavior.json"
```
