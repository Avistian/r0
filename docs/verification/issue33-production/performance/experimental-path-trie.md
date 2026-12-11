# Operation-path trie

Candidate based on `8a84b549`, tested in an isolated checkout at unchanged dataset sizes, laws and validation. The user subsequently revised acceptance to better performance than the baseline, keeping subsecond generation as a stretch goal. The combined candidate was selected under that revised rule; see the [fourth-round measurements](round4/README.md). Those measurements do not isolate this trie change from the numeric-comparison changes.

`JointSamplingRecord` checks every event's contiguous operation ownership. Previously each transition created every closed tuple prefix and hashed every current tuple prefix. The candidate represents prefixes as trie nodes and marks the active suffix closed when leaving it. A transition into an already closed node raises the same reopening error. Complete event scanning and independent graph replay remain. Unusual path types fall back to the original validator; there is no persistent cache, sampled-law change or size restriction.

Public tests compare all 256 length-four paths drawn from four ancestor/sibling choices against an independent interval oracle: each operation prefix must own a contiguous interval of event positions. They also mutate an event after construction and exercise an exotic path. A profiled public constructor at 256 depth-four operations made 256 closed-prefix set updates before the change and zero afterward; this is call-count evidence, not elapsed speed evidence.

Validation command (shared environment explicitly selected):

```sh
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv PYTHONPATH=src \
python3 scripts/run_check.py pytest -q \
  tests/priors/test_joint_path_trie.py \
  tests/priors/test_joint_sampling.py \
  tests/priors/test_operation_event_cost.py
```

All 24 focused tests passed. RED/GREEN logs are local `/tmp/r0-trie-red.log` and `/tmp/r0-trie-green.log`. Combined measurements retain the modest primary improvement, mixed catalog results and failure to reach the subsecond goal.
