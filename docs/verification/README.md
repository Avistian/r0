# Committed verification summaries

`docs/verification/` holds compact, committed summaries of verification runs. A
reviewer can open them from the pull request without the author's machine. Link them
from the PR template's verification table.

`docs/evidence/` holds raw logs, receipts, screenshots and run outputs. It is
gitignored, so a fresh clone cannot reproduce historical ignored logs, and a PR
cannot link to them as proof.

## Rules

- Commit aggregates, not per-draw or per-row dumps. Every committed text file must
  stay under the hook and CI caps: `scripts/check_file_tokens.py` rejects text files
  over 5000 tokens (`ceil(bytes / 4)`, about 20 KiB), and
  `scripts/check_artifact_sizes.py` rejects any index blob over 1 MiB. If a summary
  would be larger, shrink it or split it. Do not bypass the token check with a binary
  encoding.
- Each summary is written by a script, never by `make check` or pytest. Run the
  script, then commit its output. Tests read the committed file and compare it with a
  fresh run.
- `git_head` is the commit the run started from. The summary itself is committed on
  top, so `git_head` is normally the parent of the commit that adds it.

## Summaries

| File | Written by | Checked by |
| --- | --- | --- |
| `laws/network-beta-prior-v1.summary.json` | `scripts/write_verification_summary.py` | `tests/priors/test_verification_summaries.py` |
| `seed-atlas/summary.json` | `scripts/build_seed_atlas.py` (see `seed-atlas/README.md`) | `tests/generation/test_seed_atlas.py` (tiny runs) |
| [Issue 35 architecture screen](issue35/README.md) and [longer training](issue35/medium/README.md) | [Paired screen report](../../scripts/architecture35/report.py), [initial replay](issue35/reproduce.md) and [medium replay](issue35/longer-replay.md) | [Initial checks](../../tests/model/test_release35.py) and [duration checks](../../tests/model/test_duration35.py) |
| [Issue 35 follow-up at 15k](issue35/extended/README.md) | [Paired changes](../../scripts/architecture35/endpoints.py), [continuation replay](issue35/extension-replay.md) and [full review timing](issue35/review-timing.md) | [Release checks](../../tests/model/test_continuation_release35.py) and [course checks](../../tests/workflows/test_tabicl_course_architecture.py) |

The Beta summary re-runs every `docs/contracts/laws/network-beta-*.json` contract
(see `docs/contracts/README.md`) with the same checker as the contract tests:

```sh
python3 scripts/run_check.py python scripts/write_verification_summary.py
```

It refuses to overwrite a summary that lists a different contract set unless given
`--allow-contract-set-change`; say so in the commit message when you use it.
