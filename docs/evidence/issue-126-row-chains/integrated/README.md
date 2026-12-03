# Combined row-chain and matched-batch qualification

Source `7a0138e0126fd8eca35742070f4a52b13d0da786` integrates PR322, PR323
and PR325 with the prior through321 source, fast-suite selection and CI repairs.
The immutable published base is `review/explorer126-through325`.

- `make check`: all static gates passed; 4,106 tests passed, one skipped, six
  deselected, one warning, in 289.84 seconds (4m49s for tests).
- Focused batch interventions, row chains, traces and saved session controls:
  29 cases passed. These matrices remain available in the exhaustive suite.
- Fresh pointer/keyboard walkthrough: three chain steps, origin/current/current
  basis; 85 actual generation nodes; row order 9,2,9 retained; earlier clamp
  retained; invalid draft rollback; exact download; saved reopen/replay/reset;
  family-state control guards and zero JavaScript exceptions.
- The first static attempt rejected a Markdown example's formatting. That log
  is retained; formatting was corrected before the successful check.

The focused/browser source was `658d38b4255513d2b43edc6ea55cc3434935d797`;
the successful check head differs only by the Markdown formatting correction.
No production code changed between those runs.

This does not qualify subsequent sampler/UI/ancestry changes, all theoretical
compositions, hosted Colab or downstream training benefit. Prior smoke attempts
found training/evaluation CLI commands unimplemented; no smoke pass is claimed.
