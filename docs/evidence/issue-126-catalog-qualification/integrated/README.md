# Final local integration qualification

Source: `278ce71de1a16110305f79d7e0e4cfce8b75b463`, the published PR345 source, including the notebook preparation and final UI notice.

`make check` passed with exit status 0. All static gates passed; the default suite completed with 4,107 passed, 1 skipped, 6 deselected and 1 warning in **280.13 seconds (4m40s)**. See [the complete log](make-check.log). The exhaustive suite remains separate. Training/evaluation smoke commands remain unimplemented; no pass is claimed.

Independent packet inspection verified all 64 case-chunk SHA256 hashes, exact ordering of the 684 cases, and agreement with the published status counts. All 1,950 retained artifact byte lengths and SHA256 hashes matched their case receipts. These checks verify retained evidence custody; they do not rerun generation or establish mathematical correctness.

The catalog retains its actual per-case source revisions. Its 656 generation/graph passes and 28 declared scalar-cap refusals are separate from the final-source test suite. Browser workflows retain their own source revisions and limitations in the parent packet. Hosted Colab interaction, Drive resume and hosted CPU/GPU agreement remain **NOT_RUN**. Downstream training benefit is unmeasured.
