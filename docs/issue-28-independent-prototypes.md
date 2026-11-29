# Independent categorical prototypes

`PrototypeConverterPrior` selects `prototype_embed`: nearest Euclidean center
assigns the category, and a separately sampled embedding supplies the state
received by descendant mechanisms. Center and embedding matrices have the same
category count and configured width. The width is independent of the count.
Equal distances select the first category. Duplicate centers are allowed.

The two matrices consume separate retained raw draws. Each independently supports
normal, uniform, Laplace or Student-t vectors, with explicit mean and scale.
These distribution choices are r0 extensions; this implementation does not claim
an exact reproduction of an unspecified paper sampling distribution. Zero scale
is allowed and still consumes the declared draw. Nonfinite outcomes fail without
clipping or retry. Transactional public construction restores all caller streams
on failure.

The existing converter prior and its seven modes retain their schemas and
semantics. The new prior is a separate versioned record. Calibration rows remain
in the construction receipt for input custody, but do not select or fit these
centers or embeddings. Changing only those rows leaves both matrices unchanged.

The prior composes with converted graphs, Gamma-sampled category counts and typed
topologies. Recipe decoding replays construction and rejects changed embeddings.
Capture-only interventions preserve the original downstream state; interventions
at representation and capture replace it with the forced category's embedding.

## Verification status

`tests/priors/test_prototype_converter.py` covers independent NumPy draw oracles
for all four distributions and five engines, literal nearest-center decisions,
embedding-based linear outputs, intervention locations, complete batch replay,
tampered embeddings, rollback after both real vector draws, Gamma graph archive
reopening and generation traces, and typed-topology replay with width exceeding
category count. The focused 24 cases pass. Eighty existing converter and Gamma
regression cases also pass. Full-suite verification of this change is pending;
these results do not establish campaign diversity or 100M-task throughput.

## Local CLI pilot and compatibility

`configs/generation/independent-prototypes-cpu.json` combines Gamma counts with
independent vectors and fresh per-task construction. Run:

```sh
r0 generate --config configs/generation/independent-prototypes-cpu.json --out prototypes
```

Repeating the same command resumes the output directory. The local two-task
pilot completed without failures; resume generated zero additional tasks.
Both archives retained identical SHA-256 hashes and exactly replayed inputs,
targets, scores and context/query indices. Their construction snapshots differ.
This tiny pilot validates persistence, not diversity or production throughput.

Complete batch-fit record hashes for all seven existing converter modes match
the immutable pre-change commit `6cdd80676a08dc7ae796b2f7983ee51b79b9ae19`.
Evidence remains ignored under `docs/evidence/issue-28-independent-prototypes/`.
