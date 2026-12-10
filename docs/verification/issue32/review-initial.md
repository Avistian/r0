# Initial independent review

Reviewed commit: `8e3ea4a90728c2d9e98236c8e9289cd4a7f99371`.
Both reviewers inspected source independently without executing tests or training.
These findings are retained as the initial result, not erased by later fixes.

## Standards

P1: checkpoint resume was not bound to the destination budget/run identity. A
same-limit unrelated run could supply its remaining allowance and have its run
record overwritten. This violated ADR 0014's stable identity/accounting contract
and the coding standard against overwriting run records.

Heuristics: duplicate frozen-profile configuration in CLI validation and execution;
duplicate process-tree RSS measurement in the CLI and budget module.

## Spec

P1: elapsed disconnected downtime was charged as execution instead of being
separated from unknown active consumption.

P1: reaching a resource deadline had no early cooperative checkpoint phase before
the hard kill.

P2: numerical-failure handling did not retain the failing task inputs/identities.

The reviewer found the specified per-seed improvements and separate medians
implemented correctly, with no material unrequested scope. GPU/Colab/Drive remained
unverified environment evidence rather than a source defect.

## Correction receipts

The public-boundary regression tests and retained RED logs reproduce the identity,
failing-input and startup-accounting defects. Corrected behavior uses a unique
budget identity, preserves immutable run identity, saves failed episodes, accounts
active execution with a bounded heartbeat lease, requests an orderly checkpoint,
and retains an outer hard supervisor deadline. A shared profile constructor and
resource-measurement function replace the duplicate definitions.
