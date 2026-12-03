# Population XGBoost chain construction

Publication parent: PR339, backend `8b92f38fee979e07037291322c2052e75ea9ce71`.

The public GraphConstruction regression covers two real sources: support-bound query37/41 and independent-ancestor query43/41 with original fit37/41. Both task-record extraction and two ordered policy construction steps retain the whole source. Initial bounds match actual generated fitted values; current bounds retain the earlier hard clamp. Strict recipe replay succeeds.

[Publication focused results](focused.txt): both cases pass. New cases remain exhaustive; no fast default expansion. The root's public Explorer workflow initially failed at task-record extraction because the fitted source stores task controls under its base; the adapter normalizes this without dropping the outer fitted source.

Mandatory commit hooks are required. Explorer controls/browser qualification are a separate PR. Combined integration `make check` remains pending; training/evaluation smoke targets remain unimplemented. No hosted execution or training-benefit claim.
