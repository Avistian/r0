# Combined sampler, lessons and inspection qualification

Source `629130390f351218a5d62519cbd0ab6321bc6f80` passed `make check`:
all static gates and 4,107 default tests passed, with one skipped, six deselected
and one warning. Tests took 267.72 seconds (4m27s).

This includes PR326 sampled batch policies, PR327 upstream trace highlighting,
PR328 generated lessons and PR331 original-row network activation diagnostics.
Production `src/` is byte-identical to PR331 source commit `ef21ac68`.
The 52 focused network cases and activation browser packet are retained one level
up. The 22 sampler/lesson cases and fresh integrated lesson/ancestry browser
receipts are in `../../issue-126-learning-flows/integrated/`.

This does not qualify subsequent PR329/330 replay/settings fixes or PR332 batch
controls. Hosted CI and Colab remain separate; no training benefit is established.
Training/evaluation CLI smoke commands remain unimplemented as previously checked.
