# Typed populations consume uniforms only for stochastic emissions

The typed actual-population extraction in PR232/234 owns an emission path separate
from ordinary converted tasks. It previously used the converter's `stochastic`
property, which identifies softmax geometry, to decide whether to draw an emission
uniform. A deterministic softmax argmax converter still has that geometry but
must not receive a uniform.

This preparatory change introduces `uses_uniforms` and uses it in the extracted
typed materializer. All converter versions constructible before the Kumo argmax
binding behave identically. The new property uses the same explicit version
condition as that binding, so the two PRs combine without a hidden runtime patch.
The ordinary converted and continuation paths are updated by the gate PR.

The retained combined-head RED failed during actual typed construction because
argmax received a uniform. After this one-condition change, eight fixed actual
typed populations passed, including active argmax captures. Their captured
categories equal the literal argmax of retained scores; active converters retain
no emission uniforms; exact decoder replay passes. The
[report](examples/typed-uniform-contract/report.json) records original scores,
categories and seeds. This is finite first-population evidence, not exhaustive
I2/Kumo or all later-population qualification.

```sh
# Requires both the Kumo gate binding and the typed extraction.
python3 scripts/run_check.py python scripts/inspect_kumo_typed_uniforms.py
```

The standalone branch also passes 23 existing typed-batch/I2 lifecycle cases,
which verify compatibility before the new converter version is enabled.
