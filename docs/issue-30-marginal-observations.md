# Bounded and heavy-tailed observed features

[O’Prior §2.2](https://arxiv.org/html/2605.18971v1#S2.SS2) lists Pareto-like,
Beta, sigmoid and Kumaraswamy marginal transformations (`OP.observation.12`–`.14`
and `.19`). These explicit r0 equations implement selectable family variants;
the paper does not specify these links, defaults or the complete sampling law.
They are measurement stages, separate from latent structural functions.

| Stage | Declared equation and parameters | Input |
| --- | --- | --- |
| `sigmoid` | `sigmoid(slope*x + shift)`; defaults slope 1, shift 0 | Finite real values and finite computed logits |
| `beta-sample` | Draw Beta(`m*c`, `(1-m)*c`), where `m=sigmoid(slope*x+shift)` and concentration `c>0` defaults to 2 | Finite real values; both computed shapes must remain positive |
| `pareto-quantile` | Type-I Pareto inverse CDF: `scale*(1-u)**(-1/shape)`; positive shape/scale default to 2/1 | Probabilities `0 <= u < 1` |
| `kumaraswamy-cdf` | `1-(1-u**a)**b`; positive a/b default to 1/1 | Values `0 <= u <= 1` |

Beta is a stochastic conditional map: it retains association with the input
through its mean, with conditional variance `m*(1-m)/(c+1)`. It is not a Beta
inverse-CDF transform or a guarantee that the marginal mixture itself has one
Beta law. Zero slope removes this association. The other three stages consume
no random draws. Sigmoid uses stable log-space arithmetic and can produce exact
zero/one under finite floating-point saturation; those values remain valid.

The Kumaraswamy option is its **CDF**, not its inverse. Uniform input through
that CDF does not itself guarantee a Kumaraswamy-distributed output. Pareto's
name refers to an inverse CDF; its specified marginal law requires uniform input.
The existing empirical support-fitted uniform map provides an explicit finite
sample coupling, not exact independent uniforms. These distinctions remain
visible in the serialized stage names and controls.

No stage fits query statistics. For probability-domain stages, supply explicit
probabilities or precede them with support-only `QuantileColumnSpec` maps.
Out-of-domain values and nonfinite outputs fail; no implicit clipping or retries
are performed. Beta shape underflow or saturated means fail rather than silently
switching to a point mass. An explicit `clip` stage is available when clipping is
part of the intended recipe. Failures roll back all measurement-stage draws.

```sh
r0 generate --config configs/generation/marginal-observations-cpu.json --out marginal-run
r0 generate --config configs/generation/marginal-observations-cpu.json --out marginal-run
```

This example composes support-fitted uniform columns, all four maps and MCAR
masking. It explicitly clips Pareto input probabilities to `[0, 0.99]` because
query values beyond the support range can map to one. This is a bounded-tail
example, not an untruncated Pareto sample; removing that declared clip retains
the domain failure at one. Saved observation receipts bind source values, calibration rows,
parameters and RNG snapshots. Reload validates replay, and the second command
resumes without regenerating completed IDs. Source restoration preserves original
continuous inputs. These options broaden the generator; full hyperprior/campaign
coverage, scale qualification and downstream benefit remain unproven.
