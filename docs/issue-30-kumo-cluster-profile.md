# Kumo cluster norm and log-width profile

The [Kumo appendix A.1](https://arxiv.org/html/2611.23001v1#A1) restricts cluster
distances to L1 or L2 and samples the spread of log widths. The older `em` catalog
samples a continuous distance exponent between 1 and 4. These are distinct laws.

`KumoClusterSpec(distance_p, spread_low, spread_high, distance_q).token()` supplies
a versioned token for the existing `JointFunctionPrior` catalog. The caller must
choose L1 or L2, an explicit bounded interval for the log-width spread, and the
assignment penalty exponent q. The spread is independently uniform on that
interval for each function; each cluster width is `exp(spread * Gaussian)` using
the retained existing raw Gaussian vector. Equal bounds support a fixed spread,
including the historical 0.1 comparison. The profile admits spreads in [0,10] and
q in [1,2], with overflow refused without retries.

```python
from r0.modules import priors as p

catalog = ",".join(p.KumoClusterSpec(norm, 0.2, 0.8, 2.0).token() for norm in (1, 2))
functions = p.JointFunctionPrior(functions=catalog)
```

The existing categorical policy chooses catalog slots; a caller can use the
Dirichlet catalog policy from PR246 for table-level shared preferences. A mixed
`kumo-prod` catalog inherits these declared cluster tokens for product children.
Legacy `prod` children and catalogs without new tokens remain unchanged. The
encoded token avoids adding empty fields to old serialized requests. Parameters,
selected slot and named decisions remain bound during plan and graph decoding.

The L1/L2 restriction and variable spread are disclosed. Their mixture weights,
spread distribution/range and full Kumo joint law are not established here.
Uniform[0.2,0.8], q=2, base component-count/center/matrix construction and the
four-table profile are explicit r0 choices, not source-equivalent defaults.

The [public config](../configs/generation/kumo-clusters-cpu.json) constructs four
fresh tasks with both norms. The [summary](examples/kumo-clusters/summary.json)
and per-task files retain actual frozen kernels, literal independent NumPy
queries/outputs and errors. Twelve kernel checks have maximum absolute error
1.57e-16; saved/online values, targets and records agree exactly, archive decoding
passes and resume attempts zero new tasks. No training was run. Three initial
public tests failed on the missing interface; thirty new/legacy checks then
passed, including raw EM oracles, malformed profiles and mixed-product custody.

```sh
python3 scripts/run_check.py python scripts/kumo_cluster_walkthrough.py \
  --out /tmp/kumo-cluster-fresh
```
