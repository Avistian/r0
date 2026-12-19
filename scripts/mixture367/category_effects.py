"""Fresh synthetic tables with a nominal cause and random category-specific effects."""

import numpy as np

from r0.modules.episodes import Feature, PredictorView, Row


def draw(seed, *, context=128, queries=32):
    """Use independent parameter, context and query streams. All outcomes are synthetic."""
    if type(seed) is not int or seed < 0 or not 32 <= context <= 3072 or not 1 <= queries <= 1024:
        raise ValueError("invalid nominal prior request")
    parameters, train, test = np.random.SeedSequence([36704, seed]).spawn(3)
    rng = np.random.default_rng(parameters)
    levels = int(rng.choice((3, 4, 5, 8, 12, 16, 24, 32, 64)))
    width = int(rng.choice((2, 4, 8, 12, 16)))
    classes = int(rng.choice((0, 2, 2, 2, 3, 4)))
    main = rng.normal(size=levels)
    main = (main - main.mean()) / main.std()
    interaction = rng.normal(size=levels) * rng.choice((0.0, 0.25, 0.75))
    intercept = rng.uniform(-0.25, 0.25)
    sigma = rng.uniform(0.01, 0.2)
    order = rng.permutation(width)
    names = [f"v{n}" for n in rng.permutation(levels)]
    probabilities = rng.dirichlet(np.full(levels, rng.choice((0.7, 4.0, 20.0))))
    missing = rng.choice((0.0, 0.0, 0.02, 0.1))
    kinds = ["categorical", "continuous"] + [
        "categorical" if rng.random() < 0.3 else "continuous" for _ in range(width - 2)
    ]
    features = tuple(Feature(str(j), kinds[i]) for j, i in enumerate(order))

    def sample(stream, n, prefix):
        random = np.random.default_rng(stream)
        level = random.choice(levels, size=n, p=probabilities)
        x = random.normal(size=(n, width))
        # Category occurs before the response. A new task has an independent
        # intercept and slope per level. Observation loss is independent of y.
        y = main[level] + (interaction[level] + intercept) * x[:, 1] + sigma * random.normal(size=n)
        cells = x.astype(object)
        cells[:, 0] = np.asarray(names)[level]
        for j in range(2, width):
            if kinds[j] == "categorical":
                cells[:, j] = random.choice(names, n)
        cells[random.random(cells.shape) < missing] = None
        rows = tuple(Row(f"{prefix}{i}", tuple(v)) for i, v in enumerate(cells[:, order].tolist()))
        return rows, y

    rows, y = sample(train, context, "c")
    future, z = sample(test, queries, "q")
    if classes:
        cuts = np.quantile(y, np.arange(1, classes) / classes)
        labels = tuple(map(str, np.searchsorted(cuts, y)))
        targets = tuple(map(str, np.searchsorted(cuts, z)))
        vocabulary = tuple(map(str, range(classes)))
    else:
        labels, targets = tuple(y.tolist()), tuple(z.tolist())
        vocabulary = ()
    task = "regression" if not classes else "binary" if classes == 2 else "multiclass"
    return PredictorView(
        task,
        features,
        rows,
        labels,
        future,
        vocabulary,
        "declared nominal prior" if classes else None,
    ), targets
