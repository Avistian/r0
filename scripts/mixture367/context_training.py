"""A matched extra pass over the context-only #367 draw, using synthetic inputs only."""

import numpy as np

from . import training_windows

BATCH = 4
LENGTHS = {"fixed": (1, 1, 1, 1), "varied": (1, 1, 2, training_windows.COUNT)}


def draw(physical, policy, inputs: np.random.Generator, lengths: np.random.Generator):
    """The length stream cannot change table order, query partition or class mapping."""
    if policy not in LENGTHS:
        raise ValueError("unexpected context policy")
    block = LENGTHS[policy]
    if not physical or len(physical) % (BATCH * len(block)):
        raise ValueError("expected complete groups of four batches")
    order = inputs.permutation(len(physical))
    windows = inputs.integers(training_windows.COUNT, size=len(physical))
    counts = np.ones(len(physical) // BATCH, dtype=int)
    if policy == "varied":
        for batch in range(0, len(counts), len(block)):
            counts[batch : batch + len(block)] = lengths.permutation(block)
    return [
        dict(physical[j], window=int(windows[i]), context_windows=int(counts[i // BATCH]))
        for i, j in enumerate(order)
    ]


def labeled_positions(spec):
    block = LENGTHS[spec["context_policy"]]
    return spec["steps"] // len(block) * sum(block) * spec["batch"] * spec["context"]


LETTERS = {36701: "a", 36702: "b"}


def condition(seed, policy):
    return f"v2-context-{policy}-{LETTERS[seed]}"


CONDITIONS = {
    condition(seed, policy): (f"v2-search-repeat-{letter}", policy)
    for seed, letter in LETTERS.items()
    for policy in LENGTHS
}
# These four original audits include schedule, parent, ordered rows and view counts.
# Continuations append a checkpoint link but must preserve the complete original audit.
AUDITS = {
    "v2-context-fixed-a": "7b43965a387d11bda5f3f8c164dd1863f764d211306d69198db1af4538d72c97",
    "v2-context-varied-a": "73f007a9d790a54ec3e7cac4f642746ea4d5b45ca300bba1975732ac6ad83838",
    "v2-context-fixed-b": "6c7abd5fa72658f41d8675f1ed5d6ab4bb119b62340ad9161dd47d8def17f87c",
    "v2-context-varied-b": "f993c19392e6ed6b621dbe9101c2f4786fb5d35f4b48e1f4f8ec05c97edd87b2",
}

# The two completed synthetic runs are the only allowed starting points.
PINS = {
    36701: dict(
        queries="07a0e59f8e9437dc7ce8d9604552b7b3be5947a51571a66cf7fb01aa51a032b8",
        fixed_support="6980f6ed7fbf8caab26093a524ca5d243c4f4dd524d4642f60e2e2bd0afea8b6",
        varied_support="c2a1daf32a9b76a96105de084a67afc1867ebdafadebf54548d45176585872dc",
        settings="3daadca952bbfc32f13162f046cf875c439fd0713937149632345d5361a4dc0f",
        schedule="571b5e466967da6105689186d2e1c39073e9853a69da45b2a0f6c7476bd8361f",
        weights="fc8b2557710faefad0c16648baee8ec2d3a52dbe912d1636c663cc00d0b3acdd",
        classification="84ebba0b00735f5c4396ca4b072404a02b23d54d7dbbe5ceedf3403cb6707309",
        regression="0a880a6b66159326cc91bcd8b1b232b9c1775e55cf26e04b3d20ef24a617a6c9",
        fixed="726ef0351aaafcf747235d36a970d8caede53ef414434e905d40c9f237625f8b",
        varied="bce1e08c91a267ce2d45e6ef14a3f26c0a203ab78df6777a4a8980473192f88c",
    ),
    36702: dict(
        queries="906aa15973326b27b887f40b99ecb134390fa26be67b3ae5f11d8f28522f184f",
        fixed_support="792989960df13571c312c47895f6d300a841559356df978184c0c3339d0c076e",
        varied_support="bed0add2d68bfa14d6c1da04aa1a6913a4151a4d41faf29a515a47bfe165ed65",
        settings="20adf2f7a0d7b86e8ffe2a70fcc99b2111a7908a940812118587a296a59a5726",
        schedule="a234f6328dabc848bc14a3d4674d37049aceccfefd4e8b5835ded1189a6f853e",
        weights="42973ea14da5aa79916658f7503d2aa376aa9e7cd6cb657cbf5252f2a4aa00d9",
        classification="96244014cd2903f629fb7c627bf710092f1196577d6f9b22500306213f5895bb",
        regression="570335134bbfdc646abd265500272b8aefdf378be6212091312248707575c21c",
        fixed="277068144ecfc018538eb9ec06843e9c0572b17f563c23f9640f2913e99e6f62",
        varied="d57bf32983b482ba246502b6992188978e4190ae261750d486ae31787d25eabb",
    ),
}


def recipe(parent, policy):
    from .mixture_schedule import digest

    pin = PINS.get(parent.get("seed"))
    if not pin or digest(parent) != pin["settings"] or policy not in LENGTHS:
        raise ValueError("unexpected context training parent or policy")
    spec = dict(
        parent,
        lr=0.0001,
        steps=2500,
        interval=250,
        context_policy=policy,
        initial_fingerprint=pin["weights"],
    )
    del spec["segment_steps"]
    return spec


def parent_spec(spec):
    """Rebuild the previous recipe and verify every setting of the new one."""
    from .mixture_schedule import digest

    base = dict(spec, lr=0.0008, steps=10000, interval=500, segment_steps=5000)
    policy = base.pop("context_policy", None)
    base.pop("initial_fingerprint", None)
    if "training_bank" in spec:
        from . import replacement

        del base["training_bank"]
        base["graph_index"] = replacement.PARENT_INDEX
        expected = replacement.recipe(recipe(base, policy))
    else:
        expected = recipe(base, policy)
    if digest(expected) != digest(spec):
        raise ValueError("unexpected context training spec")
    return base


def draw_spec(spec):
    """Keep the original weights while binding the actual bank for this pass."""
    origin = parent_spec(spec)
    return dict(origin, graph_index=spec["graph_index"])


def binding(spec):
    """Return the input hashes for this study, independently of the weight parent."""
    seed, policy = spec["seed"], spec["context_policy"]
    if "training_bank" in spec:
        from . import replacement

        if spec["training_bank"] != replacement.TAG:
            raise ValueError("unknown context training bank")
        study = replacement
        return study.condition(seed, policy), study.PINS[seed], study.AUDITS, study.CONDITIONS
    return condition(seed, policy), PINS[seed], AUDITS, CONDITIONS


def redraw(original, base, spec):
    from .mixture_schedule import digest

    seed = spec["seed"]
    _, pin, _, _ = binding(spec)
    if digest(original) != pin["schedule"]:
        raise ValueError("different context training schedule")
    rows = training_windows.sources(original["training"], base)
    policy = spec["context_policy"]
    inputs = np.random.default_rng([36791, seed])
    lengths = np.random.default_rng([36792, seed])
    plan = dict(original, training=draw(rows, policy, inputs, lengths))
    if digest(plan) != pin[policy]:
        raise ValueError("different context training order or window sizes")
    return plan


def record(event, train, spec, net, attempt_metrics):
    from r0.modules import model

    event["context_rows"] = spec["context"] * sum(
        row["context_windows"] for row in train[: event["tables"]]
    )
    if not event["step"]:
        event["initial_fingerprint"] = model.weight_fingerprint(net)
        if event["initial_fingerprint"] != spec["initial_fingerprint"]:
            raise ValueError("different initial context weights")
        if "training_bank" in spec:
            from . import replacement

            replacement.check_initial(spec["seed"], event)
    if attempt_metrics is not None:
        event["attempt"] = attempt_metrics()


def initialize(net, spec, initial, *, resume):
    """Load only the selected per-seed weights. Make a new optimizer after this check."""
    from r0.modules import model

    from . import reference_resume, tabicl_specialists

    parent = parent_spec(spec)
    if resume != (initial is None):
        raise ValueError("the extra pass requires the selected parent only on a fresh start")
    if resume:
        return
    pin = PINS[spec["seed"]]
    if initial.is_symlink() or any(
        not (initial / f"{task}.npz").is_file()
        or reference_resume.digest(initial / f"{task}.npz") != pin[task]
        for task in ("classification", "regression")
    ):
        raise ValueError("unexpected context training parent export")
    previous = tabicl_specialists.load(initial, parent)
    if previous.config != net.config or model.weight_fingerprint(previous) != pin["weights"]:
        raise ValueError("different context training parent weights")
    net.load_state_dict(previous.state_dict())
    print(f"stage=training initial_fingerprint={pin['weights']} optimizer=fresh", flush=True)
