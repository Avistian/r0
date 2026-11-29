"""Source shape laws on independently addressed sequence and feature streams.

Pinned _dataset.py:191-280,593-685. Sequence draws retain source order internally;
separating shape/family/scalar streams is r0 RNG addressing, not source bit replay.
"""

import numpy as np

from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.tabicl_addressing import TabICLTaskAddress
from r0.modules.priors.lib.tabicl_shape_options import TabICLShapeOptions


def tabicl_shape_rng(options: TabICLShapeOptions, address: TabICLTaskAddress, role: str):
    if role not in ("sequence", "features"):
        raise ValueError("unknown shape stream role")
    batch, group, subgroup = address.coordinates
    owner = (
        (batch, group, subgroup)
        if role == "features"
        else (batch, group)
        if options.seq_len_per_gp
        else (batch,)
    )
    entropy = [0x53485045, 1, int(role == "features"), len(owner)]
    for value in (address.policy.seed, address.episode_seed, *owner):
        entropy.extend((value & 0xFFFFFFFF, value >> 32))
    return np.random.Generator(
        getattr(np.random, address.policy.engine)(np.random.SeedSequence(entropy))
    )


def _draw(ledger: RawDrawLedger, rng: np.random.Generator, role: str, high: int | None = None):
    return ledger.draw(
        rng,
        owner=("tabicl-shape",),
        role=role,
        distribution="random" if high is None else "integers",
        shape=(),
        parameters=() if high is None else (("high", high),),
    ).item()


def adjusted_feature_cap(rows: int, maximum: int) -> int:
    for upper, cap in (
        (10240, maximum),
        (20000, 80),
        (30000, 60),
        (40000, 40),
        (50000, 30),
        (60000, 20),
        (65000, 15),
    ):
        if rows <= upper:
            return min(cap, maximum)
    return 10  # Pinned source returns ten, even when the authored maximum is smaller.


def _log_size(low: int, high: int, u: float) -> int:
    return int(np.exp(np.log(low) + u * (np.log(high) - np.log(low))))


def sequence_values(options: TabICLShapeOptions, rng: np.random.Generator, ledger: RawDrawLedger):
    minimum = options.min_seq_len
    if minimum is None:
        rows = options.max_seq_len  # Source early return bypasses replay_small entirely.
    else:
        rows = (
            _log_size(minimum, options.max_seq_len, float(_draw(ledger, rng, "base-rows-log-u")))
            if options.log_seq_len
            else minimum
            + int(_draw(ledger, rng, "base-rows-integer", options.max_seq_len - minimum))
        )
        if options.replay_small:
            p = float(_draw(ledger, rng, "replay-selector"))
            if p < 0.05:
                rows = 200 + int(_draw(ledger, rng, "replay-small-integer", 800))
            elif p < 0.3:
                rows = _log_size(1000, 10000, float(_draw(ledger, rng, "replay-medium-log-u")))
    low, high = options.min_train_size, options.max_train_size
    train = (
        int(low) + int(_draw(ledger, rng, "train-integer", int(high - low)))
        if type(low) is int
        else int(rows * (low + float(_draw(ledger, rng, "train-fraction")) * (high - low)))
    )
    cap = (
        adjusted_feature_cap(rows, options.max_features)
        if options.seq_len_per_gp
        else options.max_features
    )
    k = options.seq_lens_multiple_of
    return (
        rows,
        train,
        k * round(rows / k) if k > 1 else rows,
        k * round(train / k) if k > 1 else train,
        cap,
    )


def feature_value(
    options: TabICLShapeOptions, maximum: int, rng: np.random.Generator, ledger: RawDrawLedger
):
    if maximum < options.min_features or options.log_n_features and maximum == options.min_features:
        raise ValueError("source adjusted feature interval is invalid; no clipping or retry")
    u = float(
        _draw(ledger, rng, "feature-log-u" if options.log_n_features else "feature-uniform-u")
    )
    return (
        _log_size(options.min_features, maximum, u)
        if options.log_n_features
        else round(options.min_features + u * (maximum - options.min_features))
    )


def sample_tabicl_shape(options: TabICLShapeOptions, address: TabICLTaskAddress):
    from r0.modules.priors.lib.tabicl_shape_records import (
        TabICLFeatureShape,
        TabICLSequenceShape,
        TabICLShapeRecord,
    )

    if type(options) is not TabICLShapeOptions or type(address) is not TabICLTaskAddress:
        raise ValueError("shape sampling requires exact options and address")
    options.__post_init__()
    address.policy.__post_init__()
    address.__post_init__()
    sequence_rng, feature_rng = (
        tabicl_shape_rng(options, address, role) for role in ("sequence", "features")
    )
    cap = options.raw_limits.state_bytes
    ledger = RawDrawLedger(limits=options.raw_limits)
    with ledger.transactions({"sequence": sequence_rng}) as (streams, capture):
        active = streams["sequence"]
        initial = snapshot_generator(active, byte_limit=cap)
        values = sequence_values(options, active, capture)
        sequence = TabICLSequenceShape(
            *values, initial, snapshot_generator(active, byte_limit=cap), capture.freeze()
        )
    ledger = RawDrawLedger(limits=options.raw_limits)
    with ledger.transactions({"features": feature_rng}) as (streams, capture):
        active = streams["features"]
        initial = snapshot_generator(active, byte_limit=cap)
        feature = feature_value(options, sequence.max_features, active, capture)
        subgroup = TabICLFeatureShape(
            feature, initial, snapshot_generator(active, byte_limit=cap), capture.freeze()
        )
    return TabICLShapeRecord(options, address, sequence, subgroup)
