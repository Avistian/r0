"""An admitted feature matrix must be unique before any update can see it."""

import hashlib
import struct
import sys
import time
from importlib import import_module
from multiprocessing import Pipe, get_context
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def modules(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return SimpleNamespace(
        unique=import_module("graph_supply.uniqueness"),
        variable=import_module("graph_supply.variable"),
        content=import_module("rehearsal.content"),
        pool=import_module("graph_supply.variable_pool"),
    )


def test_feature_claim_matches_the_original_shape_and_signed_zero_contract(modules: Any) -> None:
    x = np.arange(419 * 5, dtype=np.float32).reshape(419, 5)
    digest = hashlib.sha256(struct.pack("!II", 419, 5) + x.tobytes()).hexdigest()
    x[0, 0] = -0.0
    assert modules.unique.fingerprint(x) == digest
    assert np.signbit(x[0, 0])
    assert modules.unique.fingerprint(x.reshape(5, 419)) != digest
    assert modules.content.Unique().admit(x[None]) == [digest]


def test_two_candidate_claims_and_an_earlier_checkpoint_are_distinct(modules: Any) -> None:
    u = modules.unique
    past = "a" * 64
    pending = "b" * 64
    seen = modules.content.Unique([[past]])
    parent, child = Pipe()
    with parent, child, u.history(child, seen):
        claims = u.Claims(parent, time.monotonic() + 10, 1)
        assert not claims.try_claim(1, 0, past)
        assert claims.try_claim(1, 0, pending)
        assert not claims.try_claim(1, 1, pending)
        assert not claims.try_claim(2, 0, pending)
        # Reordering speculative answers for a single physical slot is valid.
        assert claims.try_claim(1, 0, pending)
        seen._insert([pending])
        claims.release(1)
        assert not claims.try_claim(3, 0, pending)
        assert seen.seen == {bytes.fromhex(k) for k in (past, pending)}
        with pytest.raises(ValueError, match="duplicate feature matrix"):
            seen._insert([pending])


def test_duplicate_is_a_visible_refusal_before_acceptance(
    modules: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    v = modules.variable
    outputs: list[Any] = []
    calls: list[Any] = []
    keys: set[str] = set()

    class Producer:
        def __call__(self, job: Any, width: int) -> Any:
            calls.append(job)
            val = int(len(calls) >= 3)
            return SimpleNamespace(values=np.full((job.rows, width), val, np.float32)), dict(
                **vars(job), width=width, status="accepted"
            )

        def close(self) -> None:
            pass

    def claim(slot: int, digest: str) -> bool:
        if digest in keys:
            return False
        keys.add(digest)
        return True

    def role(_slot: int) -> tuple[str, int, str]:
        return "typed", 2, "rare"

    monkeypatch.setattr(v.reuse, "Producer", Producer)
    tables = v.make(
        v.Group(419, 5, (2, 3)),
        count=200,
        offset=v.campaign.FIRST,
        emit=outputs.append,
        role=role,
        claim=claim,
    )
    assert [(r["slot"], r["attempt"], r["status"]) for r in outputs] == [
        (2, 0, "accepted"),
        (3, 0, "refused"),
        (3, 1, "accepted"),
    ]
    assert outputs[1]["reason"] == "duplicate_feature_matrix"
    assert outputs[1]["feature_key"] == outputs[0]["feature_key"]
    assert isinstance(calls[1], v.plan.Sibling)
    assert not hasattr(calls[2], "origin")
    assert calls[2].address == calls[1].address + 1
    assert all(
        r["group"] == "typed" and r["balance"] == "rare" and r["classes"] == 2 for r in outputs
    )
    assert len(modules.content.Unique().admit(np.stack([s.values for s in tables]))) == 2


def test_wrong_prior_count_and_corrupt_page_fail_closed(modules: Any) -> None:
    u = modules.unique
    seen = modules.content.Unique()
    parent, child = Pipe()
    with parent, child, u.history(child, seen), pytest.raises(ValueError, match="history"):
        u.Claims(parent, time.monotonic() + 10, 2)
    x = np.zeros((2, 128, 5), np.float32)
    x[0, 0, 1] = 1
    keys = [u.fingerprint(t) for t in x]
    with pytest.raises(ValueError, match="claim"):
        seen.admit(x, claims=keys[::-1])
    assert not seen.seen
    with pytest.raises(ValueError, match="duplicate feature matrix"):
        seen.admit(x[[0, 0]], claims=keys[:1] * 2)
    assert not seen.seen


@pytest.mark.parametrize("speculative", [False, True])
def test_repeated_features_get_the_next_address_inside_the_live_farm(
    modules: Any, monkeypatch: pytest.MonkeyPatch, speculative: bool
) -> None:
    pool = modules.pool
    v = modules.variable
    u = modules.unique
    source = import_module("graph_supply.source")
    slot = next(
        i
        for i in range(200)
        if v.strata.role(i)[0] == ("equal" if speculative else "native") and v.strata.role(i)[1] > 2
    )
    group = v.Group(64, 32, (slot,))
    groups = [group] + [v.Group(64, 32, (i,)) for i in range(200) if i != slot]

    def series(_self: Any) -> list[Any]:
        return groups

    monkeypatch.setattr(pool.Rolling, "series", series)
    case = pool.Rolling(3, count=200, pages=2, lanes=3, offset=v.campaign.FIRST)
    address = v.issue(slot, 64, 200, case.offset, 0, None).address

    def produce(job: Any, *, width: int, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        fill = job.address - address if job.slot == slot else job.slot + 2
        dtype = np.int64 if job.classes else np.float32
        sample = source.Example(
            np.full((64, width), fill, np.float32),
            np.zeros(48, dtype),
            np.ones(16, dtype),
            0.0,
            1.0,
        )
        return sample, dict(**vars(job), width=width, status="accepted")

    monkeypatch.setattr(v.plan, "produce", produce)
    original = np.zeros((64, 32), np.float32)
    seen = modules.content.Unique([[u.fingerprint(original)]])

    gpu = import_module("graph_supply.variable_gpu")
    pinned = import_module("graph_supply.pinned")
    series_spec = pool.relay.Series((case,))
    notes: list[dict[str, Any]] = []
    deadline = time.monotonic() + 30
    query, reply = Pipe()
    parent, child = Pipe()

    def consume(fd: int) -> None:
        def receive(batch: Any, step: int, *, source: Any) -> dict[str, Any]:
            keys, _ = reader.pending.pop(source.gid)
            assert len(keys) == 1
            if source.gid == 0:
                assert source.addresses == (address + 1,)
                assert bool((batch.values == 1).all())
            return dict(
                classification=batch.classification,
                stepped=False,
                count=1,
                peak_gib=0,
                compact_log=True,
            )

        with (
            reply,
            child,
            u.history(reply, seen),
            modules.content.BoundedPages(
                case, fd, series=series_spec, unique=seen, claimed=True
            ) as reader,
        ):
            child.send(("ready", []))
            pinned.consume(
                len(groups),
                child,
                reader,
                pool.torch.device("cpu"),
                receive,
                groups=groups,
                ready_first=True,
                record_inputs=True,
                prepare=reader.prepare,
            )
            assert len(seen.seen) == 201
            assert not reader.pending

    with pool.backing(case) as f, parent, child, query, reply:
        learner = get_context("fork").Process(target=consume, args=(f.fileno(),))
        learner.start()
        child.close()
        reply.close()
        try:
            claims = u.Claims(query, deadline, 1)
            stats = gpu.serve(
                case,
                f.fileno(),
                parent,
                deadline,
                notes.append,
                series=series_spec,
                wait_for_device=True,
                claims=claims,
            )
            learner.join(timeout=5)
            assert learner.exitcode == 0
            assert stats["tables"] == 200
        finally:
            if learner.is_alive():
                learner.kill()
                learner.join()
    assert not claims.pages
    assert not claims.pending
    observed = [r for r in notes if r["section"] == "attempt" and r["slot"] == slot]
    assert [(r["address"], r["status"]) for r in observed] == [
        (address, "refused"),
        (address + 1, "accepted"),
    ]
    assert observed[0]["reason"] == "duplicate_feature_matrix"
    assert observed[1]["slot"] == observed[0]["slot"] == slot


def test_producer_copy_supports_strided_float32_and_multiple_row_chunks(modules: Any) -> None:
    raw = np.arange(2 * 8193 * 7, dtype=np.float32).reshape(8193, 14)
    x = raw[::-1, ::2]
    x[4096, 0] = -0.0
    expected = modules.content.Unique().admit(np.ascontiguousarray(x[None]))
    assert modules.unique.fingerprint(x) == expected[0]
    assert np.signbit(x[4096, 0])
    with pytest.raises(ValueError, match="feature matrix"):
        modules.unique.fingerprint(raw.astype(np.float64))


def test_feature_admission_is_required_only_for_the_metered_campaign(modules: Any) -> None:
    worker = import_module("rehearsal.worker")
    plan = import_module("pretrain.plan")
    campaign = dict(total=45000000, version=plan.VERSION)
    packet = dict(arm="pretrain", cores=64, campaign=campaign)
    assert not worker.distinct_admission({})
    assert not worker.distinct_admission(packet)
    assert worker.distinct_admission(dict(packet, policy=plan.METERED))
    with pytest.raises(ValueError, match="unexpected metered campaign"):
        worker.distinct_admission(dict(packet, policy="eager"))


def test_bad_history_responses_stop_before_issuing_pages(modules: Any) -> None:
    query, reply = Pipe()
    with query, reply:
        reply.send(("history", 0))
        guard = modules.unique.Claims(query, time.monotonic() + 3, 0)
        reply.send_bytes(b"0" * 33)
        with pytest.raises(ValueError, match="mismatched"):
            guard.try_claim(1, 2, "0" * 64)
        assert not guard.pending
        with pytest.raises(ValueError, match="unclaimed"):
            guard.verify(1, [dict(slot=2, feature_key="0" * 64)])
        with pytest.raises(ValueError, match="invalid feature claim"):
            guard.try_claim(1, 2, "a" * 30)
        with pytest.raises(TimeoutError, match="deadline"):
            modules.unique.Claims(query, time.monotonic() - 1, 0)
