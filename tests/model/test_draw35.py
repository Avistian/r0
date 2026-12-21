"""Independent accounting for the continuation inputs. Never reads a private table."""

from importlib import import_module

import pytest

pytestmark = pytest.mark.usefixtures("architecture35_scripts")


def test_binary_receipts_charge_every_failed_attempt_and_exhausted_slot() -> None:
    draw = import_module("architecture35.draw")
    partitions = [dict(accepted=len(range(i, 3008, 11)), lost_width=4) for i in range(11)]
    rows = [
        dict(
            source=f"{i:064x}",
            measured=f"{200 + i:064x}",
            counts=partitions[i],
        )
        for i in range(11)
    ]
    partitions[0].update(accepted=273, lost_width=132)
    counts = dict(accepted=3007, lost_width=172)
    assert draw.binary(rows, counts) == dict(
        requests=3008, accepted=3007, exhausted=1, attempts=3179, refused=172
    )
    with pytest.raises(ValueError, match="attempts"):
        draw.binary(rows, dict(accepted=3007, lost_width=171))
    with pytest.raises(ValueError, match="partition"):
        draw.binary([rows[1], *rows[1:]], counts)
    partitions[0]["lost_width"] = 127
    with pytest.raises(ValueError, match="attempts"):
        draw.binary(rows, dict(accepted=3007, lost_width=167))


def test_unique_inputs_are_distinct_from_repeated_queries() -> None:
    draw = import_module("architecture35.draw")
    probe = import_module("graph_supply.fixed_probe")
    counts = [20000] * 3
    record = dict(
        parent=dict(
            views=40000, unique=[40000] * 3, queries=10240000, matches=179966, all_match=12
        ),
        new=dict(views=20000, unique=counts, queries=5120000, matches=257, all_match=1),
        validation=dict(views=96, unique=[96] * 3, queries=24576, matches=3458, all_match=3),
        fixed_probe=dict(unique=256, panel=probe.SEAL),
    )
    assert draw.content(record) == pytest.approx(257 / 5120000)
    counts[2] -= 1
    with pytest.raises(ValueError, match="views"):
        draw.content(record)
    counts[2] += 1
    record["new"]["all_match"] = 2
    with pytest.raises(ValueError, match="matches"):
        draw.content(record)
    record["new"]["all_match"] = 1
    record["fixed_probe"]["unique"] = 255
    with pytest.raises(ValueError, match="probe"):
        draw.content(record)
