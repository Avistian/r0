"""Prediction and training contracts for the frozen-stream architecture comparison."""

from pathlib import Path

import pytest
import torch

from r0.modules import model
from r0.modules.episodes import Feature, PredictorView, Row


def test_axial_reorders_attention_at_fixed_weights_without_cross_query_access() -> None:
    def build(axial: bool) -> model.TabICLv2:
        config = model.TabICLv2Config(
            "classification", "small", v2_layout=True, trunk="axial" if axial else "tabicl"
        )
        return model.TabICLv2(config, rng=torch.Generator().manual_seed(7))

    baseline, candidate = build(False), build(True)
    assert model.weight_fingerprint(baseline) == model.weight_fingerprint(candidate)
    x = torch.randn(2, 19, 7, generator=torch.Generator().manual_seed(8))
    y = torch.arange(16).remainder(3).repeat(2, 1)
    raw = candidate.forward_prepared_tables(x, y)
    assert not torch.allclose(raw, baseline.forward_prepared_tables(x, y))
    changed = x.clone()
    changed[0, 17:] = 99
    changed[1] = -9
    torch.testing.assert_close(raw[0, 0], candidate.forward_prepared_tables(changed, y)[0, 0])
    raw.square().mean().backward()  # pyright: ignore[reportUnknownMemberType]
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in candidate.parameters())


def test_latent_row_reads_every_feature_but_never_another_table() -> None:
    config = model.TabICLv2Config("regression", "cpu", v2_layout=True, trunk="latent-row")
    net = model.TabICLv2(config, rng=torch.Generator().manual_seed(7))
    x = torch.randn(2, 19, 37, generator=torch.Generator().manual_seed(9), requires_grad=True)
    y = torch.arange(16).float().repeat(2, 1)
    raw = net.forward_prepared_tables(x, y, schedule=model.TableSchedule(5, 6, packed=True))
    assert raw.shape == (2, 3, 999)
    derivative = torch.autograd.grad(raw[0, 0].mean(), x)[0]
    assert derivative[0, 16].ne(0).all()
    assert derivative[1].eq(0).all()
    assert derivative[0, 17:].eq(0).all()
    torch.testing.assert_close(raw, net.forward_prepared_tables(x, y), atol=1e-5, rtol=1e-4)


def test_induced_context_reads_all_labeled_rows_and_isolates_query_states() -> None:
    config = model.TabICLv2Config("classification", "cpu", v2_layout=True, trunk="induced-icl")
    net = model.TabICLv2(config, rng=torch.Generator().manual_seed(7))
    rng = torch.Generator().manual_seed(21)
    x = torch.randn(1, 41, 5, generator=rng, requires_grad=True)
    y = torch.randint(0, 3, (1, 35), generator=rng)
    schedule = model.TableSchedule(3, 7, recompute=False, compact_queries=True)
    raw = net.forward_prepared_tables(x, y, schedule=schedule)
    assert raw.shape == (1, 6, 10)
    grad = torch.autograd.grad(raw[0, 0, 0], x)[0]
    assert grad[0, :35].abs().sum(dim=-1).gt(0).all()
    assert grad[0, 36:].eq(0).all()
    reorder = torch.randperm(35, generator=rng)
    mixed = torch.cat((x[:, reorder], x[:, 35:]), 1)
    replay = net.forward_prepared_tables(mixed, y[:, reorder])
    torch.testing.assert_close(raw, replay, atol=1e-5, rtol=1e-4)
    assert not torch.allclose(raw, net.forward_prepared_tables(mixed, y))


def test_rank_inputs_replay_predictor_views_and_preserve_every_trunk_on_disk(
    tmp_path: Path,
) -> None:
    view = PredictorView(
        "binary",
        (Feature("city", "categorical"), Feature("x", "continuous")),
        tuple(Row(str(i), ("A" if i % 2 else "B", float(i))) for i in range(13)),
        tuple("x" if i % 3 else "y" for i in range(13)),
        (Row("u", ("C", 0.1)), Row("v", (None, 0.2))),
        ("y", "x"),
        "fixture",
    )
    for trunk in ("tabicl", "axial", "latent-row", "induced-icl"):
        config = model.TabICLv2Config("classification", "cpu", v2_layout=True, trunk=trunk)
        net = model.TabICLv2(config, rng=torch.Generator().manual_seed(7))
        packed = model.pack(view, net.packing, torch.device("cpu"))
        raw = net.forward_prepared_tables(
            model.rank_values(packed)[None],
            packed.targets[None],
            schedule=model.TableSchedule(2, 8, packed=True, pooled=True, compact_queries=True),
        )
        file = tmp_path / (trunk + ".npz")
        model.save_tabicl(net, file)
        restored = model.load_tabicl(file)
        assert restored.config == config
        torch.testing.assert_close(restored(view).raw, raw[0], atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(net.forward_tables([view])[0].raw, raw[0], atol=2e-6, rtol=2e-5)


def test_axial_artifact_cannot_be_relabelled_as_the_sequential_control(tmp_path: Path) -> None:
    import json

    import numpy as np

    config = model.TabICLv2Config("classification", "cpu", v2_layout=True, trunk="axial")
    net = model.TabICLv2(config, rng=torch.Generator().manual_seed(7))
    path = tmp_path / "axial.npz"
    model.save_tabicl(net, path)
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata"].item()))  # pyright: ignore[reportUnknownMemberType]
        meta["config"]["trunk"] = "tabicl"
        np.savez(
            tmp_path / "changed.npz",
            metadata=json.dumps(meta),
            **{k: archive[k] for k in archive.files if k != "metadata"},
        )
    with pytest.raises(ValueError, match="TabICLv2"):
        model.load_tabicl(tmp_path / "changed.npz")


def test_all_arms_can_optimize_both_tasks_with_the_guarded_precision_policy() -> None:
    for trunk in ("tabicl", "axial", "latent-row", "induced-icl"):
        for classification in (True, False):
            cfg = model.TabICLv2Config(
                "classification" if classification else "regression",
                "small" if trunk == "axial" else "cpu",
                v2_layout=True,
                trunk=trunk,
            )
            net = model.TabICLv2(cfg, rng=torch.Generator().manual_seed(7))
            net.use_fp32_query_scaling()
            rng = torch.Generator().manual_seed(101)
            features = torch.randn(1, 24, 5, generator=rng)
            y = torch.arange(24).remainder(2)[None] if classification else features[:, :, 0]
            optimizer = torch.optim.AdamW(net.parameters(), lr=0.0003)
            scales: list[torch.dtype] = []

            def record(
                _module: torch.nn.Module,
                _args: object,
                result: torch.Tensor,
                seen: list[torch.dtype] = scales,
            ) -> None:
                seen.append(result.dtype)

            for layer in net.modules():
                if isinstance(layer, model.QueryScale):
                    layer.base.register_forward_hook(record)
                    layer.gate.register_forward_hook(record)
            losses: list[float] = []
            for _ in range(5):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    raw = net.forward_prepared_tables(
                        features,
                        y[:, :16],
                        schedule=model.TableSchedule(
                            6, 24, recompute=False, packed=True, pooled=True, compact_queries=True
                        ),
                    )
                assert raw.dtype == torch.float32
                if classification:
                    objective = torch.nn.functional.cross_entropy(raw[0], y[0, 16:])
                else:
                    objective = (raw - y[:, 16:, None]).abs().mean()
                objective.backward()  # pyright: ignore[reportUnknownMemberType]
                assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
                optimizer.step()  # pyright: ignore[reportUnknownMemberType]
                losses.append(float(objective.detach()))
            assert losses[-1] < losses[0]
            assert set(scales) == {torch.float32}


def test_one_column_row_pair_matches_control_including_cls_routing() -> None:
    # At depth one interleaved and sequential must be the same function.
    x = torch.randn(2, 19, 7, generator=torch.Generator().manual_seed(33))
    y = torch.arange(16).remainder(3).repeat(2, 1)
    results: list[torch.Tensor] = []
    for trunk in ("tabicl", "axial"):
        config = model.TabICLv2Config("classification", "cpu", v2_layout=True, trunk=trunk)
        net = model.TabICLv2(config, rng=torch.Generator().manual_seed(10))
        schedule = model.TableSchedule(
            3, 5, recompute=True, packed=True, pooled=True, compact_queries=True
        )
        results.append(net.forward_prepared_tables(x, y, schedule=schedule))
    torch.testing.assert_close(results[0], results[1])


def test_tiling_and_recomputation_match_independent_full_attention_gradients() -> None:
    x = torch.randn(2, 19, 7, generator=torch.Generator().manual_seed(33))
    y = torch.arange(16).remainder(3).repeat(2, 1)
    for trunk in ("tabicl", "axial", "latent-row", "induced-icl"):
        config = model.TabICLv2Config("classification", "small", v2_layout=True, trunk=trunk)
        net = model.TabICLv2(config, rng=torch.Generator().manual_seed(10))
        schedule = model.TableSchedule(
            4, 17, recompute=True, packed=True, pooled=True, compact_queries=True
        )
        tiled = net.forward_prepared_tables(x, y, schedule=schedule)
        full = torch.cat(
            [
                net.forward_prepared_tables(
                    x[i : i + 1], y[i : i + 1], schedule=model.TableSchedule(8, 24, recompute=False)
                )
                for i in range(len(x))
            ]
        )
        torch.testing.assert_close(tiled, full, atol=1e-5, rtol=1e-4)
        actual = torch.autograd.grad(tiled.square().mean(), list(net.parameters()))
        reference = torch.autograd.grad(full.square().mean(), list(net.parameters()))
        for a, b in zip(actual, reference, strict=True):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-4)


def test_extra_slots_preserve_the_rotated_cls_and_feature_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import Any

    from torch.nn import functional as functional

    actual: list[torch.Tensor] = []
    sdpa = functional.scaled_dot_product_attention

    def trace(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        if q.shape[0] == 19 and k.shape[-2] in (11, 23):
            actual.append(k.detach().clone())
        return sdpa(q, k, v, **kwargs)

    monkeypatch.setattr(functional, "scaled_dot_product_attention", trace)
    x = torch.randn(1, 19, 7, generator=torch.Generator().manual_seed(33))
    y = torch.arange(16).remainder(3)[None]
    for trunk in ("tabicl", "latent-row"):
        config = model.TabICLv2Config("classification", "cpu", v2_layout=True, trunk=trunk)
        net = model.TabICLv2(config, rng=torch.Generator().manual_seed(10))
        net.forward_prepared_tables(x, y, schedule=model.TableSchedule(8, 24, recompute=False))
    assert len(actual) == 2
    torch.testing.assert_close(actual[0][:, :, :4], actual[1][:, :, :4])
    torch.testing.assert_close(actual[0][:, :, 4:], actual[1][:, :, 16:])


@torch.inference_mode()
def test_query_count_duplication_and_extreme_distractors_cannot_change_a_prediction() -> None:
    rng = torch.Generator().manual_seed(598)
    c = 33
    support = torch.randn(1, c, 5, generator=rng)
    y = torch.arange(c).remainder(5)[None]
    queries = torch.randn(1, 257, 5, generator=rng)
    queries[:, 1::2] *= 100
    schedule = model.TableSchedule(
        4, 256, recompute=False, packed=True, pooled=True, compact_queries=True
    )
    for trunk in ("tabicl", "axial", "latent-row", "induced-icl"):
        cfg = model.TabICLv2Config("classification", "small", v2_layout=True, trunk=trunk)
        net = model.TabICLv2(cfg, rng=torch.Generator().manual_seed(17)).eval()
        single = net.forward_prepared_tables(torch.cat((support, queries[:, :1]), dim=1), y)
        for size in (255, 256, 257):
            query = queries[:, :size].clone()
            query[:, -1] = queries[:, 0]
            raw = net.forward_prepared_tables(
                torch.cat((support, query), dim=1), y, schedule=schedule
            )
            torch.testing.assert_close(raw[:, :1], single, atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(raw[:, -1:], single, atol=1e-5, rtol=1e-4)
            reverse = net.forward_prepared_tables(
                torch.cat((support.flip(1), query.flip(1)), dim=1), y.flip(1), schedule=schedule
            )
            torch.testing.assert_close(raw, reverse.flip(1), atol=1e-5, rtol=1e-4)
