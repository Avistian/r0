"""Compare fresh r0 parameters with an independent, randomly initialized TabICL 2.2.1 instance.

All parameter transfers go from the locally seeded model into a new reference instance.
This diagnostic does not read released weights, training pools or development datasets.
"""

import argparse
import importlib.metadata
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from r0.modules import model
from r0.modules.episodes import Feature, PredictorView, Row
from r0.modules.model.lib.preprocessing import pack


def example(regression, width, seed):
    rng = np.random.default_rng(seed)
    n = 21
    raw = rng.normal(size=(n + 8, width))
    rows = tuple(Row(str(i), tuple(v.tolist())) for i, v in enumerate(raw))
    features = tuple(Feature(f"x{j}", "continuous") for j in range(width))
    y = tuple(rng.normal(size=n).tolist()) if regression else tuple(str(i % 10) for i in range(n))
    return PredictorView(
        "regression" if regression else "multiclass",
        features,
        rows[:n],
        y,
        rows[n:],
        () if regression else tuple(map(str, range(10))),
        None if regression else "fixture",
    )


def upstream(config):
    from tabicl._model.tabicl import TabICL

    d, h, inds, col, row, icl = config.dimensions
    return TabICL(
        max_classes=0 if config.task == "regression" else 10,
        num_quantiles=999,
        embed_dim=d,
        col_num_blocks=col,
        col_nhead=h,
        col_num_inds=inds,
        col_affine=False,
        col_feature_group="same",
        col_feature_group_size=3,
        col_target_aware=True,
        col_ssmax="qassmax-mlp-elementwise",
        row_num_blocks=row,
        row_nhead=h,
        row_num_cls=4,
        row_rope_base=100000,
        row_rope_interleaved=False,
        icl_num_blocks=icl,
        icl_nhead=h,
        icl_ssmax="qassmax-mlp-elementwise",
        ff_factor=2,
        dropout=0.0,
        activation="gelu",
        norm_first=True,
        bias_free_ln=config.task == "regression",
        zero_init=False,
    ).train()


def translation(net):
    task = net.config.task
    names = {"row_interactor.cls_tokens": ["cls"]}
    local = dict(net.named_parameters())

    def match(a, b):
        for suffix in ("weight", "bias"):
            if f"{a}.{suffix}" in local:
                names[f"{b}.{suffix}"] = [f"{a}.{suffix}"]

    match("group", "col_embedder.in_linear")
    match(f"{task}.early", "col_embedder.y_encoder")
    match(f"{task}.late", "icl_predictor.y_encoder")
    match("row_norm", "row_interactor.out_ln")
    match("final_norm", "icl_predictor.ln")
    for j in [0, 2]:
        match(f"{task}.head.{j}", f"icl_predictor.decoder.{j}")

    def block(a, b):
        for x, y in (
            ("norm", "norm1"),
            ("ff.0", "norm2"),
            ("ff.1", "linear1"),
            ("ff.3", "linear2"),
            ("out", "attn.out_proj"),
        ):
            match(f"{a}.{x}", f"{b}.{y}")
        for kind, name in [("gate", "query_mlp"), ("base", "base_mlp")]:
            for j in [0, 2]:
                match(f"{a}.scale.{kind}.{j}", f"{b}.attn.ssmax_layer.{name}.{j}")
        for field in ("weight", "bias"):
            names[f"{b}.attn.in_proj_{field}"] = [f"{a}.{x}.{field}" for x in "qkv"]

    for i in range(len(net.column)):
        path = f"col_embedder.tf_col.blocks.{i}"
        names[path + ".ind_vectors"] = [f"column.{i}.inducing"]
        block(f"column.{i}.summarize", path + ".multihead_attn1")
        block(f"column.{i}.broadcast", path + ".multihead_attn2")
    for i in range(len(net.row)):
        block(f"row.{i}", f"row_interactor.tf_row.blocks.{i}")
    for i in range(len(net.icl)):
        block(f"icl.{i}", f"icl_predictor.tf_icl.blocks.{i}")
    if sorted(x for group in names.values() for x in group) != sorted(local):
        raise ValueError("unmatched local parameter")
    return names


def check(task, profile, seed, width, *, perturb=False):
    config = model.TabICLv2Config(v2_layout=True, profile=profile, task=task)
    net = model.TabICLv2(config, rng=torch.Generator().manual_seed(seed)).train()
    # Only the external constructor consumes the default CPU generator.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        ref = upstream(config)
    mapping = translation(net)
    local = dict(net.named_parameters())
    remote = {k: v for k, v in ref.named_parameters() if v.requires_grad}
    if set(remote) != set(mapping):
        raise ValueError(f"unmatched reference parameters {set(remote) ^ set(mapping)}")
    with torch.no_grad():
        if perturb:
            # At initialization the last query gate is zero. Exercise both
            # nonlinear paths and nontrivial normalization after optimizers move.
            generator = torch.Generator().manual_seed(seed + 17)
            for name, value in local.items():
                if ".gate.2." in name or ".norm." in name or name.endswith(".bias"):
                    value.add_(torch.randn(value.shape, generator=generator) * 0.02)
        for key, labels in mapping.items():
            remote[key].copy_(torch.cat([local[k] for k in labels]))
    view = example(task == "regression", width, seed)
    data = pack(view, net.packing, torch.device("cpu"))
    x = net._values(data).unsqueeze(0)
    y = data.targets.reshape(1, -1)
    actual = net(view).raw
    expected = ref(x, y, return_logits=True).squeeze(0)
    if actual.shape != expected.shape:
        raise ValueError(f"changed prediction shape {actual.shape} / {expected.shape}")
    err = (actual - expected).abs().max().item()
    print(f"{profile} {task} features={width} max_output_difference={err:.8g}", flush=True)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    gradient = (
        torch.randn(expected.shape, generator=torch.Generator().manual_seed(seed + 1))
        / expected.numel() ** 0.5
    )
    actual.backward(gradient)
    expected.backward(gradient)
    largest = 0.0
    for key, labels in mapping.items():
        ours = torch.cat([local[k].grad for k in labels])
        theirs = remote[key].grad
        torch.testing.assert_close(
            ours, theirs, rtol=1e-3, atol=2e-5, msg=lambda reason, key=key: key + " " + reason
        )
        largest = max(largest, float((ours - theirs).abs().max()))
    return dict(
        task=task,
        profile=profile,
        seed=seed,
        width=width,
        parameters=sum(v.numel() for v in local.values()),
        weights=model.weight_fingerprint(net),
        max_output_difference=err,
        max_gradient_difference=largest,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--perturb", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    version = importlib.metadata.version("tabicl")
    if version != "2.2.1":
        raise ValueError("pin the reference version")
    os.environ["HF_HUB_OFFLINE"] = "1"

    def audit(event, _):
        if event in ("socket.connect", "socket.bind", "socket.getaddrinfo", "socket.sendto"):
            raise PermissionError("offline fixtures only")

    sys.addaudithook(audit)
    torch.set_num_threads(1)
    rows = []
    for profile, width in [("cpu", 7), ("cpu", 1), ("small", 17), ("paper", 13)]:
        for task in ("classification", "regression"):
            rows.append(check(task, profile, 36700 + width, width, perturb=args.perturb))
    with args.out.open("x") as stream:
        json.dump(
            dict(
                tabicl=version,
                torch=torch.__version__,
                fresh_weights=True,
                results=rows,
                **({"perturbed": True} if args.perturb else {}),
            ),
            stream,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
