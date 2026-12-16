"""Operator-run A100 compute probe. No data source, storage reader or trainer."""

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from r0.modules.model import (
    LearnerConfig,
    TinyLearner,
    regression_flops,
    tensor_forward,
    training_rates,
)


def probe(config, rows, batch, steps, warmup, checkpoint, compile_mode):
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    model = TinyLearner(config, rng=torch.Generator().manual_seed(367)).to(device).train()
    model.set_activation_checkpointing(checkpoint)
    forward = torch.compile(tensor_forward, dynamic=True) if compile_mode else tensor_forward
    context, features = 3 * rows // 4, 256
    rng = torch.Generator(device=device).manual_seed(367)
    shape = batch, rows, features
    x = torch.randn(shape, dtype=torch.bfloat16, device=device, generator=rng)
    y = torch.randn((batch, context, 1), dtype=torch.bfloat16, device=device, generator=rng)
    zeros = torch.zeros(shape, dtype=torch.long, device=device)
    kinds = torch.zeros((batch, features), dtype=torch.long, device=device)

    def update():
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw = forward(model, x, zeros, zeros, kinds, y, regression=True)
        loss = raw.float().square().mean()
        loss.backward()
        return loss.detach()

    print("stage=benchmark warmup", flush=True)
    for _ in range(warmup):
        update()
    torch.cuda.synchronize()
    print("stage=benchmark measuring", flush=True)
    start = time.perf_counter()
    losses = [update() for _ in range(steps)]
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if not torch.isfinite(torch.stack(losses)).all():
        raise ValueError("nonfinite probe loss")
    flops = regression_flops(config, rows, features, context)
    peak = torch.cuda.max_memory_allocated() / 2**30
    return dict(
        status="COMPLETED",
        seconds=elapsed,
        peak_gib=peak,
        below_stage_a_limit=peak < 64,
        forward_flops=flops,
        **training_rates(forward_flops=flops, tables=batch * steps, seconds=elapsed),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--scale", choices=("pilot", "small", "medium", "target"), default="small")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--checkpoint", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.warmup) < 1:
        parser.error("steps and warmup must be positive")
    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
        parser.error("requires an operator-provided A100")
    config = LearnerConfig.a100(scale=args.scale, max_features=512)
    with args.out.open("x") as stream:
        for rows in (4096, 1024):
            for batch in (4, 8, 16, 32):
                print(
                    f"stage=benchmark rows={rows} batch={batch} eager={args.eager}",
                    flush=True,
                )
                gc.collect()
                torch.cuda.empty_cache()
                try:
                    result = probe(
                        config,
                        rows,
                        batch,
                        args.steps,
                        args.warmup,
                        args.checkpoint,
                        not args.eager,
                    )
                except torch.cuda.OutOfMemoryError:
                    result = dict(status="OOM", peak_gib=torch.cuda.max_memory_allocated() / 2**30)
                record = dict(
                    rows=rows,
                    features=256,
                    batch=batch,
                    scale=args.scale,
                    steps=args.steps,
                    warmup=args.warmup,
                    checkpoint=args.checkpoint,
                    dynamic=not args.eager,
                    gpu=torch.cuda.get_device_name(),
                    torch_version=str(torch.__version__),
                    **result,
                )
                print(json.dumps(record, allow_nan=False), file=stream, flush=True)
                print(record, flush=True)


if __name__ == "__main__":
    main()
