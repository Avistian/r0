"""Versioned Muon choices for the standalone transformer experiments."""

import math
from collections import defaultdict

import torch


class MuonTraining:
    """Versioned short pretraining schedule. All counters derive from completed updates."""

    def __init__(self, net, lr, *, cosine_steps=None):
        matrix, other = [], []
        for name, value in net.named_parameters():
            # Exclude embeddings, learned tokens and prediction heads. Use
            # Muon only on linear weights inside the three attention stacks.
            inside = {"column", "row", "icl"}.intersection(name.split("."))
            group = matrix if inside and name.endswith(".weight") and value.ndim == 2 else other
            group.append(value)
        self.peak = lr
        self.cosine_steps = cosine_steps
        self.groups = {
            "muon": torch.optim.Muon(
                matrix, lr=lr, weight_decay=0.01, adjust_lr_fn="match_rms_adamw"
            ),
            "adamw": torch.optim.AdamW(other, lr=lr / 8, weight_decay=0.01),
        }

    def rates(self, step):
        # Ten-step ramp followed by a constant rate makes extensions prefix-stable.
        lr = self.peak * min(step / 10, 1)
        if self.cosine_steps is not None:
            warmup = max(1, round(self.cosine_steps * 0.01))
            if step <= warmup:
                lr = self.peak * step / warmup
            else:
                phase = (step - warmup) / (self.cosine_steps - warmup)
                lr = 1e-7 + (self.peak - 1e-7) * 0.5 * (1 + math.cos(math.pi * phase))
        return {"muon": lr, "adamw": lr / 8}

    def prepare(self, step):
        for name, rate in self.rates(step).items():
            for params in self.groups[name].param_groups:
                params["lr"] = rate

    def zero_grad(self, *, set_to_none):
        for group in self.groups.values():
            group.zero_grad(set_to_none=set_to_none)

    def step(self):
        for group in self.groups.values():
            group.step()

    def state_dict(self):
        return {k: g.state_dict() for k, g in self.groups.items()}

    def load_state_dict(self, state):
        if set(state) != set(self.groups):
            raise ValueError("incomplete Muon or AdamW optimizer checkpoint")
        for key, group in self.groups.items():
            group.load_state_dict(state[key])


def packed_parameters(net):
    """Keep one matrix per upstream tensor, including the combined QKV projections."""
    named = dict(net.named_parameters())
    for name, value in named.items():
        if name.endswith((".q.weight", ".q.bias")):
            prefix, _, suffix = name.rsplit(".", 2)
            yield tuple(named[f"{prefix}.{part}.{suffix}"] for part in "qkv")
        elif not name.endswith((".k.weight", ".v.weight", ".k.bias", ".v.bias")):
            yield (value,)


class FP32Muon(torch.optim.Optimizer):
    """Apply the v2 quintic to many independent, equally shaped matrices per call."""

    def __init__(self, matrices, lr):
        super().__init__(matrices, dict(lr=lr, momentum=0.9, weight_decay=0.01))
        for group in self.param_groups:
            if any(p.dtype != torch.float32 or p.ndim != 2 for p in group["params"]):
                raise ValueError("the reference optimizer expects FP32 matrices")

    @staticmethod
    def orthogonalize(batch):
        # Form a separate small Gram matrix and Frobenius norm for each parameter.
        # Accumulating in FP32 also preserves the behavior of very small gradients.
        tall = batch.shape[1] > batch.shape[2]
        x = batch.mT if tall else batch
        x = x / (torch.linalg.vector_norm(x, dim=(1, 2), keepdim=True) + 1e-7)
        for _ in range(5):
            gram = torch.bmm(x, x.mT)
            correction = torch.bmm(2.0315 * gram, gram) - 4.775 * gram
            x = 3.4445 * x + torch.bmm(correction, x)
        return x.mT if tall else x

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            batches = defaultdict(list)
            for p in group["params"]:
                if p.grad is not None:
                    batches[p.device, p.shape].append(p)
            beta = group["momentum"]
            shrink = 1 - group["lr"] * group["weight_decay"]
            for (_, size), params in batches.items():
                directions = []
                for p in params:
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    history = state["momentum_buffer"].mul_(beta).add_(p.grad)
                    directions.append(p.grad.add(history, alpha=beta))
                updates = self.orthogonalize(torch.stack(directions))
                rate = group["lr"] * 0.2 * math.sqrt(max(size))
                for p, direction in zip(params, updates.unbind(), strict=True):
                    p.mul_(shrink).add_(direction, alpha=-rate)


class FullMuon(MuonTraining):
    """Apply Muon to all parameters in the v2 layout, including vectors."""

    def __init__(self, net, lr, *, cosine_steps, fp32=False):
        self.net = net
        self.peak = lr
        self.cosine_steps = cosine_steps
        self.sources = list(packed_parameters(net))
        self.matrices = []
        for group in self.sources:
            views = [p.detach().view(len(p), -1) for p in group]
            # Single matrices share storage with the original parameters. Only
            # QKV needs a copy and a scatter back into the three projections.
            value = views[0] if len(group) == 1 else torch.cat(views)
            self.matrices.append(torch.nn.Parameter(value))
        self.groups = {
            "muon": FP32Muon(self.matrices, lr)
            if fp32
            else torch.optim.Muon(
                self.matrices,
                lr=lr,
                momentum=0.9,
                weight_decay=0.01,
                adjust_lr_fn="match_rms_adamw",
            )
        }

    def rates(self, step):
        return {"muon": super().rates(step)["muon"]}

    def zero_grad(self, *, set_to_none):
        self.net.zero_grad(set_to_none=set_to_none)
        super().zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self):
        scatter = []
        for group, matrix in zip(self.sources, self.matrices, strict=True):
            grads = [p.grad.reshape(len(p), -1) for p in group if p.grad is not None]
            if not grads:
                # Exclude an absent task from both decay and momentum.
                matrix.grad = None
            elif len(grads) != len(group):
                raise ValueError("partial QKV gradients")
            elif len(group) == 1:
                matrix.grad = grads[0]
            else:
                # A resume can load model weights after the optimizer was built.
                torch.cat([p.view(len(p), -1) for p in group], out=matrix)
                matrix.grad = torch.cat(grads)
                scatter.append((group, matrix))
        super().step()
        for group, matrix in scatter:
            for p, updated in zip(group, matrix.chunk(3), strict=True):
                p.copy_(updated.view_as(p))


def build(net, spec):
    choice = spec.get("optimizer", "adamw")
    full = choice in ("muon-v2", "muon-v2-fp32")
    if "lr_schedule" in spec and (
        spec["lr_schedule"] != "cosine" or not (choice == "muon" or full) or spec["steps"] < 2
    ):
        raise ValueError("the cosine schedule requires at least two Muon steps")
    if full:
        if not spec.get("v2_layout") or "lr_schedule" not in spec:
            raise ValueError("muon-v2 requires the v2 layout and cosine schedule")
        return FullMuon(net, spec["lr"], cosine_steps=spec["steps"], fp32=choice == "muon-v2-fp32")
    if choice == "muon":
        return MuonTraining(
            net, spec["lr"], cosine_steps=spec["steps"] if "lr_schedule" in spec else None
        )
    if choice == "adamw":
        return torch.optim.AdamW(net.parameters(), lr=spec["lr"])
    raise ValueError("unknown optimizer")
