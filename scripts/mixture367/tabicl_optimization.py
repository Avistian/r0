"""Opt-in Muon on transformer matrix weights, with AdamW for remaining parameters."""

import math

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


def build(net, spec):
    choice = spec.get("optimizer", "adamw")
    if "lr_schedule" in spec and (
        spec["lr_schedule"] != "cosine" or choice != "muon" or spec["steps"] < 2
    ):
        raise ValueError("the cosine schedule requires at least two Muon steps")
    if choice == "muon":
        return MuonTraining(
            net, spec["lr"], cosine_steps=spec["steps"] if "lr_schedule" in spec else None
        )
    if choice == "adamw":
        return torch.optim.AdamW(net.parameters(), lr=spec["lr"])
    raise ValueError("unknown optimizer")
