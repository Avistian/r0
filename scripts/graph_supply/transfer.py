"""Accelerate the input clock after training, on the same container and device."""

import time
from dataclasses import dataclass

import torch

from . import demand


@dataclass(frozen=True)
class Transfer:
    rows: int
    count: int
    workers: int
    offset: int
    stratified: bool = False
    target: float = 0.50
    matching: bool = False
    repeat: bool = False

    @property
    def rate(self):
        # The optimized learner does less work per table. Stress the producer
        # at the higher rate implied by its actual projections and CLS queries.
        return demand.tables_per_second(self.rows, 512, self.target, pooled=True)


FOLLOW = {
    "exact4": "transfer-exact4",
    "tail4": "transfer-tail4",
    "reuse4": "transfer-reuse4",
    "flex4": "transfer-flex4",
    "mixed4": "transfer4",
    "mixed25": "transfer25",
    "mixed60": "transfer60",
}
CASES = {
    "transfer-exact4": Transfer(
        4096, 3200, 62, 66_100_000, stratified=True, matching=True, repeat=True
    ),
    "rates30": Transfer(
        4096, 1200, 62, 67_100_000, stratified=True, matching=True, repeat=True, target=0.30
    ),
    "rates40": Transfer(
        4096, 800, 62, 68_100_000, stratified=True, matching=True, repeat=True, target=0.40
    ),
    "transfer-tail4": Transfer(
        4096, 3200, 62, 65_100_000, stratified=True, matching=True, repeat=True
    ),
    "transfer-reuse4": Transfer(
        4096, 1600, 62, 64_100_000, stratified=True, matching=True, repeat=True
    ),
    "ramp30": Transfer(4096, 1200, 62, 62_100_000, stratified=True, matching=True, target=0.30),
    "ramp40": Transfer(4096, 800, 62, 63_100_000, stratified=True, matching=True, target=0.40),
    "transfer-flex4": Transfer(4096, 1600, 62, 61_100_000, stratified=True, matching=True),
    "transfer4": Transfer(4096, 1600, 62, 41_100_000, stratified=True),
    "transfer25": Transfer(25000, 128, 40, 42_100_000),
    "transfer60": Transfer(60000, 60, 30, 43_100_000),
}


def followups(phase):
    if phase == "rates4":
        return "rates30", "rates40"
    if phase == "ramp4":
        return "ramp30", "ramp40"
    return (FOLLOW[phase],) if phase in FOLLOW else ()


def record(emit, name, event):
    """Keep clock-only samples out of the list of measured training updates."""
    entry = dict(event)
    if entry["section"] == "update":
        entry.update(section="copy", paced_s=entry.pop("train_s"))
    if entry["section"] == "live":
        entry["section"] = "delivery"
    emit(dict(section=name, event=entry))


def advance(case, batch, step):
    if (
        batch is None
        or any(t.device.type != "cuda" for t in (batch.values, batch.support, batch.labels))
        or tuple(batch.values.shape) != (1, case.rows, 512)
    ):
        raise ValueError("the entire table must have reached the GPU")
    # consume() took the transfer timestamp after synchronous Tensor.to.
    # No learner operations or FLOPs are claimed in this second experiment.
    time.sleep(1 / case.rate)
    if step == 1 or step % max(1, case.count // 10) == 0 or step == case.count:
        print(f"stage=transfer rows={case.rows} received={step}/{case.count}", flush=True)
    return dict(count=1, classification=batch.classification)


def results(case, receipts, elapsed, wait):
    if any(r["train_s"] + 1e-8 < 1 / case.rate for r in receipts):
        raise ValueError("shortened compute allowance")
    overrun = max(0.0, 1 - case.count / case.rate / elapsed)
    return dict(
        tables=case.count,
        target_per_second=case.rate,
        seconds=elapsed,
        tables_per_second=case.count / elapsed,
        wait_s=wait,
        wait_fraction=wait / elapsed,
        overrun_fraction=overrun,
        wait_passed=wait / elapsed < 0.05,
        passed=max(overrun, wait / elapsed) < 0.05,
    )


def receive(case, device, slots, connection, consume):
    # Check the same device as the actual training probe. Do not initialize a
    # network, advance the optimizer, or include this work in training timing.
    torch.cuda.synchronize(device)
    connection.send(("ready", [dict(section="device", gpu=torch.cuda.get_device_name(device))]))
    consume(case, connection, slots, device, lambda batch, step: advance(case, batch, step))
    slots.close()
