"""A reusable page-locked batch and one overlapped host-to-device copy."""

import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Event

import torch

from . import input_replay, learner


class Copy:
    """Only the loader thread writes staging memory. Each DMA finishes before its reuse."""

    def __init__(self, device):
        self.device = device
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self.storage = {}

    def _upload(self, k, x):
        key = k, x.dtype
        dest = self.storage.get(key)
        if dest is None or dest.numel() < x.numel():
            dest = self.storage[key] = torch.empty(
                x.numel(), dtype=x.dtype, device="cpu", pin_memory=True
            )
        view = dest[: x.numel()].view(x.shape)
        view.copy_(x)
        if not view.is_pinned():
            raise RuntimeError("expected pinned CPU inputs")
        return view.to(self.device, non_blocking=True)

    def transfer(self, batch):
        if self.stream is None:
            return learner.tensors(batch, device=self.device)
        cpu = learner.borrowed(batch)
        with torch.cuda.stream(self.stream):
            data = learner.Tensors(
                self._upload("x", cpu.values),
                self._upload("s", cpu.support),
                self._upload("y", cpu.labels),
            )
        self.stream.synchronize()
        return data


def consume(
    steps, pipe, slots, device, update, *, groups=None, ready_first=False, record_inputs=False
):
    """Report only the unhidden input wait to the learner clock.

    Also retain the entire overlapped validation, staging and copy duration
    for each step. The training clock synchronizes only its own stream.
    """
    copy = Copy(device)
    cancelled = Event()
    seen = set()

    def load(i):
        while not pipe.poll(0.1):
            if cancelled.is_set():
                raise RuntimeError("staging cancelled")
        message = pipe.recv()
        arrival = time.monotonic()
        gid = i - 1
        signature = {}
        if groups is not None:
            gid = message["gid"]
            if gid in seen or not 0 <= gid < steps or (not ready_first and gid != i - 1):
                raise ValueError("unexpected variable group")
            seen.add(gid)
            cpu = slots.read(groups[gid], message)
            signature["input_sha256"] = input_replay.digest(
                cpu, expected=message.get("expected_sha256")
            )
        else:
            bank = (i - 1) % 2
            if (
                message["step"] != i
                or message["bank"] != bank
                or len(message["records"]) != slots.count
            ):
                raise ValueError("unexpected bank or batch")
            cpu = slots.view(bank, message["records"])
        tensors = copy.transfer(cpu)
        return (
            gid,
            cpu.records,
            tensors,
            arrival,
            time.monotonic(),
            signature,
            message.get("grants", []),
        )

    previous = pipe.recv()
    with ExitStack() as stack:
        loader = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        stack.callback(cancelled.set)
        pending = loader.submit(load, 1)
        for i in range(1, steps + 1):
            gid, records, batch, arrival, complete, signature, grants = pending.result()
            if device.type == "cuda":
                stream = torch.cuda.current_stream(device)
                for tensor in (batch.values, batch.support, batch.labels):
                    tensor.record_stream(stream)
            loaded = time.monotonic()
            pipe.send(("copied", i if groups is None else gid))
            if i < steps:
                pending = loader.submit(load, i + 1)
            if record_inputs:
                # The last update may publish a checkpoint before the IPC response.
                source = dict(
                    input_sha256=signature["input_sha256"],
                    slots=[r["slot"] for r in records],
                    addresses=[r["address"] for r in records],
                    grants=grants,
                )
                result = update(batch, gid + 1, source=source)
            else:
                result = update(batch, gid + 1)
            done = time.monotonic()
            when = max(previous, arrival)
            first = records[0]
            meta = (
                dict(step=i, slot=first["slot"], address=first["address"], group=first["group"])
                if groups is None
                else dict(gid=gid, rows=groups[gid].rows, width=groups[gid].width)
            )
            row = dict(
                **meta,
                **signature,
                slots=[r["slot"] for r in records],
                addresses=[r["address"] for r in records],
                input_s=when - previous,
                transfer_s=loaded - when,
                wait_s=loaded - previous,
                full_copy_s=complete - arrival,
                pinned=copy.stream is not None,
                train_s=done - loaded,
                finished=done,
                **result,
            )
            pipe.send(("step", row))
            previous = done
