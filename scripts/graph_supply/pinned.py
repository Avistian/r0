"""A reusable page-locked batch and one overlapped host-to-device copy."""

import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Event

import torch

from . import input_replay, learner


class Copy:
    """Only the loader thread writes staging memory. Each DMA finishes before its reuse."""

    def __init__(self, device, *, prepare=None):
        self.device = device
        self.prepare = prepare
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
        if self.prepare is None and self.stream is None:
            return learner.tensors(batch, device=self.device)
        cpu = learner.borrowed(batch) if self.prepare is None else self.prepare(batch)
        if self.stream is None:
            return learner.Tensors(
                *(t.to(self.device, copy=True) for t in (cpu.values, cpu.support, cpu.labels))
            )
        with torch.cuda.stream(self.stream):
            data = learner.Tensors(
                self._upload("x", cpu.values),
                self._upload("s", cpu.support),
                self._upload("y", cpu.labels),
            )
        self.stream.synchronize()
        return data


class Prepared:
    """Bind the page digest and the precise tensor copy before the worker gets the page back."""

    def __init__(self, copy, cpu, message):
        self.gid = message["gid"]
        self.expected = message.get("expected_sha256")
        self.sha256 = input_replay.digest(cpu, expected=self.expected)
        self.classes = tuple(r["classes"] for r in cpu.records)
        self.slots = tuple(r["slot"] for r in cpu.records)
        self.addresses = tuple(r["address"] for r in cpu.records)
        self.choices = [[r["slot"], *r["choice"]] for r in cpu.records if "choice" in r]
        self.grants = [dict(r) for r in message.get("grants", ())]
        self.issued = [dict(r) for r in message.get("issued", ())]
        self.batch = copy.transfer(cpu)
        self._versions = self._current_versions()
        self._owned = input_replay.cpu_bytes(self.batch) if self.batch.values.is_cpu else None

    def _current_versions(self):
        x = self.batch
        return tuple(t._version for t in (x.values, x.support, x.labels))

    def unchanged(self):
        """Check CPU bytes and tensor versions without a device-to-host transfer."""
        return self._versions == self._current_versions() and (
            self._owned is None or self._owned == input_replay.cpu_bytes(self.batch)
        )

    def event(self, series):
        index = series.index(self.gid)
        base = series.ends[index - 1] if index else 0
        case = series.cases[index]
        extra = {}
        if hasattr(series, "focus"):
            chosen = [s for s in self.slots if s in series.focus[index].targets]
            if chosen != [item[0] for item in self.choices]:
                raise ValueError("unmatched adaptive input receipt")
            if chosen:
                extra["selection"] = [series.focus_sha, self.choices]
        elif self.choices:
            raise ValueError("unexpected adaptive input receipt")
        return dict(
            gid=self.gid - base,
            seed=case.seed,
            offset=case.offset,
            input_sha256=self.sha256,
            slots=list(self.slots),
            addresses=list(self.addresses),
            grants=self.grants,
            **extra,
        )


def consume(
    steps,
    pipe,
    slots,
    device,
    update,
    *,
    groups=None,
    ready_first=False,
    record_inputs=False,
    prepare=None,
):
    """Report only the unhidden input wait to the learner clock.

    Also retain the entire overlapped validation, staging and copy duration
    for each step. The training clock synchronizes only its own stream.
    """
    copy = Copy(device, prepare=prepare)
    cancelled = Event()
    seen = set()

    def load(i):
        while not pipe.poll(0.1):
            if cancelled.is_set():
                raise RuntimeError("staging cancelled")
        message = pipe.recv()
        arrival = time.monotonic()
        gid = i - 1
        prepared = None
        if groups is not None:
            gid = message["gid"]
            if gid in seen or not 0 <= gid < steps or (not ready_first and gid != i - 1):
                raise ValueError("unexpected variable group")
            seen.add(gid)
            cpu = slots.read(groups[gid], message)
            prepared = Prepared(copy, cpu, message)
        else:
            bank = (i - 1) % 2
            if (
                message["step"] != i
                or message["bank"] != bank
                or len(message["records"]) != slots.count
            ):
                raise ValueError("unexpected bank or batch")
            cpu = slots.view(bank, message["records"])
        tensors = prepared.batch if prepared else copy.transfer(cpu)
        return (
            gid,
            cpu.records,
            tensors,
            arrival,
            time.monotonic(),
            prepared,
        )

    previous = pipe.recv()
    with ExitStack() as stack:
        loader = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        stack.callback(cancelled.set)
        pending = loader.submit(load, 1)
        for i in range(1, steps + 1):
            gid, records, batch, arrival, complete, prepared = pending.result()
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
                result = update(batch, gid + 1, source=prepared)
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
                **({"input_sha256": prepared.sha256} if prepared else {}),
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
