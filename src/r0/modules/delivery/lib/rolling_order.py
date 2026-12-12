"""Map learner positions to manifest indices, including uncommitted replay."""

from typing import Any

from r0.modules.delivery.lib.contracts import digest


class BatchOrder:
    def __init__(self, ledger: dict[str, Any], count: int, batch: int, ready_first: bool):
        self.ledger = ledger
        self.batch = batch
        self.ready_first = ready_first
        self.durable: set[int] = set()
        if not ready_first:
            return
        cursor = ledger["durable_cursor"]
        order: list[int] | None = ledger.get("order")
        if (
            type(order) is not list
            or not cursor <= len(order) <= count
            or len(order) % batch
            or cursor % batch
            or any(type(i) is not int or not 0 <= i < count for i in order)
            or len(set(order)) != len(order)
            or any(str(i) not in ledger["files"] for i in order[cursor:])
            or ledger.get("order_sha256") != digest(order)
        ):
            raise ValueError("invalid rolling batch order")
        self.durable.update(order[:cursor])

    def reclaimed(self, index: int) -> bool:
        if self.ready_first:
            return index in self.durable
        return index < self.ledger["durable_cursor"]

    def next_draw(self, *, skip_inflight: bool = False) -> int:
        index = 0 if self.ready_first else self.ledger["durable_cursor"]
        while (
            index in self.durable
            or str(index) in self.ledger["files"]
            or (skip_inflight and str(index) in self.ledger["inflight"])
        ):
            index += 1
        return index

    def candidates(self, cursor: int) -> list[int]:
        files = self.ledger["files"]
        if not self.ready_first:
            return [i for i in range(cursor, cursor + self.batch) if str(i) in files]
        order: list[int] = self.ledger["order"]
        if cursor < len(order):
            # A previous attempt selected a batch before the learner checkpoint.
            return order[cursor : cursor + self.batch]
        consumed = set(order)
        return sorted(int(key) for key in files if int(key) not in consumed)[: self.batch]

    def record(self, cursor: int, indices: list[int]) -> bool:
        if not self.ready_first or cursor < len(self.ledger["order"]):
            return False
        self.ledger["order"].extend(indices)
        self.ledger["order_sha256"] = digest(self.ledger["order"])
        return True

    def state(self, identity: str, cursor: int) -> dict[str, object]:
        state: dict[str, object] = dict(identity=identity, cursor=cursor)
        if self.ready_first:
            state["order_sha256"] = digest(self.ledger["order"][:cursor])
        return state

    def validate_restore(self, state: dict[str, object], identity: str) -> int:
        cursor = state.get("cursor")
        limit = len(self.ledger["order"]) if self.ready_first else self.next_draw()
        if (
            type(cursor) is not int
            or not self.ledger["durable_cursor"] <= cursor <= limit
            or cursor % self.batch
            or state.get("identity") != identity
            or (self.ready_first and state != self.state(identity, cursor))
        ):
            raise ValueError("rolling checkpoint identity or reclaimed cursor mismatch")
        return cursor

    def commit(self, cursor: int) -> None:
        if self.ready_first:
            self.durable.update(self.ledger["order"][self.ledger["durable_cursor"] : cursor])
        self.ledger["durable_cursor"] = cursor
