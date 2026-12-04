"""Clean-room bounded CPM local moves, Leiden refinement and weighted aggregation."""

from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Partition = tuple[tuple[int, ...], ...]


def _groups(labels: list[int]) -> Partition:
    return tuple(
        sorted(
            (tuple(i for i, label in enumerate(labels) if label == c) for c in set(labels)),
            key=lambda c: c[0],
        )
    )


def _flatten(groups: Partition, members: Partition) -> Partition:
    return tuple(
        sorted(
            (tuple(sorted(v for i in c for v in members[i])) for c in groups), key=lambda c: c[0]
        )
    )


@dataclass
class _Moves:
    graph: NDArray[np.float64]
    sizes: NDArray[np.float64]
    resolution: float
    rng: np.random.Generator
    cap: int
    visits: int = 0

    def visit(self) -> None:
        self.visits += 1
        if self.visits > self.cap:
            raise ValueError("community visit cap reached; no partial selection")

    def contribution(self, v: int, target: list[int]) -> float:
        return float(
            self.graph[v, target].sum() - self.resolution * self.sizes[v] * self.sizes[target].sum()
        )

    def move(self, v: int, labels: list[int]) -> bool:
        self.visit()
        current = labels[v]
        best, best_gain = current, 0.0
        old = [i for i in range(len(labels)) if labels[i] == current and i != v]
        leaving = self.contribution(v, old)
        # Stable original-node community order, followed by a fresh singleton.
        targets = [list(c) for c in _groups(labels) if labels[c[0]] != current] + [[]]
        for target in targets:
            gain = self.contribution(v, target) - leaving
            if gain > best_gain:
                best, best_gain = (labels[target[0]] if target else max(labels) + 1), gain
        labels[v] = best
        return best != current

    def local(self, labels: list[int], fast: bool) -> None:
        if fast:
            queue = deque(map(int, self.rng.permutation(len(labels))))
            pending = set(queue)
            while queue:
                v = queue.popleft()
                pending.remove(v)
                if self.move(v, labels):
                    for u in range(len(labels)):
                        if self.graph[v, u] > 0 and labels[u] != labels[v] and u not in pending:
                            queue.append(u)
                            pending.add(u)
        else:
            while True:
                moved = False
                for v in self.rng.permutation(len(labels)):
                    moved |= self.move(int(v), labels)
                if not moved:
                    break

    def refine(self, groups: Partition, temperature: float) -> Partition:
        labels = list(range(len(self.graph)))
        for parent in groups:
            parent_size = float(self.sizes[list(parent)].sum())
            for raw in self.rng.permutation(parent):
                v = int(raw)
                self.visit()
                if sum(label == labels[v] for label in labels) != 1:
                    continue
                rest = [u for u in parent if u != v]
                if self.contribution(v, rest) < 0:
                    continue
                choices: list[int] = []
                gains: list[float] = []
                for c in _groups(labels):
                    if c[0] not in parent:
                        continue
                    size = float(self.sizes[list(c)].sum())
                    outside = [u for u in parent if u not in c]
                    connection = float(self.graph[np.ix_(c, outside)].sum())
                    if connection < self.resolution * size * (parent_size - size):
                        continue
                    gain = 0.0 if v in c else self.contribution(v, list(c))
                    if gain >= 0:
                        choices.append(labels[c[0]])
                        gains.append(gain)
                # Staying in its own singleton is eligible by the node check above.
                if not choices:
                    raise ValueError("community refinement has no admissible choice")
                logits = np.asarray(gains, dtype=np.float64)
                weights = np.exp((logits - logits.max()) / temperature)
                labels[v] = choices[int(self.rng.choice(len(choices), p=weights / weights.sum()))]
        return _groups(labels)


def partition_graph(
    graph: NDArray[np.float64],
    *,
    method: str,
    resolution: float,
    temperature: float,
    max_levels: int,
    max_visits: int,
    seed: int,
) -> tuple[Partition, tuple[Partition, ...], tuple[Partition, ...], int]:
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x434F4D]))
    members = tuple((i,) for i in range(len(graph)))
    labels = list(range(len(graph)))
    partitions: list[Partition] = []
    refinements: list[Partition] = []
    moves = _Moves(graph, np.ones(len(graph)), resolution, rng, max_visits)
    for _ in range(max_levels):
        moves.local(labels, method == "leiden")
        groups = _groups(labels)
        partitions.append(_flatten(groups, members))
        if len(groups) == len(graph):
            return partitions[-1], tuple(partitions), tuple(refinements), moves.visits
        if method == "leiden":
            refined = moves.refine(groups, temperature)
            refinements.append(_flatten(refined, members))
        else:
            refined = groups
        graph = np.asarray([[graph[np.ix_(a, b)].sum() for b in refined] for a in refined])
        members = tuple(tuple(v for i in c for v in members[i]) for c in refined)
        labels = [labels[c[0]] for c in refined] if method == "leiden" else list(range(len(graph)))
        moves.graph = graph
        moves.sizes = np.asarray([len(c) for c in members], dtype=np.float64)
    raise ValueError("community level cap reached; no partial selection")
