"""Controlled samples with declared oracle laws, independent deterministic streams."""

import hashlib

import numpy as np

from r0.modules.episodes import Episode, Feature, Row, Target, TaskType

KINDS: tuple[TaskType, ...] = ("regression", "binary", "multiclass")


def controlled_episode(seed: int, index: int, kind: TaskType, *, overfit: bool = False) -> Episode:
    """Draw outcomes, never posterior targets. Eight context rows and four queries."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, index, KINDS.index(kind)]))
    classes = (
        () if kind == "regression" else tuple(str(i) for i in range(2 if kind == "binary" else 3))
    )
    x = rng.uniform(-2.0, 2.0, 12) if kind == "regression" else np.zeros(12)
    if kind == "regression":
        covariance = np.exp(-0.5 * (x[:, None] - x[None, :]) ** 2) + 0.1 * np.eye(12)
        y = tuple(float(v) for v in np.linalg.cholesky(covariance) @ rng.standard_normal(12))
    else:
        probabilities = rng.dirichlet(np.ones(len(classes)))
        y = tuple(str(v) for v in rng.choice(classes, size=12, p=probabilities))
    targets: tuple[Target, ...] = y
    if overfit:
        x = np.asarray([i % (len(classes) or 2) for i in range(12)], dtype=np.float64)
        targets = tuple(float(v) if not classes else classes[int(v)] for v in x)
    identity = f"controlled-v1:{seed}:{index}:{kind}:{int(overfit)}"
    rows = tuple(Row(f"{identity}:{i}", (float(value),)) for i, value in enumerate(x))
    return Episode(
        identity,
        identity,
        kind,
        (Feature("x", "continuous"),),
        rows[:8],
        targets[:8],
        rows[8:],
        targets[8:],
        classes,
        "declared-prior" if classes else None,
    )


class ControlledSource:
    def __init__(self, seed: int, *, overfit: bool = False) -> None:
        self.seed, self.overfit = seed, overfit
        self.position = 0
        self.pending = False

    @property
    def identity(self) -> str:
        return hashlib.sha256(f"controlled-v1:{self.seed}:{self.overfit}".encode()).hexdigest()

    def next_batch(self) -> tuple[Episode, ...]:
        if self.pending:
            raise ValueError("acknowledge pending training batch first")
        self.pending = True
        index = 0 if self.overfit else self.position
        return tuple(
            controlled_episode(self.seed, index, kind, overfit=self.overfit) for kind in KINDS
        )

    def acknowledge(self) -> None:
        if not self.pending:
            raise ValueError("no pending training batch")
        self.position += 1
        self.pending = False

    def state_dict(self) -> dict[str, object]:
        return {"identity": self.identity, "position": self.position}

    def restore(self, state: dict[str, object]) -> None:
        position = state.get("position")
        if state.get("identity") != self.identity or type(position) is not int or position < 0:
            raise ValueError("incompatible controlled stream state")
        self.position, self.pending = position, False

    def close(self) -> None:
        pass
