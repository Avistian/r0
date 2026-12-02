"""Pinned SCMPrior shape knobs, independent of task-carrier resource admission.

Source: soda-inria/tabicl@9530bd65a7b806f6ad4f9f4335af745577e9d3cc,
prior/_dataset.py:103-115,455-471; graph_lib/_config.py:33.
Authored integer knobs are operationally bounded to 2**31; this does not clip draws.
"""

from dataclasses import dataclass

from r0.modules.priors.lib.raw_draw_records import RawDrawLimits


@dataclass(frozen=True, slots=True)
class TabICLShapeOptions:
    min_features: int = 2
    max_features: int = 100
    min_seq_len: int | None = None
    max_seq_len: int = 1024
    log_seq_len: bool = False
    log_n_features: bool = False
    seq_len_per_gp: bool = False
    min_train_size: int | float = 0.1
    max_train_size: int | float = 0.9
    replay_small: bool = False
    seq_lens_multiple_of: int = 1
    raw_limits: RawDrawLimits = RawDrawLimits()
    version: str = "tabicl-9530bd6-shape-options-v1"

    def __post_init__(self) -> None:
        if (
            self.version
            not in (
                "tabicl-9530bd6-shape-options-v1",
                "tabicl-9530bd6-shape-large-rows-v1",
            )
            or any(
                type(v) is not int or not 1 <= v <= 2**31
                for v in (
                    self.min_features,
                    self.max_features,
                    self.max_seq_len,
                    self.seq_lens_multiple_of,
                )
            )
            or self.min_features > self.max_features
            or self.min_seq_len is not None
            and (type(self.min_seq_len) is not int or not 1 <= self.min_seq_len < self.max_seq_len)
            or any(
                type(v) is not bool
                for v in (
                    self.log_seq_len,
                    self.log_n_features,
                    self.seq_len_per_gp,
                    self.replay_small,
                )
            )
            or type(self.raw_limits) is not RawDrawLimits
        ):
            raise ValueError("invalid TabICL shape options")
        low, high = self.min_train_size, self.max_train_size
        if not (
            (type(low) is int and type(high) is int and 0 < low < high <= 2**31)
            or (type(low) is float and type(high) is float and 0 < low <= high < 1)
        ):
            raise ValueError("train sizes require increasing integers or ordered fractional floats")
        self.raw_limits.__post_init__()
