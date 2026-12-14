"""Lossless raw draw records with explicit laws and live-state replay checks."""

import copy
import hashlib
import math
import pickle
import re
from dataclasses import dataclass
from itertools import repeat
from operator import is_
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from r0.modules.priors.lib.activation_sampling import finite_number
from r0.modules.priors.lib.joint_sampling_records import validate_name, validate_path


@dataclass(frozen=True, slots=True)
class RawDrawLimits:
    draws: int = 100_000
    numbers: int = 1_000_000
    working_bytes: int = 256 * 1024**2
    state_bytes: int = 1024**2

    def __post_init__(self) -> None:
        if any(
            type(v) is not int or not 1 <= v < 2**63
            for v in (
                self.draws,
                self.numbers,
                self.working_bytes,
                self.state_bytes,
            )
        ):
            raise ValueError("raw draw limits must be positive bounded integers")


def state_digest(rng: np.random.Generator, limit: int = 1024**2) -> str:
    """Hash trusted live state only. No record ever contains or unpickles a pickle."""
    # State publication relies on the concrete NumPy setter contract. A subclass
    # may impersonate an engine name while overriding setters or deepcopy and
    # cause a partially published multi-stream transaction.
    if type(rng) is not np.random.Generator or type(rng.bit_generator) not in (
        np.random.PCG64,
        np.random.PCG64DXSM,
        np.random.Philox,
        np.random.SFC64,
        np.random.MT19937,
    ):
        raise ValueError("raw draws require a supported injected NumPy generator")
    raw = pickle.dumps(rng.bit_generator.state)
    if len(raw) > limit:
        raise ValueError("raw draw RNG state byte limit exceeded")
    return hashlib.sha256(raw).hexdigest()


_SINGLE = {
    "cauchy-fp32",
    "student_t-fp32",
    "normal-fp32",
    "uniform-fp32",
    "random-fp32",
    "gamma-fp32",
    "choice-fp32",
}


def draw_arguments(
    distribution: str, shape: tuple[int, ...], parameters: tuple[tuple[str, Any], ...]
) -> dict[str, Any]:
    if (
        type(shape) is not tuple
        or len(shape) > 8
        or any(type(n) is not int or not 1 <= n < 2**63 for n in shape)
    ):
        raise ValueError("raw draw shape must contain bounded positive dimensions")
    if type(parameters) is not tuple or any(
        type(pair) is not tuple or len(pair) != 2 or type(pair[0]) is not str for pair in parameters
    ):
        raise ValueError("raw draw parameters must be frozen named pairs")
    args = dict(parameters)
    if len(args) != len(parameters):
        raise ValueError("raw draw parameters must have distinct names")
    single = distribution in _SINGLE
    if single:
        distribution = distribution.removesuffix("-fp32")
    expected: dict[str, set[str]] = {
        "normal": set(),
        "cauchy": set(),
        "random": set(),
        "uniform": {"low", "high"},
        "student_t": {"df"},
        "zipf": {"exponent"},
        "gamma": {"concentration"},
        "gamma_vector": {"concentrations"},
        "multinomial": {"trials", "probabilities"},
        "exponential": {"scale"},
        "integers": {"high"},
        "permutation": {"count"},
        "choice": {"count", "probabilities"},
    }
    if distribution not in expected or set(args) != expected[distribution]:
        raise ValueError("unsupported raw draw law or parameter fields")
    if distribution in ("multinomial", "gamma_vector"):
        key = "probabilities" if distribution == "multinomial" else "concentrations"
        vector = args[key]
        if (
            not shape
            or type(vector) is not tuple
            or len(cast(tuple[Any, ...], vector)) != shape[-1]
        ):
            raise ValueError("raw vector law requires its final category dimension")
        entries = cast(tuple[Any, ...], vector)
        if distribution == "multinomial":
            if (
                type(args["trials"]) is not int
                or not 1 <= args["trials"] < 2**31
                or any(not finite_number(v) or not 0 <= v <= 1 for v in entries)
                or not math.isclose(math.fsum(entries), 1.0, rel_tol=1e-12, abs_tol=1e-12)
                or math.fsum(entries[:-1]) > 1.0
            ):
                raise ValueError(
                    "raw multinomial requires bounded trials and normalized probabilities"
                )
        elif any(not finite_number(v) or v <= 0 for v in entries):
            raise ValueError("raw vector Gamma concentrations must be positive and finite")
    if distribution == "uniform" and (
        not finite_number(args["low"])
        or not finite_number(args["high"])
        or args["low"] >= args["high"]
    ):
        raise ValueError("raw uniform bounds must be finite and ordered")
    if distribution == "student_t" and (not finite_number(args["df"]) or args["df"] <= 0):
        raise ValueError("raw Student-t degrees must be positive and finite")
    if distribution == "zipf" and (not finite_number(args["exponent"]) or args["exponent"] <= 1):
        raise ValueError("raw Zipf exponent must be finite and greater than one")
    if distribution == "exponential" and (not finite_number(args["scale"]) or args["scale"] <= 0):
        raise ValueError("raw exponential scale must be finite and positive")
    if distribution == "gamma" and (
        not finite_number(args["concentration"]) or args["concentration"] <= 0
    ):
        raise ValueError("raw Gamma concentration must be finite and positive")
    if distribution in ("integers", "permutation", "choice"):
        bound = args["high" if distribution == "integers" else "count"]
        if type(bound) is not int or not 1 <= bound < 2**63:
            raise ValueError("raw discrete bounds must be positive bounded integers")
    if distribution == "permutation" and shape != (args["count"],):
        raise ValueError("raw permutation shape must match its count")
    if distribution == "choice":
        if type(args["probabilities"]) is not tuple:
            raise ValueError("raw choice probabilities must be a frozen vector")
        probabilities = cast(tuple[Any, ...], args["probabilities"])
        if len(probabilities) != args["count"] or any(
            not finite_number(v) or v < 0 for v in probabilities
        ):
            raise ValueError("raw choice probabilities must be a finite nonnegative vector")
        tolerance = 1e-6 if single else 1e-10
        if not math.isclose(math.fsum(probabilities), 1.0, rel_tol=tolerance, abs_tol=tolerance):
            raise ValueError("raw choice probabilities must sum to one")
    return args


def numpy_draw(
    rng: np.random.Generator,
    distribution: str,
    shape: tuple[int, ...],
    parameters: tuple[tuple[str, Any], ...],
) -> NDArray[Any]:
    args = draw_arguments(distribution, shape, parameters)
    if distribution in ("student_t-fp32", "cauchy-fp32"):
        # Cauchy is Student t with one degree of freedom.
        half = np.float32(args.get("df", 1.0)) / 2
        normal = rng.standard_normal(size=shape, dtype=np.float32)
        gamma = rng.standard_gamma(float(half), size=shape, dtype=np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.asarray(normal / np.sqrt(gamma / half))
    if distribution == "normal-fp32":
        return rng.standard_normal(size=shape, dtype=np.float32)
    if distribution == "random-fp32":
        return rng.random(size=shape, dtype=np.float32)
    if distribution == "uniform-fp32":
        low, high = np.float32(args["low"]), np.float32(args["high"])
        if not low < high:
            raise ValueError("raw uniform bounds collapse at FP32 precision")
        return np.asarray(low + (high - low) * rng.random(size=shape, dtype=np.float32))
    if distribution == "gamma-fp32":
        return rng.standard_gamma(args["concentration"], size=shape, dtype=np.float32)
    if distribution == "choice-fp32":
        cumulative = np.cumsum(args["probabilities"], dtype=np.float32)
        cumulative /= cumulative[-1]
        draws = rng.random(size=shape, dtype=np.float32)
        return np.asarray(np.searchsorted(cumulative, draws, side="right"), dtype=np.int64)
    if distribution == "normal":
        values = rng.normal(size=shape)
    elif distribution == "cauchy":
        values = rng.standard_cauchy(size=shape)
    elif distribution == "random":
        values = rng.random(size=shape)
    elif distribution == "uniform":
        values = rng.uniform(args["low"], args["high"], size=shape)
    elif distribution == "student_t":
        values = rng.standard_t(args["df"], size=shape)
    elif distribution == "zipf":
        values = rng.zipf(args["exponent"], size=shape)
    elif distribution == "exponential":
        values = rng.exponential(args["scale"], size=shape)
    elif distribution == "multinomial":
        values = rng.multinomial(args["trials"], args["probabilities"], size=shape[:-1])
    elif distribution == "gamma_vector":
        values = rng.gamma(args["concentrations"], size=shape)
    elif distribution == "gamma":
        values = rng.gamma(args["concentration"], size=shape)
    elif distribution == "integers":
        values = rng.integers(args["high"], size=shape)
    elif distribution == "permutation":
        values = rng.permutation(args["count"])
    else:
        values = rng.choice(args["count"], size=shape, p=args["probabilities"])
    return np.asarray(values)


@dataclass(frozen=True, slots=True)
class RawDrawRecord:
    owner: tuple[str, ...]
    role: str
    stream: str
    sequence: int
    distribution: str
    shape: tuple[int, ...]
    parameters: tuple[tuple[str, Any], ...]
    dtype: str
    values: tuple[float | int, ...]
    generator: str
    state_before: str
    state_after: str
    version: str = "raw-draw-v1"

    def __post_init__(self) -> None:
        validate_path(self.owner)
        validate_name(self.role, "raw draw role")
        validate_name(self.stream, "raw draw stream")
        if self.version != "raw-draw-v1" or type(self.sequence) is not int or self.sequence < 0:
            raise ValueError("raw draw requires its version and nonnegative sequence")
        draw_arguments(self.distribution, self.shape, self.parameters)
        integer = self.distribution in (
            "integers",
            "permutation",
            "choice",
            "choice-fp32",
            "zipf",
            "multinomial",
        )
        if (
            self.dtype != ("<i8" if integer else "<f4" if self.distribution in _SINGLE else "<f8")
            or type(self.values) is not tuple
            or len(self.values) != math.prod(self.shape)
        ):
            raise ValueError("raw draw values must match canonical dtype and shape")
        # Float draws are usually large, homogeneous tuples. Preserve the
        # exact scalar checks for integers, subclasses and mixed payloads.
        if not integer and all(map(is_, map(type, self.values), repeat(float))):
            valid = all(map(math.isfinite, self.values))
        else:
            valid = all(
                finite_number(v) and (not integer or (type(v) is int and -(2**63) <= v < 2**63))
                for v in self.values
            )
        if not valid:
            raise ValueError("raw draw values must be finite and match their numeric type")
        if self.dtype == "<f4" and tuple(self.array().ravel().tolist()) != self.values:
            raise ValueError("raw FP32 draw values must be exactly representable")
        if self.distribution == "zipf" and any(value < 1 for value in self.values):
            raise ValueError("raw Zipf samples must be positive integers")
        if self.distribution == "multinomial":
            trials = dict(self.parameters)["trials"]
            width = self.shape[-1]
            if any(not 0 <= value <= trials for value in self.values) or any(
                sum(self.values[start : start + width]) != trials
                for start in range(0, len(self.values), width)
            ):
                raise ValueError("raw multinomial counts must be nonnegative and sum to trials")
        if self.generator not in ("PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937") or any(
            type(s) is not str or re.fullmatch(r"[0-9a-f]{64}", s) is None
            for s in (self.state_before, self.state_after)
        ):
            raise ValueError("raw draw requires supported generator and state digests")

    def array(self) -> NDArray[Any]:
        return np.asarray(self.values, dtype=self.dtype).reshape(self.shape)

    def replay(self, rng: np.random.Generator) -> NDArray[Any]:
        """Caller supplies the matching live pre-state; a digest does not recover a seed."""
        if (
            type(rng) is not np.random.Generator
            or type(rng.bit_generator).__name__ != self.generator
            or state_digest(rng) != self.state_before
        ):
            raise ValueError("raw draw replay requires its original generator pre-state")
        staged = copy.deepcopy(rng)
        result = numpy_draw(staged, self.distribution, self.shape, self.parameters)
        if (
            state_digest(staged) != self.state_after
            or np.asarray(result, dtype=self.dtype).tobytes() != self.array().tobytes()
        ):
            raise ValueError("raw draw replay differs from retained values or state")
        if state_digest(rng) != self.state_before:
            raise ValueError("caller RNG changed during raw draw replay")
        rng.bit_generator.state = staged.bit_generator.state
        return result
