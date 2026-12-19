"""Transactional numerical and categorical choices with task-wide preferences."""

import copy
from collections.abc import Generator
from contextlib import contextmanager

import numpy as np

from r0.modules.priors.lib.categorical_preferences import CategoricalDraw, CategoricalParameter
from r0.modules.priors.lib.categorical_sampling import CategoricalSampler
from r0.modules.priors.lib.joint_operation_registry import (
    JointOperationRegistry,
    JointOperationSpan,
    JointRegistryLimits,
)
from r0.modules.priors.lib.joint_sampling_records import (
    JointDecision,
    JointSamplingRecord,
    check_numerical_contract,
    numerical_policy,
    validate_name,
    validate_path,
)
from r0.modules.priors.lib.joint_streams import JointStreamLimits, stream_states, validate_streams
from r0.modules.priors.lib.parameter_preferences import (
    NumericalDraw,
    NumericalParameter,
    ParameterSampler,
)
from r0.modules.priors.lib.preference_limits import PreferenceLimits

_DEFAULT_LIMITS = PreferenceLimits()
_DEFAULT_REGISTRY_LIMITS = JointRegistryLimits()
_DEFAULT_STREAM_LIMITS = JointStreamLimits()


class JointSamplingContext:
    """One outer scope; categorical weight hyperpriors retain their nested scopes."""

    def __init__(
        self,
        rng: np.random.Generator,
        *,
        mode: str = "meta",
        categorical_policy: str = "shared",
        global_policy: str = "scalar-quantile-v1",
        limits: PreferenceLimits = _DEFAULT_LIMITS,
        registry_limits: JointRegistryLimits = _DEFAULT_REGISTRY_LIMITS,
        streams: dict[str, np.random.Generator] | None = None,
        stream_limits: JointStreamLimits = _DEFAULT_STREAM_LIMITS,
    ) -> None:
        if type(registry_limits) is not JointRegistryLimits:
            raise ValueError("joint context requires frozen registry limits")
        self._streams = validate_streams(rng, streams, stream_limits)
        self._stream_limits = stream_limits
        self._registry_limits = registry_limits
        self._operations: list[JointOperationSpan] = []
        self._operation_bytes = 0
        self._numerical = ParameterSampler(
            rng, default_mode=mode, global_policy=numerical_policy(global_policy), limits=limits
        )
        self._categorical = CategoricalSampler(
            rng, default_mode=mode, policy=categorical_policy, limits=limits
        )
        self._rng = rng
        self._events: list[JointDecision] = []
        self._snapshot: JointSamplingRecord | None = None
        self._path: tuple[str, ...] = ()
        self._closed = False
        self._busy = False
        self._completed: set[tuple[str, ...]] = set()
        self._roles: set[tuple[tuple[str, ...], str]] = set()
        self._counts = {"numerical": 0, "categorical": 0, "forced_identity": 0}
        self._mode = mode
        self._global_policy = global_policy
        self._contracts: dict[tuple[str, str], NumericalParameter] = {}
        self._limits = limits

    @classmethod
    def from_registry(
        cls, registry: JointOperationRegistry, rng: np.random.Generator
    ) -> "JointSamplingContext":
        """Continue completed named operations; the caller owns the next RNG state.

        This reconstructs cached preference laws and accounting, not provenance of
        an arbitrary supplied state. Full generator replay binds that state.
        """
        if type(registry) is not JointOperationRegistry:
            raise ValueError("joint continuation requires a frozen registry")
        record = registry.decisions
        result = cls(
            rng,
            mode=record.numerical.default_mode,
            categorical_policy=record.categorical.policy,
            global_policy=record.global_policy,
            limits=record.limits,
            registry_limits=registry.limits,
        )
        result._numerical = ParameterSampler.from_preferences(record.numerical, rng)
        result._categorical = CategoricalSampler.from_preferences(record.categorical, rng)
        result._events = list(record.events)
        result._snapshot = record
        result._operations = list(registry.operations)
        result._operation_bytes = sum(span.path_bytes for span in registry.operations)
        result._completed = {span.operation for span in registry.operations}
        result._roles = {(event.operation, event.role) for event in record.events}
        result._counts = {
            kind: sum(e.kind == kind for e in record.events)
            for kind in ("numerical", "categorical", "forced_identity")
        }
        for draw in record.numerical.draws:
            mode = (
                record.numerical.default_mode if draw.request.mode == "meta" else draw.request.mode
            )
            result._contracts[draw.request.name, mode] = draw.request
        return result

    def _available(self) -> None:
        if self._closed:
            raise ValueError("joint operation handle is closed")
        if self._busy:
            raise ValueError("joint context has an active child transaction")

    @property
    def operation(self) -> tuple[str, ...]:
        """Current owner path; the outer context has the empty path."""
        self._available()
        return self._path

    @contextmanager
    def transaction(self, name: str) -> Generator["JointSamplingContext"]:
        self._available()
        path = (*self._path, name)
        validate_path(path)
        if path in self._completed:
            raise ValueError("joint operation has already completed")
        opened = JointOperationSpan(path, len(self._events), len(self._events))
        operation_bytes = self._operation_bytes + opened.path_bytes
        self._registry_limits.admit(len(self._operations) + 1, operation_bytes)
        original_generators = (self._rng, *self._streams.values())
        initial_states = stream_states(original_generators, self._stream_limits)
        staged = copy.copy(self)
        staged._rng = copy.deepcopy(self._rng)
        staged._streams = copy.deepcopy(self._streams)
        staged._numerical = self._numerical.fork(staged._rng)
        staged._categorical = self._categorical.fork(staged._rng)
        staged._events = self._events.copy()
        slot = len(self._operations)
        staged._operations = [*self._operations, opened]
        staged._operation_bytes = operation_bytes
        staged._path = path
        staged._completed = self._completed.copy()
        staged._roles = self._roles.copy()
        staged._counts = self._counts.copy()
        staged._contracts = self._contracts.copy()
        self._busy = True
        try:
            yield staged
            validated = staged.freeze()
            staged._operations[slot] = JointOperationSpan(
                path, opened.event_start, len(staged._events)
            )
            # Prepare all record copies before changing any caller stream. A child
            # commits into its parent's staged generators; only the outer success
            # reaches the caller's generators. This is not a concurrency lock.
            numerical = staged._numerical.fork(self._rng)
            categorical = staged._categorical.fork(self._rng)
            events = staged._events.copy()
            operations = staged._operations.copy()
            completed = staged._completed.copy()
            roles = staged._roles.copy()
            counts = staged._counts.copy()
            contracts = staged._contracts.copy()
            staged_generators = (staged._rng, *staged._streams.values())
            stream_states(staged_generators, self._stream_limits)
            states = tuple(generator.bit_generator.state for generator in staged_generators)
            if stream_states(original_generators, self._stream_limits) != initial_states:
                raise ValueError("caller RNG changed during the joint transaction")
            for original, state in zip(original_generators, states, strict=True):
                original.bit_generator.state = state
            self._numerical = numerical
            self._categorical = categorical
            self._events = events
            self._snapshot = validated
            self._operations = operations
            self._operation_bytes = staged._operation_bytes
            self._completed = completed
            self._roles = roles
            self._counts = counts
            self._contracts = contracts
            # Successful operations own their path even when no named draws were needed.
            self._completed.add(path)
        finally:
            staged._closed = True
            self._busy = False

    def _event(self, role: str, kind: str, reason: str | None = None) -> JointDecision:
        self._available()
        index = None if kind == "forced_identity" else self._counts[kind]
        event = JointDecision(self._path, role, kind, index, reason)
        if (self._path, role) in self._roles:
            raise ValueError("joint decision role already belongs to an earlier draw")
        return event

    def _accept(self, event: JointDecision, rng: np.random.Generator | None = None) -> None:
        if rng is not None:
            self._rng.bit_generator.state = rng.bit_generator.state
        self._events.append(event)
        self._roles.add((event.operation, event.role))
        self._counts[event.kind] += 1

    def _remaining(self, other: dict[str, int]) -> PreferenceLimits:
        forced = self._counts["forced_identity"]
        counts = dict(
            max_draws=self._limits.max_draws - other["draws"] - forced,
            max_values=self._limits.max_values - other["values"],
            max_parameters=self._limits.max_parameters
            - other["parameters"]
            - len(self._events)
            + forced
            - 1,
        )
        if min(counts.values()) <= 0:
            raise ValueError("joint preference limit exceeded")
        return PreferenceLimits(**counts)

    def numerical(self, role: str, request: NumericalParameter) -> NumericalDraw:
        event = self._event(role, "numerical")
        if type(request) is not NumericalParameter:
            raise ValueError("joint numerical sampling requires a frozen request")
        mode = self._mode if request.mode == "meta" else request.mode
        key = (request.name, mode)
        check_numerical_contract(request, mode, self._global_policy, self._contracts.get(key))
        rng = copy.deepcopy(self._rng)
        sampler = self._numerical.fork(rng, limits=self._remaining(self._categorical.admission))
        draw = sampler.numerical(request)
        self._numerical = sampler.fork(self._rng, limits=self._limits)
        self._accept(event, rng)
        self._contracts[key] = request
        return draw

    def forced_identity(self, role: str, *, reason: str) -> JointDecision:
        event = self._event(role, "forced_identity", reason)
        numerical, categorical = self._numerical.admission, self._categorical.admission
        forced = self._counts["forced_identity"]
        self._limits.admit(
            draws=numerical["draws"] + categorical["draws"] + forced + 1,
            values=numerical["values"] + categorical["values"],
            parameters=numerical["parameters"]
            + categorical["parameters"]
            + len(self._events)
            - forced,
        )
        self._accept(event)
        return event

    def categorical(self, role: str, request: CategoricalParameter) -> CategoricalDraw:
        event = self._event(role, "categorical")
        rng = copy.deepcopy(self._rng)
        sampler = self._categorical.fork(rng, limits=self._remaining(self._numerical.admission))
        draw = sampler.categorical(request)
        self._categorical = sampler.fork(self._rng, limits=self._limits)
        self._accept(event, rng)
        return draw

    def freeze(self) -> JointSamplingRecord:
        self._available()
        # Transactions only append immutable decisions. Each new decision
        # owns exactly one numerical or categorical draw, or a forced identity.
        # A rolled back child never publishes its snapshot to the parent.
        previous = self._snapshot
        if previous is not None and len(previous.events) == len(self._events):
            return previous
        numerical = (
            previous.numerical
            if previous is not None and len(previous.numerical.draws) == self._counts["numerical"]
            else self._numerical.freeze()
        )
        categorical = (
            previous.categorical
            if previous is not None
            and len(previous.categorical.draws) == self._counts["categorical"]
            else self._categorical.freeze()
        )
        self._snapshot = JointSamplingRecord(
            numerical,
            categorical,
            tuple(self._events),
            global_policy=self._global_policy,
            limits=self._limits,
        )
        return self._snapshot

    def freeze_registry(self) -> JointOperationRegistry:
        """Snapshot completed operation ownership from the outer, idle context only."""
        self._available()
        if self._path:
            raise ValueError("joint registry snapshots require the outer context after completion")
        return JointOperationRegistry(
            self.freeze(), tuple(self._operations), limits=self._registry_limits
        )

    def stream(self, name: str) -> np.random.Generator:
        """Return a staged auxiliary stream inside a live, idle operation handle."""
        self._available()
        if not self._path:
            raise ValueError("joint streams are accessible only inside an operation")
        validate_name(name, "stream name")
        if name not in self._streams:
            raise ValueError("joint stream name is not registered")
        return self._streams[name]
