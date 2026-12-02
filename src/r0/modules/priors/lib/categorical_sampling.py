"""Explicit-RNG named categorical sampling with retained scope and admission."""

import copy

import numpy as np

from r0.modules.priors.lib.categorical_preferences import (
    CategoricalDraw,
    CategoricalParameter,
    CategoricalPreference,
    CategoricalPreferences,
    categorical_weight_requests,
)
from r0.modules.priors.lib.dirichlet_catalogs import DirichletCatalogWeights, catalog_policy
from r0.modules.priors.lib.parameter_preferences import ParameterSampler
from r0.modules.priors.lib.preference_limits import PreferenceLimits
from r0.modules.priors.lib.weight_vectors import PolynomialWeightVector

_DEFAULT_LIMITS = PreferenceLimits()


class CategoricalSampler:
    def __init__(
        self,
        rng: np.random.Generator,
        *,
        default_mode: str = "meta",
        policy: str = "shared",
        limits: PreferenceLimits = _DEFAULT_LIMITS,
    ) -> None:
        if type(rng) is not np.random.Generator or default_mode not in ("local", "global", "meta"):
            raise ValueError(
                "categorical sampler requires an injected Generator and supported mode"
            )
        if type(limits) is not PreferenceLimits:
            raise ValueError("categorical sampler requires frozen limits")
        self._catalog_policy = catalog_policy(policy)
        if self._catalog_policy is not None and default_mode != "meta":
            raise ValueError("Dirichlet catalog policy requires meta mode")
        self._policy = policy
        self._rng = rng
        self._default_mode = default_mode
        self._limits = limits
        self._preferences: list[CategoricalPreference] = []
        self._draws: list[CategoricalDraw] = []
        self._keys: dict[tuple[str, str], int] = {}
        self._parameters = (
            self._catalog_policy.parameter_count if self._catalog_policy is not None else 0
        )
        self._draw_count = 0
        self._value_count = 0

    @classmethod
    def from_preferences(
        cls, record: CategoricalPreferences, rng: np.random.Generator
    ) -> "CategoricalSampler":
        """Retain cached laws and ownership while continuing on an injected stream."""
        if type(record) is not CategoricalPreferences:
            raise ValueError("categorical continuation requires frozen preferences")
        result = cls(
            rng, default_mode=record.default_mode, policy=record.policy, limits=record.limits
        )
        result._preferences = list(record.preferences)
        result._draws = list(record.draws)
        result._keys = {(p.request.name, p.mode): i for i, p in enumerate(record.preferences)}
        result._parameters = record.parameter_count
        result._draw_count = record.draw_count
        result._value_count = record.value_count
        return result

    @property
    def admission(self) -> dict[str, int]:
        return dict(draws=self._draw_count, values=self._value_count, parameters=self._parameters)

    def fork(
        self, rng: np.random.Generator, *, limits: PreferenceLimits | None = None
    ) -> "CategoricalSampler":
        """Copy scope bookkeeping onto an injected stream, sharing frozen records."""
        if type(rng) is not np.random.Generator:
            raise ValueError("sampling fork requires an injected Generator")
        fork = copy.copy(self)
        fork._rng = rng
        if limits is not None:
            if type(limits) is not PreferenceLimits:
                raise ValueError("sampling fork requires frozen limits")
            limits.admit(**self.admission)
            fork._limits = limits
        fork._preferences = self._preferences.copy()
        fork._draws = self._draws.copy()
        fork._keys = self._keys.copy()
        return fork

    def categorical(self, request: CategoricalParameter) -> CategoricalDraw:
        if type(request) is not CategoricalParameter:
            raise ValueError("categorical sampling requires a frozen request")
        mode = self._default_mode if request.mode == "meta" else request.mode
        key = (request.name, mode)
        reference = self._keys.get(key)
        if (
            reference is not None
            and self._preferences[reference].request.choices != request.choices
        ):
            raise ValueError("categorical choice contract changed for a cached name")
        if mode == "meta" and self._policy == "refresh":
            reference = None
        concentration = (
            self._catalog_policy.concentration(request.name)
            if self._catalog_policy is not None and mode == "meta"
            else None
        )
        additional = 3 + int(reference is None and mode == "global")
        if reference is None and mode == "meta":
            # Two singleton Beta requests cost 22, the polynomial vector 2*n+2.
            additional += (
                len(request.choices) + 1
                if concentration is not None
                else 24 + 2 * len(request.choices)
            )
        new_hyper = 2 if reference is None and mode == "meta" and concentration is None else 0
        self._limits.admit(
            draws=self._draw_count + 1 + new_hyper,
            values=self._value_count + 1 + new_hyper,
            parameters=self._parameters + additional,
        )
        staged = copy.deepcopy(self._rng) if concentration is not None else self._rng
        if reference is None:
            reference = len(self._preferences)
            if concentration is not None:
                masses = DirichletCatalogWeights(
                    tuple(
                        float(v)
                        for v in staged.gamma(
                            concentration / len(request.choices), size=len(request.choices)
                        )
                    ),
                    concentration,
                )
                preference = CategoricalPreference(request, mode, weights=masses)
            elif mode == "meta":
                hyper = ParameterSampler(self._rng)
                decay, scale = (
                    hyper.numerical(r).values[0]
                    for r in categorical_weight_requests(len(request.choices))
                )
                weights = PolynomialWeightVector(
                    tuple(float(v) for v in self._rng.normal(size=len(request.choices))),
                    decay=decay,
                    log_noise_scale=scale,
                    permutation=tuple(int(i) for i in self._rng.permutation(len(request.choices))),
                )
                preference = CategoricalPreference(
                    request, mode, weights=weights, hyperparameters=hyper.freeze()
                )
            else:
                preference = CategoricalPreference(
                    request, mode, float(self._rng.random()) if mode == "global" else None
                )
        else:
            preference = self._preferences[reference]
        unit = preference.unit if mode == "global" else float(staged.random())
        assert unit is not None
        index = preference.choose(unit)
        draw = CategoricalDraw(request, reference, unit, index, request.choices[index])
        if concentration is not None:
            self._rng.bit_generator.state = copy.deepcopy(staged.bit_generator.state)
        if reference == len(self._preferences):
            self._keys[key] = reference
            self._preferences.append(preference)
        self._draws.append(draw)
        self._parameters += additional
        self._draw_count += 1 + new_hyper
        self._value_count += 1 + new_hyper
        return draw

    def freeze(self) -> CategoricalPreferences:
        return CategoricalPreferences(
            tuple(self._preferences),
            tuple(self._draws),
            self._default_mode,
            self._limits,
            policy=self._policy,
            version="categorical-preferences-v2"
            if self._catalog_policy is not None
            else "categorical-preferences-v1",
        )
