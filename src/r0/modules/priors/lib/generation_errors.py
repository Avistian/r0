"""Typed rejection categories; callers must not classify arbitrary message text."""


class GenerationResourceError(ValueError):
    """A declared generation resource budget rejected an operation."""


class MomentCertificationError(ValueError):
    """Required finite moments could not be certified; not proof of divergence."""
