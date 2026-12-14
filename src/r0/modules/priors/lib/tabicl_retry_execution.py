"""Bounded source retry control flow, independent of fitting and storage."""

from collections.abc import Callable

from r0.modules.priors.lib.tabicl_retry_request import TabICLRetryRequest


class TabICLRetryExhausted(RuntimeError):
    """Strict operational policy preserves every failed candidate for inspection."""

    def __reduce__(self) -> tuple[object, ...]:
        """Reconstruct evidence with its original constructor across process workers."""
        return type(self), (self.attempts,), self.__dict__

    def __init__(self, attempts: tuple[object, ...]):
        super().__init__(f"TabICL source exhausted {len(attempts)} whole-table attempts")
        self.attempts = attempts


def run_retry_attempts[T](
    request: TabICLRetryRequest,
    *,
    build: Callable[[int, bool], T],
    accepted: Callable[[T], bool],
) -> tuple[T, ...]:
    """Build fresh tables until first success; backend/resource errors propagate.

    The callback receives the zero-based attempt and whether source filtering is
    eligible. It must still perform postprocessing before any eligible filter.
    A returned tuple on exhaustion is retained evidence, not a success signal;
    callers must inspect the final attempt's acceptance predicate.
    """
    if type(request) is not TabICLRetryRequest:
        raise ValueError("retry execution requires its exact request")
    request.__post_init__()
    attempts: list[T] = []
    for index in range(request.max_attempts):
        attempt = build(index, index <= 5)
        attempts.append(attempt)
        result = accepted(attempt)
        if type(result) is not bool:
            raise ValueError("retry acceptance must be an explicit boolean")
        if result:
            return tuple(attempts)
    retained = tuple(attempts)
    if request.exhaustion == "raise":
        raise TabICLRetryExhausted(retained)
    return retained
