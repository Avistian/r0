"""A deterministic work budget for the profiled scalar-metadata bottleneck."""

import cProfile
import pstats

from r0.modules.delivery import build_manifest
from r0.modules.generation import generate_requested_task, task_matches_request


def test_forest_online_validation_avoids_scalar_dataclass_inspections() -> None:
    request = next(s.request for s in build_manifest().tasks if s.stratum == "forest")
    profile = cProfile.Profile()
    with profile:
        item = generate_requested_task(request, request.start)
        assert item.training_eligible
        assert task_matches_request(item.task, request)
    inspections = sum(
        int(entry.ncalls.split("/")[0])
        for name, entry in pstats.Stats(profile).get_stats_profile().func_profiles.items()
        if name == "is_dataclass"
    )
    # The original implementation made 81,179 inspections. This is a work-count
    # guard through the public generator, not a machine-dependent latency gate.
    assert inspections < 10_000
