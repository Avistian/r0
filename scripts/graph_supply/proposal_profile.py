"""Sample the CPU cost of typed binary requests during the real learner trial."""

import cProfile
import pstats
from pathlib import Path


def selected(job):
    # Rotate through all four categorical fractions, including failed draws.
    return job.group == "typed" and job.classes == 2 and (job.address // 4) % 3 == 0


def run(draw, job):
    clock = cProfile.Profile()
    sample, receipt = clock.runcall(draw, job)
    profile = pstats.Stats(clock)
    hot = []
    for (filename, line, name), (_, calls, own, total, _) in profile.stats.items():
        # Suppress paths, object addresses and tiny calls. The denominator
        # still includes all measured self time. Inclusive costs overlap.
        if own < 0.002 and total < 0.05:
            continue
        tag = name.split(" at 0x")[0].replace("/", ".")
        key = f"{Path(filename).name}:{line}:{tag}"[:128]
        hot.append((key, calls, own, total))
    receipt["profile"] = dict(seconds=profile.total_tt, hot=sorted(hot))
    return sample, receipt
