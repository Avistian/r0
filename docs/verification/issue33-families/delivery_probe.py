import json
import sys
import time

import torch

from r0.modules.delivery import build_manifest
from r0.modules.delivery.lib.events import content_digest
from r0.modules.generation import generate_requested_task, task_matches_request

torch.set_num_threads(1)
extra = sys.argv[1] == "before"
results = []
for spec in build_manifest().tasks:
    samples = []
    for repeat in range(6):
        start = time.perf_counter()
        item = generate_requested_task(spec.request, spec.request.start)
        generated = time.perf_counter()
        if extra:
            assert task_matches_request(item.task, spec.request)
        assert item.training_eligible
        validated = time.perf_counter()
        digest = content_digest(item.task)
        hashed = time.perf_counter()
        episode = item.task.episode()
        finished = time.perf_counter()
        if repeat:
            samples.append(
                dict(
                    producer=generated - start,
                    caller=validated - generated,
                    hash=hashed - validated,
                    episode=finished - hashed,
                    total=finished - start,
                    task_hash=digest,
                    episode_hash=content_digest(episode),
                )
            )
    results.append(dict(stratum=spec.stratum, samples=samples))
print(json.dumps(results))
