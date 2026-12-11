"""Spawn-safe CPU production with parent-owned event logging and explicit timings."""

import os
import pickle
import time
from dataclasses import dataclass
from typing import Any

import torch

from r0.modules.delivery.lib.contracts import TaskSpec
from r0.modules.delivery.lib.events import content_digest
from r0.modules.generation import generate_requested_task
from r0.modules.priors import TrainingTask


@dataclass
class Generated:
    payload: TrainingTask | bytes
    event: dict[str, Any]


def initialize_producer() -> None:
    # Spawn never inherits the trainer's initialized CUDA context. Each producer
    # uses CPU-only requests and one numerical-library thread.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def generate(index: int, spec: TaskSpec, serialize: bool = False) -> Generated:
    start, cpu = time.monotonic(), time.thread_time()
    item = generate_requested_task(spec.request, spec.request.start)
    generated_at = time.monotonic()
    # The public producer has already checked CPU placement and full request
    # provenance. Replaying the same provenance again here duplicates work.
    if item.task_id != spec.request.start or not item.training_eligible:
        raise ValueError("generated task is not eligible for the requested training index")
    validated_at = time.monotonic()
    content = content_digest(item.task)
    hashed_at = time.monotonic()
    # Bytes avoid torch multiprocessing's tensor-sharing/file-descriptor lifetime
    # protocol. Deserialization is measured separately in the consuming parent.
    payload = pickle.dumps(item.task, protocol=pickle.HIGHEST_PROTOCOL) if serialize else item.task
    finished = time.monotonic()
    return Generated(
        payload,
        dict(
            index=index,
            key=spec.identity,
            stratum=spec.stratum,
            started=start,
            finished=finished,
            cpu_seconds=time.thread_time() - cpu,
            generation_seconds=generated_at - start,
            validation_seconds=validated_at - generated_at,
            hash_seconds=hashed_at - validated_at,
            serialization_seconds=finished - hashed_at,
            content=content,
            targets=len(item.task.query_indices),
            pid=os.getpid(),
            numerical_threads=torch.get_num_threads(),
        ),
    )
