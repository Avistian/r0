"""Original serial rolling production path, unchanged across backend selection."""

# Internal delivery helper shares its owner's private state.
# pyright: reportPrivateUsage=false

import os
import time
from dataclasses import asdict
from typing import TYPE_CHECKING

from r0.modules.delivery.lib.compact import _file
from r0.modules.delivery.lib.compact_codec import write_episode
from r0.modules.delivery.lib.events import content_digest
from r0.modules.generation import generate_requested_task, task_matches_request

if TYPE_CHECKING:
    from r0.modules.delivery.lib.rolling import RollingDeliverySource


def produce_serial(source: "RollingDeliverySource", index: int) -> None:
    spec = source.manifest.tasks[index]
    with source._condition:
        source._ledger["failure"] = dict(index=index, key=spec.identity, error="interrupted draw")
        source._save()
    source.journal.emit(
        "generation_started",
        index=index,
        key=spec.identity,
        stratum=spec.stratum,
        request=asdict(spec.request),
    )
    started = time.monotonic()
    try:
        item = generate_requested_task(spec.request, spec.request.start)
        if not item.training_eligible or not task_matches_request(item.task, spec.request):
            raise ValueError("rolling generation refused or request mismatch")
        generated = time.monotonic()
        episode = item.task.episode()
        path = source._path(index)
        write_episode(path, episode, available_bytes=source.dataset_bytes_upper)
        with path.open("rb") as handle:
            os.fsync(handle.fileno())
        encoded = time.monotonic()
        file_record, task_content = _file(path), content_digest(item.task)
        hashed = time.monotonic()
        receipt = dict(
            file=file_record,
            source_task_id=episode.source_task_id,
            episode_id=episode.episode_id,
            request_identity=spec.identity,
            task_content=task_content,
        )
        source.journal.emit(
            "produced",
            index=index,
            key=spec.identity,
            stratum=spec.stratum,
            rows=len(episode.context) + len(episode.queries),
            context_rows=len(episode.context),
            features=len(episode.features),
            generation_seconds=generated - started,
            encode_seconds=encoded - generated,
            hash_seconds=hashed - encoded,
            receipt=receipt,
        )
        with source._condition:
            source._ledger["files"][str(index)] = dict(
                file=file_record,
                source_task_id=episode.source_task_id,
                episode_id=episode.episode_id,
                request_identity=spec.identity,
                task_content=task_content,
            )
            source._ledger["failure"] = None
            source._save()
            source.metrics["produced"] += 1
            source.metrics["production_seconds"] += time.monotonic() - started
            source._condition.notify_all()
    except Exception as error:
        with source._condition:
            source._ledger["failure"] = dict(index=index, key=spec.identity, error=str(error))
            source._save()
            source.journal.emit(
                "generation_failed",
                index=index,
                key=spec.identity,
                stratum=spec.stratum,
                error=str(error),
                seconds=time.monotonic() - started,
            )
        raise
