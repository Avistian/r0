"""Fresh-mechanism admission for explicitly addressed quality source controllers."""

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from r0.modules.generation.lib.requests import RunRequest


def quality_request_is_fresh(request: "RunRequest") -> bool:
    from r0.modules.generation.lib.coverage import fresh_source_request
    from r0.modules.generation.lib.quality_retry import quality_controls

    source = quality_controls(request)[0]
    assert request.construction is not None
    if source.construction is not None and json.loads(request.construction.controls_json)[
        "version"
    ] in ("source-quality-retry-r0-v2", "source-quality-retry-r0-v3"):
        # Admission above validates the source adapter before this whitelist.
        return json.loads(source.construction.controls_json).get("topology") in (
            "sampled-native",
            "sampled-native-vector",
            "sampled-converted",
        )
    return fresh_source_request(source)
