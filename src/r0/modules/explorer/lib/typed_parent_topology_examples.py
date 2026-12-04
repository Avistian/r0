"""Source-specific multi-parent compositions with explicit editable graph custody."""

from copy import deepcopy
from dataclasses import asdict
from typing import Any

from r0.modules import priors as p
from r0.modules.explorer.lib.typed_topology_examples import typed_topology_examples


def typed_parent_topology_examples() -> dict[str, Any]:
    # Three nodes with scalar latent widths and 16 rows keep generation small. The larger byte
    # limits are conservative metadata-admission bounds, not measured memory.
    linear = p.JointFunctionPrior(
        "lin", matrix=p.JointMatrixPrior(families=("gaussian",), simple_families=("gaussian",))
    )
    root = p.JointRootPrior(families=("gaussian",), function=linear)
    result: dict[str, Any] = {}
    for source in ("tabiclv2", "mitra2", "extension"):
        for example in typed_topology_examples().values():
            controls = deepcopy(example)
            request = controls["request"]
            family = request["family"]
            request["task"].update(features=1, signal_features=1, active_features=1)
            if family == "converted":
                request["converted"]["vocabularies"] = [["low", "high"]]
                request["converted"]["converter"]["function"] = asdict(linear)
                request["converted"]["converter"]["embeddings"] = asdict(root)
                request["pipeline"]["converter"] = asdict(
                    p.JointNumericalConverterPrior(allow_kumaraswamy=False, allow_activation=False)
                )
            memory_gib = 9 if family == "converted" else 3 if family == "functional" else 2
            request.update(
                version="typed-parent-topology-request-r0-v1",
                topology=asdict(p.FixedParentTopology(((), (), (0, 1)))),
                width_prior=asdict(p.JointWidthPrior(1, 2)),
                calibration_rows=2,
                root_prior=asdict(root),
                function_prior=asdict(linear),
                composition=asdict(
                    p.ParentCompositionPrior(
                        source=source,
                        mode="sample" if source == "mitra2" else "aggregate",
                        aggregation="max",
                    )
                ),
                limits=asdict(
                    p.CausalLimits(parameters=24_000_000, working_bytes=memory_gib * 1024**3)
                ),
                raw_limits=asdict(
                    p.RawDrawLimits(numbers=300_000, draws=16_000, working_bytes=512 * 1024**2)
                ),
            )
            result[f"Parent topology: {source} / {request['family']}"] = controls
    return result
