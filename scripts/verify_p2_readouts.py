"""Retain native vector readout census with an independent permutation oracle."""

import argparse
import hashlib
import json
import math
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def run(out: Path) -> dict[str, object]:
    out.mkdir(parents=True, exist_ok=False)
    records: list[dict[str, object]] = []
    functions = p.JointFunctionPrior(
        functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",))
    )
    for engine in ("PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937"):
        for classes in (0, 2, 4):
            case = f"{engine}-{classes}"
            task = p.LinearRecipe(
                rows=16,
                context_rows=8,
                features=2,
                signal_features=2,
                active_features=2,
                task_type="regression"
                if not classes
                else "binary"
                if classes == 2
                else "multiclass",
                classes=classes,
            )
            role = p.NativeDomainPrior(
                kinds=(
                    "continuous" if not classes else "binary" if classes == 2 else "categorical",
                ),
                cardinalities=(max(2, classes),),
                emissions=("argmax",),
                frequency_laws=("uniform",),
            )
            request = p.TypedTopologyRequest(
                topology=p.FixedSizeTopologyHyperprior(6),
                task=task,
                family="native-vector",
                width_prior=p.JointWidthPrior(2, 4),
                calibration_rows=8,
                root_prior=p.JointRootPrior(families=("gaussian",), function=functions),
                function_prior=functions,
                native=p.NativeTopologyRoles(target=role),
                limits=p.CausalLimits(parameters=100_000_000, working_bytes=16 * 1024**3),
                raw_limits=p.RawDrawLimits(numbers=100_000_000, working_bytes=16 * 1024**3),
            )
            streams = [np.random.Generator(getattr(np.random, engine)(410 + i)) for i in range(5)]
            oracle = np.random.Generator(getattr(np.random, engine)(412))
            widths = tuple(
                math.floor(math.exp(math.log(2) + float(q) * math.log(2))) for q in oracle.random(6)
            )
            order = tuple(int(i) for i in oracle.permutation(6))
            graph = p.sample_typed_topology_graph(
                request,
                topology_rng=streams[0],
                named_rng=streams[1],
                raw_rng=streams[2],
                calibration_rng=streams[3],
                fit_rng=streams[4],
            )
            assert graph.geometry is not None
            assert graph.geometry.widths == widths
            assert graph.geometry.observed == tuple((i, 0) for i in order[:2])
            assert graph.geometry.target == (order[-1], 0)
            assert graph.runtime.observed == graph.geometry.observed
            assert graph.runtime.target == graph.geometry.target
            record = asdict(graph)
            (out / f"{case}.construction.json").write_text(json.dumps(record, sort_keys=True))
            generated = p.generate_task(graph, seed=71, task_id=len(records))
            assert generated.task_type == task.task_type
            assert len(generated.classes) == classes
            archive = out / f"{case}.zip"
            g.save_group(archive, [(len(records), generated)], max_bytes=20_000_000)
            loaded = next(g.load_group(archive))
            restored = p.recipe_from_dict(
                json.loads(loaded.recipe_json)["recipe"], limits=request.limits
            )
            assert restored == graph
            replay = p.generate_task(restored, seed=71, task_id=len(records))
            for field in ("inputs", "targets", "scores", "context_indices", "query_indices"):
                assert torch.equal(getattr(loaded, field), getattr(replay, field))
            assert p.explain_generation(loaded, [15, 0, 15], limits=request.limits)["rows"] == [
                15,
                0,
                15,
            ]
            records.append(
                {
                    "case": case,
                    "widths": widths,
                    "observed": graph.geometry.observed,
                    "target": graph.geometry.target,
                    "classes": classes,
                    "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                }
            )
    targets = sorted({record["target"][0] for record in records})
    assert len(targets) > 1
    assert any(i != 5 for i in targets)
    summary = {
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cases": len(records),
        "target_positions": targets,
        "records": records,
        "status": "PASS",
        "scope": "placement and replay; not a training diversity estimate",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().out), indent=2))
