"""Fresh heterogeneous native vectors participate in saved and online quality retries."""

import copy
import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def vector_source(family: str = "disc", parent: bool = False):
    continuous = p.NativeDomainPrior(kinds=("continuous",))
    category = p.AsymmetricNativeDomainPrior(
        kinds=("categorical",),
        cardinalities=(3,),
        emissions=("softmax",),
        concentration_vectors=((1.0, 2.0, 4.0),),
    )
    function = p.JointFunctionPrior(
        functions=family,
        discretization_centers=2,
        matrix=p.JointMatrixPrior(families=("gaussian",)),
    )
    graph = p.NativeVectorGraphRequest(
        parents=((), (0,)),
        domains=((continuous, category), (category, continuous)),
        observed=((0, 0), (0, 1)),
        target=(1, 0),
        rows=32,
        context_rows=16,
        calibration_rows=32,
        root_prior=p.JointRootPrior(families=("gaussian",), function=function),
        function_prior=function,
        mode="local",
    )
    if parent:
        graph = replace(
            graph,
            parents=((), (), (0, 1)),
            domains=(graph.domains[0], graph.domains[0], graph.domains[1]),
            target=(2, 0),
            composition=p.ParentCompositionPrior(
                source="extension",
                mode="aggregate",
                aggregation="weighted",
            ),
        )
    return g.request_from_dict(
        {
            "seed": 202,
            "count": 1,
            "max_seconds": 120,
            "max_bytes": 16777216,
            "construction": {
                "seed": 8,
                "controls_json": json.dumps(
                    {
                        "topology": "sampled-native-vector",
                        **asdict(graph),
                    }
                ),
            },
        }
    )


def test_fresh_vector_quality_saved_online_and_resume(tmp_path: Path):
    request = g.source_quality_request(
        vector_source(),
        p.SourceQualityPolicy(
            "op",
            max_attempts=1,
            signal_check=False,
            require_class_match=False,
        ),
        retry_seed=73,
    )
    result = g.run_generation(request, tmp_path)
    assert (result.completed, result.failed) == (1, 0)
    saved = next(g.load_group(next(tmp_path.rglob("*.zip"))))
    assert saved.inputs.shape == (32, 2)
    assert len(saved.classes) == 3
    assert [feature.kind for feature in saved.feature_schema] == [
        "continuous",
        "categorical",
    ]
    with g.OnlineDatasetStream(request, workers=1) as stream:
        item = next(stream)
        assert item.task.recipe_json == saved.recipe_json
        assert torch.equal(item.task.inputs, saved.inputs)
        assert torch.equal(item.task.targets, saved.targets)
        state = g.OnlineStreamState.from_dict(stream.state_dict())
    with g.OnlineDatasetStream(request, workers=1, state=state) as resumed:
        replayed = next(resumed)
        assert replayed.task.recipe_json == saved.recipe_json
        resumed.acknowledge(replayed.task_id, used_for_training=False)
        assert resumed.state_dict()["trained"] == 0
    with pytest.raises(ValueError, match="online state differs"):
        g.OnlineDatasetStream(replace(request, seed=203), state=state)
    assert g.run_generation(request, tmp_path).attempted == 0


@pytest.mark.parametrize(
    ("family", "parent"),
    [
        ("lin", False),
        ("quad", False),
        ("gp", False),
        ("disc", False),
        ("tree", False),
        ("em", False),
        ("mlp", False),
        ("prod", False),
        ("disc", True),
    ],
)
def test_frozen_vector_archive_preserves_legacy_emission_and_rejects_tampering(
    family: str,
    parent: bool,
):
    source = vector_source(family, parent)
    assert source.construction is not None
    graph = source.construction.build(p.CausalLimits(), episode_seed=202, task_id=0)
    assert type(graph) is p.SampledNativeVectorGraph
    original = p.generate_task(graph, seed=202, task_id=0)
    archived = p.native_vector_graph_from_dict_frozen(asdict(graph))
    frozen = p.generate_frozen_native_vector(archived, seed=202, task_id=0)
    assert frozen.recipe_json == original.recipe_json
    assert frozen.mechanism_json == original.mechanism_json
    assert torch.equal(frozen.inputs, original.inputs)
    assert torch.equal(frozen.targets, original.targets)
    # Authored logical-variable readout remains distinct from categorical state width.
    assert frozen.inputs.shape == (32, 2)
    assert len(frozen.classes) == 3
    bad = copy.deepcopy(asdict(graph))
    bad["recipe"]["observed"] = ((0, 1), (0, 0))
    with pytest.raises(ValueError, match="construction differs"):
        p.native_vector_graph_from_dict_frozen(bad)
