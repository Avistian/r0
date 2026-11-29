"""Fresh proposal campaigns retain old controls and expose explicit new coverage."""

import json

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.campaign_source_proposals import source_proposal_campaign_strata
from r0.modules.generation.lib.requests import generate_requested, record_matches


def test_v11_preserves_previous_cells_and_exact_100m_budget():
    limits = p.CausalLimits(parameters=8_000_000, working_bytes=1024**3)
    previous = g.generator_campaign(
        version="generator-campaign-candidate-v10", causal_limits=limits
    )
    current = g.generator_campaign(version="generator-campaign-candidate-v11", causal_limits=limits)
    old = {s.key: s for s in previous.strata}
    new = {s.key: s for s in current.strata}
    assert len(new) == len(old) + 180 == 1612
    for key, before in old.items():
        after = new[key]
        assert before.request == after.request
        assert before.minimum == after.minimum
        assert dict(before.tags) | {"campaign": "generator-campaign-candidate-v11"} == dict(
            after.tags
        )
    allocations = g.coverage_allocations(current)
    assert sum(a.count for a in allocations) == 100_000_000
    assert all(a.count >= 1000 for a in allocations)
    added = [s for s in current.strata if s.key not in old]
    assert len([s for s in added if dict(s.tags)["group"] == "source-i1"]) == 36
    assert len([s for s in added if dict(s.tags)["group"] == "source-i2"]) == 144
    assert {dict(s.tags)["family"] for s in added if s.key.startswith("source-i2.")} == {
        "lin",
        "quad",
        "gp",
        "tree",
        "disc",
        "em",
        "mlp",
        "prod",
    }


def test_added_campaign_requests_generate_and_match():
    limits = p.CausalLimits(parameters=8_000_000, working_bytes=1024**3)
    strata = {
        s.key: s
        for s in source_proposal_campaign_strata(
            seed=30, minimum=1, limits=limits, version="generator-campaign-candidate-v11"
        )
    }
    for key in (
        "source-i1.tree.compact.regression.causal",
        "source-i2.lin.regression.meta.unfiltered",
    ):
        request = strata[key].request
        task = generate_requested(request, 0)
        record = json.loads(task.recipe_json)
        assert record_matches(record, request, 0)
        trace = p.explain_generation(task, [0], limits=limits)
        assert trace["signal_max_error"] == trace["target_max_error"] == 0
