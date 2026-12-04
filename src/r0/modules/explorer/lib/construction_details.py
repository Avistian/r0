"""Compact construction provenance for the explorer's active frozen dataset."""

from typing import Any


def construction_details(recipe: dict[str, Any]) -> dict[str, Any] | None:
    if recipe.get("version") == "sampled-xgboost-functional-causal-v1":
        from r0.modules.explorer.lib.sampled_xgboost_examples import sampled_xgboost_details

        return sampled_xgboost_details(recipe)
    if recipe.get("version") in (
        "sampled-typed-topology-r0-v1",
        "sampled-typed-parent-topology-r0-v1",
    ):
        return {
            "kind": "typed-topology",
            "request": recipe["request"],
            "geometry": recipe["geometry"],
            "stream_engines": [s["engine"] for s in recipe["initial"]],
            "notice": "One retained topology feeds typed geometry and mechanisms. "
            "Replay keeps every construction stream; Next changes only task identity. "
            "Width and role laws remain explicit in the retained request. "
            "This composition is an r0 extension, not a complete paper reproduction.",
        }
    if recipe.get("version") == "population-xgboost-graph-v1":
        return {
            "kind": "population-xgboost",
            "population": recipe["population"],
            "fit_seed": recipe["fit_seed"],
            "fit_task_id": recipe["fit_task_id"],
            "fits": [
                {"node": fit["node"], "row_ids": fit["row_ids"], "plan": fit["realization"]["plan"]}
                for fit in recipe["fits"]
            ],
            "notice": "Frozen native XGBoost models fitted to actual synthetic parent rows. "
            "Replay and independent queries do not refit. Fitting tables retain their own row IDs.",
        }
    if recipe.get("version") == "gp-root-intervention-v1":
        return {
            "kind": "gp-root-intervention",
            "population_id": recipe["population"]["population_id"],
            "mode": recipe["change"]["mode"],
            "source": construction_details(recipe["base"]),
            "notice": "Retained GP intervention with its complete original source. "
            "Any original independent target fit remains unchanged. "
            "Replay preserves this comparison side. Open the original source for another change.",
        }
    if recipe.get("version") in (
        "gp-root-dag-v1",
        "gp-root-calibration-v1",
        "gp-root-calibration-query-v1",
    ):
        calibrated = recipe["version"] != "gp-root-dag-v1"
        fitting = recipe
        while fitting["version"] == "gp-root-calibration-query-v1":
            fitting = fitting["source"]
        original = recipe["original"] if calibrated else recipe
        return {
            "kind": "finite-gp-root-dag",
            "population_id": original["source"]["population_id"],
            "root_bindings": original["bindings"],
            "runtime": original["base"]["version"],
            "request": original["source"]["request"],
            "calibration": fitting["calibration"] if calibrated else None,
            "notice": "Finite GP columns feed the named root inputs; the causal graph "
            "defines targets. Replay preserves all original rows. Independent target "
            "calibration, when present, retains a separate fit population and never "
            "fits query rows. Inspect and edit the complete GP/root/graph draft below.",
        }
    if recipe.get("version") == "gp-column-target-link-v1":
        parent = recipe
        depth = 0
        while parent.get("version") == "gp-column-target-link-v1" and depth < 8:
            depth += 1
            parent = parent["parent"]
        return {
            "kind": "gp-linked-target-environment",
            "lineage_depth": depth,
            "root_environment": construction_details(parent),
            "target": recipe["target"],
            "notice": "Exact selected parent retained; same inputs and adapter streams. "
            "Only new target calibration uses original independent marginal inputs. "
            "Use reference and parent selectors to inspect or branch either saved side.",
        }
    if recipe.get("version") == "gp-column-target-recipe-v1":
        comparison = recipe["comparison"]
        return {
            "kind": "gp-target-environment",
            "population_id": comparison["original"]["population_id"],
            "mode": comparison["mode"],
            "fresh_seed": comparison["fresh_seed"],
            "side": recipe["side"],
            "original_target": comparison["original"]["target"],
            "replacement_target": comparison["replacement"],
            "notice": "Fixed original locations/kernels and independent calibration inputs. "
            "Both targets share matched/fresh innovations and adapter streams. "
            "This environment does not claim a new original GP population identity. "
            "Reopen the original population to construct a new comparison; "
            "reference and linked-edit controls preserve the selected environment.",
        }
    if recipe.get("version") == "gp-column-recipe-v1":
        population = recipe["source"]
        return {
            "kind": "finite-gp-columns",
            "population_id": population.get("population_id"),
            "request": population.get("request", population),
            "notice": "Joint finite GP feature rows with a frozen target mechanism. "
            "Replay preserves all locations, covariance factors, innovations and calibration. "
            "Construct a new population explicitly to change identity. Kernel settings, "
            "target weights and independent calibration are named r0 choices. "
            "No jitter or retries. Episode seed and task identity determine the population; "
            "the generic construction seed is unused by this deterministic request adapter.",
        }
    if recipe.get("version") in (
        "sampled-intervention-policy-v1",
        "sampled-typed-intervention-policy-v1",
    ):
        request = recipe["request"]
        return {
            "kind": "sampled-intervention-policy",
            "profile": request["profile"],
            "locations": request.get("locations", []),
            "retained_base_version": request["base"]["version"],
            "selected": recipe["selected"],
            "bounds": recipe["bounds"],
            "parameter_laws": request["parameter_laws"],
            "bounds_lifecycle": request["bounds_lifecycle"]
            if recipe["bounds"]
            else "not-used-soft"
            if request["kind"] == "soft"
            else "not-used",
            "mode": request["mode"],
            "population": request["population"],
            "policy_raw_draw_count": len(recipe["raw"]),
            "reference_raw_draw_count": len(recipe["reference_raw"]),
            "notice": "Selection, values and calibration remain frozen on Next/replay. "
            "Next changes query identities, not the intervention environment. "
            "Source selection and explicit r0 parameter laws are distinct. "
            "The complete receipt and all raw draws remain in the saved recipe.",
        }
    if recipe.get("version") == "xgboost-fitted-functional-causal-v1":
        return {
            "kind": "independent-xgboost-shared-vector",
            "notice": (
                "CPU histogram trees fitted once on independent iid normal inputs. "
                "Regression emits values; binary emits Bernoulli probabilities; multiclass "
                "emits a softmax vector. These are structural outputs, not native task labels. "
                "Next/replay preserve fitted functions. Reconstruct explicitly to refit. "
                "Raw inputs, targets, backend seed, parameters and native model are archived. "
                "Backend internal draws are not captured. This independent fitting lifecycle "
                "is an r0 adaptation; source ancestor/support/batch variants are separate."
            ),
            "fits": [
                {
                    "node": f["node"],
                    "actual_plan": f["realization"]["plan"],
                    "backend_parameters": f["realization"]["backend_parameters"],
                    "raw_draw_count": len(f["realization"]["raw"]),
                }
                for f in recipe["fits"]
            ],
        }
    if recipe.get("version") == "prototype-batch-network-realized-v1":
        from r0.modules.explorer.lib.networks import network_details

        return {
            **network_details(recipe["request"]["source"]),
            "kind": "prototype-batch-network",
            "population_identity": {
                "seed": recipe["seed"],
                "task_id": recipe["task_id"],
                "rows": recipe["request"]["source"]["task"]["rows"],
            },
            "population": recipe["population"],
            "notice": "Explicit batch reference: changing seed, task identity or rows reconstructs "
            "the bank and row weights. Replay retains this exact population. Count and "
            "temperature conventions are named r0 reconstructions, not uniquely specified "
            "paper laws. The bank is inspected here; edit the source/request to construct "
            "a linked new population. Internal network innovations remain a required follow-on.",
        }
    if recipe.get("version") == "network-observation-recipe-v1":
        return {
            "kind": "source-qualified-network-observations",
            "notice": "Full source and selection receipt retained. Selected internal channels "
            "are observations, not original network inputs. Pinned overlap may leak targets; "
            "aliases preserve it explicitly. Frozen Next preserves source/selection draws. "
            "Coordinate-root row-shape RNG behavior is source-dependent. P1 profiles retain "
            "equal-width sequential limits; r0 general selects propagated DAG block states. "
            "Causal references clamp "
            "observed channels while fixing hidden roots and structural innovations.",
            "receipt": recipe["observations"],
        }
    if recipe.get("version") == "standalone-network-innovations-v1":
        from r0.modules.explorer.lib.networks import network_details

        return {
            **network_details(recipe["source"]),
            "kind": "standalone-network-innovations",
            "innovation_plan": recipe["plan"],
            "statistics_sampling": recipe["sampling"],
            "compiled_node_count": len(recipe["nodes"]),
            "notice": (
                "Original network plus explicit internal row innovations; "
                "fixed masks and statistics stay frozen. Source placement/law profiles "
                "do not claim full prior reproduction."
            ),
        }
    if recipe.get("version") in (
        "standalone-network-v1",
        "network-input-view-v1",
        "network-input-view-v2",
    ):
        from r0.modules.explorer.lib.networks import network_details

        return network_details(recipe)
    if recipe.get("version") in (
        "population-fitted-functional-causal-v1",
        "sampled-population-fitted-functional-causal-v1",
    ):
        return {
            "kind": "explicit-population-fitted-trees",
            "parameter_samples": [
                {
                    "node": node,
                    "actual_plan": sample["plan"],
                    "profile": sample["prior"]["profile"],
                    "laws": sample["prior"]["laws"],
                    "parameter_source": sample["parameter_source"],
                    "row_binding": sample["row_binding"],
                    "lifecycle": sample["lifecycle"],
                    "backend_semantics": sample["backend_semantics"],
                    "unused_parameters": sample["unused_parameters"],
                    "raw_draw_count": len(sample["raw"]),
                }
                for node, sample in recipe.get("parameter_samples", [])
            ],
            "population": recipe["population"],
            "lifecycle": recipe["lifecycle"],
            "fit_seed": str(recipe["fit_seed"]),
            "fit_task_id": str(recipe["fit_task_id"]),
            "notice": "Explicit fit event then frozen replay. Support rows exclude query values; "
            "batch reference includes queries and changes function identity on refit. "
            "Mixed populations are independent. Source settings not disclosed by papers "
            "are explicit r0 choices; no full source reproduction or XGBoost claim.",
            "fits": [
                {
                    "node": f["node"],
                    "actual_plan": f["realization"]["plan"],
                    "mixed": f["realization"]["mixed"],
                    "source_contract": f["realization"]["source_contract"],
                    "cardinalities": f["realization"]["cardinalities"],
                    "backend_semantics": f["realization"]["backend_semantics"],
                    "raw_draw_count": len(f["realization"]["raw_draws"]),
                }
                for f in recipe["fits"]
            ],
        }
    if recipe.get("version") in (
        "fitted-functional-causal-v1",
        "sampled-fitted-functional-causal-v1",
    ):
        return {
            "kind": "independent-fitted-trees",
            "notice": (
                "Trees were fitted once on independent synthetic ancestor rows and targets. "
                "Queries never calibrate or refit them. This is an r0 adaptation; XGBoost and "
                "paper-specific refitting lifecycles remain pending. Classifier components "
                "emit category codes into the enclosing task adapter, not native task labels."
            ),
            "fits": [
                {
                    "node": fit["node"],
                    "family": fit["realization"]["plan"]["family"],
                    "task": fit["realization"]["plan"]["task"],
                    "rows": fit["realization"]["plan"]["rows"],
                    "input_law": fit["realization"]["input_law"],
                    "adaptation": fit["realization"]["adaptation"],
                    "backend_version": fit["realization"]["backend_version"],
                    "backend_seeds": fit["realization"]["backend_seeds"],
                    "combiners": [o["combiner"] for o in fit["realization"]["function"]["outputs"]],
                }
                for fit in recipe["fits"]
            ],
            "parameter_samples": [
                {
                    "node": node,
                    "profile": sample["prior"]["profile"],
                    "source": sample["source"],
                    "actual_plan": sample["plan"],
                    "laws": sample["prior"]["laws"],
                    "pinned_formula": (
                        "depth=min(4,2+floor(Exp(scale=2))); count=min(4,1+floor(Exp(scale=2)))"
                        if sample["prior"]["profile"] == "tabicl-pinned-depth-count-v1"
                        else None
                    ),
                    "backend_semantics": sample["backend_semantics"],
                    "lifecycle": sample["lifecycle"],
                    "unused_parameters": sample["unused_parameters"],
                    "raw_draw_count": len(sample["raw"]),
                }
                for node, sample in recipe.get("parameter_samples", [])
            ],
            "backend_randomness": "seeds/version retained; internal backend draws not captured",
        }
    if recipe.get("version") in ("native-vector-causal-v1", "sampled-native-vector-graph-v1"):
        runtime = recipe.get("recipe", recipe)
        return {
            "kind": "native-vector",
            "notice": (
                "One joint score equation per node; ordered logical variables emit continuous "
                "values or one-hot categorical state. Score width, variable count and encoded "
                "width are distinct. This heterogeneous layout is an r0 extension, not a "
                "claim of exact TabAbax reproduction."
            ),
            "domains": [[d["kind"] for d in n["domains"]] for n in runtime["nodes"]],
            "composition": recipe.get("request", {}).get("composition"),
        }
    if recipe.get("version") in ("converted-causal-v1", "sampled-converted-graph-v1"):
        runtime = recipe.get("recipe", recipe)
        return {
            "kind": "typed-category-converters",
            "notice": (
                "Categories are captured before structural innovation and node importance. "
                "Descendants consume the width-preserving numeric representation. Seven TabICL "
                "converter modes use frozen independent calibration (r0 adaptation). Optional "
                "non-Gaussian innovations are r0 extensions; "
                "frequency biases do not guarantee marginals."
            ),
            "converters": [
                [
                    {
                        "name": c["name"],
                        "mode": c["mode"],
                        "span": [c["start"], c["stop"]],
                        "vocabulary": c["vocabulary"],
                    }
                    for c in node["converters"]
                ]
                for node in runtime["nodes"]
            ],
            "composition": recipe.get("request", {}).get("composition"),
            "innovations": [
                p.get("noise", {"sigma": p["plan"]["sigma"]}) for p in recipe.get("pipelines", [])
            ],
        }
    pipelines = recipe.get("pipelines", [])
    if any(p.get("version") == "r0-innovation-pipeline-realization-v2" for p in pipelines):
        return {
            "kind": "r0-innovation-pipelines",
            "notice": (
                "Explicit r0 innovation laws; not the source Gaussian-only profile. "
                "Response scales use the pre-pipeline function output. Innovations enter "
                "after converter capture and before node importance. Independent fit "
                "populations use final ancestor states; query rows never fit laws."
            ),
            "composition": recipe.get("request", {}).get("composition"),
            "innovations": [p["noise"] for p in pipelines],
        }
    composition = recipe.get("composition", recipe.get("request", {}).get("composition"))
    if composition is None:
        return None
    return {
        "kind": "parent-composition",
        "composition": composition,
        "notice": (
            "Parent functions and their reduction are frozen with shared construction choices. "
            "TabICLv2 separates concat from per-parent aggregation. Mitra2 reduces the joint "
            "nonlinear output together with parent projections; weighted/neural parameter "
            "laws are r0 adaptations. The extension catalog is separately named."
        ),
    }
