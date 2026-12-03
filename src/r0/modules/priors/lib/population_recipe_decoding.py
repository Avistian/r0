"""Distinct explicit population recipe versions share strict archive dispatch."""

from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits


def population_recipe_from_dict(fields: dict[str, Any], *, limits: CausalLimits):
    version = fields.get("version", "linear-v1")
    if version == "sampled-batch-intervention-policy-v1":
        from r0.modules.priors.lib.batch_policy_decoding import batch_policy_from_dict

        return batch_policy_from_dict(fields, limits=limits)

    if version == "matched-batch-graph-intervention-v1":
        from r0.modules.priors.lib.batch_intervention_decoding import batch_intervention_from_dict

        return batch_intervention_from_dict(fields, limits=limits)

    if version == "row-population-chain-r0-v1":
        from r0.modules.priors.lib.population_chain_decoding import population_chain_from_dict

        return population_chain_from_dict(fields, limits=limits)
    if version == "population-xgboost-intervention-chain-r0-v1":
        from r0.modules.priors.lib.population_xgboost_chain_sampling import (
            population_xgboost_chain_from_dict,
        )

        return population_xgboost_chain_from_dict(fields, limits=limits)
    if version == "sampled-population-xgboost-policy-r0-v1":
        from r0.modules.priors.lib.population_xgboost_policy_sampling import (
            population_xgboost_policy_from_dict,
        )

        return population_xgboost_policy_from_dict(fields, limits=limits)

    if version == "sampled-i2-typed-actual-batch-v1":
        from r0.modules.priors.lib.i2_typed_batch_decoding import i2_typed_batch_from_dict

        return i2_typed_batch_from_dict(fields, limits=limits)
    if version == "sampled-i2-converted-geometry-v1":
        from r0.modules.priors.lib.i2_converted_output import i2_converted_from_dict

        return i2_converted_from_dict(fields, limits=limits)
    if version == "sampled-i2-actual-batch-v1":
        from r0.modules.priors.lib.i2_batch_output import i2_batch_from_dict

        return i2_batch_from_dict(fields, limits=limits)
    if version in (
        "sampled-i2-proposed-geometry-v1",
        "sampled-i2-pipeline-geometry-v2",
        "sampled-i2-parent-geometry-v3",
    ):
        from r0.modules.priors.lib.i2_geometry_output import i2_geometry_from_dict

        return i2_geometry_from_dict(fields, limits=limits)
    if version == "tabicl-retried-source-r0-v1":
        from r0.modules.priors.lib.tabicl_retry_decoding import tabicl_retried_source_from_dict

        return tabicl_retried_source_from_dict(fields, limits=limits)
    if version == "tabicl-addressed-source-r0-v1":
        from r0.modules.priors.lib.tabicl_addressed_source_output import (
            tabicl_addressed_source_from_dict,
        )

        return tabicl_addressed_source_from_dict(fields, limits=limits)
    if version == "tabicl-causal-mlp-v1":
        from r0.modules.priors.lib.tabicl_causal_output import tabicl_causal_mlp_from_dict

        return tabicl_causal_mlp_from_dict(fields, limits=limits)
    if version == "tabicl-addressed-noncausal-scm-r0-v1":
        from r0.modules.priors.lib.tabicl_fixed_scm_output import tabicl_addressed_scm_from_dict

        return tabicl_addressed_scm_from_dict(fields, limits=limits)
    if version == "tabicl-subgroup-tree-v1":
        from r0.modules.priors.lib.tabicl_subgroup_tree_output import tabicl_subgroup_tree_from_dict

        return tabicl_subgroup_tree_from_dict(fields, limits=limits)
    if version == "tabicl-addressed-mlp-r0-v1":
        from r0.modules.priors.lib.tabicl_fixed_output import tabicl_addressed_mlp_from_dict

        return tabicl_addressed_mlp_from_dict(fields, limits=limits)
    if version == "tabicl-converted-mlp-v1":
        from r0.modules.priors.lib.tabicl_converted_output import tabicl_converted_mlp_from_dict

        return tabicl_converted_mlp_from_dict(fields, limits=limits)
    if version == "tabicl-subgroup-scalar-mlp-v1":
        from r0.modules.priors.lib.tabicl_scalar_decoding import tabicl_scalar_mlp_from_dict

        return tabicl_scalar_mlp_from_dict(fields, limits=limits)
    if version == "tabicl-population-network-v1":
        from r0.modules.priors.lib.tabicl_population_output import (
            tabicl_population_network_from_dict,
        )

        return tabicl_population_network_from_dict(fields, limits=limits)
    if version == "p1-sampled-class-boundaries-r0-v1":
        from r0.modules.priors.lib.paper_class_boundaries import paper_boundaries_from_dict

        return paper_boundaries_from_dict(fields, limits)
    if version == "class-frequency-task-r0-v1":
        from r0.modules.priors.lib.class_frequency_task import class_frequency_recipe_from_dict

        return class_frequency_recipe_from_dict(fields, limits=limits)
    if version == "warmup-batch-graph-recipe-v1":
        from r0.modules.priors.lib.warmup_batch_task import warmup_batch_recipe_from_dict

        return warmup_batch_recipe_from_dict(fields, limits=limits)
    if version == "actual-typed-batch-graph-recipe-v1":
        from r0.modules.priors.lib.typed_batch_task import typed_batch_recipe_from_dict

        return typed_batch_recipe_from_dict(fields, limits=limits)
    if version == "actual-batch-graph-recipe-v1":
        from r0.modules.priors.lib.batch_graph_task import batch_graph_recipe_from_dict

        return batch_graph_recipe_from_dict(fields, limits=limits)
    if version == "sampled-row-population-policy-r0-v1":
        from r0.modules.priors.lib.population_policy_output import population_policy_from_dict

        return population_policy_from_dict(fields, limits=limits)
    if version == "gp-intervention-chain-r0-v1":
        from r0.modules.priors.lib.gp_chain_decoding import gp_chain_from_dict

        return gp_chain_from_dict(fields, limits=limits)
    if version == "sampled-gp-root-policy-v1":
        from r0.modules.priors.lib.gp_policy_decoding import gp_policy_from_dict

        return gp_policy_from_dict(fields, limits=limits)
    if version == "gp-root-intervention-v1":
        from r0.modules.priors.lib.gp_root_intervention_decoding import (
            gp_root_intervention_from_dict,
        )

        return gp_root_intervention_from_dict(fields, limits=limits)
    if version == "gp-root-calibration-query-v1":
        from r0.modules.priors.lib.gp_root_query_decoding import gp_root_calibration_query_from_dict

        return gp_root_calibration_query_from_dict(fields, limits=limits)
    if version in ("population-xgboost-graph-v1", "sampled-population-xgboost-graph-v1"):
        from r0.modules.priors.lib.xgboost_population_graph_decoding import (
            xgboost_population_graph_from_dict,
        )

        return xgboost_population_graph_from_dict(fields, limits=limits)
    if version in ("sampled-typed-topology-r0-v1", "sampled-typed-parent-topology-r0-v1"):
        from r0.modules.priors.lib.typed_topology_decoding import typed_topology_graph_from_dict

        return typed_topology_graph_from_dict(fields, limits=limits)
    if version == "gp-root-calibration-v1":
        from r0.modules.priors.lib.gp_root_calibration_decoding import gp_root_calibration_from_dict

        return gp_root_calibration_from_dict(fields, limits=limits)
    if version == "gp-root-dag-v1":
        from r0.modules.priors.lib.gp_root_decoding import gp_root_dag_from_dict

        return gp_root_dag_from_dict(fields, limits=limits)
    if version == "network-input-view-v2":
        from r0.modules.priors.lib.matched_network_view import matched_view_from_dict

        return matched_view_from_dict(fields, limits=limits)
    if version == "network-input-view-v1":
        from r0.modules.priors.lib.network_input_view import network_view_from_dict

        return network_view_from_dict(fields, limits=limits)
    if version == "sampled-joint-hyperprior-graph-v1":
        from r0.modules.priors.lib.joint_hyperprior_decoding import joint_hyperprior_graph_from_dict

        return joint_hyperprior_graph_from_dict(fields, limits=limits)
    if version == "sampled-hyperprior-graph-v1":
        from r0.modules.priors.lib.hyperprior_graph_decoding import hyperprior_graph_from_dict

        return hyperprior_graph_from_dict(fields, limits=limits)
    if version == "calibrated-population-query-v1":
        from r0.modules.priors.lib.calibrated_query_decoding import calibrated_query_from_dict

        return calibrated_query_from_dict(fields, limits=limits)
    if version == "calibrated-population-intervention-v1":
        from r0.modules.priors.lib.calibrated_population_intervention_decoding import (
            calibrated_intervention_from_dict,
        )

        return calibrated_intervention_from_dict(fields, limits=limits)
    if version == "calibrated-population-graph-v1":
        from r0.modules.priors.lib.population_calibration_decoding import (
            calibrated_population_from_dict,
        )

        return calibrated_population_from_dict(fields, limits=limits)
    if version == "network-observation-recipe-v1":
        from r0.modules.priors.lib.network_observation_recipe_decoding import (
            network_observation_recipe_from_dict,
        )

        return network_observation_recipe_from_dict(fields, limits=limits)
    if version == "gp-column-target-link-v1":
        from r0.modules.priors.lib.gp_target_links import gp_column_target_link_from_dict

        return gp_column_target_link_from_dict(fields, limits=limits)
    if version == "gp-column-target-recipe-v1":
        from r0.modules.priors.lib.gp_target_environment import gp_column_target_recipe_from_dict

        return gp_column_target_recipe_from_dict(fields, limits=limits)
    if version == "gp-column-recipe-v1":
        from r0.modules.priors.lib.gp_column_decoding import gp_column_recipe_from_dict

        return gp_column_recipe_from_dict(fields, limits=limits)
    if (
        "parent_rows" in fields
        and "observed_rows" in fields
        and fields.get("version")
        not in ("recursive-population-v1", "recursive-population-intervention-v1")
    ):
        raise ValueError("population archive requires its explicit version")
    if (
        "bindings" in fields
        and "request" in fields
        and fields.get("version") != "recursive-population-graph-v1"
    ):
        raise ValueError("population DAG archive requires its explicit version")
    if {"base", "change", "samples", "inputs"} <= fields.keys() and fields.get(
        "version"
    ) != "recursive-population-graph-intervention-v1":
        raise ValueError("population DAG intervention requires its explicit version")
    version = fields.get("version", "linear-v1")
    if version == "sampled-i2-typed-actual-batch-v1":
        from r0.modules.priors.lib.i2_typed_batch_decoding import i2_typed_batch_from_dict

        return i2_typed_batch_from_dict(fields, limits=limits)
    if version == "sampled-i2-converted-geometry-v1":
        from r0.modules.priors.lib.i2_converted_output import i2_converted_from_dict

        return i2_converted_from_dict(fields, limits=limits)
    if version == "sampled-i2-actual-batch-v1":
        from r0.modules.priors.lib.i2_batch_output import i2_batch_from_dict

        return i2_batch_from_dict(fields, limits=limits)
    if version == "gp-root-dag-v1":
        from r0.modules.priors.lib.gp_root_decoding import gp_root_dag_from_dict

        return gp_root_dag_from_dict(fields, limits=limits)
    if version == "network-input-view-v2":
        from r0.modules.priors.lib.matched_network_view import matched_view_from_dict

        return matched_view_from_dict(fields, limits=limits)
    if version == "network-input-view-v1":
        from r0.modules.priors.lib.network_input_view import network_view_from_dict

        return network_view_from_dict(fields, limits=limits)
    if version == "sampled-joint-hyperprior-graph-v1":
        from r0.modules.priors.lib.joint_hyperprior_decoding import joint_hyperprior_graph_from_dict

        return joint_hyperprior_graph_from_dict(fields, limits=limits)
    if version == "sampled-hyperprior-graph-v1":
        from r0.modules.priors.lib.hyperprior_graph_decoding import hyperprior_graph_from_dict

        return hyperprior_graph_from_dict(fields, limits=limits)
    if version == "network-observation-recipe-v1":
        from r0.modules.priors.lib.network_observation_recipe_decoding import (
            network_observation_recipe_from_dict,
        )

        return network_observation_recipe_from_dict(fields, limits=limits)
    if version == "gp-column-target-link-v1":
        from r0.modules.priors.lib.gp_target_links import gp_column_target_link_from_dict

        return gp_column_target_link_from_dict(fields, limits=limits)
    if version == "recursive-population-graph-intervention-v1":
        from r0.modules.priors.lib.population_graph_intervention_decoding import (
            population_graph_intervention_from_dict,
        )

        return population_graph_intervention_from_dict(fields, limits=limits)
    if version == "recursive-population-graph-v1":
        from r0.modules.priors.lib.recursive_population_graph_decoding import (
            recursive_population_graph_from_dict,
        )

        return recursive_population_graph_from_dict(fields, limits=limits)
    if version == "recursive-population-intervention-v1":
        from r0.modules.priors.lib.recursive_population_decoding import (
            recursive_population_intervention_from_dict,
        )

        return recursive_population_intervention_from_dict(fields, limits=limits)
    if version == "recursive-population-v1":
        from r0.modules.priors.lib.recursive_population_decoding import (
            recursive_population_from_dict,
        )

        return recursive_population_from_dict(fields, limits=limits)
    return None
