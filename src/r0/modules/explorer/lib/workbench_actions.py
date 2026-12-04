"""Read-only workbenches and diagnostics bound to the active dataset."""

from typing import TYPE_CHECKING, Any, cast

from r0.modules.explorer.lib.construction import caller_limits

if TYPE_CHECKING:
    from r0.modules.explorer.lib.session import ExplorerSession


def workbench_action(
    session: "ExplorerSession", action: str, data: dict[str, Any]
) -> dict[str, Any] | None:
    if action == "construction_task":
        from r0.modules.explorer.lib.construction import construction_task_metadata

        return construction_task_metadata(data)
    if action == "learning_flows":
        from r0.modules.explorer.lib.learning_flow_examples import learning_flow_examples

        return {action: learning_flow_examples()}
    if action not in (
        "rejection_view",
        "observation_compare",
        "tree_response",
        "tree_workbench",
        "observation_view",
        "difficulty_view",
        "dual_target_view",
        "dual_target_export",
    ):
        return None
    if session.task is None:
        raise ValueError("generate or open a dataset before inspecting it")
    if data.get("expected_episode_id", session.task.episode_id) != session.task.episode_id:
        raise ValueError("active dataset changed; refresh the displayed dataset")
    if action == "rejection_view":
        if "cohort" in data:
            from r0.modules.explorer.lib.rejection_cohort import inspect_rejection_cohort

            return inspect_rejection_cohort(session.output_dir, data)
        from r0.modules.explorer.lib.rejection_view import inspect_rejection_view

        return {action: inspect_rejection_view(session.task, data)}
    if action in ("dual_target_view", "dual_target_export"):
        from r0.modules.explorer.lib.dual_target_actions import dual_target_action

        return dual_target_action(session.task, action, data)
    if action == "tree_response":
        from r0.modules.explorer.lib.tree_response_view import inspect_tree_response

        return {
            action: inspect_tree_response(
                session.task,
                row=data.get("row", 0),
                component=data.get("component"),
                axes=data.get("axes"),
                points=data.get("points", 9),
                limits=caller_limits(data),
            )
        }
    if action == "observation_compare":
        from r0.modules.explorer.lib.observation_compare import (
            compare_observation_view,
            observation_compare_draft,
        )

        if data.get("draft") is True:
            return {action: observation_compare_draft(session.task)}
        seed = data.get("seed", 0)
        if type(seed) is str and seed.isascii() and seed.isdecimal():
            seed = int(seed)
        if type(seed) is not int:
            raise ValueError("Observation comparison requires valid column and seed")
        document = data.get("document")
        if type(document) is not dict:
            raise ValueError("Observation comparison requires a JSON object of public controls")
        return {
            action: compare_observation_view(
                session.task,
                cast(dict[str, Any], document),
                data.get("indices", [0]),
                seed=seed,
                column_start=data.get("column_start", 0),
                limits=caller_limits(data),
            )
        }
    if action == "difficulty_view":
        from r0.modules.explorer.lib.difficulty_view import inspect_difficulty_view

        return {action: inspect_difficulty_view(session.task)}
    if action == "observation_view":
        from r0.modules.explorer.lib.observation_view import inspect_observation_view

        return {
            action: inspect_observation_view(
                session.task,
                data.get("indices", [0]),
                column_start=data.get("column_start", 0),
                limits=caller_limits(data),
            )
        }
    from r0.modules.explorer.lib.tree_workbench import inspect_tree_workbench

    return {
        action: inspect_tree_workbench(
            session.task, data.get("indices", [0]), limits=caller_limits(data)
        )
    }
