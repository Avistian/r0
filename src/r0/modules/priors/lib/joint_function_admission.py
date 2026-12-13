"""Admit source function constructions and retained metadata before raw arrays."""

from dataclasses import fields, is_dataclass
from typing import TYPE_CHECKING, Any, cast

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.float_matrix import float_matrix_width
from r0.modules.priors.lib.joint_activation_plans import JointActivationPlan
from r0.modules.priors.lib.joint_function_plans import JointFunctionPlan
from r0.modules.priors.lib.joint_matrix_plans import JointMatrixPlan
from r0.modules.priors.lib.joint_matrix_realization import matrix_realization_parameters
from r0.modules.priors.lib.joint_sampling_records import JointSamplingRecord
from r0.modules.priors.lib.record_cost_scope import record_costs


def function_record_cost(value: Any, limits: CausalLimits) -> tuple[int, int]:
    """Count serialized numeric fields and estimated storage without copying records."""
    numbers, storage, nodes = 0, 0, 0
    node_limit = 16 * limits.parameters + 64 * limits.nodes

    # Strong references prevent identity reuse. Entries exist only for this scope;
    # mutable records and their ancestors are never memoized. Costs still charge
    # every occurrence, even when Python shares the same immutable subtree.
    scoped = record_costs.get()
    memo: dict[int, tuple[Any, int, int, int, int]] = {} if scoped is None else scoped

    def visit(item: Any, depth: int) -> int:
        nonlocal numbers, storage, nodes
        if TYPE_CHECKING:
            kind = cast("type[Any]", type(item))
        else:
            kind = type(item)
        record_fields = ()
        cached = memo.get(id(item)) if kind not in (int, float, bool, str, type(None)) else None
        if cached is not None:
            _, extra_numbers, extra_storage, extra_nodes, height = cached
            if (
                depth + height <= 32
                and nodes + extra_nodes <= node_limit
                and numbers + extra_numbers <= limits.parameters
                and storage + extra_storage <= limits.working_bytes
            ):
                numbers += extra_numbers
                storage += extra_storage
                nodes += extra_nodes
                return height
            # Walk on a boundary failure to preserve the original first error.
        before = numbers, storage, nodes
        height = 0
        immutable = True
        nodes += 1
        if depth > 32 or nodes > node_limit:
            raise ValueError("function metadata traversal limit exceeded")
        if kind in (int, float, bool):
            numbers += 1
            storage += 64
        elif kind is str:
            text: str = item
            if len(text) > limits.working_bytes:
                raise ValueError("function metadata text limit exceeded")
            storage += len(text.encode("utf-8"))
        elif kind is tuple:
            storage += 32
        elif item is not None:
            record_fields = (
                fields(item) if is_dataclass(item) and not isinstance(item, type) else ()
            )
            if not record_fields:
                raise ValueError("function metadata requires frozen records and primitive values")
            if TYPE_CHECKING:
                record_type = cast(Any, type(item))
            else:
                record_type = type(item)
            immutable = bool(record_type.__dataclass_params__.frozen)
            storage += 32
        if numbers > limits.parameters or storage > limits.working_bytes:
            raise ValueError("function metadata parameter or storage limit exceeded")
        if kind is tuple:
            if TYPE_CHECKING:
                children = cast(tuple[Any, ...], item)
            else:
                children = item
            count = len(children)
            # Numeric rows are the common retained-population representation.
            # Aggregate only when every leaf fits every original guard. Anything
            # else follows the original walk and its first-failure semantics.
            if (
                depth < 32
                and count <= node_limit - nodes
                and count <= limits.parameters - numbers
                and 64 * count <= limits.working_bytes - storage
                and all(map((int, float, bool).__contains__, map(type, children)))
            ):
                nodes += count
                numbers += count
                storage += 64 * count
                height = int(count > 0)
                if count >= 16:
                    if len(memo) >= 8192:
                        memo.clear()
                    memo[id(item)] = (
                        item,
                        numbers - before[0],
                        storage - before[1],
                        nodes - before[2],
                        height,
                    )
                return height
            # A complete immutable matrix has a container per row and height two.
            # Charge every occurrence even if identical rows are shared.
            cells = 0
            if count >= 8 and depth <= 30:
                cells = count * float_matrix_width(
                    children,
                    min(
                        node_limit - nodes - count,
                        limits.parameters - numbers,
                        (limits.working_bytes - storage - 32 * count) // 64,
                    ),
                )
            if cells:
                numbers += cells
                storage += 32 * count + 64 * cells
                nodes += count + cells
                height = 2
            else:
                for child in children:
                    child_height = visit(child, depth + 1)
                    immutable = immutable and child_height >= 0
                    height = max(height, child_height + 1)
        elif record_fields:
            for field in record_fields:
                name = field.name
                if type(name) is str:
                    # Field names are scalar strings. Apply the same guards in
                    # the same order without another generic recursive visit.
                    nodes += 1
                    if depth + 1 > 32 or nodes > node_limit:
                        raise ValueError("function metadata traversal limit exceeded")
                    if len(name) > limits.working_bytes:
                        raise ValueError("function metadata text limit exceeded")
                    storage += len(name.encode("utf-8"))
                    if numbers > limits.parameters or storage > limits.working_bytes:
                        raise ValueError("function metadata parameter or storage limit exceeded")
                else:
                    visit(name, depth + 1)
                child_height = visit(getattr(item, field.name), depth + 1)
                immutable = immutable and child_height >= 0
                height = max(height, 1, child_height + 1)
        if immutable and (kind is tuple or record_fields) and nodes - before[2] >= 16:
            if len(memo) >= 8192:
                memo.clear()
            memo[id(item)] = (
                item,
                numbers - before[0],
                storage - before[1],
                nodes - before[2],
                height,
            )
        return height if immutable else -1

    visit(value, 0)
    return numbers, storage


def admit_matrix_function(
    plan: JointFunctionPlan, decisions: JointSamplingRecord, limits: CausalLimits
) -> dict[str, int]:
    """Conservatively include the complete ledger, both stored plans and raw/derived copies."""
    if plan.family not in ("lin", "quad"):
        raise ValueError("matrix function realization branch is not implemented")
    matrix = plan.matrices[0]
    metadata, metadata_bytes = function_record_cost((plan, decisions, matrix), limits)
    frozen = plan.input_width * plan.output_width
    permutation = 0
    if plan.family == "quad":
        selected = min(plan.input_width, 20)
        frozen = 1 + selected + plan.output_width * (selected + 1) ** 2
        permutation = plan.input_width if plan.input_width > 20 else 0
    parameters = metadata + matrix_realization_parameters(matrix) + frozen + permutation
    report = limits.admit_dimensions(
        (max(plan.input_width, plan.output_width),),
        ((),),
        rows=matrix.batch * matrix.rows,
        calibration_rows=0,
        features=plan.input_width,
        outputs=plan.output_width,
        extra_parameters=parameters,
        extra_working_channels=8 * (matrix.rows + matrix.columns),
    )
    # Numeric storage is already covered by the conservative 128 bytes/parameter;
    # add record containers, keys and strings without double-counting those leaves.
    report["estimated_working_bytes"] += metadata_bytes - 64 * metadata
    if report["estimated_working_bytes"] > limits.working_bytes:
        raise ValueError("estimated function working memory exceeds declared limit")
    return report


def admit_rff_function(
    plan: JointFunctionPlan, decisions: JointSamplingRecord, limits: CausalLimits
) -> dict[str, int]:
    if plan.family != "gp":
        raise ValueError("Fourier realization branch is not implemented")
    i, o, k = plan.input_width, plan.output_width, plan.prior.frequencies
    metadata, metadata_bytes = function_record_cost((plan, decisions), limits)
    product = dict(plan.parameters)["product_kernel"] is True
    raw = k * ((i if product else 1) + 1 + o)
    if not product:
        assert plan.weights is not None
        raw += i * k + i * i + plan.weights.realization_parameter_count
    frozen = k * (i + 1 + o)
    report = limits.admit_dimensions(
        (max(i, o),),
        ((),),
        rows=k,
        calibration_rows=0,
        features=i,
        outputs=o,
        extra_parameters=metadata + raw + frozen,
        extra_working_channels=8 * i + 4 * o + 4,
    )
    report["estimated_working_bytes"] += metadata_bytes - 64 * metadata
    if report["estimated_working_bytes"] > limits.working_bytes:
        raise ValueError("estimated Fourier working memory exceeds declared limit")
    return report


def admit_tree_function(
    plan: JointFunctionPlan, decisions: JointSamplingRecord, limits: CausalLimits
) -> dict[str, int]:
    if plan.family != "tree":
        raise ValueError("tree realization requires a tree plan")
    i, o, rows = plan.input_width, plan.output_width, plan.calibration_rows
    values = dict(plan.parameters)
    trees, depth = int(values["trees"]), int(values["depth"])
    leaves = trees * 2**depth * o
    metadata, metadata_bytes = function_record_cost((plan, decisions), limits)
    # Sample, masses, two retained index tables, raw leaves and the frozen tree.
    raw = rows * i + i + 2 * trees * depth + leaves
    frozen = 1 + 2 * trees * depth + leaves
    report = limits.admit_dimensions(
        (max(i, o),),
        ((),),
        rows=rows,
        calibration_rows=0,
        features=i,
        outputs=o,
        extra_parameters=metadata + raw + frozen,
        extra_working_channels=8 * i + 4 * trees * depth + 4 * trees * o,
    )
    report["estimated_working_bytes"] += metadata_bytes - 64 * metadata + 256
    if report["estimated_working_bytes"] > limits.working_bytes:
        raise ValueError("estimated tree fitting memory exceeds declared limit")
    return report


def admit_discretization_function(
    plan: JointFunctionPlan, decisions: JointSamplingRecord, limits: CausalLimits
) -> dict[str, int]:
    if plan.family != "disc":
        raise ValueError("discretization realization requires a discretization plan")
    i, o, rows = plan.input_width, plan.output_width, plan.calibration_rows
    count = plan.center_count
    assert count is not None
    matrix = plan.matrices[0]
    metadata, metadata_bytes = function_record_cost((plan, decisions, matrix), limits)
    # Retain the sample, full permutation, matrix construction, targets and equation.
    raw = rows * i + (rows if rows > 1 else 0) + matrix_realization_parameters(matrix)
    frozen = count * (i + o) + i * o + 1
    report = limits.admit_dimensions(
        (max(i, o),),
        ((),),
        rows=max(rows, o),
        calibration_rows=0,
        features=i,
        outputs=o,
        extra_parameters=metadata + raw + frozen,
        extra_working_channels=8 * (i + o) + 4 * count,
    )
    report["estimated_working_bytes"] += metadata_bytes - 64 * metadata + 256
    if report["estimated_working_bytes"] > limits.working_bytes:
        raise ValueError("estimated discretization fitting memory exceeds declared limit")
    return report


def admit_em_function(
    plan: JointFunctionPlan, decisions: JointSamplingRecord, limits: CausalLimits
) -> dict[str, int]:
    if plan.family != "em":
        raise ValueError("EM realization requires an EM plan")
    i, o, rows = plan.input_width, plan.output_width, plan.calibration_rows
    count = int(dict(plan.parameters)["components"])
    matrix = plan.matrices[0]
    metadata, metadata_bytes = function_record_cost((plan, decisions, matrix), limits)
    # Sample, anchors, Gaussian jitter/spreads, actual fit assignments and matrix.
    raw = rows * i + count * (i + 2) + rows * count + matrix_realization_parameters(matrix)
    frozen = count * (i + 1 + o) + 2
    report = limits.admit_dimensions(
        (max(i, o, count),),
        ((),),
        rows=max(rows, o),
        calibration_rows=0,
        features=i,
        outputs=o,
        extra_parameters=metadata + raw + frozen,
        extra_working_channels=16 * count * i + 12 * count + 8 * (i + o),
    )
    report["estimated_working_bytes"] += metadata_bytes - 64 * metadata + 256
    if report["estimated_working_bytes"] > limits.working_bytes:
        raise ValueError("estimated EM fitting memory exceeds declared limit")
    return report


def _product_frozen_parameters(plan: JointFunctionPlan) -> int:
    i, o = plan.input_width, plan.output_width
    if plan.family == "lin":
        return i * o
    if plan.family == "quad":
        selected = min(i, 20)
        return 1 + selected + o * (selected + 1) ** 2
    if plan.family == "gp":
        return plan.prior.frequencies * (i + 1 + o)
    if plan.family == "disc":
        assert plan.center_count is not None
        return plan.center_count * i + i * o + 1
    if plan.family == "tree":
        values = dict(plan.parameters)
        trees, depth = int(values["trees"]), int(values["depth"])
        return 1 + 2 * trees * depth + trees * 2**depth * o
    if plan.family == "em":
        count = int(dict(plan.parameters)["components"])
        return count * (i + 1 + o) + 2
    if plan.family == "mlp":
        count = 2 + sum(m.rows * m.columns for m in plan.matrices)
        width = i
        for child in plan.ordered_children:
            if isinstance(child, JointActivationPlan):
                count += child.activation.parameter_count + 6 * width + 2
            else:
                assert isinstance(child, JointMatrixPlan)
                width = child.rows
        return count
    raise ValueError("product children must be nonrecursive non-product functions")


def admit_product_function(
    plan: JointFunctionPlan,
    decisions: JointSamplingRecord,
    limits: CausalLimits,
) -> dict[str, int]:
    if plan.family != "prod":
        raise ValueError("product realization requires a product plan")
    admitters = {
        "lin": admit_matrix_function,
        "quad": admit_matrix_function,
        "gp": admit_rff_function,
        "tree": admit_tree_function,
        "disc": admit_discretization_function,
        "em": admit_em_function,
        "mlp": admit_mlp_function,
    }
    children = tuple(admitters[child.family](child, decisions, limits) for child in plan.children)
    metadata, metadata_bytes = function_record_cost((plan, decisions), limits)
    fitted = any(child.family in ("tree", "disc", "em", "mlp") for child in plan.children)
    rows = plan.calibration_rows if fitted else 1
    sample = rows * plan.input_width if fitted else 0
    # Child budgets retain their complete constructions. The outer equation
    # serializes a second copy of each frozen child equation, not just references.
    frozen = sum(_product_frozen_parameters(child) for child in plan.children)
    report = limits.admit_dimensions(
        (max(plan.input_width, plan.output_width),),
        ((),),
        rows=rows,
        calibration_rows=0,
        features=plan.input_width,
        outputs=plan.output_width,
        extra_parameters=metadata + sample + frozen,
        extra_working_channels=4 * (plan.input_width + plan.output_width),
    )
    report["parameters"] += sum(child["parameters"] for child in children)
    report["estimated_working_bytes"] += (
        sum(child["estimated_working_bytes"] for child in children)
        + metadata_bytes
        - 64 * metadata
        + (256 if fitted else 0)
    )
    if report["parameters"] > limits.parameters:
        raise ValueError("aggregate product parameter limit exceeded")
    if report["estimated_working_bytes"] > limits.working_bytes:
        raise ValueError("aggregate product working memory limit exceeded")
    return report


def admit_mlp_function(
    plan: JointFunctionPlan,
    decisions: JointSamplingRecord,
    limits: CausalLimits,
) -> dict[str, int]:
    if plan.family != "mlp":
        raise ValueError("MLP realization requires an MLP plan")
    rows, i, o = plan.calibration_rows, plan.input_width, plan.output_width
    widths = (i, *(matrix.rows for matrix in plan.matrices))
    metadata, metadata_bytes = function_record_cost((plan, decisions, plan.matrices), limits)
    raw = rows * (i + o) + sum(matrix_realization_parameters(matrix) for matrix in plan.matrices)
    frozen = 2 + sum(matrix.rows * matrix.columns for matrix in plan.matrices)
    width = i
    for child in plan.ordered_children:
        if isinstance(child, JointActivationPlan):
            raw += rows * width
            frozen += child.activation.parameter_count + 6 * width + 2
        else:
            assert isinstance(child, JointMatrixPlan)
            width = child.rows
    report = limits.admit_dimensions(
        widths,
        tuple(() for _ in widths),
        rows=max(rows, *widths),
        calibration_rows=0,
        features=i,
        outputs=o,
        extra_parameters=metadata + raw + frozen,
        extra_working_channels=24 * sum(widths),
    )
    report["estimated_working_bytes"] += (
        metadata_bytes - 64 * metadata + 512 * (1 + len(plan.activations))
    )
    if report["estimated_working_bytes"] > limits.working_bytes:
        raise ValueError("estimated MLP fitting memory exceeds declared limit")
    return report
