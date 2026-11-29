"""Admit explicit original-row root populations before prefix tensor allocation."""

from r0.modules.priors.lib.activation_sampling import finite_number
from r0.modules.priors.lib.functional_prefix import FunctionalPrefix
from r0.modules.priors.lib.root_populations import RootPopulations


def admit_prefix_populations(prefix: FunctionalPrefix, context: RootPopulations) -> None:
    if (
        type(context) is not RootPopulations
        or type(context.population_id) is not str
        or not context.population_id
        or len(context.population_id) > 1024
        or type(context.row_ids) is not tuple
        or len(context.row_ids) != prefix.rows
        or any(type(i) is not int or i < 0 for i in context.row_ids)
        or len(set(context.row_ids)) != prefix.rows
        or type(context.populations) is not tuple
        or not context.populations
        or type(context.source_columns) is not tuple
        or len(context.populations) != len(context.source_columns)
    ):
        raise ValueError("invalid prefix root population identity or geometry")
    # Account for matrices and metadata before converting any external rows.
    FunctionalPrefix(prefix.nodes, prefix.rows, prefix.limits, (*prefix.retained, context))
    seen: set[int] = set()
    for pair, columns_pair in zip(context.populations, context.source_columns, strict=True):
        if (
            type(pair) is not tuple
            or len(pair) != 2
            or type(columns_pair) is not tuple
            or len(columns_pair) != 2
        ):
            raise ValueError("invalid prefix root population binding")
        index, matrix = pair
        column_index, columns = columns_pair
        if (
            type(index) is not int
            or not 0 <= index < len(prefix.nodes)
            or index in seen
            or type(column_index) is not int
            or column_index != index
            or prefix.nodes[index].parents
            or prefix.nodes[index].root is None
        ):
            raise ValueError("prefix populations require unique matching root bindings")
        seen.add(index)
        width = prefix.nodes[index].function.input_width
        if (
            type(columns) is not tuple
            or len(columns) != width
            or any(type(i) is not int or i < 0 for i in columns)
            or type(matrix) is not tuple
            or len(matrix) != prefix.rows
            or any(
                type(row) is not tuple
                or len(row) != width
                or any(not finite_number(v) for v in row)
                for row in matrix
            )
        ):
            raise ValueError("prefix root population rows or columns differ")
