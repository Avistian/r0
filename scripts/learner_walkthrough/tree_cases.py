"""Additional bounded frozen tree witnesses using the public generator boundary."""

from r0.modules import priors as p


def recipes():
    controls = p.LinearRecipe(
        rows=16, context_rows=8, features=2, signal_features=2, active_features=2
    )
    root = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(((1.0, 0.0), (0.0, 1.0))), p.JointRootBase("gaussian", 2)
    )
    oblivious = p.FrozenTreeFunction(
        2, ((0, 1),), ((0.0, 0.0),), (((-2.0,), (-1.0,), (1.0,), (2.0,)),)
    )
    yield (
        "oblivious",
        p.FunctionalCausalRecipe(
            controls, (root, p.FunctionalCausalNode((0,), oblivious)), ((0, 0), (0, 1)), ((1, 0),)
        ),
    )
    table = p.FittedSplitTable(
        (0, -2, -2), (0.0, 0.0, 0.0), (1, -1, -1), (2, -1, -1), ((0.0,), (-1.0,), (2.0,))
    )
    fitted = p.FrozenFittedTreeFunction(2, (p.FittedTreeOutput((table,), "mean"),))
    yield (
        "fitted-snapshot",
        p.FunctionalCausalRecipe(
            controls, (root, p.FunctionalCausalNode((0,), fitted)), ((0, 0), (0, 1)), ((1, 0),)
        ),
    )
    tree = p.RecursiveTree(
        (
            p.RecursiveTreeNode(0, 0.0, (-1.0, 1.0), 0, 1, 2),
            p.RecursiveTreeNode(0, -1.0, (-1.0, 0.0), 1, value=(-1.0,)),
            p.RecursiveTreeNode(0, 1.0, (0.0, 1.0), 1, value=(2.0,)),
        )
    )
    forest = p.RecursiveForest(1, (tree,))
    yield "oblique", p.oblique_tree_recipe(controls, ((1.0, -1.0),), forest)
