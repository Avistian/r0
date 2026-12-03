# Inspect paired regression and classification targets

Generate a regression dataset, open **How it works**, and use the paired-target
panel. Supply fixed cutpoints as a JSON array, or leave the field blank for the
zero-cutpoint default. Inspect selected original row indices before exporting.
The diagnostic leaves the active dataset unchanged.

For an already saved dual-target dataset, the retained cutpoints are immutable.
The table shows both declared cutpoints and their effective values after casting
to the regression target's dtype. Equality goes to the upper class: the class
index is the number of effective cutpoints at or below the emitted regression
target. This differs from a tree's usual left-on-equality split rule.

Counts include every original row, including query rows; these are privileged
labels, not predictor inputs. Empty classes and cutpoints that collapse after
dtype conversion remain visible. Observation pipelines with a changed target
are refused rather than silently mapped back to a different clean target.

The paired ZIP contains `regression.zip`, `classification.zip` and `mapping.json`.
Both inner bundles retain the same original input rows and split, with predictor
and diagnostic truth arrays separated by the existing replay format. Inspection
and export validate the original frozen task first. This fixed-boundary mapping
is an r0 adaptation, not a claim about another method's undisclosed target rule.
