# Typed batch sidebar correction

Independent review found that the sidebar used an unsupported `classification`
select value and displayed two classes for regression. The first actual browser
check reproduced a blank binary selector. The frontend now mirrors
`ConvertedGraphRequest.task()`: zero target categories means regression, two
means binary, otherwise multiclass; class count equals target cardinality.

The next sequential-archive check found hidden task labels after replacing the
retained-family option temporarily selected the training default. `red.json`
retains this second failure. The batch view now explicitly restores archive
labels/editor visibility and hides unrelated training/construction settings.

`fixture.py` creates genuine saved binary, three-class and regression typed
batches through public generation. `browser.mjs` opens all three using actual
pointer/keyboard events and compares visible values to each backend task's
semantics. `green.json` and three screenshots record the complete passing rerun;
no browser exceptions occurred. The selector and class values remain immutable
for retained batches. No generation backend or fast-test manifest changed.
