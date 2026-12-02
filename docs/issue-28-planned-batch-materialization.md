# Materialize an already planned actual batch

`sample_batch_graph_pass` still samples the same named graph/pipeline plans and
calls the extracted private `materialize_planned_batch`. The extracted function
executes the original actual-row construction body without starting another named
sampling context. This enables an enclosing proposal sampler to retain its scope.

The ordinary path returns the unchanged `BatchGraphPass` version. An explicitly
enclosed invocation returns `MaterializedBatchGraphPass`, which refuses standalone
replay: its complete named history belongs to its outer source envelope. It cannot
be passed off as an ordinary independently sampled batch recipe.

Fixed existing linear and discretization fixtures produced identical canonical
JSON SHA256 before and after the extraction at baseline630fd2d:

| Fixture | Before = after SHA256 |
| --- | --- |
| lin | 679545153009f838b13995739fc7b51336ba77c98f05bfcd3d9c4526e6c44da3 |
| disc | cb050f95ffb2dfd2b5845d2a0fe64b83d144a7e692998bf51614a4a5bf2f094f |

These are `test_batch_graph_pass._request`/`_sample` with `_pipeline`, four RNG
seeds114–117 and canonical sorted compact JSON over `asdict(result)`. The late
pipeline-failure fault injection follows the moved implementation seam; its
all-four-stream rollback assertion is unchanged. No source distribution changes,
new standalone sampler, training run or paper-fidelity claim is introduced.
