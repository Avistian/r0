"""Vectorized compatible datasets; the scalar inspection path remains the oracle."""

from typing import TYPE_CHECKING

import torch

from r0.modules.episodes import CompactPredictorView, PredictorView
from r0.modules.model.lib.contracts import Prediction
from r0.modules.model.lib.embedding import embed_cells
from r0.modules.model.lib.preprocessing import pack

if TYPE_CHECKING:
    from r0.modules.model.lib.learner import TinyLearner


def require_finite(value: torch.Tensor, message: str) -> None:
    valid = torch.isfinite(value).all()
    if value.is_cuda:
        # Fail on the device stream without a blocking scalar copy.
        torch._assert_async(valid, message)  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
    elif not bool(valid):
        raise ValueError(message)


def tensor_forward(
    model: "TinyLearner",
    numeric_values: torch.Tensor,
    categories: torch.Tensor,
    states: torch.Tensor,
    kinds: torch.Tensor,
    targets: torch.Tensor,
    *,
    regression: bool,
) -> torch.Tensor:
    """Raw forward on device-resident B x N x F inputs, without data preparation."""
    b, n, f = numeric_values.shape
    c = targets.shape[1]
    scaled = model.config.execution_profile == "a100-v1"
    if scaled:
        cells = embed_cells(model, numeric_values, categories, states, kinds)
    else:
        numeric = model.numeric(numeric_values.unsqueeze(-1))
        cells = torch.where((kinds == 3)[:, None, :, None], model.categories[categories], numeric)
        cells = torch.where((states == 1)[:, :, :, None], torch.zeros_like(cells), cells)
        cells = cells + model.states[states] + model.kinds[kinds][:, None, :, :]
        cells = cells + model.columns[:f][None, None, :, :]
        groups = torch.stack([cells.roll(-offset, dims=2) for offset in (0, 1, 3)], dim=-2)
        cells = model.group(groups.flatten(-2))
    early = model.early_regression(targets) if regression else model.early_classes[targets]
    late = model.late_regression(targets) if regression else model.late_classes[targets]
    if scaled:
        early, late = early.to(cells.dtype), late.to(cells.dtype)
    cells = torch.cat((cells[:, :c] + early[:, :, None, :], cells[:, c:]), dim=1)
    columns = cells.transpose(1, 2)
    for summarize, read in zip(model.column_summary, model.column_read, strict=True):
        summaries = summarize(
            model.inducing.to(columns.dtype)[None, None].expand(b, f, -1, -1),
            columns[:, :, :c],
            {},
            "",
        )
        columns = read(columns, summaries, {}, "")
    cells = columns.transpose(1, 2)
    row_tokens = torch.cat(
        (model.cls.to(cells.dtype)[None, None].expand(b, n, -1, -1), cells), dim=2
    )
    for block in model.row:
        row_tokens = block(row_tokens, row_tokens, {}, "")
    rows = row_tokens[:, :, :4].flatten(2)
    rows = torch.cat((rows[:, :c] + late, rows[:, c:]), dim=1)
    for block in model.icl:
        rows = block(rows, rows[:, :c], {}, "")
    queries = rows[:, c:]
    hidden = torch.nn.functional.gelu(
        model.regression_hidden(queries) if regression else model.class_hidden(queries)
    )
    raw = model.regression_output(hidden) if regression else model.class_output(hidden)
    return raw


def forward_group(
    model: "TinyLearner", views: list[PredictorView | CompactPredictorView]
) -> tuple[Prediction, ...]:
    """One tensor program per shape/task-type group, with no cross-dataset attention."""
    if model.numeric.weight.dtype != torch.float32:
        raise ValueError("reference learner requires float32 weights")
    device = model.numeric.weight.device
    packed = [pack(view, model.config, torch.device("cpu")) for view in views]

    # Round only the independent batch axis. Padding rows or columns would
    # change attention normalization and cyclic feature grouping.
    pad = (-len(views)) % 8 if model.fixed_batches else 0

    def stack(name: str) -> torch.Tensor:
        value = torch.stack([getattr(p, name) for p in packed])
        if pad:
            value = torch.cat((value, value[:1].expand(pad, *value.shape[1:])))
        if device.type == "cuda":
            return value.pin_memory().to(device, non_blocking=True)
        return value.to(device)

    regression = views[0].task_type == "regression"
    raw = model.tensor_program(
        model,
        stack("numeric"),
        stack("category"),
        stack("state"),
        stack("kinds"),
        stack("targets"),
        regression=regression,
    )
    raw = raw[: len(views)]
    require_finite(raw, "nonfinite model output")
    if regression:
        scales = torch.tensor([p.scale for p in packed], device=raw.device, dtype=torch.float64)
        locations = torch.tensor(
            [p.location for p in packed], device=raw.device, dtype=torch.float64
        )
        decoded = raw.to(torch.float64) * scales[:, None, None] + locations[:, None, None]
        require_finite(decoded, "regression inverse scaling exceeds finite float64 range")
        values = decoded.sort(dim=-1).values
    else:
        class_counts = torch.tensor([len(view.classes) for view in views], device=raw.device)
        valid = (
            torch.arange(model.config.max_classes, device=raw.device)[None, :]
            < class_counts[:, None]
        )
        values = torch.softmax(raw.masked_fill(~valid[:, None, :], -torch.inf), -1)
    results: list[Prediction] = []
    for i, (view, p) in enumerate(zip(views, packed, strict=True)):
        if regression:
            result = Prediction(
                view.query_ids,
                (),
                values[i, :, 9:10],
                raw[i],
                values[i],
                tuple(j / 20 for j in range(1, 20)),
                p.location,
                p.scale,
            )
        else:
            result = Prediction(
                view.query_ids,
                view.classes,
                values[i, :, : len(view.classes)],
                raw[i],
            )
        results.append(result)
    return tuple(results)
