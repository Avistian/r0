"""Small typed, grouped, column-row-ICL learner with strict query independence."""

from collections.abc import Sequence

import torch
from torch import nn

from r0.modules.episodes import CompactPredictorView, PredictorView
from r0.modules.model.lib.batched import forward_group, tensor_forward
from r0.modules.model.lib.context_readout import readout
from r0.modules.model.lib.contracts import InputMask, Inspection, LearnerConfig, Prediction
from r0.modules.model.lib.embedding import embed_cells
from r0.modules.model.lib.layers import AttentionBlock, Linear, parameter
from r0.modules.model.lib.preprocessing import pack, restrict
from r0.modules.model.lib.shape_windows import shape_microbatches


class TinyLearner(nn.Module):
    category_codes: torch.Tensor

    def __init__(self, config: LearnerConfig, *, rng: torch.Generator) -> None:
        super().__init__()
        if rng.device.type != "cpu":
            raise ValueError("initialization requires an explicit CPU generator")
        self.window, self.microbatch = 32, 32
        self.fixed_batches = False
        self.tensor_program = tensor_forward
        self.config = config
        self.activation_checkpointing = True
        d = config.cell_width
        w = 4 * d
        self.numeric = Linear(1, d, rng)
        self.categories = parameter((config.category_capacity + 3, d), rng)
        self.kinds = parameter((6, d), rng)
        self.states = parameter((3, d), rng)
        self.columns = parameter((config.max_features, d), rng)
        self.group = Linear(3 * d, d, rng)
        self.early_classes = parameter((config.max_classes, d), rng)
        self.late_classes = parameter((config.max_classes, w), rng)
        self.early_regression = Linear(1, d, rng)
        self.late_regression = Linear(1, w, rng)
        self.inducing = parameter((config.inducing_states, d), rng)
        self.cls = parameter((4, d), rng)
        self.column_summary = nn.ModuleList(
            [
                AttentionBlock(
                    d,
                    config.cell_heads,
                    rng,
                    scaled=config.scaled,
                    chunk_tokens=config.attention_chunk_tokens,
                )
                for _ in range(config.column_blocks)
            ]
        )
        self.column_read = nn.ModuleList(
            [
                AttentionBlock(
                    d,
                    config.cell_heads,
                    rng,
                    scaled=config.scaled,
                    chunk_tokens=config.attention_chunk_tokens,
                )
                for _ in range(config.column_blocks)
            ]
        )
        self.row = nn.ModuleList(
            [
                AttentionBlock(
                    d,
                    config.cell_heads,
                    rng,
                    scaled=config.scaled,
                    chunk_tokens=config.attention_chunk_tokens,
                )
                for _ in range(config.row_blocks)
            ]
        )
        self.icl = nn.ModuleList(
            [
                AttentionBlock(
                    w,
                    config.icl_heads,
                    rng,
                    scaled=config.scaled,
                    chunk_tokens=config.attention_chunk_tokens,
                )
                for _ in range(config.icl_blocks)
            ]
        )
        self.class_hidden = Linear(w, 2 * w, rng)
        self.class_output = Linear(2 * w, config.max_classes, rng)
        self.regression_hidden = Linear(w, 2 * w, rng)
        self.regression_output = Linear(2 * w, 19, rng)

        if config.context_readout:
            # A small initial residual keeps the context prediction visible at startup.
            with torch.no_grad():
                self.class_output.weight.mul_(0.02)
                self.regression_output.weight.mul_(0.02)
            codes = torch.randn(
                (config.category_capacity + 3, 4), generator=torch.Generator().manual_seed(367)
            )
            codes[:3].zero_()
            self.register_buffer(
                "category_codes", torch.nn.functional.normalize(codes), persistent=False
            )

    def compile_batches(self, *, fixed: bool = False) -> None:
        """Compile only tensor operations. Keep Python packing and decoding eager."""
        self.fixed_batches = fixed
        self.tensor_program = torch.compile(tensor_forward, dynamic=not fixed)

    def set_activation_checkpointing(self, enabled: bool) -> None:
        """Toggle recomputation without changing parameter or checkpoint identities."""
        if type(enabled) is not bool:
            raise ValueError("activation checkpointing requires a boolean")
        self.activation_checkpointing = enabled
        for layer in self.modules():
            if isinstance(layer, AttentionBlock):
                layer.activation_checkpointing = enabled

    def forward(
        self, view: PredictorView | CompactPredictorView, mask: InputMask | None = None
    ) -> Prediction:
        with torch.autocast(
            device_type=self.numeric.weight.device.type,
            dtype=torch.bfloat16,
            enabled=self.numeric.weight.is_cuda and self.config.scaled,
        ):
            return self._run(view, mask, inspect=False).prediction

    def inspect(self, view: PredictorView, mask: InputMask | None = None) -> Inspection:
        if type(view) is not PredictorView:
            raise TypeError("inspection requires the scalar PredictorView reference")
        if self.training:
            raise ValueError("inspection requires eval mode")
        if self.config.scaled and (
            view.context_count > 4096 or len(view.query_ids) > 1024 or len(view.features) > 128
        ):
            raise ValueError("attention inspection exceeds the reference allocation envelope")
        with torch.no_grad():
            return self._run(view, mask, inspect=True)

    def forward_batch(
        self,
        views: Sequence[PredictorView | CompactPredictorView],
        masks: Sequence[InputMask | None] | None = None,
    ) -> tuple[Prediction, ...]:
        if not views:
            raise ValueError("batch must be nonempty")
        if masks is not None and len(masks) != len(views):
            raise ValueError("one mask per episode is required")
        selected: list[PredictorView | CompactPredictorView] = []
        for i, view in enumerate(views):
            if type(view) not in (PredictorView, CompactPredictorView):
                raise TypeError("forward accepts only PredictorView, never Episode or query labels")
            mask = None if masks is None else masks[i]
            if mask is not None:
                view = restrict(view, mask)
            selected.append(view)
        result: dict[int, Prediction] = {}
        for indices in shape_microbatches(selected, window=self.window, microbatch=self.microbatch):
            group = [(i, selected[i]) for i in indices]
            with torch.autocast(
                device_type=self.numeric.weight.device.type,
                dtype=torch.bfloat16,
                enabled=self.numeric.weight.is_cuda and self.config.scaled,
            ):
                predictions = (
                    (self.forward(group[0][1]),)
                    if len(group) == 1 and not self.numeric.weight.is_cuda
                    else forward_group(self, [view for _, view in group])
                )
            for (index, _), prediction in zip(group, predictions, strict=True):
                result[index] = prediction
        return tuple(result[i] for i in range(len(views)))

    def _run(
        self, view: PredictorView | CompactPredictorView, mask: InputMask | None, *, inspect: bool
    ) -> Inspection:
        if type(view) not in (PredictorView, CompactPredictorView):
            raise TypeError("forward accepts only PredictorView, never Episode or query labels")
        if mask is not None:
            view = restrict(view, mask)
        if self.numeric.weight.dtype != torch.float32:
            raise ValueError("reference learner requires float32 weights")
        packed = pack(view, self.config, self.numeric.weight.device)
        c, n, f = view.context_count, view.context_count + len(view.query_ids), len(view.features)
        trace: dict[str, torch.Tensor] = {}
        scaled = self.config.scaled and not inspect
        if scaled:
            cells = embed_cells(
                self,
                packed.numeric[None],
                packed.category[None],
                packed.state[None],
                packed.kinds[None],
            )[0]
        else:
            numeric = self.numeric(packed.numeric.unsqueeze(-1))
            categorical = self.categories[packed.category]
            cells = torch.where((packed.kinds == 3)[None, :, None], categorical, numeric)
            cells = torch.where((packed.state == 1)[:, :, None], torch.zeros_like(cells), cells)
            cells = cells + self.states[packed.state] + self.kinds[packed.kinds][None, :, :]
            cells = cells + self.columns[:f][None, :, :]
            groups = torch.stack([cells.roll(-offset, dims=1) for offset in (0, 1, 3)], dim=-2)
            cells = self.group(groups.flatten(-2))
        regression = view.task_type == "regression"
        early = (
            self.early_regression(packed.targets)
            if regression
            else self.early_classes[packed.targets]
        )
        late = (
            self.late_regression(packed.targets)
            if regression
            else self.late_classes[packed.targets]
        )
        if scaled:
            early, late = early.to(cells.dtype), late.to(cells.dtype)
        cells = torch.cat((cells[:c] + early[:, None, :], cells[c:]), dim=0)
        if inspect:
            trace.update(
                numeric=packed.numeric,
                category=packed.category,
                state=packed.state,
                embedded_cells=cells.detach(),
            )
        # Batch axis is feature groups, sequence axis is rows. Summaries read ONLY context.
        columns = cells.transpose(0, 1)
        for i, (summarize, read) in enumerate(
            zip(self.column_summary, self.column_read, strict=True)
        ):
            summaries = summarize(
                self.inducing.to(columns.dtype)[None].expand(f, -1, -1),
                columns[:, :c],
                trace,
                f"column.{i}.summary" if inspect else "",
            )
            columns = read(columns, summaries, trace, f"column.{i}.read" if inspect else "")
        cells = columns.transpose(0, 1)
        row_tokens = torch.cat((self.cls.to(cells.dtype)[None].expand(n, -1, -1), cells), dim=1)
        for i, block in enumerate(self.row):
            row_tokens = block(row_tokens, row_tokens, trace, f"row.{i}" if inspect else "")
        rows = row_tokens[:, :4].flatten(1)
        rows = torch.cat((rows[:c] + late, rows[c:]), dim=0)
        if inspect:
            trace["row_embeddings"] = rows.detach()
        for i, block in enumerate(self.icl):
            # One key/value set for context and queries: there is no query-to-query edge.
            rows = block(rows, rows[:c], trace, f"icl.{i}" if inspect else "")
        query_rows = rows[c:]
        hidden, raw = readout(
            self, query_rows, packed.numeric, packed.category, packed.targets, regression
        )
        if regression:
            decoded = raw.to(torch.float64) * packed.scale + packed.location
            if not bool(torch.isfinite(decoded).all()):
                raise ValueError("regression inverse scaling exceeds finite float64 range")
            quantiles = decoded.sort(dim=-1).values
            result = Prediction(
                view.query_ids,
                (),
                quantiles[:, 9:10],
                raw,
                quantiles,
                tuple(i / 20 for i in range(1, 20)),
                packed.location,
                packed.scale,
            )
        else:
            valid = torch.arange(self.config.max_classes, device=raw.device) < len(view.classes)
            probabilities = torch.softmax(raw.masked_fill(~valid, -torch.inf), -1)
            result = Prediction(
                view.query_ids,
                view.classes,
                probabilities[:, : len(view.classes)],
                raw,
            )
            if inspect:
                trace["valid_classes"] = valid
        if not bool(torch.isfinite(result.values).all()) or not bool(torch.isfinite(raw).all()):
            raise ValueError("nonfinite model output")
        if inspect:
            trace["head.hidden"] = hidden.detach()
            trace["head.weight"] = (
                self.regression_output if regression else self.class_output
            ).weight.detach()
            trace["head.bias"] = (
                self.regression_output if regression else self.class_output
            ).bias.detach()
            trace["head.raw"] = raw.detach()
            trace["visibility"] = torch.arange(n, device=raw.device)[None, :].expand(n, -1) < c
        return Inspection(view, result, trace, packed.record)
