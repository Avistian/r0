"""Print the planner's full-capacity VRAM and work estimates at each boundary."""

from graph_supply import demand, variable
from pretrain import plan


def main():
    layout = plan.select(40_000_000)
    for stage, rows in zip("ABC", demand.STAGES, strict=True):
        window = next(w for w in layout.windows() if w.stage == stage)
        case = layout.case(window)
        for width in (512, 256):
            size = case.capacity(rows, width)
            group = variable.Group(rows, width, tuple(range(size)))
            shape = case.schedule(group).balanced()
            cls, reg = (
                3
                * demand.batch_forward_flops(
                    rows,
                    width,
                    demand.context_size(rows),
                    head,
                    size,
                    shape.options()["schedule"],
                    profile="paper",
                )
                for head in (True, False)
            )
            print(
                f"phase={stage} rows={rows} features={width} batch={size} "
                f"estimated_peak_gib={shape.peak_gib:.4f} "
                f"tflops_per_table={(2 * cls + reg) / 3 / size / 1e12:.5f}"
            )


if __name__ == "__main__":
    main()
