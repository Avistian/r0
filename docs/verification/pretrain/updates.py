"""Two disposable optimizer updates in the trusted local archive, with no training credit."""

import json
from dataclasses import replace
from pathlib import Path

import torch
from graph_supply import deferred, learner, sizes, variable
from rehearsal import runtime, worker


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    root = Path.cwd().parent
    if not Path(worker.__file__).is_relative_to(Path.cwd()):
        raise ValueError("use the extracted worker")
    packet = json.loads((root / "packet.json").read_bytes())
    spec = worker.recipe_for(packet)
    if packet["stage"] != "A" or packet["first"] or not spec.PRODUCTION:
        raise ValueError("use a main pilot packet")
    case = worker.series_for(packet, spec).cases[0]
    cpu = torch.device("cpu")
    plans, pair = spec.create("A", spec.inventory("A"), cpu)
    runtime.load_initial(pair, root / "initial.pt", packet["initial"], packet["initial_weights"])

    for head, window in pair.items():
        net = window.trainer.net
        original = {k: p.detach().clone() for k, p in net.named_parameters()}
        tensors = sizes.inputs(replace(sizes.case(128, 8, head), batch_size=64), cpu)
        group = variable.Group(128, 8, tuple(range(8)))
        # CPU training runs outside autocast. The deployed grid requires BF16.
        shape = case.schedule(group).balanced().options()["schedule"]
        for i in range(0, 64, 8):
            part = slice(i, i + 8)
            batch = learner.Tensors(
                tensors.values[part], tensors.support[part], tensors.labels[part]
            )
            result = window.add(
                batch,
                last=False,
                table_goal=plans[head]["steps"],
                schedule=replace(shape, bf16_grid=False),
            )
            if result["stepped"] != (i == 56):
                raise ValueError("unexpected optimizer clock")
        deferred.check_weights(net)
        opt = window.trainer.optimizer
        lr = opt.param_groups[0]["lr"]
        changed = sum(
            torch.count_nonzero(p.detach() != original[k]).item() for k, p in net.named_parameters()
        )
        if (
            (window.step, window.tables, window.pending) != (1, 64, 0)
            or not opt.state
            or not 0 < lr < 1e-4
            or not changed
        ):
            raise ValueError("no finite update")
        print(
            f"stage=local_check classification={head} optimizer_steps=1 "
            f"grad={result['grad_norm']:.6f} lr={lr:.6g} changed={changed} credited_tables=0",
            flush=True,
        )


if __name__ == "__main__":
    main()
