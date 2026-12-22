"""Full shape census and stage digests for the three 91/7/2 choices."""

from graph_supply import session_inventory

from . import inventory, plan

WINDOWS = {
    40000000: "a49b9661f42709ce13d4f0121ba363f189056c9536e49f11ad272a11ca1fc3e6",
    45000000: "ee6a95695cfdc8b4ce59fe62f638256ff0c9a7d17c7256643b7cfa9f23188d14",
    50000000: "ad76f566b016ed0e44119b552ba83ed0a21a0f087aaaefcce7e1f8f7c36293af",
}
SHAPES = {
    40000000: (
        "a5b893af1d79ded7517fb6dc27fc7b790f18667d12943963677e9241a592a923",
        "f3dc6da889eac3d4a993993f12ee5aa89bd23ccd540554ab381fcf8b487cee07",
        "1908f7bb5184a121d5201033572de6ae29bde37e78720e87a5c248f29ae269c1",
    ),
    45000000: (
        "19c5c8b38996072c38a952cf78cf7d4bf9c93ab94efbd1cd3dc262e252041474",
        "ebf4bf05995dbf79c0af79cb2e1316cfccc6a8256fc6005a5c2f110ada25b848",
        "22d80e4aaed6ff0e5148298d5c3bed794f3ba223ab5c720d2b96837cad3cfdc3",
    ),
    50000000: (
        "a2cacd4926ee578c3ca3e5727d7cb0f491d06173368984084369b4ef007be198",
        "fced2652b546b343a0631f2901884056e5b996fb27786aaf977f7d1ee229d022",
        "071adbcf6be18b60c56a085cb672e03a7f973c2b195b301a4025013a9fff8e9d",
    ),
}


def verify(total, stage, digests):
    layout = plan.select(total)
    if stage not in ("A", "B", "C"):
        raise ValueError("invalid stage")
    rows = inventory.stage_rows(layout, stage, digests)
    info = session_inventory.Inventory(rows)
    info.require_stage(layout)
    if info.sha256 != SHAPES[total]["ABC".index(stage)]:
        raise ValueError("unexpected production stage shapes")
    return rows
