import json
import runpy
from pathlib import Path

from r0.modules.explorer import ExplorerSession

session = ExplorerSession(Path("/tmp/r0-integrated-1f5c3e0b-browser-artifacts"))
source, result = runpy.run_path("tests/explorer/test_batch_policy_workbench.py")["original"](
    session
)
Path("/tmp/r0-integrated-1f5c3e0b-qualification/batch-fixture.json").write_text(
    json.dumps({"archive": result["archive"]})
)
