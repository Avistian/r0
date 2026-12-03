"""Create tiny genuine sealed sources before running the browser (not an app action)."""

import hashlib
import json
import runpy
from pathlib import Path

from r0.modules import generation as g

helpers = runpy.run_path("tests/explorer/test_mixture_adaptive.py")
root = Path("/tmp/r0-integrated-1f5c3e0b-browser-artifacts")
out = root / "round0"
if out.exists():
    raise SystemExit("Fixture exists; preserve it or choose a separate fixture directory.")
initial = g.replay_adaptive_coverage(helpers["policy"](2))
for index in (0, 1):
    result = g.run_coverage_shard(initial.plan, index, out)
    assert result.returncode == 0, result.stderr
state = g.advance_adaptive_coverage(initial, out)
archive = next(out.rglob("*.zip"))
task = next(g.load_group(archive))
record = json.loads(task.recipe_json)
Path("/tmp/r0-integrated-1f5c3e0b-qualification/adaptive-fixture.json").write_text(
    json.dumps(
        {
            "literal": helpers["literal_state"]().to_json(),
            "verified": state.to_json(),
            "archive": str(archive.relative_to(root)),
            "task_id": str(record["task_id"]),
            "episode_id": task.episode_id,
        }
    )
)
Path("/tmp/r0-integrated-1f5c3e0b-qualification/adaptive-before.json").write_text(
    json.dumps(
        {
            str(path.relative_to(root)): {
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "mtime_ns": path.stat().st_mtime_ns,
            }
            for path in root.rglob("*")
            if path.is_file()
        }
    )
)
