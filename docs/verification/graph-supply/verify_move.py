"""Independently verify the relocation at its original revision, from the project root."""

import ast
import hashlib
import io
import subprocess
import tarfile
from collections import Counter
from pathlib import PurePosixPath

MOVED = "5170832bc63308ab6fcd48b3319aa17814c18e70"


def functions(revision):
    contents = subprocess.check_output(
        ["git", "archive", revision, "tests/generation", "tests/priors", "tests/model"]
    )
    count = Counter()
    with tarfile.open(fileobj=io.BytesIO(contents)) as archive:
        for record in archive:
            if not record.isfile() or not PurePosixPath(record.name).match("test_graph_supply*.py"):
                continue
            tree = ast.parse(archive.extractfile(record).read())
            for fn in ast.walk(tree):
                if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.name.startswith(
                    "test_"
                ):
                    content = ast.dump(fn, include_attributes=False).encode()
                    count[fn.name, hashlib.sha256(content).hexdigest()] += 1
    return count


if __name__ == "__main__":
    before = functions(MOVED + "^")
    after = functions(MOVED)
    if not before or before != after:
        raise ValueError(f"{before - after} removed, {after - before} added")
    print("Matching test functions including decorators", before.total())
