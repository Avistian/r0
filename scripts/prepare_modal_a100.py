"""Freeze an offline, reviewable packet. This script never imports or calls Modal."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from modal_a100_qualification.plan import digest, validate_documents, validate_public
from modal_a100_qualification.source_archive import create_archive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--resources", required=True, type=Path)
    parser.add_argument("--pricing", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    if args.out.exists() or args.out.resolve().is_relative_to(source):
        parser.error("use a fresh packet directory outside the source checkout")
    documents = [
        json.loads(path.read_text()) for path in (args.config, args.resources, args.pricing)
    ]
    plan = validate_documents(*documents)
    validate_public(documents[0])
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True):
        parser.error("freeze a clean, committed checkout before preparing the packet")
    names = (
        subprocess.check_output(["git", "-C", str(source), "ls-files", "-z"]).decode().split("\0")
    )
    if any(
        part == ".env" or part.startswith(".env.") for name in names for part in Path(name).parts
    ):
        parser.error("tracked environment files cannot be included in the qualification payload")
    args.out.mkdir(parents=True)
    for name, document in zip(
        ("run.json", "resources.json", "pricing.json"), documents, strict=True
    ):
        (args.out / name).write_text(json.dumps(document, indent=2) + "\n")
    # A local, shallow copy preserves the real Git identity used by existing benchmarks.
    subprocess.run(
        ["git", "clone", "--depth", "1", "--no-local", source.as_uri(), str(args.out / "source")],
        check=True,
    )
    copied = subprocess.check_output(
        ["git", "-C", str(args.out / "source"), "rev-parse", "HEAD"], text=True
    ).strip()
    if copied != revision:
        raise ValueError(
            "source changed while freezing; preserve this failed packet and use a new path"
        )
    plan.update(source_revision=revision, source_copy="local shallow Git clone; no remote fetch")
    plan["source_archive"] = create_archive(args.out / "source", args.out / "source.tar", revision)
    plan["protocol_sha256"] = digest(plan)
    (args.out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    shutil.copyfile(args.resources, args.out / "resources-input.json")
    print(f"NOT_RUN: review {args.out / 'plan.json'}; no hardware was allocated")


if __name__ == "__main__":
    main()
