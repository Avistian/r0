"""Write a summary to an offline W&B directory after local reconciliation."""

import argparse
from pathlib import Path

from r0.modules.cli import buffer_result

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--entity", required=True)
    parser.add_argument("--spool", required=True, type=Path)
    args = parser.parse_args()
    print(buffer_result(args.record, args.spool, entity=args.entity)["id"])
