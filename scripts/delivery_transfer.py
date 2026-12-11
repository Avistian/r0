"""Copy a completed packet to a mounted filesystem using its remaining allowance."""

import argparse
import json
from pathlib import Path

from r0.modules.delivery import transfer_delivery_evidence

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    result = transfer_delivery_evidence(args.source, args.destination)
    print(json.dumps(result, indent=2))
