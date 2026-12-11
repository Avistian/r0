"""User-only paid execution boundary; agents must not invoke this launch command."""

import argparse
from pathlib import Path

from modal_a100_qualification.launch import launch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--volume", required=True)
    parser.add_argument("--execute-paid-run", action="store_true")
    args = parser.parse_args()
    result = launch(
        args.packet, args.out, volume_name=args.volume, execute_paid_run=args.execute_paid_run
    )
    print(
        f"Execution: {result['status']}; "
        f"qualification: {result.get('qualification_status', 'NOT_MEASURED')}"
    )
    if result["status"] != "COMPLETED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
