"""Parse CLI requests and apply the console output policy."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, TextIO, cast

from r0.modules.cli.lib.result_tracking import buffer_result as buffer_result
from r0.modules.cli.lib.train import train_document as train_document
from r0.modules.generation import (
    curriculum_shard,
    inspect_adaptive_coverage,
    inspect_cost_allocation,
    inspect_curriculum,
    inspect_mixture,
    load_adaptive_coverage,
    load_cost_allocation,
    load_curriculum_plan,
    load_request_document,
    load_sampled_mixture,
    run_adaptive_shard,
    run_cost_aware_shard,
    run_curriculum_shard,
    run_guarded_document,
    run_mixture_shard,
    write_adaptive_coverage,
    write_cost_allocation,
    write_next_adaptive_coverage,
)
from r0.modules.replay import write_oracle_report, write_prior_diagnostics, write_report

if TYPE_CHECKING:
    from _typeshed import SupportsWrite


class _Parser(argparse.ArgumentParser):
    def __init__(self, stdout: TextIO, stderr: TextIO) -> None:
        super().__init__(prog="r0", add_help=False)
        self.stdout = stdout
        self.stderr = stderr
        self.quiet = False

    def _print_message(self, message: str, file: "SupportsWrite[str] | None" = None) -> None:
        if message and (file is not None or not self.quiet):
            (self.stdout if file is None else file).write(message)

    def print_help(self, file: "SupportsWrite[str] | None" = None) -> None:
        self._print_message(self.format_help(), file)

    def print_usage(self, file: "SupportsWrite[str] | None" = None) -> None:
        self._print_message(self.format_usage(), file)

    def exit(self, status: int = 0, message: str | None = None) -> NoReturn:
        if message:
            self.stderr.write(message)
        raise SystemExit(status)

    def error(self, message: str) -> NoReturn:
        self.print_usage(file=self.stderr)
        self.exit(2, f"{self.prog}: error: {message}\n")


def run(argv: list[str], *, stdout: TextIO, stderr: TextIO) -> None:
    """Run with supplied arguments and streams; quiet preserves only errors."""
    parser = _Parser(stdout, stderr)
    if argv and argv[0] in ("leaderboard", "ledger", "summary"):
        from r0.modules.cli.lib.results import results_command

        try:
            print(results_command(argv), file=stdout)
        except (ValueError, TypeError, KeyError, OSError, argparse.ArgumentError) as error:
            parser.error(str(error))
        return
    parser.add_argument("--quiet", action="store_true", help="suppress all output except errors")
    # Resolve quiet before argparse's help/version actions can print and exit.
    options, _ = parser.parse_known_args(argv)
    parser.quiet = options.quiet
    parser.add_argument("-h", "--help", action="help", help="show this help message and exit")
    parser.add_argument(
        "--version", action="store_true", help="show program's version number and exit"
    )
    parser.add_argument("--hello", action="store_true", help="print hello")
    parser.add_argument(
        "command",
        nargs="?",
        choices=(
            "train",
            "eval",
            "replay",
            "oracle",
            "diagnose-priors",
            "generate",
            "generate-curriculum",
            "inspect-curriculum",
            "generate-mixture",
            "inspect-mixture",
            "plan-cost-aware",
            "generate-cost-aware",
            "inspect-cost-aware",
            "plan-adaptive",
            "generate-adaptive",
            "inspect-adaptive",
            "advance-adaptive",
        ),
    )
    parser.add_argument(
        "--shard", type=int, help="one curriculum, mixture, cost-aware, or adaptive shard index"
    )
    parser.add_argument("--source", type=Path, help="terminal round directory for advance-adaptive")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--expected", type=Path, help="independent numeric reference card for oracle"
    )
    parser.add_argument("--suite", choices=["dev"])
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args(argv)
    if args.command == "eval":
        from r0.modules.cli.lib.dev_eval import dev_eval

        if (
            not (args.suite and args.checkpoint and args.out)
            or any(
                x is not None
                for x in (args.shard, args.expected, args.resume, args.config, args.source)
            )
            or args.hello
            or args.version
        ):
            parser.error("eval requires --suite dev --checkpoint and --out only")
        try:
            table = dev_eval(args.checkpoint, args.out)
        except (ValueError, OSError, RuntimeError, KeyError) as error:
            parser.error(str(error))
        if not args.quiet:
            print(table, file=stdout)
        return
    if args.suite or args.checkpoint:
        parser.error("--suite and --checkpoint require eval")
    if args.resume is not None and args.command != "train":
        parser.error("--resume requires train")
    if args.command == "train":
        if args.config is None or args.out is None:
            parser.error("train requires --config and --out")
        if args.version or args.hello or args.expected or args.shard is not None or args.source:
            parser.error("incompatible training options")
        try:
            training_report = train_document(
                args.config, args.out, args.resume, progress=None if args.quiet else stderr
            )
        except (ValueError, TypeError, OSError) as error:
            parser.error(str(error))
        if not args.quiet:
            print(json.dumps(training_report, sort_keys=True), file=stdout)
        if training_report["status"] != "PASS":
            parser.exit(1, f"training {training_report['status']}; inspect {args.out}\n")
        return
    if args.command == "advance-adaptive" and args.source is None:
        parser.error("advance-adaptive requires --source")
    if args.command != "advance-adaptive" and args.source is not None:
        parser.error("--source requires advance-adaptive")
    if (
        args.command
        not in (
            "generate-curriculum",
            "generate-mixture",
            "generate-cost-aware",
            "generate-adaptive",
        )
        and args.shard is not None
    ):
        parser.error("--shard requires a sharded generation command")
    if (
        args.command
        in ("generate-curriculum", "generate-mixture", "generate-cost-aware", "generate-adaptive")
        and args.shard is None
    ):
        parser.error(f"{args.command} requires --shard")
    if args.command in (
        "replay",
        "oracle",
        "diagnose-priors",
        "generate",
        "generate-curriculum",
        "inspect-curriculum",
        "generate-mixture",
        "inspect-mixture",
        "plan-cost-aware",
        "generate-cost-aware",
        "inspect-cost-aware",
        "plan-adaptive",
        "generate-adaptive",
        "inspect-adaptive",
        "advance-adaptive",
    ):
        if args.version or args.hello:
            parser.error(f"{args.command} cannot be combined with --version or --hello")
        if args.config is None or args.out is None:
            parser.error(f"{args.command} requires --config and --out")
        if args.command != "oracle" and args.expected is not None:
            parser.error("--expected requires oracle")
        try:
            if args.command in ("plan-adaptive", "advance-adaptive"):
                if args.command == "plan-adaptive":
                    adaptive = write_adaptive_coverage(args.config, args.out)
                else:
                    assert args.source is not None
                    adaptive = write_next_adaptive_coverage(args.config, args.source, args.out)
                if not args.quiet:
                    print(
                        json.dumps(
                            {
                                "adaptive_state_id": adaptive.identity,
                                "round": len(adaptive.feedback),
                                "start": adaptive.plan.start,
                                "total": adaptive.plan.total,
                            },
                            sort_keys=True,
                        ),
                        file=stdout,
                    )
                return
            if args.command == "inspect-adaptive":
                adaptive_report = inspect_adaptive_coverage(
                    load_adaptive_coverage(args.config), args.out
                )
                if not args.quiet:
                    print(json.dumps(adaptive_report, sort_keys=True), file=stdout)
                return
            if args.command == "plan-cost-aware":
                allocation = write_cost_allocation(args.config, args.out)
                if not args.quiet:
                    print(
                        json.dumps(
                            {
                                "cost_allocation_id": allocation.identity,
                                "estimated_microseconds": allocation.estimated_microseconds,
                                "actual_compute": "NOT_MEASURED",
                            },
                            sort_keys=True,
                        ),
                        file=stdout,
                    )
                return
            if args.command == "inspect-cost-aware":
                cost_report = inspect_cost_allocation(load_cost_allocation(args.config), args.out)
                if not args.quiet:
                    print(json.dumps(cost_report, sort_keys=True), file=stdout)
                return
            if args.command == "inspect-mixture":
                mixture_report = inspect_mixture(load_sampled_mixture(args.config), args.out)
                if not args.quiet:
                    print(json.dumps(mixture_report, sort_keys=True), file=stdout)
                return
            if args.command == "inspect-curriculum":
                curriculum_report = inspect_curriculum(load_curriculum_plan(args.config), args.out)
                if not args.quiet:
                    print(json.dumps(curriculum_report, sort_keys=True), file=stdout)
                return
            if args.command in (
                "generate",
                "generate-curriculum",
                "generate-mixture",
                "generate-cost-aware",
                "generate-adaptive",
            ):
                if args.command == "generate-curriculum":
                    assert args.shard is not None
                    curriculum = load_curriculum_plan(args.config)
                    selected = curriculum_shard(curriculum, args.shard)
                    result = run_curriculum_shard(curriculum, args.shard, args.out)
                    if result.summary is not None:
                        result.summary.update(
                            curriculum_id=curriculum.identity,
                            curriculum_shard=args.shard,
                            phase=selected.phase_key,
                            stratum=selected.stratum,
                        )
                elif args.command == "generate-adaptive":
                    assert args.shard is not None
                    adaptive = load_adaptive_coverage(args.config)
                    result = run_adaptive_shard(adaptive, args.shard, args.out)
                    if result.summary is not None:
                        result.summary.update(
                            adaptive_state_id=adaptive.identity,
                            adaptive_shard=args.shard,
                            adaptive_round=len(adaptive.feedback),
                        )
                elif args.command == "generate-cost-aware":
                    assert args.shard is not None
                    cost_policy = load_cost_allocation(args.config)
                    result = run_cost_aware_shard(cost_policy, args.shard, args.out)
                    if result.summary is not None:
                        result.summary.update(
                            cost_allocation_id=cost_policy.identity, cost_shard=args.shard
                        )
                elif args.command == "generate-mixture":
                    assert args.shard is not None
                    mixture = load_sampled_mixture(args.config)
                    result = run_mixture_shard(mixture, args.shard, args.out)
                    if result.summary is not None:
                        result.summary.update(mixture_id=mixture.identity, mixture_shard=args.shard)
                else:
                    result = run_guarded_document(load_request_document(args.config), args.out)
                if not args.quiet and result.summary is not None:
                    print(json.dumps(result.summary, sort_keys=True), file=stdout)
                if result.timed_out:
                    parser.exit(1, f"generation timed out; retained outputs at {args.out}\n")
                if result.returncode != 0 or result.summary is None:
                    parser.exit(1, result.stderr or f"generation incomplete; inspect {args.out}\n")
                return
            if args.command == "oracle":
                report = write_oracle_report(args.config, args.out, args.expected)
                verification = report["verification"]
                if (
                    isinstance(verification, dict)
                    and cast(dict[str, object], verification).get("status") == "FAIL"
                ):
                    parser.error(f"reference comparison failed; retained report at {args.out}")
            elif args.command == "diagnose-priors":
                diagnostic_report = write_prior_diagnostics(args.config, args.out)
                if diagnostic_report["status"] == "FAIL":
                    parser.error(f"diagnostics failed; retained records at {args.out}")
            else:
                write_report(args.config, args.out)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        if not args.quiet:
            print(f"Wrote {args.command} report to {args.out}", file=stdout)
        return
    if args.expected is not None:
        parser.error("--expected requires oracle")
    if args.config is not None or args.out is not None:
        parser.error("--config and --out require replay, oracle, diagnose-priors, or generate")
    if not args.quiet:
        greeting = "hello" if args.hello else "r0"
        print(version("r0") if args.version else greeting, file=stdout)
    if args.version:
        parser.exit()
