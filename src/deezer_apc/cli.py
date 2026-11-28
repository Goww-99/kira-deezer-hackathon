"""Command line: ``python -m deezer_apc <command> --config configs/<preset>.yaml [--set key=value ...]``.

Only parses arguments, loads settings and calls ``pipelines``; no business logic lives here.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from deezer_apc.config import ConfigError, Settings, load_settings
from deezer_apc.data.schema import SchemaError
from deezer_apc.logging_utils import get_logger, setup_logging
from deezer_apc.pipelines.data_check import validate_data

log = get_logger(__name__)

# command -> milestone that implements it (HANDOVER §7)
_PLANNED = {
    "build-split": "M2",
    "run": "M3 (level 1) - M6 (level 4)",
    "check-submission": "M3",
    "evaluate": "M2",
}


def build_parser() -> argparse.ArgumentParser:
    """Argument parser with one sub-command per pipeline entry point."""
    parser = argparse.ArgumentParser(prog="python -m deezer_apc", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def with_config(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
        p.add_argument("--config", required=True, help="preset YAML, e.g. configs/mac_m4pro.yaml")
        p.add_argument(
            "--set",
            dest="overrides",
            action="append",
            default=[],
            metavar="KEY=VALUE",
            help="override a setting, e.g. --set candidates.n_cand=100 (repeatable)",
        )
        return p

    vd = with_config(sub.add_parser("validate-data", help="check raw files and print data statistics"))
    vd.add_argument("--no-cache", action="store_true", help="re-read the raw files even if cached")
    with_config(sub.add_parser("build-split", help="build and freeze the validation split"))
    run = with_config(sub.add_parser("run", help="run a level end to end and write a submission"))
    run.add_argument("--level", type=int, choices=[1, 2, 3, 4], required=True)
    check = sub.add_parser("check-submission", help="validate a submission CSV")
    check.add_argument("path")
    check.add_argument("--config", default="configs/base.yaml")
    ev = with_config(sub.add_parser("evaluate", help="score predictions on the validation split"))
    ev.add_argument("--official", metavar="CSV", help="compare with the official evaluator")
    sub.add_parser("show-config", help="print the merged settings").add_argument("--config", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI; returns a process exit code."""
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252: emoji titles would crash
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    setup_logging()
    args = build_parser().parse_args(argv)
    try:
        settings = load_settings(args.config, getattr(args, "overrides", []))
    except ConfigError as exc:
        log.error("%s", exc)
        return 2
    if args.command == "show-config":
        _print_settings(settings)
        return 0
    if args.command == "validate-data":
        try:
            _, text = validate_data(settings, use_cache=not args.no_cache)
        except SchemaError as exc:
            log.error("%s", exc)
            return 1
        print(text)
        return 0
    log.error("'%s' is not implemented yet (planned for %s)", args.command, _PLANNED[args.command])
    return 3


def _print_settings(settings: Settings) -> None:
    import yaml

    sys.stdout.write(yaml.safe_dump(settings.to_dict(), sort_keys=False, allow_unicode=True))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
