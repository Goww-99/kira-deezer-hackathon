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
from deezer_apc.pipelines.common import SplitMismatchError
from deezer_apc.pipelines.data_check import validate_data
from deezer_apc.pipelines.level1_baseline import run_level1
from deezer_apc.pipelines.level2_ensemble import run_level2
from deezer_apc.pipelines.level3_ranker import MissingPoolsError, run_level3
from deezer_apc.pipelines.level4_sequence import run_level4
from deezer_apc.pipelines.level5_plus import MissingArtifactsError, run_level5
from deezer_apc.pipelines.level6_ensemble import run_level6
from deezer_apc.pipelines.submission_check import build_split_command, check_submission_file
from deezer_apc.pipelines.tuning import run_tuning
from deezer_apc.submission.writer import SubmissionError

log = get_logger(__name__)

# command -> milestone that implements it (HANDOVER §7)
_PLANNED = {
    "evaluate": "a later milestone (needs the official evaluator)",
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
    bs = with_config(sub.add_parser("build-split", help="build and freeze the validation split"))
    bs.add_argument("--rebuild", action="store_true", help="replace the frozen split (team agreement only!)")
    run = with_config(sub.add_parser("run", help="run a level end to end and write a submission"))
    run.add_argument("--level", type=int, choices=[1, 2, 3, 4, 5, 6], required=True)
    tune = with_config(sub.add_parser("tune", help="try tuning.level<N>_params one at a time (no CSV)"))
    tune.add_argument("--level", type=int, choices=[1, 2, 3, 4, 5], required=True)
    check = with_config(sub.add_parser("check-submission", help="validate a submission CSV"))
    check.add_argument("path")
    ev = with_config(sub.add_parser("evaluate", help="score predictions on the validation split"))
    ev.add_argument("--official", metavar="CSV", help="compare with the official evaluator")
    with_config(sub.add_parser("audio-study", help="audio projection + int8 study (reads audio only)"))
    blend = with_config(sub.add_parser("blend", help="rank-average exported level-5 rankers -> submission_7"))
    blend.add_argument(
        "--inputs", nargs="+", required=True, help="two or more outputs/exports/ranks_*.parquet"
    )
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
    try:
        return _dispatch(args, settings)
    except (
        SchemaError,
        SplitMismatchError,
        SubmissionError,
        ConfigError,
        MissingPoolsError,
        MissingArtifactsError,
    ) as exc:
        log.error("%s", exc)
        return 1


def _dispatch(args: argparse.Namespace, settings: Settings) -> int:
    """Call the pipeline for one command; returns the exit code."""
    if args.command == "validate-data":
        print(validate_data(settings, use_cache=not args.no_cache)[1])
        return 0
    if args.command == "build-split":
        print(build_split_command(settings, rebuild=args.rebuild)[1])
        return 0
    if args.command == "check-submission":
        check = check_submission_file(settings, args.path)
        print(f"OK {check.path}: {check.rows:,} rows, {check.evaluated_playlists:,} evaluated playlists")
        return 0
    if args.command == "run" and args.level in (1, 2):
        print((run_level1 if args.level == 1 else run_level2)(settings).text)
        return 0
    if args.command == "run" and args.level in (3, 4, 5, 6):
        print({3: run_level3, 4: run_level4, 5: run_level5, 6: run_level6}[args.level](settings).text)
        return 0
    if args.command == "blend":
        from deezer_apc.pipelines.blend_exports import run_blend

        print(run_blend(settings, args.inputs).text)
        return 0
    if args.command == "audio-study":
        from deezer_apc.pipelines.audio_study import run_audio_study

        print(run_audio_study(settings).text)
        return 0
    if args.command == "tune":
        print(run_tuning(settings, args.level).text)
        return 0
    log.error("'%s' is not implemented yet (planned for %s)", args.command, _PLANNED[args.command])
    return 3


def _print_settings(settings: Settings) -> None:
    import yaml

    sys.stdout.write(yaml.safe_dump(settings.to_dict(), sort_keys=False, allow_unicode=True))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
