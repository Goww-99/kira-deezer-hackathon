"""Run Kartikeya's pinned v3 album experiment on the Mac's existing FINAL B files."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from time import monotonic

from deezer_apc.config import load_settings
from deezer_apc.data import cache
from deezer_apc.data.loader import dataset_fingerprint

V3 = "a94fdf137f00626eff4993c991d1ff076b99e1fb"


def with_prefix_replay(source: bytes) -> bytes:
    """Add the Trisha post-processing hooks to the exact pinned v3 revision."""
    text = source.decode("utf-8")
    hooks = {
        '    final = _evaluate(base, "s", val_b, fallback)': (
            "    from scripts.check_prefix_replay import replay_test, validate_on_v3\n"
            "    replay_count, final = validate_on_v3(dataset, split, choice_split, val_b, base, fallback)\n"
        ),
        "    out = Path(settings.output.submissions_dir)": (
            "    preds = replay_test(dataset, preds, replay_count)\n"
        ),
    }
    for anchor, hook in hooks.items():
        if text.count(anchor) != 1:
            raise ValueError("unexpected pinned v3 layout")
        replacement = hook if anchor.startswith("    final =") else hook + anchor
        text = text.replace(anchor, replacement.rstrip("\n"), 1)
    text = text.replace("submission_inject_", "submission_{'v3_prefix' if replay_count else 'inject'}_")
    return text.encode("utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/exports/ranks_mac_m4pro_final_20261129-065949.parquet"),
    )
    parser.add_argument(
        "--prefix-replay", action="store_true", help="compare v3 with Trisha's no-training add-on"
    )
    args = parser.parse_args()
    deadline = monotonic() + 55 * 60
    repo = Path(__file__).resolve().parents[1]
    export = args.input.resolve()
    config = repo / "configs" / "mac_m4pro.yaml"
    overrides = ["data.audio_center=true"]
    settings = load_settings(config, overrides)
    if not export.is_file():
        parser.error(f"FINAL B export missing: {export}")
    manifest = settings.cache_dir / cache.DATASET_DIR / cache.MANIFEST
    if not manifest.is_file() or cache.load_json(manifest).get("fingerprint") != dataset_fingerprint(
        settings
    ):
        parser.error("matching FINAL B dataset cache missing")
    if not (settings.cache_dir / cache.SPLIT_DIR / cache.MANIFEST).is_file():
        parser.error("frozen validation split missing")
    try:
        source = subprocess.check_output(
            ["git", "show", f"{V3}:scripts/inject_mates.py"],
            cwd=repo,
            timeout=deadline - monotonic(),
        )
        if args.prefix_replay:
            source = with_prefix_replay(source)
        command = [
            sys.executable,
            "-u",
            "-",
            "--config",
            str(config),
            "--input",
            str(export),
            "--sources",
            "album,album_last2,album_last3",
            "--fixed",
            "album=3,12,5",
            "--beat",
            "0.2001",
            "--set",
            overrides[0],
        ]
        print("Running Kartikeya v3. Compare its Val-B score with 0.2001 and the 0.205 target.", flush=True)
        return subprocess.run(
            command, input=source, cwd=repo, timeout=deadline - monotonic(), check=False
        ).returncode
    except subprocess.CalledProcessError:
        parser.error(f"v3 commit {V3[:7]} missing; fetch origin/Kartikeya first")
    except subprocess.TimeoutExpired:
        print("Stopped after 55 minutes. Keep the validated incumbent.", file=sys.stderr)
        return 124


if __name__ == "__main__":
    raise SystemExit(main())
