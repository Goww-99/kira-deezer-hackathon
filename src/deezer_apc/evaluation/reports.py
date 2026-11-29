"""Readable score tables and the experiment log (``outputs/experiments.csv``, the team score sheet).

Experiment log columns: ``timestamp, level, experiment, profile, commit, dirty, split_id, score, ndcg,
recall, n_playlists, score_<scenario>... , notes``. New columns are added automatically when needed.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import pandas as pd

from deezer_apc.domain.scenarios import EVALUATED_SCENARIOS
from deezer_apc.evaluation.metrics import ScoreReport


def format_report(report: ScoreReport, title: str) -> str:
    """Text table: overall line, then one line per scenario."""
    lines = [
        f"{title}: SCORE {report.score:.4f} | NDCG@50 {report.ndcg:.4f} | Recall@50 {report.recall:.4f} "
        f"({report.n_playlists:,} playlists)",
        f"  {'scenario':<14}{'score':>8}{'ndcg':>8}{'recall':>8}{'playlists':>11}",
    ]
    for name, row in report.per_scenario.iterrows():
        values = f"{row['score']:>8.4f}{row['ndcg']:>8.4f}{row['recall']:>8.4f}"
        lines.append(f"  {name:<14}{values}{int(row['playlists']):>11,}")
    return "\n".join(lines)


def compare_reports(reports: dict[str, ScoreReport]) -> str:
    """One row per model, one column per scenario score (plus overall)."""
    scenarios = [str(s) for s in EVALUATED_SCENARIOS]
    width = max([len("model"), *(len(n) for n in reports)]) + 2  # long variant labels stay aligned
    header = f"  {'model':<{width}}{'overall':>9}" + "".join(f"{s:>14}" for s in scenarios)
    lines = [header]
    for name, rep in reports.items():
        scores = rep.scenario_scores()
        lines.append(
            f"  {name:<{width}}{rep.score:>9.4f}"
            + "".join(f"{scores.get(s, float('nan')):>14.4f}" for s in scenarios)
        )
    return "\n".join(lines)


def git_commit(cwd: str | Path | None = None) -> tuple[str, bool]:
    """``(short hash, has uncommitted changes)``, or ``("unknown", False)`` outside a git checkout."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, cwd=cwd
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
            cwd=cwd,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return "unknown", False
    return commit, bool(status.strip())


def previous_best(path: str | Path, profile: str, split_id: str, levels: tuple[int, ...]) -> dict | None:
    """Best earlier run of ``levels`` for this profile and split in the experiment log (tuning rows ignored).

    Returns ``{score, level, experiment, timestamp}``, or ``None`` if there is none.
    """
    path = Path(path)
    if not path.exists():
        return None
    log_rows = pd.read_csv(path, dtype=str)
    if log_rows.empty or "score" not in log_rows:
        return None
    rows = log_rows[
        log_rows["level"].isin([str(v) for v in levels])
        & (log_rows["profile"] == profile)
        & (log_rows["split_id"] == split_id)
        & ~log_rows["experiment"].fillna("").str.startswith("tune")
    ].copy()
    if rows.empty:
        return None
    rows["score"] = rows["score"].astype(float)
    best = rows.loc[rows["score"].idxmax()]
    return {
        k: (float(best[k]) if k == "score" else str(best[k]))
        for k in ("score", "level", "experiment", "timestamp")
    }


def champion_verdict(score: float, previous: dict | None, margin: float, submission: str) -> str:
    """One line: is this run a new best (by more than ``margin``) or should the previous file be kept?"""
    if previous is None:
        return f"VERDICT: first run of its kind (Val-B {score:.4f}) -> {submission}"
    delta = score - previous["score"]
    old = f"level {previous['level']} {previous['experiment']} of {previous['timestamp']}"
    if delta > margin:
        return (
            f"VERDICT: NEW BEST {score:.4f} (+{delta:.4f} vs {previous['score']:.4f}, {old}) "
            f"-> submit {submission}"
        )
    return (
        f"VERDICT: NOT better ({score:.4f} vs {previous['score']:.4f}, {delta:+.4f}; margin {margin}) "
        f"-> keep the submission of {old}"
    )


def log_experiment(
    path: str | Path,
    *,
    level: int,
    experiment: str,
    profile: str,
    split_id: str,
    report: ScoreReport,
    notes: str = "",
) -> dict[str, object]:
    """Append one row to the experiment log and return it."""
    commit, dirty = git_commit()
    row: dict[str, object] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "level": level,
        "experiment": experiment,
        "profile": profile,
        "commit": commit,
        "dirty": dirty,
        "split_id": split_id,
        "score": round(report.score, 5),
        "ndcg": round(report.ndcg, 5),
        "recall": round(report.recall, 5),
        "n_playlists": report.n_playlists,
    }
    row.update({f"score_{k}": round(v, 5) for k, v in report.scenario_scores().items()})
    row["notes"] = notes
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path, dtype=str)
        if list(old.columns) != list(new.columns):
            pd.concat([old, new.astype(str)], ignore_index=True).to_csv(path, index=False)
            return row
    new.to_csv(path, mode="a", header=not path.exists(), index=False)
    return row
