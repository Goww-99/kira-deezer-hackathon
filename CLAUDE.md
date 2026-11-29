# CLAUDE.md — rules for this repository

> **On the MacBook Air (branch `Kartikeya_2`)?** Follow [`ORCHESTRATION.md`](ORCHESTRATION.md), Part B.
>
> **On the run machine (MacBook Pro M4 Pro that runs the pipeline on real data)?** Follow
> [`ORCHESTRATION.md`](ORCHESTRATION.md) (Part A) instead of the development rules below: run, check, report; small fixes only on
> the `run-fixes` branch.

Read `HANDOVER.md` fully before any work. It is the source of truth for the task, data, architecture and build order.

Reading order: `HANDOVER.md` → `reference/docs/01_final_summary.md` → `reference/deezer_pipeline/README.md` and the
guide for the current level (`1_GUIDE.md` … `4_GUIDE.md`) → `reference/official/challenge_page.html` for data details.

## Always
- Follow the layout and dependency rule in HANDOVER §4: `domain ← data/evaluation/validation ← candidates/features/ranking/sequence/submission ← pipelines ← cli/notebooks`. Never import from a layer to the right.
- No I/O outside `data/`, `submission/`, `evaluation/reports.py`, `sequence/sasrec.py` (save/load).
- No business logic in notebooks or `cli.py`; they call `pipelines/` only.
- Typed settings from `configs/*.yaml`; no magic numbers in modules.
- Type hints + docstrings on public functions; `ruff check . && ruff format .` clean; `pytest -q` green before every commit.
- Keep IDs as strings; integer indices are internal only.
- Seeds from config for every random step.
- Log every run to `outputs/experiments.csv` (level, profile, commit, overall + per-scenario Val-B score).

## Before every push to `Kartikeya` (the run machine pulls it directly)
- `git fetch` first: if `origin/run-fixes` has new commits, review and merge them before anything else.
- `pytest -q`, `ruff check .`, `ruff format --check .` all clean.
- Every implemented CLI command run once end to end on the synthetic data (tests cover this; add a test when a
  command is added).
- `README.md` status table and `ORCHESTRATION.md` §A.4 updated for the new milestone (commands + what to check).

## Never
- Regenerate or edit the frozen validation split without asking.
- Fit generators on validation playlists when scoring validation (leakage).
- Use train-only columns (`nb_tracks`, `nb_distinct_artists`, `nb_distinct_albums`, `nb_favorites`) as features.
- Treat `popularity_rank` as "lower = more popular": 1 = least, 1,000,000 = most, 0 = unranked.
- Modify anything in `reference/`.
- Load the full training set on the 8 GB Windows laptop (use `configs/laptop_tiny.yaml`).

## Commands
```bash
pip install -e ".[dev]"
pytest -q
ruff check . && ruff format .
python -m deezer_apc validate-data --config configs/mac_m4pro.yaml
python -m deezer_apc run --level 1 --config configs/mac_m4pro.yaml
```

## Current milestone
M0–M6 done (levels 1–4; real-data Val-B: level 1 0.1612, level 2 0.1671); next is M7 (HANDOVER §7). After each milestone, report: what changed, tests, Val-B per-scenario table, time and memory used.
