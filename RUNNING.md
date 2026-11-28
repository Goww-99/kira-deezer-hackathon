# RUNNING.md — guide for the run machine (MacBook Pro M4 Pro, 24 GB)

You are the Claude agent on the **run machine**. Code is written on another laptop and pushed to the
`Kartikeya` branch. Your job: **set up, run the pipeline on the real data, check the outputs, and report back.**
You do not develop features. `HANDOVER.md` explains the project if you need background; the rules below
take priority for you.

## 1. Rules

1. **Run, check, report.** Work from the `Kartikeya` branch. Do not commit to `Kartikeya` or `main`.
2. **Small fixes are allowed only on the branch `run-fixes`** (see §6) when a run fails because of
   something specific to the real data or macOS. Anything bigger: report it, don't fix it.
3. **Never** regenerate or edit the validation split (`data/cache/<profile>/validation*`) once built.
   Ask the user first.
4. **Never** commit `data/`, `outputs/`, `.venv/` or model files. Never modify `reference/`.
5. **Never** upload a submission to the leaderboard yourself; the team decides, based on Val-B.
6. Use the preset `configs/mac_m4pro.yaml` unless the user says otherwise.

## 2. One-time setup

```bash
git clone https://github.com/Goww-99/kira-deezer-hackathon.git   # or: git fetch && git checkout Kartikeya
cd kira-deezer-hackathon
git checkout Kartikeya
python3 --version                      # must be >= 3.11
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,notebooks]"
brew install libomp                    # needed later by LightGBM (level 3); harmless now
pytest -q                              # must be all green before any run
```

**Data.** The raw data must be in `data/raw/` inside the repo (git-ignored):

```bash
python3 download-datasets.py --output data/raw --include-audio   # team code required; links expire after 3 h
```

If the data is already downloaded elsewhere, either symlink it (`ln -s /path/to/dataset data/raw`) or add
`--set data.raw_dir=/path/to/dataset` to every command. The folder must contain `playlists/train/`,
`playlists/test-input/`, `tracks/` and (optional) `embeddings-audio/`. Do not mix an old and a new download
in the same folder (rows would be read twice).

## 3. Every time new code is pushed

```bash
git checkout Kartikeya && git pull
source .venv/bin/activate
pip install -e ".[dev,notebooks]"      # dependencies may have changed
pytest -q                              # if this fails on the Mac but the commit says it passed: report it (§5)
```

Check which milestone is ready: the **Status** table in `README.md` and the latest commit message
(`git log --oneline -5`).

## 4. What to run per milestone

Time every command (`time python -m ...`) and note peak memory (Activity Monitor, or `/usr/bin/time -l`).

### M1 — data check (ready now)

```bash
time python -m deezer_apc validate-data --config configs/mac_m4pro.yaml
```

Check:
- It finishes without error. A `SchemaError` means the real files differ from the documented schema:
  report the full message.
- **Test scenarios:** `found` should equal `expected` (702 / 682 / 710 / 722 / 3,500 / 684). About 128 rows in
  `other` is normal (provenance control playlists). Any `<-- differs` line: report it.
- **Track occurrences found in metadata** (train and test): should be close to 100%.
- Note the playlist-length distribution and "playlists long enough per scenario".

Output to report: the full printed text, and the file `data/cache/mac_m4pro/data_summary.json`.

### M2 — validation split (when pushed)

```bash
python -m deezer_apc build-split --config configs/mac_m4pro.yaml    # ONCE; never again without asking
```

### M3 — level 1 baseline (when pushed)

```bash
time python -m deezer_apc run --level 1 --config configs/mac_m4pro.yaml
```
or open `notebooks/1_baseline.ipynb` and run all cells (same result). Check that the submission check prints
`OK` with 350,000 rows (7,000 playlists × 50; control playlists may add rows) and that a new line was appended
to `outputs/experiments.csv`.

Later levels follow the same pattern (`--level 2`, `--level 3`); the README will list them as they land.

## 5. How to report back

Write the report in a message the user can paste to the other agent:

```
Commit: <git rev-parse --short HEAD>   Machine: M4 Pro 24 GB   Preset: mac_m4pro
Command: <exact command>
Result: OK | FAILED
Time: <wall clock>   Peak memory: <GB>
Output: <full printed text, or the traceback>
Val-B table: <per-scenario scores, from M2 on>
Notes: <anything surprising>
```

For a failure, include the **full traceback** and the output of `pip list | grep -Ei "duckdb|pyarrow|pandas|numpy"`.

## 6. Fixing something yourself (`run-fixes` branch)

Only for small, clearly local problems (e.g. a column type in the real data that the loader rejects, a
macOS path issue). Never change validation logic, the metric, model logic or configs' meaning.

```bash
git checkout Kartikeya && git pull
git checkout -B run-fixes
# make the minimal fix + add or adjust a test that reproduces the problem
pytest -q && ruff check . && ruff format --check .
git commit -m "fix: <what> (found on real data, M<k>)"
git push -u origin run-fixes
```

Then tell the user: what failed, what you changed, and the commit hash. The other agent merges `run-fixes`
into `Kartikeya`; after that, go back to `Kartikeya` (`git checkout Kartikeya && git pull`) and delete your local
`run-fixes` branch (`git branch -D run-fixes`).

## 7. Things that are normal (don't report as bugs)

- First `validate-data` run reads the raw files (about a minute); later runs load the cache in seconds.
- Changing any `data.*` setting or re-downloading data rebuilds the dataset cache automatically.
- "unexpected extra columns ... (ignored)" warnings.
- Commands for milestones not pushed yet print `not implemented yet (planned for M<k>)` and exit with code 3.
