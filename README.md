# kira-deezer-hackathon

Team Kira — Unaite × Deezer Hackathon 2026, Data Challenge: playlist continuation (top 50 tracks per playlist).

Package: `deezer_apc` (in `src/`). Plan, rules and architecture: [HANDOVER.md](HANDOVER.md) (source of truth)
and [CLAUDE.md](CLAUDE.md). Running on the Mac with real data: [RUNNING.md](RUNNING.md). Background and the tested prototype: [reference/](reference/) (read-only).

## Status

| Milestone | What | State |
|---|---|---|
| M0 | Scaffold, configs, synthetic test data, architecture checks | done |
| M1 | Data layer + `validate-data`, `notebooks/00_eda.ipynb` | done |
| M2 | Validation split + metric (`build-split`) | done |
| M3 | Level 1 baseline → `submission_1_<ts>.csv`, `notebooks/1_baseline.ipynb` | done — run on the Mac |
| M4 | Level 2 modern ensemble (`run --level 2`, `tune`), `notebooks/2_ensemble.ipynb` | done — run on the Mac |
| M5 | Level 3 learned ranker (`run --level 3`), `notebooks/3_ranker.ipynb` | done — run on the Mac |
| M6 | Level 4 SASRec (`run --level 4`), `notebooks/4_sequence.ipynb` | done — run on the Mac (MPS) |
| 3+ | Level 5: ranker on 30k extra playlists + pair features + RP3beta (`run --level 5`) | done — run on the Mac |

## Install

Python 3.11+.

**macOS (main machine)**

```bash
brew install libomp                      # needed by LightGBM (level 3)
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"                  # core + tests; add ,rank,text,seq,notebooks as needed
```

**Windows (dev laptop)** — with [uv](https://docs.astral.sh/uv/):

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
.venv\Scripts\activate
```

Optional extras: `rank` (LightGBM, CatBoost), `text` (sentence-transformers), `seq` (PyTorch),
`notebooks` (JupyterLab), `all`.

## Data

```bash
python3 download-datasets.py --output data/raw --include-audio   # team code required; links expire after 3 h
```

`data/` and `outputs/` are git-ignored.

## Run

```bash
pytest -q
ruff check . && ruff format .
python -m deezer_apc show-config   --config configs/mac_m4pro.yaml
python -m deezer_apc validate-data --config configs/mac_m4pro.yaml              # M1
python -m deezer_apc build-split   --config configs/mac_m4pro.yaml              # M2, once
python -m deezer_apc run --level 1 --config configs/mac_m4pro.yaml              # M3
python -m deezer_apc tune --level 1 --config configs/mac_m4pro.yaml             # try tuning.level1_params
python -m deezer_apc tune --level 2 --config configs/mac_m4pro.yaml             # try tuning.level2_params
python -m deezer_apc tune --level 3 --config configs/mac_m4pro.yaml             # ranker settings (after level 2)
python -m deezer_apc tune --level 4 --config configs/mac_m4pro.yaml             # SASRec settings (after level 2)
python -m deezer_apc tune --level 5 --config configs/mac_m4pro.yaml             # ranker settings (after level 5)
python -m deezer_apc run --level 2 --config configs/mac_m4pro.yaml              # M4
python -m deezer_apc run --level 3 --config configs/mac_m4pro.yaml              # M5 (after level 2)
python -m deezer_apc run --level 4 --config configs/mac_m4pro.yaml              # M6 (after level 2)
python -m deezer_apc run --level 5 --config configs/mac_m4pro.yaml              # level 3+ (standalone)
python -m deezer_apc run --level 1 --config configs/mac_m4pro.yaml --set candidates.n_cand=120
```

| Preset | Machine | Use |
|---|---|---|
| `configs/mac_m4pro.yaml` | MacBook Pro M4 Pro, 24 GB | all full runs |
| `configs/laptop_tiny.yaml` | Windows laptop, 8 GB | tests and tiny smoke runs only |
| `configs/colab_gpu.yaml` | Colab T4 | SASRec training (level 4) |

Every preset inherits from `configs/base.yaml`, where each setting is documented.
