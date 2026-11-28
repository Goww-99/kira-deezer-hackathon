# Plan documents (reference)

Exported from the team's Claude Docs on 2026-11-28. Diagrams from the originals are described in text.
`HANDOVER.md` at the repo root is the source of truth; where these documents disagree with it, follow HANDOVER.

| File | Content |
|---|---|
| `01_final_summary.md` | One-page summary: goal, four steps, expected scores, workflow |
| `02_20h_winning_guide.md` | Detailed 20-hour plan, per-scenario playbook, pitfalls |
| `03_models_per_step.md` | Which model at which step, in plain language, top 3 per step |
| `04_spotify2018_and_modern_models.md` | RecSys 2018 winners' approaches, how close the challenge is, modern replacements |
| `team_notes.pdf` | 3-page plain-language notes for non-technical teammates |

Known corrections since these were written (see HANDOVER §6): `popularity_rank` is 1 = least popular … 1,000,000 = most popular
(0 = unranked); use `artist_id` / `album_id`; train-only columns (`nb_*`) are never features; 128 control playlists in the test file.
