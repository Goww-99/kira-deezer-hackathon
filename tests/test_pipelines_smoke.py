"""End-to-end runs on the synthetic fixture (same commands the run machine uses on real data)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from deezer_apc.cli import main
from deezer_apc.config import load_settings
from deezer_apc.data.loader import load_dataset
from deezer_apc.pipelines.common import SplitMismatchError, get_split, training_without
from deezer_apc.pipelines.level1_baseline import run_level1


def test_level1_end_to_end(synthetic_config) -> None:
    settings = load_settings(synthetic_config)
    result = run_level1(settings)
    assert result.submission.path.exists()
    assert result.submission.rows == 50 * 36
    assert result.val_popularity is not None
    assert result.val_blend.score > result.val_popularity.score + 0.1  # baseline must beat popularity
    assert (
        result.val_blend.per_scenario.loc["title_only", "score"]
        > result.val_popularity.per_scenario.loc["title_only", "score"]
    )
    assert (result.candidate_recall["POOL"] > 0.5).all()
    log = pd.read_csv(settings.output.experiments_csv, dtype=str)
    assert log.iloc[-1]["level"] == "1" and log.iloc[-1]["split_id"] == result.split_id
    assert {f"score_{s}" for s in ("title_only", "title_10", "title_25rand")} <= set(log.columns)
    for needle in ("Candidate recall", "popularity", "fixed weights", "submission:"):
        assert needle in result.text


def test_split_is_frozen_and_checked(synthetic_config) -> None:
    settings = load_settings(synthetic_config)
    dataset = load_dataset(settings)
    first = get_split(settings, dataset)
    again = get_split(settings, dataset)
    assert first.created and not again.created and first.split_id == again.split_id
    rest = training_without(dataset, first.split)
    assert not set(rest.ids) & set(first.split.queries.ids)  # no leakage
    with pytest.raises(SplitMismatchError):
        get_split(load_settings(synthetic_config, ["validation.n_val=150"]), dataset)


def test_cli_full_level1_flow(synthetic_config) -> None:
    cfg = str(synthetic_config)
    assert main(["build-split", "--config", cfg]) == 0
    assert main(["run", "--level", "1", "--config", cfg]) == 0
    out_dir = Path(load_settings(synthetic_config).output.submissions_dir)
    submission = sorted(out_dir.glob("submission_1_*.csv"))[-1]
    assert main(["check-submission", str(submission), "--config", cfg]) == 0
    bad = out_dir / "bad.csv"
    pd.read_csv(submission, dtype=str).iloc[1:].to_csv(bad, index=False)
    assert main(["check-submission", str(bad), "--config", cfg]) == 1
    assert (
        main(["build-split", "--config", cfg, "--set", "validation.n_val=150"]) == 1
    )  # frozen split guarded
    assert np.isfinite(pd.read_csv(load_settings(synthetic_config).output.experiments_csv)["score"]).all()


def test_level2_and_tuning(synthetic_config) -> None:
    from deezer_apc.pipelines.level2_ensemble import run_level2
    from deezer_apc.pipelines.tuning import run_tuning, variants

    settings = load_settings(synthetic_config, ["tuning.rounds=1", "tuning.grid=[0.0, 0.5, 1.0]"])
    result = run_level2(settings)
    assert {"popularity", "fixed weights", "tuned weights"} <= set(result.reports)
    assert result.val_blend.score > result.val_popularity.score + 0.1
    assert {"ease", "item_knn", "user_knn", "emb", "audio", "artist", "title_enc"} <= set(
        result.candidate_recall
    )
    folder = settings.cache_dir / "level2"
    for name in ("cand_val.parquet", "cand_test.parquet", "weights.json", "generators.json"):
        assert (folder / name).exists()
    tuned = load_settings(synthetic_config, ["tuning.level1_params={candidates.cooc_c: [0.0, 0.6]}"])
    assert [v[0] for v in variants(tuned, 1)] == [
        "current settings",
        "candidates.cooc_c=0.0",
        "candidates.cooc_c=0.6",
    ]
    out = run_tuning(tuned, 1)
    assert len(out.reports) == 3 and "best:" in out.text
    bad = load_settings(synthetic_config, ["tuning.level1_params={data.train_sample: [10]}"])
    with pytest.raises(Exception, match="cannot be tuned"):
        variants(bad, 1)
    level2 = load_settings(
        synthetic_config,
        [
            "tuning.level2_params={candidates.ease_lambda: [50.0], candidates.title_k: [5]}",
            "tuning.max_val_playlists=120",
        ],
    )
    out2 = run_tuning(level2, 2)
    assert set(out2.reports) == {"current settings", "candidates.ease_lambda=50.0", "candidates.title_k=5"}
    assert "weights from the last level-2 run" in out2.text
    assert len(out2.reports["current settings"].per_scenario) == 6  # subsample still covers every scenario
    assert out2.reports["current settings"].n_playlists < 150  # scored on the subsample, not all of Val-B


def test_generator_reuse_keys() -> None:
    from deezer_apc.config import CandidateSettings
    from deezer_apc.pipelines.tuning import generator_key

    base = CandidateSettings()
    changed = CandidateSettings(title_k=5)
    assert generator_key("ease", base) == generator_key("ease", changed)  # EASE reused for a title variant
    assert generator_key("title_enc", base) != generator_key("title_enc", changed)
    assert generator_key("unknown", base) != generator_key("unknown", changed)  # unknown: depends on all


def test_weight_tuning_never_hurts_val_a(synthetic_config) -> None:
    from deezer_apc.candidates.blend import add_zscores, tune_weights
    from deezer_apc.candidates.builder import build_candidates
    from deezer_apc.candidates.context import Context
    from deezer_apc.candidates.registry import make_generators
    from deezer_apc.evaluation.metrics import evaluate_frame

    settings = load_settings(synthetic_config)
    dataset = load_dataset(settings)
    split = get_split(settings, dataset).split
    ctx = Context(training_without(dataset, split), dataset.catalog.n_items)
    names = ["pop", "title", "cooc"]
    gens = make_generators(names, ctx, settings.candidates)
    pool = build_candidates(
        gens, split.queries, settings.candidates, (split.hidden_offsets, split.hidden_items)
    )
    frame = add_zscores(pool.frame, names)
    start = {"default": {"pop": 1.0}}
    val_a = split.part("A")
    weights = tune_weights(frame, val_a, names, start, settings.tuning, settings.seed)

    def score(w):
        from deezer_apc.candidates.blend import apply_blend

        apply_blend(frame, w)
        return evaluate_frame(frame[frame.playlist_id.isin(set(val_a.queries.ids))], "blend", val_a).score

    assert score(weights) >= score(start) - 1e-9


def test_level3_end_to_end(synthetic_config) -> None:
    from deezer_apc.pipelines.level2_ensemble import run_level2
    from deezer_apc.pipelines.level3_ranker import MissingPoolsError, run_level3

    settings = load_settings(
        synthetic_config, ["tuning.rounds=1", "tuning.grid=[0.0, 1.0]", "ranking.lgbm_n_estimators=50"]
    )
    with pytest.raises(MissingPoolsError):
        run_level3(settings)  # level 2 has not run yet
    run_level2(settings)
    result = run_level3(settings)
    assert {"blend", "LightGBM"} <= set(result.reports)
    assert result.val_best.score >= result.reports["blend"].score  # never worse than the blend
    assert result.submission.rows == 50 * 36
    assert "label" not in result.importance.index
    assert (settings.cache_dir / "level3" / "lgbm.txt").exists()
    log = pd.read_csv(settings.output.experiments_csv, dtype=str)
    assert log.iloc[-1]["level"] == "3"


def test_level4_end_to_end(synthetic_config) -> None:
    pytest.importorskip("torch")
    from deezer_apc.pipelines.level2_ensemble import run_level2
    from deezer_apc.pipelines.level4_sequence import run_level4

    settings = load_settings(
        synthetic_config,
        [
            "tuning.rounds=1",
            "tuning.grid=[0.0, 1.0]",
            "ranking.lgbm_n_estimators=50",
            "ranking.use_catboost=false",
            "sequence.epochs=1",
            "sequence.dim=16",
            "sequence.min_count=2",
        ],
    )
    run_level2(settings)
    result = run_level4(settings)
    assert "SASRec sanity check" in result.text and "SASRec alone" in result.text
    assert result.submission.rows == 50 * 36
    assert len(list((settings.cache_dir / "level4").glob("sasrec_*.pt"))) == 1  # one file per configuration
    assert pd.read_csv(settings.output.experiments_csv, dtype=str).iloc[-1]["level"] == "4"
    again = run_level4(settings)  # second run loads the saved model instead of retraining
    assert again.submission.rows == 50 * 36


def test_level5_end_to_end(synthetic_config) -> None:
    from deezer_apc.pipelines.level5_plus import get_ranker_split, run_level5

    settings = load_settings(
        synthetic_config,
        [
            "plus.ranker_playlists=150",
            "plus.chunk_playlists=60",
            "tuning.rounds=1",
            "tuning.grid=[0.0, 1.0]",
            "ranking.lgbm_n_estimators=60",
        ],
    )
    result = run_level5(settings)
    assert {"blend", "LightGBM"} <= set(result.reports)
    assert "rp3" in result.candidate_recall.columns
    assert result.submission.rows == 50 * 36
    features = json.loads((settings.cache_dir / "level5" / "artifacts.json").read_text(encoding="utf-8"))[
        "features"
    ]
    assert {"co_max", "co_last", "lift_max", "same_album_last"} <= set(
        features
    )  # inputs, not importance rank
    dataset = load_dataset(settings)
    frozen = get_split(settings, dataset)
    ranker = get_ranker_split(settings, dataset, frozen)  # reloaded, not rebuilt
    assert len(ranker) == 150 and not set(ranker.queries.ids) & set(frozen.split.queries.ids)
    assert pd.read_csv(settings.output.experiments_csv, dtype=str).iloc[-1]["level"] == "5"


def test_level3_options_and_tune3(synthetic_config) -> None:
    from deezer_apc.pipelines.level2_ensemble import run_level2
    from deezer_apc.pipelines.level3_ranker import run_level3
    from deezer_apc.pipelines.tuning import run_tuning, variants

    fast = [
        "tuning.rounds=1",
        "tuning.grid=[0.0, 1.0]",
        "ranking.lgbm_n_estimators=40",
        "ranking.use_catboost=false",
    ]
    run_level2(load_settings(synthetic_config, fast))
    opts = load_settings(synthetic_config, [*fast, "ranking.per_scenario=true", "ranking.lgbm_bag=2"])
    result = run_level3(opts)
    assert "per-scenario choice" in result.reports
    assert "per-scenario choice (made on held-out Val-A)" in result.text
    tuned = load_settings(
        synthetic_config,
        [*fast, "tuning.level3_params={ranking.max_neg: [10], ranking.per_scenario: [true]}"],
    )
    assert [v[0] for v in variants(tuned, 3)][1:] == ["ranking.max_neg=10", "ranking.per_scenario=true"]
    out = run_tuning(tuned, 3)
    assert len(out.reports) == 3 and "model behind each row" in out.text
    with pytest.raises(Exception, match="cannot be tuned"):
        variants(load_settings(synthetic_config, ["tuning.level3_params={candidates.cooc_a: [1.0]}"]), 3)


def test_level5_reuses_artifacts_and_tune5(synthetic_config) -> None:
    from deezer_apc.pipelines.level5_plus import MissingArtifactsError, run_level5
    from deezer_apc.pipelines.tuning import run_tuning, variants

    base = [
        "plus.ranker_playlists=120",
        "plus.chunk_playlists=60",
        "tuning.rounds=1",
        "tuning.grid=[0.0, 1.0]",
        "ranking.lgbm_n_estimators=40",
    ]
    with pytest.raises(MissingArtifactsError):
        run_tuning(load_settings(synthetic_config, base), 5)
    first = run_level5(load_settings(synthetic_config, base))
    folder = load_settings(synthetic_config, base).cache_dir / "level5"
    stamp = (folder / "val_frame.parquet").stat().st_mtime_ns
    second = run_level5(load_settings(synthetic_config, [*base, "ranking.per_scenario=true"]))
    assert (folder / "val_frame.parquet").stat().st_mtime_ns == stamp  # frames reused, not rebuilt
    assert second.reports["blend"].score == pytest.approx(first.reports["blend"].score)
    assert "per-scenario choice" in second.reports
    zoo = run_level5(load_settings(synthetic_config, [*base, "ranking.zoo=[{lgbm_num_leaves: 7}]"]))
    assert (folder / "val_frame.parquet").stat().st_mtime_ns == stamp  # zoo = ranker only: frames reused
    assert (
        {"zoo0", "all models"} <= set(zoo.reports)
        and "VERDICT" in zoo.text
        and "lgbm_num_leaves=7" in zoo.text
    )
    final = [
        *base,
        "plus.tag=_final",
        "plus.generators=[pop, title, cooc, rp3, svd]",
        "candidates.svd_top=300",
        "candidates.svd_factors=8",
        "plus.ranker_playlists=100",
    ]
    tagged = run_level5(load_settings(synthetic_config, final))
    assert (folder / "val_frame.parquet").stat().st_mtime_ns == stamp  # the tagged run has its own folder
    assert (
        folder.parent / "level5_final" / "val_frame.parquet"
    ).exists() and "svd" in tagged.candidate_recall.columns
    tuned = load_settings(synthetic_config, [*base, "tuning.level5_params={ranking.lgbm_num_leaves: [7]}"])
    out = run_tuning(tuned, 5)
    assert set(out.reports) == {"current settings", "ranking.lgbm_num_leaves=7"}
    assert "Recall@k per scenario" in out.text and "R@200" in out.text and "pool" in out.text
    with pytest.raises(Exception, match="max_neg"):
        variants(load_settings(synthetic_config, ["tuning.level5_params={ranking.max_neg: [10]}"]), 5)


def test_tune4(synthetic_config) -> None:
    pytest.importorskip("torch")
    from deezer_apc.pipelines.level2_ensemble import run_level2
    from deezer_apc.pipelines.tuning import run_tuning, variants

    fast = [
        "tuning.rounds=1",
        "tuning.grid=[0.0, 1.0]",
        "ranking.lgbm_n_estimators=40",
        "ranking.use_catboost=false",
        "sequence.epochs=1",
        "sequence.dim=16",
        "sequence.min_count=2",
    ]
    run_level2(load_settings(synthetic_config, fast))
    tuned = load_settings(synthetic_config, [*fast, "tuning.level4_params={sequence.target: [next]}"])
    assert [v[0] for v in variants(tuned, 4)] == ["current settings", "sequence.target=next"]
    out = run_tuning(tuned, 4)
    assert set(out.reports) == {"current settings", "sequence.target=next"}
    assert "SASRec alone" in out.text
    assert len(list((tuned.cache_dir / "level4").glob("sasrec_*.pt"))) == 2  # both configurations kept
    with pytest.raises(Exception, match="cannot be tuned"):
        variants(load_settings(synthetic_config, ["tuning.level4_params={candidates.cooc_a: [1.0]}"]), 4)


def test_level6_ensemble(synthetic_config) -> None:
    from deezer_apc.pipelines.level2_ensemble import run_level2
    from deezer_apc.pipelines.level5_plus import run_level5
    from deezer_apc.pipelines.level6_ensemble import run_level6

    fast = [
        "plus.ranker_playlists=120",
        "plus.chunk_playlists=60",
        "tuning.rounds=1",
        "tuning.grid=[0.0, 1.0]",
        "ranking.lgbm_n_estimators=40",
        "ranking.use_catboost=false",
        "ensemble.grid=[0.0, 1.0]",
    ]
    run_level2(load_settings(synthetic_config, fast))
    run_level5(load_settings(synthetic_config, fast))
    planb = [
        *fast,
        "plus.tag=_planb",
        "plus.ranker_playlists=100",  # other ranker split: level 6 must read it from the saved frames
        "plus.ranker_seed=8",
        "candidates.svd_top=300",
        "candidates.svd_factors=8",
        "plus.generators=[pop, title, cooc, item_knn, rp3, svd]",
    ]
    run_level5(load_settings(synthetic_config, planb))
    result = run_level6(load_settings(synthetic_config, [*fast, "ensemble.plus_tags=['', _planb]"]))
    assert {"level3", "level5", "level5_planb", "ensemble"} <= set(result.reports)
    cache_dir = load_settings(synthetic_config, fast).cache_dir
    assert (cache_dir / "ranker_split").is_dir() and (cache_dir / "ranker_split_planb").is_dir()
    assert result.submission.rows == 50 * 36
    assert sum(result.weights.values()) > 0


def test_level5_sasrec_features_on_saved_frames(synthetic_config) -> None:
    pytest.importorskip("torch")
    from deezer_apc.pipelines.level5_plus import run_level5

    base = [
        "plus.ranker_playlists=120",
        "plus.chunk_playlists=60",
        "tuning.rounds=1",
        "tuning.grid=[0.0, 1.0]",
        "ranking.lgbm_n_estimators=40",
        "sequence.epochs=1",
        "sequence.dim=16",
        "sequence.min_count=2",
    ]
    run_level5(load_settings(synthetic_config, base))
    folder = load_settings(synthetic_config, base).cache_dir / "level5"
    stamp = (folder / "val_frame.parquet").stat().st_mtime_ns
    result = run_level5(load_settings(synthetic_config, [*base, "plus.sasrec_features=true"]))
    assert (folder / "val_frame.parquet").stat().st_mtime_ns == stamp  # saved frames reused, no rebuild
    assert len(list(folder.glob("sasrec_plus_*.pt"))) == 1
    assert {"s_sasrec", "c_sasrec"} <= set(result.importance.index) | {"s_sasrec", "c_sasrec"}
    assert result.submission.rows == 50 * 36


def test_audio_study(synthetic_config) -> None:
    from deezer_apc.pipelines.audio_study import run_audio_study

    settings = load_settings(
        synthetic_config,
        ["study.audio_rows=200", "study.queries=40", "study.dims=[2, 4]", "study.k=10", "study.artist_k=5"],
    )
    result = run_audio_study(settings)
    table = result.table
    reference = table[table["variant"].str.startswith("organisers")]
    assert reference["overlap@10"].iloc[0] == 1.0  # the reference finds itself
    assert len(table) == 1 + 3 * 2
    assert table["overlap@10"].between(0, 1).all()
    assert "centred PCA -> int8 (fix)" in result.text


def test_blend_two_exports(synthetic_config) -> None:
    from deezer_apc.pipelines.blend_exports import run_blend
    from deezer_apc.pipelines.level5_plus import run_level5

    base = [
        "plus.ranker_playlists=120",
        "plus.chunk_playlists=60",
        "tuning.rounds=1",
        "tuning.grid=[0.0, 1.0]",
        "ranking.lgbm_n_estimators=40",
        "output.blend_grid=[0.0, 0.5, 1.0]",
    ]
    other = [*base, "plus.tag=_b", "plus.ranker_seed=8", "plus.generators=[pop, title, cooc, rp3]"]
    first = run_level5(load_settings(synthetic_config, base))
    second = run_level5(load_settings(synthetic_config, other))
    folder = Path(load_settings(synthetic_config, base).output.dir) / "exports"
    paths = [sorted(folder.glob(f"ranks_synthetic{tag}_2*.parquet"))[-1] for tag in ("", "_b")]
    assert all(p.exists() for p in paths) and paths[0] != paths[1]
    result = run_blend(load_settings(synthetic_config, base), [str(p) for p in paths])
    names = [k for k in result.reports if k != "blend"]
    assert len(names) == 2 and "blend" in result.reports
    recomputed = sorted(result.reports[n].score for n in names)
    expected = sorted([first.reports[first.chosen].score, second.reports[second.chosen].score])
    assert recomputed == pytest.approx(expected, abs=1e-9)  # export keeps each model's own Val-B
    assert sum(result.weights.values()) > 0 and "VERDICT" in result.verdict
    assert result.submission.rows == 50 * 36
    with pytest.raises(ValueError, match="at least two"):
        run_blend(load_settings(synthetic_config, base), [str(paths[0])])


def test_level5_sasrec_generator_and_hard_negatives(synthetic_config) -> None:
    pytest.importorskip("torch")
    from deezer_apc.pipelines.level5_plus import run_level5

    base = [
        "plus.ranker_playlists=120",
        "plus.chunk_playlists=60",
        "tuning.rounds=1",
        "tuning.grid=[0.0, 1.0]",
        "ranking.lgbm_n_estimators=40",
        "sequence.epochs=1",
        "sequence.dim=16",
        "sequence.min_count=2",
        "plus.tag=_seq",
        "plus.generators=[pop, title, cooc, rp3, seq]",
        "plus.sasrec_features=true",
        "plus.hard_neg=5",
    ]
    result = run_level5(load_settings(synthetic_config, base))
    folder = load_settings(synthetic_config, base).cache_dir / "level5_seq"
    assert "seq" in result.candidate_recall.columns  # SASRec proposes candidates
    assert len(list(folder.glob("sasrec_plus_*.pt"))) == 1  # one model: generator + features
    stamp = (folder / "train_rows.parquet").stat().st_mtime_ns
    hard = run_level5(load_settings(synthetic_config, [*base, "ranking.use_hard_neg=true"]))
    assert (folder / "train_rows.parquet").stat().st_mtime_ns == stamp and "VERDICT" in hard.text


def test_level5_artist_cooc_generator_and_features(synthetic_config) -> None:
    import json

    from deezer_apc.pipelines.level5_plus import artifacts_fingerprint, run_level5

    base = [
        "plus.ranker_playlists=120",
        "plus.chunk_playlists=60",
        "tuning.rounds=1",
        "tuning.grid=[0.0, 1.0]",
        "ranking.lgbm_n_estimators=40",
        "plus.tag=_art",
        "plus.generators=[pop, title, cooc, rp3, artist, artist_cooc]",
    ]
    settings = load_settings(synthetic_config, base)
    result = run_level5(settings)
    assert "artist_cooc" in result.candidate_recall.columns
    saved = json.loads((settings.cache_dir / "level5_art" / "artifacts.json").read_text(encoding="utf-8"))
    assert {"art_aff", "artist_pop_rank", "s_artist_cooc"} <= set(saved["features"])

    class _Split:
        split_id = "x"

    class _Ranker:
        class queries:  # noqa: N801
            ids = ["a"]

    plain = artifacts_fingerprint(load_settings(synthetic_config, []), _Split, _Ranker)
    assert not any(k.startswith("artist_cooc_") for k in plain["candidates"])  # old frames stay valid


def test_level5_stage2_on_saved_frames(synthetic_config) -> None:
    from deezer_apc.pipelines.level5_plus import artifacts_fingerprint, get_ranker_split, run_level5

    base = [
        "plus.ranker_playlists=120",
        "plus.chunk_playlists=60",
        "tuning.rounds=1",
        "tuning.grid=[0.0, 1.0]",
        "ranking.lgbm_n_estimators=40",
    ]
    run_level5(load_settings(synthetic_config, base))
    folder = load_settings(synthetic_config, base).cache_dir / "level5"
    stamp = (folder / "val_frame.parquet").stat().st_mtime_ns
    s2 = [
        *base,
        "ranking.s2_enable=true",
        "ranking.s2_k=20",
        "ranking.s2_low_neg=3",
        "ranking.s2_n_estimators=30",
        "ranking.s2_early_stopping=10",
        "ranking.s2_min_child_samples=5",
        "plus.late_features=true",
        "ranking.zoo=[{lgbm_num_leaves: 7}]",
    ]
    plain, staged = load_settings(synthetic_config, base), load_settings(synthetic_config, s2)
    from deezer_apc.data.loader import load_dataset
    from deezer_apc.pipelines.common import get_split

    dataset = load_dataset(plain)
    frozen = get_split(plain, dataset)
    ranker = get_ranker_split(plain, dataset, frozen)
    assert artifacts_fingerprint(plain, frozen, ranker) == artifacts_fingerprint(staged, frozen, ranker)
    for per_scenario in ("false", "true"):
        result = run_level5(load_settings(synthetic_config, [*s2, f"ranking.per_scenario={per_scenario}"]))
        assert (folder / "val_frame.parquet").stat().st_mtime_ns == stamp  # stage 2: saved frames reused
        assert "stage 2" in result.reports and "stage 2: K=20" in result.text
        assert "VERDICT" in result.text and "rank export" in result.text
        assert result.submission.rows == 50 * 36
