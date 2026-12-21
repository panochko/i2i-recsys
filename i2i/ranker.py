"""Обучение CatBoost-ранкера и оценка на более позднем отсечении."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from catboost import CatBoostRanker, Pool

from .config import Config
from .metrics import evaluate
from .snapshot import FEATURES

SOURCES = ("src_own", "src_cv", "src_pop", "src_poploc")


def read_parts(d: Path) -> pl.DataFrame:
    return pl.concat([pl.read_parquet(p) for p in sorted(d.glob("part-*.parquet"))])


def _arrays(df: pl.DataFrame, group_offset: int = 0):
    """CatBoost требует, чтобы строки одной группы шли подряд: сортируем и нумеруем группы подряд."""
    df = df.sort("request_id", "item_id")
    group_id = df["request_id"].rank("dense").cast(pl.Int64) + group_offset
    return df.select(FEATURES).to_numpy(), df["label"].to_numpy(), group_id.to_numpy(), int(group_id.max())


def _with_positives(df: pl.DataFrame) -> pl.DataFrame:
    """Запрос без единого релевантного кандидата не даёт сигнала для ранжирования, при обучении его пропускаем."""
    with_positive = df.group_by("request_id").agg((pl.col("label").sum() > 0).alias("ok")).filter(pl.col("ok"))
    return df.join(with_positive.select("request_id"), on="request_id", how="semi")


def _baselines(df: pl.DataFrame) -> dict[str, pl.Series]:
    return {
        "popularity (7d weighted)": df["pop_score"],
        # сначала объявления из истории пользователя (недавние выше), потом остальные
        "own history recency": (-df["o_last_gap"]).fill_null(-1e9),
    }


def _candidate_recall(val: pl.DataFrame, n_pos: pl.DataFrame, full_recall: float) -> tuple[dict, dict]:
    """Recall каждого источника отдельно и потеря Recall, если источник убрать."""
    def recall(d: pl.DataFrame) -> float:
        hits = d.group_by("request_id").agg(pl.col("label").sum().alias("h"))
        return float(n_pos.join(hits, on="request_id", how="left")
                     .select((pl.col("h").fill_null(0) / pl.col("n_pos")).mean()).item())

    alone = {s: recall(val.filter(pl.col(s) == 1)) for s in SOURCES}
    lost = {s: full_recall - recall(val.filter(pl.sum_horizontal([pl.col(o) for o in SOURCES if o != s]) > 0))
            for s in SOURCES}
    return alone, lost


def train(cfg: Config, work: Path, report_dir: Path) -> dict:
    features = work / "features"

    parts, offset = [], 0
    for d in cfg.train_days_back:
        df = _with_positives(read_parts(features / f"train_{d}d"))
        X, y, group, offset = _arrays(df, offset)
        parts.append((X, y, group))
        print(f"[train] отсечение -{d}д: {df['request_id'].n_unique()} запросов, {df.height} строк")
    train_pool = Pool(np.vstack([p[0] for p in parts]), label=np.concatenate([p[1] for p in parts]),
                      group_id=np.concatenate([p[2] for p in parts]))

    val = read_parts(features / "val")
    Xv, yv, group_v, _ = _arrays(_with_positives(val))
    val_pool = Pool(Xv, label=yv, group_id=group_v)

    model = CatBoostRanker(
        loss_function=cfg.loss, iterations=cfg.iterations, depth=cfg.depth,
        learning_rate=cfg.learning_rate, random_seed=cfg.seed, thread_count=cfg.thread_count,
        eval_metric="NDCG:top=10", od_type="Iter", od_wait=cfg.early_stopping,
        use_best_model=True, verbose=50, allow_writing_files=False,
    )
    model.fit(train_pool, eval_set=val_pool)
    work.mkdir(parents=True, exist_ok=True)
    model.save_model(str(work / "model.cbm"))

    # Итоговые метрики по ВСЕМ запросам валидации: у catboost NDCG считается только по группам с положительными
    n_pos = pl.read_parquet(features / "val" / "n_pos.parquet")
    val = val.sort("request_id", "item_id")
    keys = val.select("request_id", "item_id", "label")
    scores = pl.Series("score", model.predict(val.select(FEATURES).to_numpy()), dtype=pl.Float64)
    report = {
        "model": evaluate(keys.with_columns(scores), n_pos),
        "baselines": {name: evaluate(keys.with_columns(s.alias("score").cast(pl.Float64)), n_pos)
                      for name, s in _baselines(val).items()},
    }
    report["candidate_recall_by_source"], report["candidate_recall_lost_without"] = _candidate_recall(
        val, n_pos, report["model"]["recall@100"])
    report["best_iteration"] = int(model.get_best_iteration())
    importance = zip(FEATURES, map(float, model.get_feature_importance(val_pool)), strict=True)
    report["feature_importance"] = dict(sorted(importance, key=lambda x: -x[1])[:15])

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in report.items() if k != "feature_importance"}, indent=2, ensure_ascii=False))
    return report
