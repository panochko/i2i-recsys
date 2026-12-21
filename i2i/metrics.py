"""NDCG@k и Recall@k по формулам из условия задания."""
from __future__ import annotations

import math

import polars as pl


def _ideal_dcg(k: int) -> list[float]:
    """ideal_dcg[m] — IDCG@k для запроса с m релевантными объявлениями."""
    table, acc = [0.0], 0.0
    for i in range(1, k + 1):
        acc += 1.0 / math.log2(i + 1)
        table.append(acc)
    return table


def evaluate(scored: pl.DataFrame, n_pos: pl.DataFrame, k: int = 10, k_cand: int = 100) -> dict:
    """scored: request_id, item_id, score, label. n_pos: request_id, n_pos для всех запросов выборки.

    IDCG и знаменатель Recall берут все релевантные объявления запроса, а не только попавшие в кандидаты.
    Запрос без кандидатов получает нулевые метрики, поэтому считаем по n_pos, а не по scored.
    """
    ranked = (
        scored.sort(["request_id", "score", "item_id"], descending=[False, True, False])
        .with_columns((pl.int_range(pl.len()).over("request_id") + 1).alias("rank"))
    )
    dcg = (
        ranked.filter(pl.col("rank") <= k)
        .group_by("request_id")
        .agg((pl.col("label") / (pl.col("rank") + 1).cast(pl.Float64).log(2.0)).sum().alias("dcg"))
    )
    hits = (
        ranked.filter(pl.col("rank") <= k_cand)
        .group_by("request_id").agg(pl.col("label").sum().alias("hits"))
    )
    ideal = _ideal_dcg(k)
    per_request = (
        n_pos.join(dcg, on="request_id", how="left").join(hits, on="request_id", how="left")
        .with_columns(pl.col("dcg", "hits").fill_null(0))
        .with_columns(pl.col("n_pos").map_elements(lambda m: ideal[min(k, m)], return_dtype=pl.Float64).alias("idcg"))
        .with_columns((pl.col("dcg") / pl.col("idcg")).alias("ndcg"), (pl.col("hits") / pl.col("n_pos")).alias("recall"))
    )
    return {
        f"ndcg@{k}": float(per_request["ndcg"].mean()),
        f"recall@{k_cand}": float(per_request["recall"].mean()),
        "requests": per_request.height,
    }
