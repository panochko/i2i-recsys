"""Запросы с таргетом для виртуальных отсечений: те же правила, что в реальной задаче.

Реальная задача: отсечение 0, анкор в [-6ч, 0), релевантные это первые сообщения в [0, +24ч).
Виртуальная:     отсечение T < 0, анкор в [T-6ч, T), релевантные это первые сообщения в [T, T+24ч).
"""
from __future__ import annotations

import polars as pl

from .config import MSG, VIEW, Config
from .data import Data


def make_labeled_requests(data: Data, cutoff: int, n: int, cfg: Config):
    """Возвращает (requests, labels, n_pos).

    requests: request_id, user_id, anchor_item_id, anchor_t
    labels:   request_id, item_id всех релевантных объявлений запроса
    n_pos:    request_id, n_pos, то есть |R_q| для знаменателей NDCG и Recall

    В выборку попадают только запросы с хотя бы одним релевантным объявлением, иначе NDCG не определён.
    """
    h = data.hist
    et, t = pl.col("etype"), pl.col("t")
    catalog = data.catalog.select("item_id", "microcat_id", "region_id")  # только активные

    messages = (
        h.filter((et == MSG) & (t >= cutoff) & (t < cutoff + cfg.target_window_s))
        .select("user_id", "item_id").unique()
        .join(catalog, on="item_id", how="inner")
        .rename({"item_id": "pos_item_id"})
    )
    anchors = (
        h.filter((et == VIEW) & (t >= cutoff - cfg.anchor_window_s) & (t < cutoff))
        .join(messages.select("user_id").unique(), on="user_id", how="semi")
        .group_by("user_id", "item_id").agg(t.max().alias("anchor_t"))
        .join(catalog, on="item_id", how="inner")
        .rename({"item_id": "anchor_item_id"})
    )
    # Релевантно только то, что в той же микрокатегории и регионе, что и анкор, и не сам анкор
    pairs = (
        anchors.join(messages, on=["user_id", "microcat_id", "region_id"], how="inner")
        .filter(pl.col("pos_item_id") != pl.col("anchor_item_id"))
    )
    all_requests = pairs.select("user_id", "anchor_item_id", "anchor_t").unique().sort("user_id", "anchor_item_id")
    requests = (
        all_requests.sample(n=min(n, all_requests.height), seed=cfg.seed)
        .with_columns(pl.format("r_{}_{}", "user_id", "anchor_item_id").alias("request_id"))
        .select("request_id", "user_id", "anchor_item_id", "anchor_t")
        .sort("request_id")
    )
    labels = (
        pairs.join(requests.select("user_id", "anchor_item_id", "request_id"),
                   on=["user_id", "anchor_item_id"], how="inner")
        .select("request_id", pl.col("pos_item_id").alias("item_id"))
        .unique().sort("request_id", "item_id")
    )
    n_pos = labels.group_by("request_id").agg(pl.len().alias("n_pos"))
    return requests, labels, n_pos
