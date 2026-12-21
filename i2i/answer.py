"""Формирование answer.csv и проверка ограничений задания."""
from __future__ import annotations

from pathlib import Path

import polars as pl

from .config import K_ANSWER
from .snapshot import Snapshot


def top_k(scored: pl.DataFrame, k: int = K_ANSWER) -> pl.DataFrame:
    """scored: request_id, item_id, score. Возвращает top-k с рангом (0 — лучший); при равных скорах по item_id."""
    return (
        scored.sort(["request_id", "score", "item_id"], descending=[False, True, False])
        .group_by("request_id", maintain_order=True).head(k)
        .with_columns(pl.int_range(pl.len()).over("request_id").alias("rank"))
        .select("request_id", "item_id", "rank")
    )


def finalize(top: pl.DataFrame, snap: Snapshot, R: pl.DataFrame, k: int = K_ANSWER) -> pl.DataFrame:
    """Добивает короткие списки из fallback и склеивает item_id в строку через пробел."""
    counts = top.group_by("request_id").agg(pl.len().alias("n"))
    short = (R.join(counts, on="request_id", how="left").with_columns(pl.col("n").fill_null(0))
             .filter(pl.col("n") < k))
    if short.height:
        padding = (
            snap.fallback(short)
            .join(top.select("request_id", "item_id"), on=["request_id", "item_id"], how="anti")
            .sort("request_id", "fb_rank")
            # ранг после основных (у них меньше k), чтобы добивка шла в конец списка
            .with_columns((1000 + pl.int_range(pl.len()).over("request_id")).alias("rank"))
            .select("request_id", "item_id", "rank")
        )
        top = pl.concat([top, padding])
    final = top.sort("request_id", "rank").group_by("request_id", maintain_order=True).head(k)
    return final.group_by("request_id", maintain_order=True).agg(
        pl.col("item_id").cast(pl.Utf8).str.join(" ").alias("item_ids"))


def check_answer(answer: pl.DataFrame, R: pl.DataFrame, snap: Snapshot, n_requests: int,
                 k: int = K_ANSWER) -> dict:
    """Проверяет ограничения задания; при любом нарушении падает с ошибкой."""
    exploded = (
        answer.filter(pl.col("item_ids") != "")
        .with_columns(pl.col("item_ids").str.split(" ")).explode("item_ids")
        .with_columns(pl.col("item_ids").cast(pl.Int32).alias("item_id")).drop("item_ids")
        .join(R.select("request_id", "user_id", "anchor_item_id", "a_microcat", "a_region"),
              on="request_id", how="left")
        .join(snap.catalog.select("item_id", pl.col("microcat_id").alias("c_micro"),
                                  pl.col("region_id").alias("c_reg")), on="item_id", how="left")
    )
    per_request = exploded.group_by("request_id").agg(pl.len().alias("n"), pl.col("item_id").n_unique().alias("u"))
    empty = n_requests - per_request.height
    stats = {
        "requests_total": n_requests,
        "requests_with_empty_list": empty,
        "requests_with_lt10": int((per_request["n"] < k).sum()) + empty,
        "violation_more_than_k": int((per_request["n"] > k).sum()),
        "violation_duplicates": int((per_request["n"] != per_request["u"]).sum()),
        "violation_anchor_in_answer": int((exploded["item_id"] == exploded["anchor_item_id"]).sum()),
        "violation_not_active": int(exploded["c_micro"].is_null().sum()),
        "violation_other_microcat_or_region": int(
            ((exploded["c_micro"] != exploded["a_microcat"]) | (exploded["c_reg"] != exploded["a_region"])).sum()),
        "violation_already_messaged": exploded.join(snap.user_msgs, on=["user_id", "item_id"], how="semi").height,
    }
    violations = {name: v for name, v in stats.items() if name.startswith("violation") and v}
    if violations:
        raise AssertionError(f"ответ нарушает ограничения: {violations}")
    return stats


def write_answer(df: pl.DataFrame, path: Path) -> None:
    """Пишет CSV вручную: нужен именно такой заголовок и пустое второе поле у пустого списка."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("request_id,item_ids\n")
        for request_id, item_ids in zip(df["request_id"], df["item_ids"], strict=True):
            f.write(f"{request_id},{item_ids}\n")
