"""Загрузка parquet-файлов в компактном виде."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from .config import EVENT_CODES


@dataclass
class Data:
    hist: pl.DataFrame        # user_id, item_id, etype, t (секунды), microcat_id, region_id
    catalog: pl.DataFrame     # активные объявления: item_id, microcat_id, location_id, region_id
    group_size: pl.DataFrame  # microcat_id, region_id, group_size_log


def load_data(data_dir: str | Path) -> Data:
    d = Path(data_dir)
    # Тип события в int8 и время в секундах: история в памяти занимает около 2 ГБ вместо 6
    hist = (
        pl.scan_parquet(d / "history.parquet")
        .select(
            "user_id", "item_id",
            pl.col("event_type").replace_strict(EVENT_CODES, return_dtype=pl.Int8).alias("etype"),
            (pl.col("event_time_offset_us") // 1_000_000).cast(pl.Int32).alias("t"),
            "microcat_id", "region_id",
        )
        .collect()
    )
    catalog = pl.read_parquet(d / "catalog.parquet", columns=["item_id", "microcat_id", "location_id", "region_id"])
    duplicates = catalog.height - catalog["item_id"].n_unique()
    if duplicates:
        print(f"[data] в каталоге {duplicates} дублей item_id, оставляем первый")
        catalog = catalog.unique("item_id", keep="first", maintain_order=True)
    group_size = (
        catalog.group_by("microcat_id", "region_id").agg((pl.len() + 1).log().alias("group_size_log"))
    )
    return Data(hist, catalog, group_size)


def load_requests(path: str | Path) -> pl.DataFrame:
    return pl.read_parquet(path).select(
        "request_id", "user_id", "anchor_item_id",
        (pl.col("anchor_view_offset_us") // 1_000_000).cast(pl.Int32).alias("anchor_t"),
    )
