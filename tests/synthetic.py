"""Синтетические данные той же схемы, что и настоящие, для сквозного теста.

Время на отрезке [-28д, +1д): события до t=0 это history, первые сообщения в [0, 24ч) нужны только
для выбора запросов. Пользователи возвращаются к тем же объявлениям, а вероятность избранного и
сообщения растёт с «привлекательностью» объявления и числом повторных просмотров.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

DAY = 86_400


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic", type=Path)
    ap.add_argument("--users", type=int, default=4000)
    ap.add_argument("--items", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    n_micro, n_reg, n_loc = 12, 4, 25
    n_dead = a.items // 10  # неактивные объявления: есть в истории, нет в каталоге
    n_all = a.items + n_dead

    def ids(n, lo=-(2**31) + 1, hi=2**31 - 1):
        v = np.unique(rng.integers(lo, hi, size=n * 2))
        rng.shuffle(v)
        return v[:n].astype(np.int32)

    item_id = ids(n_all)
    micro_id, region_id, loc_base = ids(n_micro), ids(n_reg), ids(n_reg * n_loc)
    grp = rng.integers(0, n_micro * n_reg, n_all)
    appeal = rng.lognormal(0, 1.0, n_all)
    loc = rng.integers(0, n_loc, n_all)
    g_micro, g_reg = grp // n_reg, grp % n_reg
    by_group = {g: np.where(grp == g)[0] for g in range(n_micro * n_reg)}
    cum = {g: np.cumsum(appeal[ix]) / appeal[ix].sum() for g, ix in by_group.items()}

    ev = []  # (user, item_idx, type, t_sec)
    for _ in range(a.users):
        uid = int(rng.integers(-(2**31), 2**31 - 1))
        reg = rng.integers(0, n_reg)
        interests = rng.choice(n_micro, 3, replace=False)
        n_sess = rng.poisson(25)
        seen: dict[int, list] = {}
        messaged: set[int] = set()
        for ts in np.sort(rng.uniform(-28 * DAY, DAY, n_sess)):
            g = int(rng.choice(interests)) * n_reg + int(reg)
            for j in range(1 + min(int(rng.geometric(0.3)), 9)):
                short = seen.setdefault(g, [])
                if short and rng.random() < 0.45:
                    it = int(rng.choice(short))
                else:
                    it = int(by_group[g][min(np.searchsorted(cum[g], rng.random()), len(cum[g]) - 1)])
                short.append(it)
                t = ts + 45 * j + rng.uniform(0, 30)
                reps = short.count(it) - 1
                ev.append((uid, it, 0, t))
                if rng.random() < min(0.5, 0.04 * appeal[it]):
                    ev.append((uid, it, 1, t + rng.uniform(5, 300)))
                if it not in messaged and rng.random() < min(0.6, 0.02 * appeal[it] * (1 + 0.8 * reps)):
                    messaged.add(it)
                    ev.append((uid, it, 2, t + rng.uniform(60, 3600)))

    e = pl.DataFrame(ev, schema=["user_id", "ix", "etype", "t"], orient="row")
    e = e.with_columns(pl.col("user_id").cast(pl.Int32), pl.col("t").cast(pl.Float64))
    ix = e["ix"].to_numpy()
    e = e.with_columns(
        pl.Series("item_id", item_id[ix]), pl.Series("microcat_id", micro_id[g_micro[ix]]),
        pl.Series("region_id", region_id[g_reg[ix]]),
        pl.Series("location_id", loc_base[g_reg[ix] * n_loc + loc[ix]]),
        (pl.col("t") * 1000).floor().cast(pl.Int64).mul(1000).alias("t_us"),
    )
    # Как в реальных данных: группа в событии может отличаться от каталожной
    flip = rng.random(e.height) < 0.03
    alt = micro_id[rng.integers(0, n_micro, e.height)]
    e = e.with_columns(pl.when(pl.Series(flip)).then(pl.Series(alt)).otherwise(pl.col("microcat_id")).alias("microcat_id"))
    hist = e.filter(pl.col("t_us") < 0).with_columns(pl.col("t_us").clip(upper_bound=-1_000_000))
    truth = (e.filter((pl.col("etype") == 2) & (pl.col("t_us") >= 0)).select("user_id", "item_id").unique())
    hist = hist.filter(pl.col("t_us") >= -28 * DAY * 1_000_000)

    a.out.mkdir(parents=True, exist_ok=True)
    names = {0: "view", 1: "favorite", 2: "first_text_message"}
    hist.select(
        "user_id", "item_id",
        pl.col("etype").replace_strict(names, return_dtype=pl.Utf8).alias("event_type"),
        pl.col("t_us").alias("event_time_offset_us"), "microcat_id", "location_id", "region_id",
    ).write_parquet(a.out / "history.parquet")
    active = np.arange(a.items)
    pl.DataFrame({
        "item_id": item_id[active], "microcat_id": micro_id[g_micro[active]],
        "location_id": loc_base[g_reg[active] * n_loc + loc[active]], "region_id": region_id[g_reg[active]],
    }).write_parquet(a.out / "catalog.parquet")

    # запросы: просмотры за последние 6 часов у пользователей, которые пишут продавцу в следующие 24 часа
    views = hist.filter((pl.col("etype") == 0) & (pl.col("t_us") >= -6 * 3600 * 1_000_000)) \
        .group_by("user_id", "item_id").agg(pl.col("t_us").max())
    cat = pl.read_parquet(a.out / "catalog.parquet").select("item_id", "microcat_id", "region_id")
    views = views.join(cat, on="item_id", how="inner")   # group = catalog group
    pos = truth.join(cat, on="item_id")
    good = views.join(pos.rename({"item_id": "pos"}), on=["user_id", "microcat_id", "region_id"]) \
        .filter(pl.col("pos") != pl.col("item_id")).select("user_id", "item_id", "t_us").unique() \
        .sort("user_id", "item_id")
    def mk(d: pl.DataFrame) -> pl.DataFrame:
        return d.select(
            pl.format("r_{}_{}", "user_id", "item_id").alias("request_id"), "user_id",
            pl.col("item_id").alias("anchor_item_id"), pl.col("t_us").alias("anchor_view_offset_us"))

    test = good.sample(n=min(3000, good.height), seed=a.seed)
    rest = views.select("user_id", "item_id", "t_us").join(test.select("user_id", "item_id"), on=["user_id", "item_id"], how="anti")
    extra = pl.concat([test, rest.sample(n=min(10000, rest.height), seed=a.seed)])
    mk(test).write_parquet(a.out / "requests.parquet")
    mk(extra).write_parquet(a.out / "requests_extra.parquet")
    print(f"history {hist.height:,}, catalog {a.items:,}, requests {test.height}, extra {extra.height}")


if __name__ == "__main__":
    main()
