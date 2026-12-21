"""Кандидаты и признаки на момент отсечения.

Все признаки считаются только по событиям строго до `cutoff`: для теста это 0 (вся история),
для train и validation это виртуальное отсечение в прошлом, поэтому признаки не видят таргет.
"""
from __future__ import annotations

import polars as pl

from .config import DAY, FAV, MSG, VIEW, Config
from .data import Data

FEATURES = [
    "src_own", "src_cv", "src_pop", "src_poploc",
    "o_view", "o_fav", "o_last_gap", "o_first_gap", "o_vs_anchor",
    "cv_users", "cv_score",
    "v1", "v7", "f7", "m1", "m7", "pop_score", "pop_rank", "pop_rank_loc", "msg_rate", "fav_rate",
    "a_v7", "a_m7", "anchor_gap", "same_location",
    "u_events", "u_msgs", "u_events_1d", "u_items", "ug_items", "ug_events", "group_size_log",
]
_SRC = ("src_own", "src_cv", "src_pop", "src_poploc")

# Запас сверх лимита источника: часть объявлений отсеется как анкор или уже написанное
_SLACK = 20


def _tag(df: pl.DataFrame, name: str) -> pl.DataFrame:
    return df.select("request_id", "item_id").with_columns(
        [pl.lit(int(n == name), dtype=pl.Int8).alias(n) for n in _SRC]
    )


class Snapshot:
    def __init__(self, data: Data, cutoff: int, cfg: Config):
        self.cfg, self.cutoff = cfg, cutoff
        hist = data.hist
        # Для теста (отсечение 0) фильтр не нужен, а копия истории стоит около 2 ГБ
        self.hist = hist if hist["t"].max() < cutoff else hist.filter(pl.col("t") < cutoff)
        self.catalog = data.catalog
        self.group_size = data.group_size
        self.item_stats = self._item_stats()

    def _item_stats(self) -> pl.DataFrame:
        """Популярность активных объявлений за последние `pop_window_days` дней."""
        c, cfg = self.cutoff, self.cfg
        et, t = pl.col("etype"), pl.col("t")
        day_ago = c - DAY
        return (
            self.hist.filter(t >= c - cfg.pop_window_days * DAY)
            .group_by("item_id")
            .agg(
                ((et == VIEW) & (t >= day_ago)).sum().alias("v1"),
                (et == VIEW).sum().alias("v7"),
                (et == FAV).sum().alias("f7"),
                ((et == MSG) & (t >= day_ago)).sum().alias("m1"),
                (et == MSG).sum().alias("m7"),
            )
            .join(self.catalog, on="item_id", how="inner")  # inner оставляет только активные
            .sort("item_id")  # порядок после group_by случаен, а ранг при равенстве берётся по порядку строк
            .with_columns((pl.col("v7") + cfg.w_fav * pl.col("f7") + cfg.w_msg * pl.col("m7")).alias("pop_score"))
            .with_columns(
                pl.col("pop_score").rank("ordinal", descending=True)
                .over("microcat_id", "region_id").alias("pop_rank"),
                pl.col("pop_score").rank("ordinal", descending=True)
                .over("microcat_id", "region_id", "location_id").alias("pop_rank_loc"),
            )
        )

    def set_users(self, users: pl.Series) -> None:
        """Агрегирует историю пользователей, которые встречаются в запросах выборки."""
        et, t = pl.col("etype"), pl.col("t")
        uh = self.hist.join(pl.DataFrame({"user_id": users.unique()}), on="user_id", how="semi")
        self.user_item = uh.group_by("user_id", "item_id").agg(
            (et == VIEW).sum().alias("o_view"),
            (et == FAV).sum().alias("o_fav"),
            (et == MSG).sum().alias("o_msg"),
            t.max().alias("o_last"),
            t.min().alias("o_first"),
        )
        # Группа в событии может отличаться от каталожной, а задание проверяет каталожную.
        # Поэтому историю по группам считаем через каталог, а не через поля события.
        self.user_item_g = self.user_item.join(
            self.catalog.select("item_id", "microcat_id", "region_id"), on="item_id", how="inner")
        self.user_stats = uh.group_by("user_id").agg(
            pl.len().alias("u_events"),
            (et == MSG).sum().alias("u_msgs"),
            (t >= self.cutoff - DAY).sum().alias("u_events_1d"),
            pl.col("item_id").n_unique().alias("u_items"),
        )
        self.user_group = self.user_item_g.group_by("user_id", "microcat_id", "region_id").agg(
            pl.len().alias("ug_items"),
            (pl.col("o_view") + pl.col("o_fav")).sum().alias("ug_events"),
        )
        # Первое сообщение по объявлению бывает только раз, повторно оно не может быть релевантным
        self.user_msgs = self.user_item.filter(pl.col("o_msg") > 0).select("user_id", "item_id")

    def resolve_anchors(self, req: pl.DataFrame) -> pl.DataFrame:
        """Добавляет микрокатегорию, регион и локацию анкора (из каталога, иначе из истории)."""
        items = req.select(pl.col("anchor_item_id").alias("item_id")).unique()
        found = items.join(self.catalog, on="item_id", how="inner").select(
            "item_id",
            pl.col("microcat_id").alias("a_microcat"),
            pl.col("region_id").alias("a_region"),
            pl.col("location_id").alias("a_location"),
        )
        missing = items.join(found.select("item_id"), on="item_id", how="anti")
        if missing.height:
            from_history = (
                self.hist.join(missing, on="item_id", how="semi")
                .group_by("item_id")
                .agg(pl.col("microcat_id").first().alias("a_microcat"),
                     pl.col("region_id").first().alias("a_region"))
                .with_columns(pl.lit(None, dtype=pl.Int32).alias("a_location"))
            )
            found = pl.concat([found, from_history.select(found.columns)])
        return req.join(found, left_on="anchor_item_id", right_on="item_id", how="left")

    def _own(self, R: pl.DataFrame) -> pl.DataFrame:
        """Объявления из истории пользователя в группе анкора, недавние первыми."""
        return (
            R.select("request_id", "user_id", "anchor_item_id", "a_microcat", "a_region")
            .join(self.user_item_g, left_on=["user_id", "a_microcat", "a_region"],
                  right_on=["user_id", "microcat_id", "region_id"], how="inner")
            .filter(pl.col("item_id") != pl.col("anchor_item_id"))
            .join(self.user_msgs, on=["user_id", "item_id"], how="anti")
            .sort(["request_id", "o_last", "item_id"], descending=[False, True, False])
            .group_by("request_id", maintain_order=True).head(self.cfg.own_k)
        )

    def _pop(self, R: pl.DataFrame) -> pl.DataFrame:
        """Популярные объявления микрокатегории и региона анкора."""
        k = self.cfg.pop_k
        groups = R.select(pl.col("a_microcat").alias("microcat_id"),
                          pl.col("a_region").alias("region_id")).unique()
        pool = (
            self.item_stats.filter(pl.col("pop_rank") <= k + _SLACK)
            .join(groups, on=["microcat_id", "region_id"], how="semi")
            .select("item_id", "microcat_id", "region_id", "pop_rank")
        )
        return (
            R.select("request_id", "user_id", "anchor_item_id", "a_microcat", "a_region")
            .join(pool, left_on=["a_microcat", "a_region"], right_on=["microcat_id", "region_id"])
            .filter(pl.col("item_id") != pl.col("anchor_item_id"))
            .join(self.user_msgs, on=["user_id", "item_id"], how="anti")
            .sort(["request_id", "pop_rank"])
            .group_by("request_id", maintain_order=True).head(k)
        )

    def _pop_loc(self, R: pl.DataFrame) -> pl.DataFrame:
        """Популярные объявления в той же локации (городе), что и анкор."""
        k = self.cfg.pop_loc_k
        pool = (
            self.item_stats.filter(pl.col("pop_rank_loc") <= k + _SLACK)
            .select("item_id", "microcat_id", "region_id", "location_id", "pop_rank_loc")
        )
        return (
            R.select("request_id", "user_id", "anchor_item_id", "a_microcat", "a_region", "a_location")
            .join(pool, left_on=["a_microcat", "a_region", "a_location"],
                  right_on=["microcat_id", "region_id", "location_id"])
            .filter(pl.col("item_id") != pl.col("anchor_item_id"))
            .join(self.user_msgs, on=["user_id", "item_id"], how="anti")
            .sort(["request_id", "pop_rank_loc"])
            .group_by("request_id", maintain_order=True).head(k)
        )

    def _covis(self, R: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Объявления, с которыми взаимодействовали пользователи, смотревшие анкор.

        Возвращает кандидатов по запросам и таблицу признаков (анкор, объявление, cv_users, cv_score).
        """
        cfg = self.cfg
        anchors = R.select("anchor_item_id", "a_microcat", "a_region").drop_nulls().unique()
        anchor_items = anchors.select(pl.col("anchor_item_id").alias("item_id"))

        # Берём последних covis_max_users пользователей на анкор, иначе join для популярных анкоров
        # разрастается. Сортировка по времени перед unique оставляет у пользователя его последнее событие.
        recent_users = (
            self.hist.join(anchor_items, on="item_id", how="semi")
            .select("item_id", "user_id", "t")
            .sort(["item_id", "t", "user_id"], descending=[False, True, False])
            .unique(["item_id", "user_id"], keep="first", maintain_order=True)
            .group_by("item_id", maintain_order=True).head(cfg.covis_max_users)
            .rename({"item_id": "anchor_item_id", "user_id": "co_user"})
        )
        # Join по (пользователь, микрокатегория, регион) оставляет только события в группе анкора,
        # так результат на порядок меньше, чем при join по одному пользователю
        pairs = recent_users.join(anchors, on="anchor_item_id").select(
            "anchor_item_id", "co_user", "a_microcat", "a_region")
        catalog_group = self.catalog.select(
            "item_id", pl.col("microcat_id").alias("c_micro"), pl.col("region_id").alias("c_reg"))
        weight = (pl.when(pl.col("etype") == VIEW).then(1.0)
                  .when(pl.col("etype") == FAV).then(cfg.w_fav).otherwise(cfg.w_msg))
        co = (
            self.hist.lazy()
            .select("user_id", "item_id", "etype", "microcat_id", "region_id")
            .join(pairs.lazy(), left_on=["user_id", "microcat_id", "region_id"],
                  right_on=["co_user", "a_microcat", "a_region"])
            .filter(pl.col("item_id") != pl.col("anchor_item_id"))
            .group_by("anchor_item_id", "item_id")
            .agg(pl.col("user_id").n_unique().alias("cv_users"), weight.sum().alias("cv_score"))
            .collect()
            .join(catalog_group, on="item_id", how="inner")
            .join(anchors, on="anchor_item_id", how="inner")
            .filter((pl.col("c_micro") == pl.col("a_microcat")) & (pl.col("c_reg") == pl.col("a_region")))
            .sort(["anchor_item_id", "cv_users", "cv_score", "item_id"], descending=[False, True, True, False])
            .group_by("anchor_item_id", maintain_order=True).head(cfg.covis_k + _SLACK)
            .with_columns(pl.int_range(pl.len()).over("anchor_item_id").alias("cv_rank"))
        )
        cand = (
            R.select("request_id", "user_id", "anchor_item_id")
            .join(co, on="anchor_item_id")
            .join(self.user_msgs, on=["user_id", "item_id"], how="anti")
            .sort(["request_id", "cv_rank"])
            .group_by("request_id", maintain_order=True).head(cfg.covis_k)
        )
        return cand, co.select("anchor_item_id", "item_id", "cv_users", "cv_score")

    def build(self, req: pl.DataFrame, labels: pl.DataFrame | None = None) -> pl.DataFrame:
        """Кандидаты и признаки для пачки запросов (request_id, user_id, anchor_item_id, anchor_t).

        Если переданы `labels` (request_id, item_id релевантных), добавляется колонка `label`.
        """
        # Запросы с анкором без известной группы отсеиваются и получают ответ только из fallback
        R = self.resolve_anchors(req).filter(pl.col("a_microcat").is_not_null())
        cv_cand, cv_feats = self._covis(R)
        sources = [_tag(self._own(R), "src_own"), _tag(cv_cand, "src_cv"),
                   _tag(self._pop(R), "src_pop"), _tag(self._pop_loc(R), "src_poploc")]
        # Объявление, найденное несколькими источниками, остаётся одной строкой с несколькими флагами
        cands = pl.concat(sources).group_by("request_id", "item_id").agg([pl.col(n).max() for n in _SRC])

        out = self._features(cands, R, cv_feats)
        if labels is not None:
            out = out.join(labels.select("request_id", "item_id", pl.lit(1, dtype=pl.Int8).alias("label")),
                           on=["request_id", "item_id"], how="left").with_columns(pl.col("label").fill_null(0))
        return out.sort("request_id", "item_id")

    def _features(self, cands: pl.DataFrame, R: pl.DataFrame, cv_feats: pl.DataFrame) -> pl.DataFrame:
        c = self.cutoff
        ctx = R.select("request_id", "user_id", "anchor_item_id", "anchor_t", "a_microcat", "a_region", "a_location")
        item_cols = ["item_id", "v1", "v7", "f7", "m1", "m7", "pop_score", "pop_rank", "pop_rank_loc"]
        df = (
            cands.join(ctx, on="request_id")
            .join(self.catalog.select("item_id", pl.col("location_id").alias("c_location")), on="item_id")
            .join(self.user_item.select("user_id", "item_id", "o_view", "o_fav", "o_last", "o_first"),
                  on=["user_id", "item_id"], how="left")
            .join(cv_feats, on=["anchor_item_id", "item_id"], how="left")
            .join(self.item_stats.select(item_cols), on="item_id", how="left")
            .join(self.item_stats.select(pl.col("item_id").alias("anchor_item_id"),
                                         pl.col("v7").alias("a_v7"), pl.col("m7").alias("a_m7")),
                  on="anchor_item_id", how="left")
            .join(self.user_stats, on="user_id", how="left")
            .join(self.user_group, left_on=["user_id", "a_microcat", "a_region"],
                  right_on=["user_id", "microcat_id", "region_id"], how="left")
            .join(self.group_size, left_on=["a_microcat", "a_region"],
                  right_on=["microcat_id", "region_id"], how="left")
            .with_columns(
                (c - pl.col("o_last")).alias("o_last_gap"),
                (c - pl.col("o_first")).alias("o_first_gap"),
                (pl.col("anchor_t") - pl.col("o_last")).alias("o_vs_anchor"),
                (c - pl.col("anchor_t")).alias("anchor_gap"),
                (pl.col("c_location") == pl.col("a_location")).cast(pl.Int8).alias("same_location"),
                # Сглаживание, чтобы у объявлений с парой просмотров не было экстремальных долей
                ((pl.col("m7").fill_null(0) + 0.5) / (pl.col("v7").fill_null(0) + 20)).alias("msg_rate"),
                ((pl.col("f7").fill_null(0) + 0.5) / (pl.col("v7").fill_null(0) + 20)).alias("fav_rate"),
            )
            # Счётчики без событий равны нулю; признаки истории и рангов остаются пустыми («не применимо»)
            .with_columns(pl.col("o_view", "o_fav", "cv_users", "cv_score", "v1", "v7", "f7", "m1", "m7",
                                 "pop_score", "a_v7", "a_m7").fill_null(0))
        )
        return df.select("request_id", "item_id", pl.col(FEATURES).cast(pl.Float32))

    def fallback(self, R: pl.DataFrame, k: int = 40) -> pl.DataFrame:
        """Объявления для добивания коротких списков: популярные группы, затем любые по item_id.

        Возвращает request_id, item_id, fb_rank (меньше значит лучше).
        """
        groups = R.select(pl.col("a_microcat").alias("microcat_id"),
                          pl.col("a_region").alias("region_id")).unique()
        by_pop = (self.item_stats.join(groups, on=["microcat_id", "region_id"], how="semi")
                  .filter(pl.col("pop_rank") <= k)
                  .select("item_id", "microcat_id", "region_id", pl.col("pop_rank").cast(pl.Int64).alias("fb_rank")))
        by_id = (self.catalog.join(groups, on=["microcat_id", "region_id"], how="semi")
                 .sort("item_id").group_by("microcat_id", "region_id", maintain_order=True).head(k)
                 .with_columns((10**6 + pl.int_range(pl.len()).over("microcat_id", "region_id")).alias("fb_rank"))
                 .select("item_id", "microcat_id", "region_id", "fb_rank"))
        pool = pl.concat([by_pop, by_id]).unique(["microcat_id", "region_id", "item_id"], keep="first",
                                                  maintain_order=True)
        return (
            R.select("request_id", "user_id", "anchor_item_id", "a_microcat", "a_region")
            .join(pool, left_on=["a_microcat", "a_region"], right_on=["microcat_id", "region_id"])
            .filter(pl.col("item_id") != pl.col("anchor_item_id"))
            .join(self.user_msgs, on=["user_id", "item_id"], how="anti")
            .select("request_id", "item_id", "fb_rank")
        )
