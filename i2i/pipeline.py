"""Стадии features -> train -> predict. Промежуточные результаты кэшируются в --work-dir."""
from __future__ import annotations

import dataclasses
import gc
import hashlib
import json
import shutil
from pathlib import Path

import polars as pl
from catboost import CatBoostRanker

from .answer import check_answer, finalize, top_k, write_answer
from .config import DAY, Config
from .data import load_data, load_requests
from .snapshot import FEATURES, Snapshot
from .splits import make_labeled_requests

# Эти параметры не влияют на признаки, поэтому не сбрасывают кэш
_RANKER_PARAMS = {"loss", "iterations", "depth", "learning_rate", "early_stopping", "thread_count"}


def _fingerprint(cfg: Config) -> str:
    """Хэш кода признаков и их параметров: при изменении кэш признаков пересчитывается."""
    h = hashlib.md5()
    for name in ("snapshot.py", "splits.py", "data.py", "config.py"):
        h.update((Path(__file__).parent / name).read_bytes())
    h.update(repr({k: v for k, v in dataclasses.asdict(cfg).items() if k not in _RANKER_PARAMS}).encode())
    return h.hexdigest()


def _test_requests(data_dir: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(requests.parquet, объединение с requests_extra.parquet без повторов)."""
    req = load_requests(data_dir / "requests.parquet")
    extra = load_requests(data_dir / "requests_extra.parquet")
    return req, pl.concat([extra, req]).unique("request_id", keep="first", maintain_order=True)


def features_stage(data_dir: Path, work: Path, cfg: Config, force: bool = False) -> None:
    data = load_data(data_dir)
    fingerprint = _fingerprint(cfg)
    plan = [(f"train_{d}d", -d * DAY, cfg.n_requests_train) for d in cfg.train_days_back]
    plan += [("val", -cfg.val_days_back * DAY, cfg.n_requests_val), ("test", 0, None)]
    for name, cutoff, n_requests in plan:
        out = work / "features" / name
        marker = out / "_SUCCESS"
        if marker.exists() and marker.read_text() == fingerprint and not force:
            print(f"[features] {name}: из кэша")
            continue
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        print(f"[features] {name}: отсечение {cutoff / 3600:.0f} ч", flush=True)

        if n_requests is None:
            _, req = _test_requests(data_dir)
            labels = None
        else:
            req, labels, n_pos = make_labeled_requests(data, cutoff, n_requests, cfg)
            n_pos.write_parquet(out / "n_pos.parquet")
            print(f"    запросов {req.height}, релевантных пар {labels.height}")

        snap = Snapshot(data, cutoff, cfg)
        snap.set_users(req["user_id"])
        n_chunks = -(-req.height // cfg.chunk_size)
        for i, chunk in enumerate(req.iter_slices(cfg.chunk_size)):
            snap.build(chunk, labels).write_parquet(out / f"part-{i:05d}.parquet", compression="zstd")
            print(f"    пачка {i + 1}/{n_chunks}", flush=True)
        marker.write_text(fingerprint)
        del snap
        gc.collect()


def predict_stage(data_dir: Path, work: Path, out_dir: Path, cfg: Config) -> dict:
    model = CatBoostRanker()
    model.load_model(str(work / "model.cbm"))
    req, all_requests = _test_requests(data_dir)

    tops = []
    for path in sorted((work / "features" / "test").glob("part-*.parquet")):
        df = pl.read_parquet(path)
        scores = pl.Series("score", model.predict(df.select(FEATURES).to_numpy()), dtype=pl.Float64)
        tops.append(top_k(df.select("request_id", "item_id").with_columns(scores)))

    snap = Snapshot(load_data(data_dir), 0, cfg)
    snap.set_users(all_requests["user_id"])
    R = snap.resolve_anchors(all_requests).filter(pl.col("a_microcat").is_not_null())
    lists = finalize(pl.concat(tops), snap, R)

    # Запросы без кандидатов и без группы получают пустой список
    answer = all_requests.select("request_id").join(lists, on="request_id", how="left") \
        .with_columns(pl.col("item_ids").fill_null(""))
    stats = check_answer(answer, R, snap, all_requests.height)
    write_answer(answer, out_dir / "answer_extra.csv")
    write_answer(req.select("request_id").join(answer, on="request_id", how="left"), out_dir / "answer.csv")
    (out_dir / "answer_checks.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    return stats
