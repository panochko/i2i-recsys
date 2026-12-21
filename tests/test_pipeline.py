"""Сквозной тест на маленьком синтетическом датасете."""
import subprocess
import sys
from pathlib import Path

import polars as pl

from i2i.config import Config
from i2i.pipeline import features_stage, predict_stage
from i2i.ranker import train

SMOKE = Config(train_days_back=(3, 2), n_requests_train=1_500, n_requests_val=1_000, chunk_size=700,
               iterations=60, early_stopping=20, thread_count=2)


def test_end_to_end(tmp_path):
    data = tmp_path / "data"
    generator = Path(__file__).parent / "synthetic.py"
    subprocess.run([sys.executable, str(generator), "--out", str(data), "--users", "6000", "--items", "20000"],
                   check=True, capture_output=True)
    work, out = tmp_path / "work", tmp_path / "out"
    features_stage(data, work, SMOKE)
    report = train(SMOKE, work, tmp_path / "reports")
    stats = predict_stage(data, work, out, SMOKE)

    assert stats["requests_with_empty_list"] == 0
    assert all(v == 0 for k, v in stats.items() if k.startswith("violation"))
    # Ранкер должен заметно обгонять простую популярность
    assert report["model"]["ndcg@10"] > 1.5 * report["baselines"]["popularity (7d weighted)"]["ndcg@10"]

    lines = (out / "answer.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "request_id,item_ids"
    assert len(lines) == pl.read_parquet(data / "requests.parquet").height + 1
    assert all(len(line.split(",", 1)[1].split()) <= 10 for line in lines[1:])
