from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .config import Config
from .pipeline import features_stage, predict_stage
from .ranker import train

SOURCE_NAMES = {"src_own": "история пользователя", "src_cv": "ко-встречаемость",
                "src_pop": "популярное в регионе", "src_poploc": "популярное в локации"}


def _fill_readme(report_dir: Path, readme: Path) -> None:
    """Подставляет метрики из reports/metrics.json между маркерами METRICS в README."""
    m = json.loads((report_dir / "metrics.json").read_text())
    lines = ["| Модель | NDCG@10 | Recall@100 (кандидаты) |", "|---|---|---|",
             f"| **CatBoost ranker** | {m['model']['ndcg@10']:.4f} | {m['model']['recall@100']:.4f} |"]
    lines += [f"| {name} | {v['ndcg@10']:.4f} | — |" for name, v in m["baselines"].items()]
    lines.append(f"\nВалидация: {m['model']['requests']} запросов на виртуальном отсечении «−24 ч», "
                 f"лучшая итерация CatBoost: {m['best_iteration']}.")
    lines += ["\n| Источник кандидатов | Recall отдельно | Потеря Recall без источника |", "|---|---|---|"]
    lines += [f"| {SOURCE_NAMES[s]} | {v:.3f} | {m['candidate_recall_lost_without'][s]:.3f} |"
              for s, v in m["candidate_recall_by_source"].items()]
    top_features = ", ".join(f"`{name}`" for name in list(m["feature_importance"])[:8])
    lines.append(f"\nСамые важные признаки: {top_features}.")

    block = "\n".join(lines)
    text = readme.read_text()
    readme.write_text(re.sub(r"(<!-- METRICS:START -->).*?(<!-- METRICS:END -->)",
                             lambda g: f"{g[1]}\n{block}\n{g[2]}", text, flags=re.S))


def main() -> None:
    parser = argparse.ArgumentParser(prog="i2i")
    parser.add_argument("stage", choices=["features", "train", "predict", "all", "readme"])
    parser.add_argument("--data-dir", default="data", type=Path)
    parser.add_argument("--work-dir", default="work", type=Path)
    parser.add_argument("--out-dir", default="outputs", type=Path)
    parser.add_argument("--report-dir", default="reports", type=Path)
    parser.add_argument("--force", action="store_true", help="пересчитать признаки, даже если они в кэше")
    args = parser.parse_args()
    cfg = Config()

    if args.stage in ("features", "all"):
        features_stage(args.data_dir, args.work_dir, cfg, args.force)
    if args.stage in ("train", "all"):
        train(cfg, args.work_dir, args.report_dir)
    if args.stage in ("predict", "all"):
        predict_stage(args.data_dir, args.work_dir, args.out_dir, cfg)
    if args.stage == "readme":
        _fill_readme(args.report_dir, Path("README.md"))
