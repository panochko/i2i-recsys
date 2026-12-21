import math

import polars as pl

from i2i.metrics import evaluate


def _scored(rows):
    return pl.DataFrame(rows, schema=["request_id", "item_id", "score", "label"], orient="row")


def test_ndcg_hand_computed():
    # q1: relevant item ranked 2nd, |R|=2 (one relevant item is not among candidates at all)
    # q2: nothing found
    scored = _scored([("q1", 1, 0.9, 0), ("q1", 2, 0.8, 1), ("q1", 3, 0.1, 0),
                      ("q2", 4, 0.5, 0)])
    n_pos = pl.DataFrame({"request_id": ["q1", "q2"], "n_pos": [2, 1]})
    m = evaluate(scored, n_pos)
    dcg = 1 / math.log2(3)
    idcg = 1 + 1 / math.log2(3)
    assert abs(m["ndcg@10"] - (dcg / idcg + 0) / 2) < 1e-9
    assert abs(m["recall@100"] - (0.5 + 0) / 2) < 1e-9


def test_request_without_candidates_counts_as_zero():
    scored = _scored([("q1", 1, 1.0, 1)])
    n_pos = pl.DataFrame({"request_id": ["q1", "q_missing"], "n_pos": [1, 1]})
    assert abs(evaluate(scored, n_pos)["ndcg@10"] - 0.5) < 1e-9


def test_only_first_ten_positions_count():
    rows = [("q", i, 100 - i, int(i == 10)) for i in range(20)]  # the relevant item sits at rank 11
    m = evaluate(_scored(rows), pl.DataFrame({"request_id": ["q"], "n_pos": [1]}))
    assert m["ndcg@10"] == 0.0 and m["recall@100"] == 1.0
