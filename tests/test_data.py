import numpy as np
import pandas as pd

from src.config import INDE_QUARTZO_MAX, TARGET_COL
from src.data import build_supervised, parse_fase, quality_report
from src.train import pick_threshold, quality_gate


def test_parse_fase():
    assert parse_fase("ALFA") == 0
    assert parse_fase("FASE 5") == 5
    assert parse_fase("7E") == 7
    assert parse_fase("11A") == 11
    assert np.isnan(parse_fase(np.nan))


def _snap(year, inde):
    return pd.DataFrame({"ra": ["a", "b", "c"], "ano": year, "inde": inde, "fase": 1, "idade": 10})


def test_target_uses_next_year_only_and_drops_unobserved():
    snaps = {2022: _snap(2022, [9.0, 9.0, 9.0]),
             2023: pd.DataFrame({"ra": ["a", "b", "z"], "ano": 2023,
                                 "inde": [INDE_QUARTZO_MAX - 0.1, 7.0, np.nan]})}
    sup = build_supervised(snaps, 2022)
    assert set(sup["ra"]) == {"a", "b"}  # 'c' evadiu / 'z' não existia em t
    assert sup.set_index("ra")[TARGET_COL].to_dict() == {"a": 1, "b": 0}
    assert (sup["inde"] == 9.0).all()  # feature vem do ano t, não de t+1


def test_pick_threshold_reaches_target_recall():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.6, 0.3, 0.5, 0.2, 0.1, 0.05])
    t = pick_threshold(y, p, 0.75)
    assert ((p >= t) & (y == 1)).sum() / y.sum() >= 0.75


def test_quality_report_counts():
    df = pd.DataFrame({"ra": ["a", "a"], "ieg": [11.0, 5.0], TARGET_COL: [0, 1]})
    r = quality_report(df)
    assert r["duplicated_ra"] == 1 and r["out_of_range"]["ieg"] == 1 and r["target_rate"] == 0.5


def test_quality_gate_rejects_when_not_better_than_baseline():
    base = {"test_pr_auc": 0.5, "test_roc_auc": 0.8, "test_recall": 0.7, "test_prevalence": 0.14}
    cand = {"test_pr_auc": 0.45, "test_roc_auc": 0.8, "test_recall": 0.7, "test_prevalence": 0.14}
    assert not quality_gate(cand, base)["passed"]
    cand["test_pr_auc"] = 0.6
    assert quality_gate(cand, base)["passed"]
