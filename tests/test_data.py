import numpy as np
import pandas as pd

from src.config import INDE_QUARTZO_MAX, TARGET_COL
from src.data import (
    build_supervised,
    harmonize_fase_to_2025,
    link_2024_2025,
    parse_fase,
    quality_report,
    sanitize_bronze_columns,
)
from src.train import pick_threshold, quality_gate


def test_parse_and_harmonize_fase():
    assert parse_fase("ALFA") == 0.0
    assert parse_fase("FASE 5") == 5.0
    assert parse_fase("7E") == 7.0
    assert parse_fase("11A") == 11.0
    assert np.isnan(parse_fase(np.nan))

    assert harmonize_fase_to_2025("ALFA", "ALFA A", 2024) == 0.5
    assert harmonize_fase_to_2025("FASE 5", "5M", 2023) == 6.5
    assert harmonize_fase_to_2025("7E", "7E", 2024) == 11.0
    assert harmonize_fase_to_2025("11A", "11A", 2025) == 11.0
    assert harmonize_fase_to_2025("3B", "3B", 2025) == 3.0


def test_sanitize_bronze_columns():
    df = pd.DataFrame(columns=["Ativo/ Inativo", "Nº Av", "INDE 2024", "Gênero", "Ativo/ Inativo"])
    out = sanitize_bronze_columns(df)
    assert list(out.columns) == ["ativo_inativo", "no_av", "inde_2024", "genero", "ativo_inativo_1"]


def test_link_2024_2025_matches_and_audits():
    r24 = pd.DataFrame({
        "RA": ["RA-100", "RA-200"],
        "Data de Nasc": ["2012-05-01", "2013-07-02"],
        "Gênero": ["Feminino", "Masculino"],
        "Ano ingresso": [2022, 2023],
        "INDE 2024": [7.5, 5.9],
        "INDE 23": [7.2, np.nan],
        "INDE 22": [6.9, np.nan],
    })
    r25 = pd.DataFrame({
        "RA": ["RA-1", "RA-2", "RA-3"],
        "Data de Nasc": ["2012-05-01", "2013-07-02", "2015-01-01"],
        "Gênero": ["Feminino", "Masculino", "Feminino"],
        "Ano ingresso": [2022, 2023, 2025],
        "INDE 24": [7.5, 5.9, np.nan],
        "INDE 23": [7.2, np.nan, np.nan],
        "INDE 22": [6.9, np.nan, np.nan],
    })
    mapping, audit = link_2024_2025(r24, r25)
    assert mapping == {"RA-1": "RA-100", "RA-2": "RA-200"}
    assert audit["n_matched_unique"] == 2
    assert audit["inde23_agreement_rate"] == 1.0
    assert audit["inde22_agreement_rate"] == 1.0


def _snap(year, inde):
    return pd.DataFrame({
        "student_id": ["a", "b", "c"],
        "ra": ["a", "b", "c"],
        "ano": year,
        "inde": inde,
        "fase": 1.0,
        "idade": 10.0,
    })


def test_target_uses_next_year_only_and_drops_unobserved():
    snaps = {
        2022: _snap(2022, [9.0, 9.0, 9.0]),
        2023: pd.DataFrame({
            "student_id": ["a", "b", "z"],
            "ra": ["a", "b", "z"],
            "ano": 2023,
            "inde": [INDE_QUARTZO_MAX - 0.1, 7.0, np.nan],
        }),
    }
    sup = build_supervised(snaps, 2022)
    assert set(sup["student_id"]) == {"a", "b"}
    assert sup.set_index("student_id")[TARGET_COL].to_dict() == {"a": 1, "b": 0}
    assert (sup["inde"] == 9.0).all()


def test_pick_threshold_reaches_target_recall():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.6, 0.3, 0.5, 0.2, 0.1, 0.05])
    t = pick_threshold(y, p, 0.75)
    assert ((p >= t) & (y == 1)).sum() / y.sum() >= 0.75


def test_quality_report_counts():
    df = pd.DataFrame({"student_id": ["a", "a"], "ieg": [11.0, 5.0], TARGET_COL: [0, 1]})
    r = quality_report(df)
    assert r["duplicated_id"] == 1 and r["out_of_range"]["ieg"] == 1 and r["target_rate"] == 0.5


def test_quality_gate_checks_both_baselines_and_brier():
    ida = {"test_pr_auc": 0.35}
    inde = {"test_pr_auc": 0.55}
    cand = {
        "test_pr_auc": 0.54, "test_roc_auc": 0.85,
        "test_recall": 0.70, "test_prevalence": 0.17, "test_brier": 0.11,
    }
    assert not quality_gate(cand, ida, inde)["passed"]  # não venceu INDE + 0.01
    cand["test_pr_auc"] = 0.58
    assert quality_gate(cand, ida, inde)["passed"]
