"""Monitoramento: drift (PSI) pós-harmonização de fases, qualidade e drift de predições."""
from __future__ import annotations

import json
from typing import Dict

import numpy as np
import pandas as pd

from src import config as C
from src.data import build_snapshots, load_raw, quality_report

PSI_WARN, PSI_ALERT = 0.10, 0.25


def psi(ref: pd.Series, new: pd.Series, bins: int = 10) -> float:
    ref_s, new_s = pd.Series(ref).dropna(), pd.Series(new).dropna()
    if len(ref_s) < 30 or len(new_s) < 30:
        return float("nan")
    edges = np.unique(np.quantile(ref_s, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref_s, edges)[0] / len(ref_s)
    n = np.histogram(new_s, edges)[0] / len(new_s)
    r, n = np.clip(r, 1e-4, None), np.clip(n, 1e-4, None)
    return float(np.sum((n - r) * np.log(n / r)))


def drift_status(value: float) -> str:
    if np.isnan(value):
        return "n/a"
    if value >= PSI_ALERT:
        return "ALERTA"
    if value >= PSI_WARN:
        return "atenção"
    return "ok"


def drift_report(ref: pd.DataFrame, new: pd.DataFrame, cols: list[str] | None = None) -> Dict[str, dict]:
    target_cols = cols or C.FEATURES
    rows: Dict[str, dict] = {}
    for c in target_cols:
        if c not in ref.columns or c not in new.columns:
            continue
        v = psi(ref[c], new[c])
        rows[c] = {
            "psi": None if np.isnan(v) else round(v, 3),
            "status": drift_status(v),
            "null_pct_ref": round(float(ref[c].isna().mean()) * 100, 1),
            "null_pct_new": round(float(new[c].isna().mean()) * 100, 1),
        }
    return rows


def prediction_drift_report(ref_probs: pd.Series, new_probs: pd.Series, threshold: float) -> dict:
    """Compara a distribuição das probabilidades preditas entre holdout e safra ativa."""
    p_psi = psi(ref_probs, new_probs)
    ref_flag = float((pd.Series(ref_probs) >= threshold).mean())
    new_flag = float((pd.Series(new_probs) >= threshold).mean())
    return {
        "psi_probability": None if np.isnan(p_psi) else round(p_psi, 3),
        "status": drift_status(p_psi),
        "mean_prob_ref": round(float(np.mean(ref_probs)), 4),
        "mean_prob_new": round(float(np.mean(new_probs)), 4),
        "flag_rate_ref": round(ref_flag, 4),
        "flag_rate_new": round(new_flag, 4),
        "flag_rate_delta_pp": round((new_flag - ref_flag) * 100, 2),
    }


def monitoring_summary(data_path: str | None = None, model=None) -> dict:
    snaps, linkage = build_snapshots(load_raw(data_path))
    ref = pd.concat([snaps[2022], snaps[2023]], ignore_index=True)
    rep_24 = drift_report(ref, snaps[2024])
    rep_25 = drift_report(ref, snaps[2025])
    out: dict = {
        "reference": "2022-2023 (Educação Básica, fases harmonizadas)",
        "linkage_2024_2025": linkage,
        "drift_2024": rep_24,
        "drift_2025": rep_25,
        "quality_2025": quality_report(snaps[2025], target=None),
        "alerts_2025": [k for k, v in rep_25.items() if v["status"] == "ALERTA"],
        "warnings_2025": [k for k, v in rep_25.items() if v["status"] == "atenção"],
    }
    if model is not None:
        p24 = model.predict(snaps[2024][C.FEATURES].astype(float))
        p25 = model.predict(snaps[2025][C.FEATURES].astype(float))
        thr = float(p24["threshold"].iloc[0])
        out["prediction_drift_2024_vs_2025"] = prediction_drift_report(
            p24["risk_probability"], p25["risk_probability"], thr
        )
    return out


if __name__ == "__main__":
    from src.predict import load_model

    try:
        champion = load_model()
    except Exception:
        champion = None
    summary = monitoring_summary(model=champion)
    print("== Drift de features (ref 2022-2023 -> 2025, pós-harmonização) ==")
    print(json.dumps({k: v for k, v in summary["drift_2025"].items() if v["status"] != "ok"}, ensure_ascii=False, indent=2))
    print(f"Total ALERTA: {len(summary['alerts_2025'])} | Total atenção: {len(summary['warnings_2025'])}")
    if "prediction_drift_2024_vs_2025" in summary:
        print("\n== Drift das predições (2024 -> 2025) ==")
        print(json.dumps(summary["prediction_drift_2024_vs_2025"], ensure_ascii=False, indent=2))
    print("\n== Qualidade 2025 ==")
    print(json.dumps(summary["quality_2025"], ensure_ascii=False, indent=2))
