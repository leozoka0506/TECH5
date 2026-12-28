"""Monitoramento: PSI de drift (treino x base mais recente) e checagens de qualidade.

    python -m src.monitoring     # compara 2025 com a base de treino (2022) e 2023
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import config as C
from src.data import build_snapshots, load_raw, quality_report

PSI_WARN, PSI_ALERT = 0.10, 0.25


def psi(ref: pd.Series, new: pd.Series, bins: int = 10) -> float:
    ref, new = ref.dropna(), new.dropna()
    if len(ref) < 30 or len(new) < 30:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    n = np.histogram(new, edges)[0] / len(new)
    r, n = np.clip(r, 1e-4, None), np.clip(n, 1e-4, None)
    return float(np.sum((n - r) * np.log(n / r)))


def drift_report(ref: pd.DataFrame, new: pd.DataFrame) -> dict:
    rows = {}
    for c in C.FEATURES:
        v = psi(ref[c], new[c])
        rows[c] = {"psi": round(v, 3), "status": "n/a" if np.isnan(v) else
                   "ALERTA" if v >= PSI_ALERT else "atenção" if v >= PSI_WARN else "ok",
                   "null_pct_new": round(float(new[c].isna().mean()) * 100, 1)}
    return rows


if __name__ == "__main__":
    s = build_snapshots(load_raw())
    ref = s[C.TRAIN_YEARS[0]]
    for y in (2023, 2024, 2025):
        rep = drift_report(ref, s[y])
        bad = {k: v["psi"] for k, v in rep.items() if v["status"] in ("ALERTA", "atenção")}
        print(f"\n== Drift {C.TRAIN_YEARS[0]} -> {y}: {len(bad)} features em atenção/alerta ==")
        print(json.dumps(bad, indent=1))
    print("\n== Qualidade 2025 ==")
    print(json.dumps(quality_report(s[2025], target=None), ensure_ascii=False, indent=1))
