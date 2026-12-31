"""Inferência: carrega o modelo registrado (@champion), pontua a safra 2025 e valida entradas.

Uso local:
    python -m src.predict
"""
from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

import mlflow
import pandas as pd

from src import config as C
from src.validation import InputValidationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_model(uri: str | None = None):
    default_uri = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", default_uri))
    if os.getenv("MLFLOW_REGISTRY_URI"):
        mlflow.set_registry_uri(os.environ["MLFLOW_REGISTRY_URI"])
    return mlflow.pyfunc.load_model(uri or f"models:/{C.MODEL_NAME}@{C.MODEL_ALIAS}")


def score(model, records: pd.DataFrame, log_path: str | None = "predictions_log.csv") -> pd.DataFrame:
    """Prediz e opcionalmente registra previsões sem identificadores diretos (RA/Nome)."""
    inp = records[C.FEATURES].astype(float) if set(C.FEATURES) <= set(records.columns) else records
    out = model.predict(inp)
    if log_path:
        log = pd.concat(
            [records[C.FEATURES].reset_index(drop=True), out.drop(columns=["aviso"]).reset_index(drop=True)],
            axis=1,
        )
        log["scored_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        log["model_name"] = C.MODEL_NAME
        log.to_csv(log_path, mode="a", header=not os.path.exists(log_path), index=False)
    return out


if __name__ == "__main__":
    from src.client import explain
    from src.data import build_snapshots, load_raw

    snaps, _ = build_snapshots(load_raw())
    snap_25 = snaps[C.SCORING_YEAR]
    sample = snap_25.sample(3, random_state=7)
    m = load_model()

    print("== Inferência válida (3 perfis anonimizados da safra 2025) ==")
    preds = score(m, sample, log_path=None)
    for idx, row in preds.iterrows():
        print(f"[Perfil {idx + 1}] {explain(row.to_dict())}")

    print("\n== Resumo da safra 2025 completa ==")
    full_preds = score(m, snap_25, log_path=None)
    print(full_preds["risk_tier"].value_counts().to_dict())
    print(f"Taxa de sinalização (Atenção + Prioritário): {full_preds['risk_flag'].mean():.1%}")

    print("\n== Teste de entrada inválida (ieg=15.0) ==")
    bad = sample[C.FEATURES].copy().head(1).astype(float)
    bad["ieg"] = 15.0
    try:
        score(m, bad, log_path=None)
    except InputValidationError as e:
        print(f"Rejeitado corretamente ({type(e).__name__}): {e}")
    except Exception as e:
        print(f"Rejeitado ({type(e).__name__}): {str(e)[:220]}")
