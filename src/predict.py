"""Inferência: carrega o modelo registrado (alias champion) e demonstra entrada válida/ inválida.

    python -m src.predict            # demo local com 3 estudantes de 2025 + entrada inválida
"""
from __future__ import annotations

import datetime as dt
import json
import os

import mlflow
import pandas as pd

from src import config as C
from src.validation import InputValidationError


def load_model(uri: str | None = None):
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    if os.getenv("MLFLOW_REGISTRY_URI"):
        mlflow.set_registry_uri(os.environ["MLFLOW_REGISTRY_URI"])
    return mlflow.pyfunc.load_model(uri or f"models:/{C.MODEL_NAME}@{C.MODEL_ALIAS}")


def score(model, records: pd.DataFrame, log_path: str | None = "predictions_log.csv") -> pd.DataFrame:
    """Prediz e (opcionalmente) registra previsões p/ monitoramento. Sem identificadores diretos."""
    out = model.predict(records[C.FEATURES] if set(C.FEATURES) <= set(records.columns) else records)
    if log_path:
        log = pd.concat([records[C.FEATURES].reset_index(drop=True), out.drop(columns=["aviso"])], axis=1)
        log["scored_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        log.to_csv(log_path, mode="a", header=not os.path.exists(log_path), index=False)
    return out


if __name__ == "__main__":
    from src.data import build_snapshots, load_raw
    snap = build_snapshots(load_raw())[C.SCORING_YEAR]
    sample = snap.sample(3, random_state=1)
    m = load_model()
    print("== Entrada válida ==")
    print(sample[C.FEATURES].to_string(index=False))
    print(score(m, sample, log_path=None).drop(columns=["aviso"]).to_string(index=False))
    print("== Entrada inválida (ieg=15) ==")
    bad = sample[C.FEATURES].copy().head(1)
    bad["ieg"] = 15.0  # fora da faixa [0,10]
    try:
        score(m, bad, log_path=None)
    except Exception as e:  # serving devolve HTTP 400 com esta mensagem
        print(type(e).__name__, "->", str(e)[:200])

