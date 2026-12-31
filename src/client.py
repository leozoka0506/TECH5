"""Cliente de consumo: Databricks Model Serving REST, MLflow Serving local ou Registry @champion.

Credenciais SOMENTE por variáveis de ambiente (nunca versionar tokens):
    DATABRICKS_HOST=https://<workspace>.cloud.databricks.com
    DATABRICKS_TOKEN=<token>          # use Databricks Secrets / env var
    SERVING_ENDPOINT=passos-magicos-risco
Ou para servidor local (`mlflow models serve`):
    MLFLOW_SERVING_URL=http://127.0.0.1:5001/invocations
"""
from __future__ import annotations

import argparse
import math
import os
from typing import Any

import pandas as pd
import requests

from src import config as C
from src.model_wrapper import AVISO


def _normalize_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Garante float/None compatíveis com o schema double e JSON estrito."""
    normalized: list[dict[str, Any]] = []
    for rec in records:
        row: dict[str, Any] = {}
        for k, v in rec.items():
            if v is None:
                row[k] = None
            elif isinstance(v, bool):
                row[k] = v
            elif isinstance(v, (int, float)):
                row[k] = None if math.isnan(float(v)) else float(v)
            else:
                row[k] = v
        normalized.append(row)
    return normalized


def _resolve_endpoint_url(endpoint_url: str | None = None) -> tuple[str, str | None]:
    if endpoint_url:
        return endpoint_url, os.getenv("DATABRICKS_TOKEN")
    if os.getenv("MLFLOW_SERVING_URL"):
        return os.environ["MLFLOW_SERVING_URL"], None
    host = os.environ["DATABRICKS_HOST"].rstrip("/")
    endpoint = os.environ["SERVING_ENDPOINT"]
    return f"{host}/serving-endpoints/{endpoint}/invocations", os.environ["DATABRICKS_TOKEN"]


def predict_rest(
    records: list[dict[str, Any]],
    endpoint_url: str | None = None,
    token: str | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    """Envia registros ao endpoint REST e retorna previsões ou erro estruturado (HTTP 400)."""
    url, env_token = _resolve_endpoint_url(endpoint_url)
    auth_token = token if token is not None else env_token
    headers = {"Content-Type": "application/json"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"

    payload = {"dataframe_records": _normalize_records(records)}
    resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
    if resp.status_code == 400:
        return {
            "erro": "Entrada inválida",
            "status_code": 400,
            "detalhe": resp.text[:400],
        }
    resp.raise_for_status()
    return resp.json()


def explain(pred: dict[str, Any]) -> str:
    """Formata resposta interpretável; nunca apresenta o sinal como decisão definitiva."""
    if "erro" in pred:
        return f"Erro ({pred.get('status_code', '4xx')}): {pred['erro']} — {pred.get('detalhe', '')}"
    p = float(pred["risk_probability"])
    thr = float(pred["threshold"])
    tier = pred.get("risk_tier", "Atenção" if pred.get("risk_flag") else "Baixo")
    flag_txt = "SINALIZADO para acompanhamento adicional" if pred.get("risk_flag") else "sem sinal de alerta"
    factors = pred.get("top_factors")
    factor_txt = f" | Principais indicadores: {factors}." if factors else "."
    return (
        f"Risco estimado (INDE < 6,2 em t+1): {p:.1%} | Faixa: {tier} "
        f"(limiar {thr:.3f}) -> {flag_txt}{factor_txt} {AVISO}"
    )


def main() -> None:
    from src.data import build_snapshots, load_raw
    from src.predict import load_model

    ap = argparse.ArgumentParser(description="Cliente demonstrativo Passos Mágicos")
    ap.add_argument("--mode", choices=["auto", "rest", "local"], default="auto")
    args = ap.parse_args()

    snaps, _ = build_snapshots(load_raw())
    sample = snaps[C.SCORING_YEAR][C.FEATURES].head(3).astype(float)
    valid_records = sample.to_dict(orient="records")
    invalid_record = dict(valid_records[0], ieg=15.0)

    use_rest = args.mode == "rest" or (
        args.mode == "auto"
        and (os.getenv("MLFLOW_SERVING_URL") or (os.getenv("DATABRICKS_HOST") and os.getenv("SERVING_ENDPOINT")))
    )

    if use_rest:
        print("== Modo REST ==")
        res = predict_rest(valid_records)
        preds = res.get("predictions", res if isinstance(res, list) else [])
        for i, p in enumerate(preds, 1):
            print(f"[Perfil {i}] {explain(p)}")
        print("\n== Teste inválido (REST ieg=15.0) ==")
        print(explain(predict_rest([invalid_record])))
    else:
        print("== Modo Local (Registry @champion) ==")
        model = load_model()
        out = model.predict(sample)
        for i, row in out.iterrows():
            print(f"[Perfil {i + 1}] {explain(row.to_dict())}")
        print("\n== Teste inválido (Local ieg=15.0) ==")
        try:
            model.predict(pd.DataFrame([invalid_record]))
        except Exception as e:
            print(f"Rejeitado ({type(e).__name__}): {e}")


if __name__ == "__main__":
    main()
