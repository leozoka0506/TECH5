"""Cliente de consumo: envia dados a um endpoint REST de Model Serving e interpreta a resposta.

Credenciais SOMENTE por variáveis de ambiente (nunca no código):
    DATABRICKS_HOST=https://<workspace>.cloud.databricks.com
    DATABRICKS_TOKEN=<token pessoal>   # use secrets; não versionar
    SERVING_ENDPOINT=passos-magicos-risco
"""
from __future__ import annotations

import os

import requests

from src.model_wrapper import AVISO


def predict_rest(records: list[dict], timeout: int = 30) -> dict:\n    # o schema do modelo exige double: envie números como float (ex.: -1.0)\n    records = [{k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v) for k, v in r.items()} for r in records]
    url = f"{os.environ['DATABRICKS_HOST'].rstrip('/')}/serving-endpoints/{os.environ['SERVING_ENDPOINT']}/invocations"
    r = requests.post(url, json={"dataframe_records": records}, timeout=timeout,
                      headers={"Authorization": f"Bearer {os.environ['DATABRICKS_TOKEN']}"})
    if r.status_code == 400:
        return {"erro": "Entrada inválida", "detalhe": r.text[:300]}
    r.raise_for_status()
    return r.json()


def explain(pred: dict) -> str:
    """Texto interpretável; nunca apresenta a saída como decisão definitiva."""
    p = pred["risk_probability"]
    flag = "SINALIZADO para atenção" if pred["risk_flag"] else "sem sinal de alerta"
    return (f"Probabilidade estimada de INDE < 6,2 no próximo ano: {p:.0%} (limiar {pred['threshold']:.2f}) → {flag}. "
            f"{AVISO}")

