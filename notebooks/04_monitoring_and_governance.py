# Databricks notebook source
# MAGIC %md
# MAGIC # 04 — Monitoramento de Drift (PSI), Qualidade e Governança
# MAGIC
# MAGIC Avalia drift de entrada (2022–2023 harmonizado vs. 2024 e 2025), drift de saída
# MAGIC (`risk_probability` e taxa de sinalização 2024 vs. 2025) e grava as tabelas Delta de governança.

# COMMAND ----------
# MAGIC %pip install openpyxl -q

# COMMAND ----------
dbutils.library.restartPython()

# COMMAND ----------
import datetime as dt
import json
import os
import sys

ROOT = os.path.abspath("..")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "passos_magicos")
dbutils.widgets.text("data_path", "/Volumes/workspace/passos_magicos/raw/BASE DE DADOS PEDE - DATATHON.xlsx")
CAT = dbutils.widgets.get("catalog")
SCH = dbutils.widgets.get("schema")
DATA = dbutils.widgets.get("data_path")
MODEL = f"{CAT}.{SCH}.passos_magicos_risco"

import mlflow
import pandas as pd
from src.monitoring import monitoring_summary

mlflow.set_registry_uri("databricks-uc")
champion = mlflow.pyfunc.load_model(f"models:/{MODEL}@champion")
summary = monitoring_summary(data_path=DATA, model=champion)

# COMMAND ----------
now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
rows = []
for yr, key in [(2024, "drift_2024"), (2025, "drift_2025")]:
    for feat, info in summary[key].items():
        rows.append({
            "evaluated_at": now_iso,
            "target_year": yr,
            "feature": feat,
            "psi": float(info["psi"]) if info["psi"] is not None else None,
            "status": info["status"],
            "null_pct_ref": float(info["null_pct_ref"]),
            "null_pct_new": float(info["null_pct_new"]),
        })
drift_df = pd.DataFrame(rows)
spark.createDataFrame(drift_df).write.mode("overwrite").option(
    "overwriteSchema", "true"
).saveAsTable(f"{CAT}.{SCH}.gold_drift_monitoring")

print("=== DRIFT DE FEATURES (2025 vs Referência 2022–2023) ===")
display(drift_df[drift_df["target_year"] == 2025].sort_values("psi", ascending=False))

print("=== DRIFT DAS PREDIÇÕES (2024 vs 2025) ===")
print(json.dumps(summary.get("prediction_drift_2024_vs_2025", {}), ensure_ascii=False, indent=2))
print(f"Features em ALERTA (PSI >= 0,25): {summary['alerts_2025']}")
print(f"Features em atenção (0,10 <= PSI < 0,25): {summary['warnings_2025']}")
if len(summary["alerts_2025"]) >= 3:
    print("AÇÃO DE GOVERNANÇA: >= 3 features em ALERTA de PSI — revisar coleta/escala e planejar retreinamento no fechamento de 2026.")
