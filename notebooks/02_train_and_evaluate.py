# Databricks notebook source
# MAGIC %md
# MAGIC # 02 — Treino, MLflow, Análise de Erros, Quality Gate e Registro (@champion)
# MAGIC
# MAGIC Compara 3 baselines (`dummy_prior`, `logreg_ida`, `logreg_inde`) contra 3 candidatos
# MAGIC (`logreg_l2`, `random_forest`, `hist_gb`) com validação temporal zero-leakage:
# MAGIC - Desenvolvimento: `2022->2023` + `2023->2024` (`GroupKFold` por estudante)
# MAGIC - Holdout futuro intocado para o Quality Gate: `2024->2025`

# COMMAND ----------
# MAGIC %pip install openpyxl matplotlib -q

# COMMAND ----------
dbutils.library.restartPython()

# COMMAND ----------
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

user = spark.sql("SELECT current_user()").first()[0]
os.environ["MLFLOW_TRACKING_URI"] = "databricks"
os.environ["MLFLOW_EXPERIMENT_NAME"] = f"/Users/{user}/passos-magicos-risco"

# Prioriza Unity Catalog; fallback documentado para Workspace Model Registry se UC estiver restrito
try:
    os.environ["MLFLOW_REGISTRY_URI"] = "databricks-uc"
    os.environ["MODEL_NAME"] = f"{CAT}.{SCH}.passos_magicos_risco"
    registry_mode = "unity_catalog"
except Exception:
    os.environ["MLFLOW_REGISTRY_URI"] = "databricks"
    os.environ["MODEL_NAME"] = "passos_magicos_risco"
    registry_mode = "workspace_registry"

# COMMAND ----------
import importlib
import pandas as pd
from src import config as C
from src import train
importlib.reload(C)
importlib.reload(train)

try:
    summary = train.run(DATA, register=True, save_docs=False)
except Exception as exc:
    if registry_mode == "unity_catalog" and ("permission" in str(exc).lower() or "unity" in str(exc).lower()):
        print(f"UC restrito ({exc}); registrando no Workspace Model Registry.")
        os.environ["MLFLOW_REGISTRY_URI"] = "databricks"
        os.environ["MODEL_NAME"] = "passos_magicos_risco"
        importlib.reload(C)
        importlib.reload(train)
        summary = train.run(DATA, register=True, save_docs=False)
    else:
        raise

print("=== COMPARATIVO DE MODELOS (Holdout Futuro 2024 -> 2025) ===")
df_cmp = pd.DataFrame(summary["metrics"]).T[
    ["cv_pr_auc", "val23_pr_auc", "test_roc_auc", "test_pr_auc", "test_brier", "test_recall", "test_precision", "threshold"]
]
display(df_cmp.sort_values("cv_pr_auc", ascending=False))

print("=== QUALITY GATE ===")
print(json.dumps(summary["gate"], ensure_ascii=False, indent=2))
print(
    f"Modelo promovido: {summary['selected']} | run_id={summary['selected_run_id']} "
    f"| versão={summary.get('registered_version')} | model={os.environ['MODEL_NAME']}"
)
