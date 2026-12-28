# Databricks notebook source
# MAGIC %md
# MAGIC # 02 – Treino, avaliação, quality gate e registro
# MAGIC Baselines (prior, IDA) vs. candidatos (logreg, random forest, hist-GB). Seleção por CV; gate no holdout temporal 2023→2024.
# MAGIC Se aprovado, registra no Unity Catalog com alias `champion`.

# COMMAND ----------
# MAGIC %pip install openpyxl -q
# COMMAND ----------
dbutils.library.restartPython()

# COMMAND ----------
import sys, os, json
sys.path.insert(0, os.path.abspath(".."))
dbutils.widgets.text("catalog", "workspace"); dbutils.widgets.text("schema", "passos_magicos")
dbutils.widgets.text("data_path", "/Volumes/workspace/passos_magicos/raw/BASE DE DADOS PEDE - DATATHON.xlsx")
CAT, SCH, DATA = (dbutils.widgets.get(k) for k in ("catalog", "schema", "data_path"))

user = spark.sql("select current_user()").first()[0]
os.environ["MLFLOW_TRACKING_URI"] = "databricks"
os.environ["MLFLOW_REGISTRY_URI"] = "databricks-uc"
os.environ["MLFLOW_EXPERIMENT_NAME"] = f"/Users/{user}/passos-magicos-risco"
os.environ["MODEL_NAME"] = f"{CAT}.{SCH}.passos_magicos_risco"

# COMMAND ----------
from src import train
summary = train.run(DATA, register=True)
print(json.dumps(summary["gate"], indent=1))
print("Selecionado:", summary["selected"], "| run:", summary["selected_run_id"], "| versão:", summary.get("registered_version"))

# COMMAND ----------
# MAGIC %md
# MAGIC Evidências para o TXT: link do experimento (aba *Experiments*), do modelo no Catalog Explorer (assinatura em *Model version*) e `gate_summary.json` no run pai.
