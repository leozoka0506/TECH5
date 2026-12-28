# Databricks notebook source
# MAGIC %md
# MAGIC # 03 – Deploy, inferência e consumo
# MAGIC 1. Cria/atualiza o endpoint de Model Serving com a versão `champion`. 2. Inferência válida e inválida. 3. Fallback sem Serving.
# MAGIC Se o Free Edition não oferecer Model Serving, documente no README e use a seção "Alternativa" (sem alegar endpoint).

# COMMAND ----------
import sys, os, json
sys.path.insert(0, os.path.abspath(".."))
dbutils.widgets.text("catalog", "workspace"); dbutils.widgets.text("schema", "passos_magicos")
CAT, SCH = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")
MODEL = f"{CAT}.{SCH}.passos_magicos_risco"; ENDPOINT = "passos-magicos-risco"
import mlflow
mlflow.set_registry_uri("databricks-uc")
client = mlflow.MlflowClient()
version = client.get_model_version_by_alias(MODEL, "champion").version
print("Champion:", MODEL, "v", version)

# COMMAND ----------
# Deploy via SDK (usa a autenticação do notebook; sem tokens no código)
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput
w = WorkspaceClient()
cfg = EndpointCoreConfigInput(served_entities=[ServedEntityInput(
    entity_name=MODEL, entity_version=str(version), workload_size="Small", scale_to_zero_enabled=True)])
try:
    w.serving_endpoints.create_and_wait(name=ENDPOINT, config=cfg)
except Exception as e:
    if "already exists" in str(e).lower():
        w.serving_endpoints.update_config_and_wait(name=ENDPOINT, served_entities=cfg.served_entities)
    else:
        raise

# COMMAND ----------
# Inferência válida e inválida via endpoint
from src import config as C
from src.data import load_raw, build_snapshots
from src.client import explain
dbutils.widgets.text("data_path", "/Volumes/workspace/passos_magicos/raw/BASE DE DADOS PEDE - DATATHON.xlsx")
snap = build_snapshots(load_raw(dbutils.widgets.get("data_path")))[C.SCORING_YEAR]
rec = snap[C.FEATURES].head(3).to_dict("records")
resp = w.serving_endpoints.query(ENDPOINT, dataframe_records=rec)
for p in resp.predictions: print(explain(p))

bad = dict(rec[0], ieg=15.0)
try:
    w.serving_endpoints.query(ENDPOINT, dataframe_records=[bad])
except Exception as e:
    print("Entrada inválida rejeitada:", str(e)[:200])

# COMMAND ----------
# MAGIC %md
# MAGIC ## Alternativa (sem Model Serving)
# MAGIC ```python
# MAGIC m = mlflow.pyfunc.load_model(f"models:/{MODEL}@champion")
# MAGIC print(m.predict(snap[C.FEATURES].head(3)))
# MAGIC ```
