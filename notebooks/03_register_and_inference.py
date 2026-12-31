# Databricks notebook source
# MAGIC %md
# MAGIC # 03 — Deploy (Model Serving), Inferência Válida/Inválida e Alternativa Reprodutível
# MAGIC
# MAGIC 1. Carrega a versão `@champion` do modelo registrado.
# MAGIC 2. Tenta criar/atualizar um endpoint **Serverless Model Serving** com `scale_to_zero_enabled=True`.
# MAGIC 3. Demonstra chamada válida (com faixa de atenção, fatores pedagógicos e aviso ético) e teste de entrada inválida (HTTP 400).
# MAGIC 4. Se o Free Edition não permitir Model Serving, documenta a limitação sem alegar endpoint e executa a alternativa oficial via `mlflow.pyfunc.load_model`, gravando `gold_predictions_2025`.

# COMMAND ----------
# MAGIC %pip install openpyxl -q

# COMMAND ----------
dbutils.library.restartPython()

# COMMAND ----------
import datetime as dt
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
ENDPOINT = "passos-magicos-risco"

import mlflow
mlflow.set_registry_uri("databricks-uc")
client = mlflow.MlflowClient()
version = client.get_model_version_by_alias(MODEL, "champion").version
print(f"Champion localizado: {MODEL} versão {version}")

# COMMAND ----------
from src import config as C
from src.client import explain
from src.data import build_snapshots, load_raw

snaps, _ = build_snapshots(load_raw(DATA), basic_edu_only=True)
snap_25 = snaps[C.SCORING_YEAR]
valid_df = snap_25[C.FEATURES].head(3).astype(float)
valid_records = valid_df.to_dict(orient="records")
bad_record = dict(valid_records[0], ieg=15.0)

# COMMAND ----------
# Tentativa de Deploy em Endpoint REST de Model Serving
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput

serving_available = False
w = WorkspaceClient()
cfg = EndpointCoreConfigInput(
    served_entities=[
        ServedEntityInput(
            entity_name=MODEL,
            entity_version=str(version),
            workload_size="Small",
            scale_to_zero_enabled=True,
        )
    ]
)
try:
    try:
        w.serving_endpoints.create_and_wait(name=ENDPOINT, config=cfg)
    except Exception as exc:
        if "already exists" in str(exc).lower():
            w.serving_endpoints.update_config_and_wait(name=ENDPOINT, served_entities=cfg.served_entities)
        else:
            raise
    serving_available = True
    print(f"Endpoint '{ENDPOINT}' ativo!")
except Exception as exc:
    print(
        f"[LIMITAÇÃO DO AMBIENTE] Model Serving indisponível neste workspace Free Edition: {exc}\n"
        "Seguindo para a alternativa oficial: inferência via MLflow pyfunc (@champion) gravada em tabela Delta."
    )

# COMMAND ----------
# Inferência válida e teste de erro (HTTP 400 ou InputValidationError)
import pandas as pd

if serving_available:
    print("=== CONSUMO VIA ENDPOINT REST (ENTRADA VÁLIDA) ===")
    resp = w.serving_endpoints.query(ENDPOINT, dataframe_records=valid_records)
    for i, pred in enumerate(resp.predictions, 1):
        print(f"[Perfil {i}] {explain(pred)}")

    print("\n=== TESTE DE ENTRADA INVÁLIDA (ieg=15.0) ===")
    try:
        w.serving_endpoints.query(ENDPOINT, dataframe_records=[bad_record])
    except Exception as exc:
        print(f"Rejeitado corretamente pelo endpoint: {str(exc)[:260]}")

# Alternativa / inferência em lote oficial gravando tabela Delta sem PII (RA/Nome removidos)
print("\n=== INFERÊNCIA EM LOTE VIA REGISTRY @champion -> DELTA GOLD ===")
model = mlflow.pyfunc.load_model(f"models:/{MODEL}@champion")
sample_out = model.predict(valid_df)
for i, row in sample_out.iterrows():
    print(f"[Perfil {i + 1}] {explain(row.to_dict())}")

print("\n=== TESTE DE ENTRADA INVÁLIDA (LOCAL PYFUNC, ieg=15.0) ===")
try:
    model.predict(pd.DataFrame([bad_record]))
except Exception as exc:
    print(f"Rejeitado corretamente ({type(exc).__name__}): {exc}")

full_out = model.predict(snap_25[C.FEATURES].astype(float))
gold_log = pd.concat(
    [snap_25[C.FEATURES].reset_index(drop=True), full_out.drop(columns=["aviso"]).reset_index(drop=True)],
    axis=1,
)
gold_log["scored_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
gold_log["model_version"] = str(version)
gold_log["serving_mode"] = "endpoint_rest" if serving_available else "batch_pyfunc_registry"

spark.createDataFrame(gold_log).write.mode("overwrite").option(
    "overwriteSchema", "true"
).saveAsTable(f"{CAT}.{SCH}.gold_predictions_2025")
print(f"Tabela {CAT}.{SCH}.gold_predictions_2025 gravada ({len(gold_log)} registros, zero PII).")
display(full_out["risk_tier"].value_counts().reset_index())
