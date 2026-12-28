# Databricks notebook source
# MAGIC %md
# MAGIC # 01 – Qualidade de dados e features
# MAGIC Importe este repositório como **Git folder** no Databricks (Repos) e suba o xlsx para um **Volume** (ex.: `/Volumes/<catalogo>/<schema>/raw/`).
# MAGIC Nenhum token/credencial neste notebook.

# COMMAND ----------
# MAGIC %pip install openpyxl -q
# COMMAND ----------
dbutils.library.restartPython()

# COMMAND ----------
import sys, os, json
sys.path.insert(0, os.path.abspath(".."))           # raiz do repo (Git folder)
dbutils.widgets.text("catalog", "workspace"); dbutils.widgets.text("schema", "passos_magicos")
dbutils.widgets.text("data_path", "/Volumes/workspace/passos_magicos/raw/BASE DE DADOS PEDE - DATATHON.xlsx")
CAT, SCH, DATA = (dbutils.widgets.get(k) for k in ("catalog", "schema", "data_path"))
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CAT}.{SCH}")

from src import config as C
from src.data import load_raw, build_snapshots, build_supervised, quality_report

# COMMAND ----------
# Bronze: dados brutos por ano (mantém colunas originais)
raw = load_raw(DATA)
for year, pdf in raw.items():
    spark.createDataFrame(pdf.astype(str)).write.mode("overwrite").saveAsTable(f"{CAT}.{SCH}.bronze_pede_{year}")

# Silver: snapshots padronizados + pares supervisionados
snaps = build_snapshots(raw)
for year, pdf in snaps.items():
    spark.createDataFrame(pdf).write.mode("overwrite").saveAsTable(f"{CAT}.{SCH}.silver_snapshot_{year}")
train = build_supervised(snaps, 2022); test = build_supervised(snaps, 2023)
spark.createDataFrame(train).write.mode("overwrite").saveAsTable(f"{CAT}.{SCH}.silver_train_2022_2023")
spark.createDataFrame(test).write.mode("overwrite").saveAsTable(f"{CAT}.{SCH}.silver_test_2023_2024")

# COMMAND ----------
# Evidências de qualidade (tipos, nulos, duplicidades, faixas, distribuição do alvo)
print(json.dumps({"train": quality_report(train), "test": quality_report(test)}, ensure_ascii=False, indent=1))
assert quality_report(train)["duplicated_ra"] == 0 and not quality_report(train)["non_numeric_features"]
