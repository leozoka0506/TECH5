# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — Qualidade de Dados, Harmonização 2025 e Feature Store (Bronze / Silver)
# MAGIC
# MAGIC Pré-requisitos no Databricks Free Edition:
# MAGIC 1. Importe este repositório (`https://github.com/leozoka0506/TECH5`) como **Git folder**.
# MAGIC 2. Suba o arquivo `BASE DE DADOS PEDE - DATATHON.xlsx` para um **Volume** do Unity Catalog.
# MAGIC 3. Ajuste os widgets `catalog`, `schema` e `data_path` abaixo.

# COMMAND ----------
# MAGIC %pip install openpyxl -q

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

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CAT}.{SCH}")

from src.data import (
    build_snapshots,
    build_supervised,
    load_raw,
    quality_report,
    sanitize_bronze_columns,
)

# COMMAND ----------
# Camada Bronze: abas brutas com nomes de colunas sanitizados para Delta Lake
raw = load_raw(DATA)
for year, pdf in raw.items():
    bronze_pdf = sanitize_bronze_columns(pdf.astype(str))
    spark.createDataFrame(bronze_pdf).write.mode("overwrite").option(
        "overwriteSchema", "true"
    ).saveAsTable(f"{CAT}.{SCH}.bronze_pede_{year}")
    print(f"Bronze {year}: {bronze_pdf.shape[0]} linhas x {bronze_pdf.shape[1]} colunas salvas.")

# COMMAND ----------
# Camada Silver: snapshots harmonizados (Educação Básica) + ponte longitudinal auditada 2024->2025
snaps, linkage_audit = build_snapshots(raw, basic_edu_only=True)
print("Auditoria de vinculação 2024 -> 2025:")
print(json.dumps(linkage_audit, ensure_ascii=False, indent=2))
assert linkage_audit["n_matched_unique"] >= 700, "Vinculação 2024->2025 abaixo do esperado!"

for year, pdf in snaps.items():
    spark.createDataFrame(pdf).write.mode("overwrite").option(
        "overwriteSchema", "true"
    ).saveAsTable(f"{CAT}.{SCH}.silver_snapshot_{year}")

train_22 = build_supervised(snaps, 2022)
val_23 = build_supervised(snaps, 2023)
import pandas as pd
dev = pd.concat([train_22, val_23], ignore_index=True)
test_24 = build_supervised(snaps, 2024)

for tbl, df_out in [
    ("silver_train_2022_2023", train_22),
    ("silver_val_2023_2024", val_23),
    ("silver_dev_2022_2024", dev),
    ("silver_test_2024_2025", test_24),
]:
    spark.createDataFrame(df_out).write.mode("overwrite").option(
        "overwriteSchema", "true"
    ).saveAsTable(f"{CAT}.{SCH}.{tbl}")

# COMMAND ----------
# Evidências de qualidade (tipos, nulos, duplicidades, faixas plausíveis e distribuição do alvo)
dq = {
    "train_2022_2023": quality_report(train_22),
    "val_2023_2024": quality_report(val_23),
    "dev_combined": quality_report(dev),
    "test_2024_2025": quality_report(test_24),
    "scoring_2025": quality_report(snaps[2025], target=None),
}
print(json.dumps(dq, ensure_ascii=False, indent=2))
for split in ("dev_combined", "test_2024_2025"):
    assert dq[split]["duplicated_id"] == 0, f"Duplicidade detectada em {split}"
    assert not dq[split]["non_numeric_features"], f"Tipos inválidos em {split}"
    assert sum(dq[split]["out_of_range"].values()) == 0, f"Valores fora de faixa em {split}"
print("Todas as verificações de qualidade passaram!")
