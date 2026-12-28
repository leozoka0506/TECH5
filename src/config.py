"""Configuração central do projeto (alvo, features, quality gate).

Os critérios do quality gate são definidos AQUI, antes de qualquer treino, e não
devem ser ajustados depois de observar o resultado no conjunto de teste.
"""
from __future__ import annotations

import os

# ---------------------------------------------------------------- alvo
# Pedra-conceito Quartzo = INDE < 6,2 (Figura 3 do documento "PEDE - Pontos importantes").
INDE_QUARTZO_MAX = 6.2
TARGET_COL = "risco_proximo_ano"

# Pares temporais: features no ano t -> alvo medido no ano t+1.
TRAIN_YEARS = [2022]  # 2022 -> 2023
TEST_YEARS = [2023]   # 2023 -> 2024 (holdout temporal, nunca usado para selecionar modelo)
SCORING_YEAR = 2025   # base mais recente; sem alvo observável -> usada p/ inferência e drift

# ---------------------------------------------------------------- features
# Variáveis NÃO usadas de propósito: IPP (ausente em 2022), nome/RA (identificadores),
# gênero e tipo de instituição (atributos sensíveis / proxies socioeconômicos; usados só
# na análise de erros por segmento), Atingiu PV / Indicado (existem só em 2022).
FEATURES = [
    "fase", "idade", "tempo_casa", "defasagem",
    "ian", "ida", "ieg", "iaa", "ips", "ipv",
    "mat", "por", "ing", "n_av",
]
SEGMENT_COLS = ["genero"]

# Faixas plausíveis para validação de entrada: (min, max)
RANGES = {
    "fase": (0, 13), "idade": (5, 30), "tempo_casa": (0, 15), "defasagem": (-10, 5),
    "ian": (0, 10), "ida": (0, 10), "ieg": (0, 10), "iaa": (0, 10), "ips": (0, 10),
    "ipv": (0, 10), "mat": (0, 10), "por": (0, 10), "ing": (0, 10), "inde": (0, 10),
    "n_av": (0, 10),
}
# Campos que não podem faltar na entrada (os demais são imputados).
REQUIRED_NOT_NULL = ["fase", "idade"]

# ---------------------------------------------------------------- modelagem
RANDOM_STATE = 42
CV_SPLITS = 5
TARGET_RECALL = 0.80  # limiar no CV (OOF): maior limiar com recall >= 0.80 (margem p/ queda de recall entre anos; ver model card)

# ---------------------------------------------------------------- quality gate (holdout temporal)
GATE = {
    "min_roc_auc": 0.70,
    "min_pr_auc_lift_vs_prevalence": 1.5,   # PR-AUC >= 1.5 x prevalência
    "min_pr_auc_gain_vs_baseline": 0.02,    # PR-AUC >= baseline (só INDE) + 0.02
    "min_recall": 0.60,
}

# ---------------------------------------------------------------- MLflow / registro
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "passos-magicos-risco")
MODEL_NAME = os.getenv("MODEL_NAME", "passos_magicos_risco")  # em UC: catalogo.schema.modelo
MODEL_ALIAS = "champion"


