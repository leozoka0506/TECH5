"""Configuração central do projeto (alvo, features, validação e quality gate).

Os critérios do quality gate são definidos AQUI, antes do treino final no holdout
temporal futuro (2024 -> 2025), e não devem ser afrouxados após observar o teste.
"""
from __future__ import annotations

import os

# ---------------------------------------------------------------- alvo
# Faixa de risco / Quartzo da Figura 3 de "PEDE - Pontos importantes 2025": INDE < 6,2.
# Nota metodológica: a coluna histórica "Pedra" nas abas usa corte <= 6,0 para Quartzo;
# ambos os índices são auditados em src/data.py e documentados em docs/model_card.md.
INDE_QUARTZO_MAX = 6.2
PEDRA_QUARTZO_LEGACY_MAX = 6.0
TARGET_COL = "risco_proximo_ano"

# População-alvo: Educação Básica (exclui Fase 8 Universitários e Fase 9 Formados em
# 2023-2024, e Fases >= 12 em 2025).
MAX_BASIC_EDU_FASE_PRE_2025 = 7
MAX_BASIC_EDU_FASE_2025 = 11

# Pares temporais longitudinais (features em t -> alvo INDE em t+1):
# - 2022 -> 2023 e 2023 -> 2024 compõem o conjunto de desenvolvimento (DEV_YEARS).
#   Dentro dele, também reportamos a validação temporal pura (2022->2023 treina, 2023->2024 valida).
# - 2024 -> 2025 é o holdout temporal futuro intocado (TEST_YEARS), reconstruído por
#   vinculação longitudinal determinística auditada (100% de concordância em INDE 22/23).
# - 2025 é a safra ativa de produção para geração de sinais de apoio para 2026 e drift.
DEV_YEARS = [2022, 2023]
TEST_YEARS = [2024]
SCORING_YEAR = 2025

# ---------------------------------------------------------------- features
# Contrato externo de entrada do modelo/API (16 variáveis observáveis ao fim do ano t).
# Variáveis excluídas de propósito:
# - IPP (ausente em 2022; causaria viés/imputação integral no primeiro ano de treino);
# - RA / Nome (identificadores diretos; privacidade/LGPD);
# - Gênero e Instituição (atributos sensíveis/proxies socioeconômicos; usados apenas na
#   auditoria de equidade/segmentos, nunca como features preditivas);
# - Atingiu PV / Indicado (existem apenas em 2022).
RAW_FEATURES = [
    "fase", "idade", "tempo_casa", "defasagem",
    "ian", "ida", "ieg", "iaa", "ips", "ipv",
    "mat", "por", "ing", "n_av", "inde", "pedra_prev",
]
# Features derivadas de domínio calculadas DENTRO do Pipeline scikit-learn (zero leakage).
ENGINEERED_FEATURES = ["min_ind", "std_ind", "gap_iaa_ida"]
FEATURES = RAW_FEATURES
ALL_MODEL_FEATURES = RAW_FEATURES + ENGINEERED_FEATURES

# Rótulos legíveis para explicabilidade individual no wrapper e na aplicação consumidora.
FEATURE_LABELS = {
    "fase": "Fase harmonizada",
    "idade": "Idade",
    "tempo_casa": "Tempo na associação",
    "defasagem": "Defasagem escolar",
    "ian": "IAN (Adequação de Nível)",
    "ida": "IDA (Desempenho Acadêmico)",
    "ieg": "IEG (Engajamento)",
    "iaa": "IAA (Autoavaliação)",
    "ips": "IPS (Psicossocial)",
    "ipv": "IPV (Ponto de Virada)",
    "mat": "Nota de Matemática",
    "por": "Nota de Português",
    "ing": "Nota de Inglês",
    "n_av": "Nº de Avaliadores",
    "inde": "INDE atual",
    "pedra_prev": "Pedra do ano anterior",
    "min_ind": "Menor indicador do aluno",
    "std_ind": "Dispersão entre indicadores",
    "gap_iaa_ida": "Gap Autoavaliação − Desempenho",
}

# Colunas de segmento usadas exclusivamente em análise de erros e auditoria de equidade.
SEGMENT_COLS = ["genero", "ciclo_fase", "tipo_ingresso"]

# Faixas plausíveis para validação de entrada: (min, max)
RANGES = {
    "fase": (0, 11),
    "idade": (5, 30),
    "tempo_casa": (0, 15),
    "defasagem": (-10, 5),
    "ian": (0, 10),
    "ida": (0, 10),
    "ieg": (0, 10),
    "iaa": (0, 10),
    "ips": (0, 10),
    "ipv": (0, 10),
    "mat": (0, 10),
    "por": (0, 10),
    "ing": (0, 10),
    "n_av": (0, 10),
    "inde": (0, 10),
    "pedra_prev": (1, 4),
}

# Campos obrigatórios na entrada (demais são imputados pela mediana do treino).
REQUIRED_NOT_NULL = ["fase", "idade"]

# ---------------------------------------------------------------- modelagem
RANDOM_STATE = 42
CV_SPLITS = 5
# Definido a priori para escolha do limiar operacional em OOF (GroupKFold) no conjunto
# de desenvolvimento: falso negativo é mais custoso que falso positivo em triagem pedagógica.
TARGET_RECALL = 0.75

# ---------------------------------------------------------------- quality gate (holdout 2024->2025)
GATE = {
    "min_roc_auc": 0.75,
    "min_pr_auc_lift_vs_prevalence": 1.5,
    "min_pr_auc_gain_vs_ida_baseline": 0.05,
    "min_pr_auc_gain_vs_inde_baseline": 0.01,
    "min_recall": 0.60,
    "max_brier": 0.15,
}

# ---------------------------------------------------------------- MLflow / registro
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "passos-magicos-risco")
MODEL_NAME = os.getenv("MODEL_NAME", "passos_magicos_risco")  # em UC: catalogo.schema.modelo
MODEL_ALIAS = "champion"
