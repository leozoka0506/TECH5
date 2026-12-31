"""Validação de entrada compartilhada por treino, predição, wrapper pyfunc e cliente."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FEATURES, RANGES, REQUIRED_NOT_NULL


class InputValidationError(ValueError):
    """Entrada inválida para o modelo."""


def validate_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Valida colunas, tipos e faixas plausíveis. Retorna DataFrame float64 na ordem de FEATURES."""
    if not isinstance(df, pd.DataFrame):
        raise InputValidationError("A entrada deve ser um DataFrame ou lista de registros.")
    if df.empty:
        raise InputValidationError("Entrada vazia.")
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise InputValidationError(f"Colunas ausentes: {missing}")

    out = pd.DataFrame(index=df.index)
    problems: list[str] = []
    for col in FEATURES:
        raw = df[col]
        num = pd.to_numeric(raw, errors="coerce")
        bad_type = raw.notna() & num.isna()
        if bad_type.any():
            problems.append(f"{col}: valores não numéricos nas linhas {list(df.index[bad_type])}")
        lo, hi = RANGES[col]
        out_of_range = num.notna() & ((num < lo) | (num > hi))
        if out_of_range.any():
            problems.append(f"{col}: fora da faixa [{lo}, {hi}] nas linhas {list(df.index[out_of_range])}")
        if col in REQUIRED_NOT_NULL and num.isna().any():
            problems.append(f"{col}: obrigatório, mas nulo nas linhas {list(df.index[num.isna()])}")
        out[col] = num.astype(float).replace([np.inf, -np.inf], np.nan)
    if problems:
        raise InputValidationError("; ".join(problems))
    return out[FEATURES]
