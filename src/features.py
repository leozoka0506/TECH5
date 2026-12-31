"""Engenharia de features reproduzível e pré-processamento (ajustado apenas no treino)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ALL_MODEL_FEATURES, RAW_FEATURES

INDICATOR_COLS = ["ida", "ieg", "iaa", "ips", "ipv"]


class PedagogicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """Deriva indicadores de risco dentro do Pipeline scikit-learn (zero leakage).

    Novas features:
    - min_ind: menor nota entre as 5 dimensões principais (IDA, IEG, IAA, IPS, IPV);
    - std_ind: dispersão/desequilíbrio entre dimensões;
    - gap_iaa_ida: diferença entre autoavaliação (IAA) e desempenho acadêmico (IDA).
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> np.ndarray:
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=RAW_FEATURES)
        out = df[RAW_FEATURES].astype(float).copy()
        ind = out[INDICATOR_COLS]
        out["min_ind"] = ind.min(axis=1, skipna=True)
        out["std_ind"] = ind.std(axis=1, skipna=True)
        out["gap_iaa_ida"] = out["iaa"] - out["ida"]
        return out[ALL_MODEL_FEATURES].to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(ALL_MODEL_FEATURES, dtype=object)


def make_pipeline_preprocessor(scale: bool) -> Pipeline:
    steps = [
        ("eng", PedagogicalFeatureEngineer()),
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)
