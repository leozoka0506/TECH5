"""Wrapper pyfunc explicável: validação de entrada + risco calibrado + fatores pedagógicos.

É este objeto que é registrado no MLflow / Unity Catalog e servido no Model Serving.
"""
from __future__ import annotations

import mlflow.pyfunc
import numpy as np
import pandas as pd

from src.config import ALL_MODEL_FEATURES, FEATURE_LABELS
from src.validation import validate_frame

AVISO = (
    "Sinal de apoio à investigação pedagógica; NÃO é um rótulo definitivo sobre o estudante "
    "nem substitui a avaliação humana."
)


def risk_tier(proba: float, threshold: float) -> str:
    high_cut = max(threshold * 1.5, 0.30)
    if proba >= high_cut:
        return "Prioritário"
    if proba >= threshold:
        return "Atenção"
    return "Baixo"


class RiskModel(mlflow.pyfunc.PythonModel):
    def __init__(self, pipeline, threshold: float, feature_names: list[str] | None = None):
        self.pipeline = pipeline
        self.threshold = float(threshold)
        self.feature_names = list(feature_names or ALL_MODEL_FEATURES)

    def _explain_rows(self, X: pd.DataFrame, top_k: int = 3) -> list[str]:
        """Retorna os até top_k indicadores pedagógicos que mais elevam o risco de cada aluno."""
        try:
            prep = self.pipeline.named_steps["prep"] if "prep" in self.pipeline.named_steps else self.pipeline[:-1]
            est = self.pipeline[-1]
            eng_vals = prep.named_steps["eng"].transform(X)
            imp_vals = prep.named_steps["imputer"].transform(eng_vals)
            Z = prep.named_steps["scaler"].transform(imp_vals) if "scaler" in prep.named_steps else None
            if hasattr(est, "coef_") and Z is not None:
                weights = est.coef_[0]
                contrib = Z * weights
            elif hasattr(est, "feature_importances_"):
                med = prep.named_steps["imputer"].statistics_
                std = np.maximum(np.std(imp_vals, axis=0), 1.0)
                contrib = -((imp_vals - med) / std) * est.feature_importances_
            else:
                return ["Explicação indisponível para este estimador"] * len(X)

            explanations: list[str] = []
            for i in range(len(X)):
                order = np.argsort(contrib[i])[::-1]
                items: list[str] = []
                for idx in order:
                    if contrib[i, idx] <= 0:
                        continue
                    fname = self.feature_names[idx]
                    label = FEATURE_LABELS.get(fname, fname)
                    val = imp_vals[i, idx]
                    items.append(f"{label} ({val:.1f})")
                    if len(items) == top_k:
                        break
                explanations.append("; ".join(items) if items else "Perfil sem fatores críticos acima da média")
            return explanations
        except Exception:
            return ["Explicação pedagógica indisponível"] * len(X)

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        X = validate_frame(pd.DataFrame(model_input))
        proba = self.pipeline.predict_proba(X)[:, 1]
        factors = self._explain_rows(X)
        return pd.DataFrame({
            "risk_probability": np.round(proba, 4).astype(float),
            "risk_flag": (proba >= self.threshold).astype(int),
            "risk_tier": [risk_tier(float(p), self.threshold) for p in proba],
            "threshold": float(self.threshold),
            "top_factors": factors,
            "aviso": AVISO,
        })
