"""Wrapper pyfunc: validação de entrada + probabilidade + sinal de apoio.

É este objeto que é registrado e servido (Model Serving / mlflow models serve).
"""
from __future__ import annotations

import mlflow.pyfunc
import pandas as pd

from src.validation import validate_frame

AVISO = (
    "Sinal de apoio à investigação pedagógica; NÃO é um rótulo definitivo sobre o estudante "
    "nem substitui a avaliação humana."
)


class RiskModel(mlflow.pyfunc.PythonModel):
    def __init__(self, pipeline, threshold: float):
        self.pipeline = pipeline
        self.threshold = float(threshold)

    def predict(self, context, model_input, params=None):
        X = validate_frame(pd.DataFrame(model_input))  # levanta InputValidationError (HTTP 400)
        proba = self.pipeline.predict_proba(X)[:, 1]
        return pd.DataFrame({
            "risk_probability": proba.round(4),
            "risk_flag": (proba >= self.threshold).astype(int),
            "threshold": self.threshold,
            "aviso": AVISO,
        })
