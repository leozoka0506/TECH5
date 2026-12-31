import py_compile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src import config as C
from src.client import explain, predict_rest
from src.features import PedagogicalFeatureEngineer, make_pipeline_preprocessor
from src.model_wrapper import AVISO, RiskModel
from src.monitoring import drift_report, prediction_drift_report, psi
from src.validation import InputValidationError


def _synthetic_df(n: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data = {}
    for col in C.FEATURES:
        lo, hi = C.RANGES[col]
        data[col] = rng.uniform(max(lo, 0), min(hi, 9), size=n)
    data["fase"] = rng.integers(0, 10, size=n).astype(float)
    data["idade"] = rng.integers(8, 17, size=n).astype(float)
    data["defasagem"] = rng.integers(-3, 2, size=n).astype(float)
    data["pedra_prev"] = rng.integers(1, 5, size=n).astype(float)
    return pd.DataFrame(data)


def test_feature_engineer_adds_expected_columns():
    df = _synthetic_df(5)
    eng = PedagogicalFeatureEngineer()
    arr = eng.fit_transform(df)
    assert arr.shape == (5, len(C.ALL_MODEL_FEATURES))
    assert list(eng.get_feature_names_out()) == C.ALL_MODEL_FEATURES


def test_risk_model_wrapper_valid_and_invalid():
    df = _synthetic_df(40)
    y = (df["inde"] < 5.0).astype(int).to_numpy()
    if y.sum() < 2:
        y[:5] = 1
    pipe = Pipeline([
        ("prep", make_pipeline_preprocessor(scale=True)),
        ("m", LogisticRegression(max_iter=500)),
    ])
    pipe.fit(df, y)
    model = RiskModel(pipe, threshold=0.25)

    out = model.predict(None, df.head(3))
    assert list(out.columns) == ["risk_probability", "risk_flag", "risk_tier", "threshold", "top_factors", "aviso"]
    assert set(out["risk_tier"]).issubset({"Baixo", "Atenção", "Prioritário"})
    assert (out["aviso"] == AVISO).all()
    assert not out["top_factors"].str.contains("indisponível", case=False).any()

    bad = df.head(1).copy()
    bad["ieg"] = 15.0
    with pytest.raises(InputValidationError, match="fora da faixa"):
        model.predict(None, bad)


def test_client_predict_rest_200_and_400():
    rec = _synthetic_df(1).to_dict(orient="records")[0]
    rec["ing"] = float("nan")  # deve virar None no JSON

    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.json.return_value = {"predictions": [{
        "risk_probability": 0.42, "risk_flag": 1, "risk_tier": "Atenção",
        "threshold": 0.14, "top_factors": "INDE atual (5.8)",
    }]}
    with patch("src.client.requests.post", return_value=ok_resp) as post:
        res = predict_rest([rec], endpoint_url="http://localhost:5001/invocations")
        sent_json = post.call_args.kwargs["json"]
        assert sent_json["dataframe_records"][0]["ing"] is None
        msg = explain(res["predictions"][0])
        assert "Atenção" in msg and "INDE atual" in msg and "NÃO é um rótulo" in msg

    err_resp = MagicMock()
    err_resp.status_code = 400
    err_resp.text = "ieg: fora da faixa [0, 10]"
    with patch("src.client.requests.post", return_value=err_resp):
        res_err = predict_rest([rec], endpoint_url="http://localhost:5001/invocations")
        assert res_err["status_code"] == 400 and "Entrada inválida" in res_err["erro"]


def test_monitoring_psi_and_drift():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(7, 1, 1000))
    same = pd.Series(rng.normal(7, 1, 1000))
    shifted = pd.Series(rng.normal(4, 1, 1000))
    assert psi(ref, same) < 0.10
    assert psi(ref, shifted) > 0.25

    df_ref = _synthetic_df(60)
    df_new = _synthetic_df(60)
    df_new["ieg"] = 1.0
    rep = drift_report(df_ref, df_new, cols=["ieg", "ida"])
    assert rep["ieg"]["status"] == "ALERTA"

    p_rep = prediction_drift_report(ref.clip(0, 1), shifted.clip(0, 1), threshold=0.5)
    assert "psi_probability" in p_rep and "flag_rate_delta_pp" in p_rep


def test_all_python_files_compile():
    root = Path(__file__).resolve().parent.parent
    for folder in ("src", "app", "notebooks", "tests"):
        for py_file in (root / folder).glob("*.py"):
            py_compile.compile(str(py_file), doraise=True)
