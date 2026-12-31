import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES
from src.validation import InputValidationError, validate_frame


def _valid():
    row = {c: 7.0 for c in FEATURES}
    row.update(fase=4.0, idade=12.0, tempo_casa=2.0, defasagem=-1.0, n_av=3.0, pedra_prev=3.0)
    return pd.DataFrame([row])


def test_valid_input_passes_and_orders_columns():
    out = validate_frame(_valid()[FEATURES[::-1]])
    assert list(out.columns) == FEATURES
    assert all(str(dt) == "float64" for dt in out.dtypes)


def test_missing_column_rejected():
    with pytest.raises(InputValidationError, match="Colunas ausentes"):
        validate_frame(_valid().drop(columns=["ieg"]))


def test_out_of_range_rejected():
    df = _valid()
    df["ieg"] = 15.0
    with pytest.raises(InputValidationError, match="fora da faixa"):
        validate_frame(df)

    df2 = _valid()
    df2["pedra_prev"] = 5.0
    with pytest.raises(InputValidationError, match="fora da faixa"):
        validate_frame(df2)


def test_non_numeric_rejected():
    df = _valid().astype({"ida": object})
    df["ida"] = "abc"
    with pytest.raises(InputValidationError, match="não numéricos"):
        validate_frame(df)


def test_required_null_rejected_but_optional_null_allowed():
    df = _valid()
    df["ing"] = np.nan
    df["pedra_prev"] = np.nan
    validate_frame(df)
    df["idade"] = np.nan
    with pytest.raises(InputValidationError, match="obrigatório"):
        validate_frame(df)


def test_empty_rejected():
    with pytest.raises(InputValidationError):
        validate_frame(pd.DataFrame(columns=FEATURES))
