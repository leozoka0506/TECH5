import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES
from src.validation import InputValidationError, validate_frame


def _valid():
    row = {c: 7.0 for c in FEATURES}
    row.update(fase=3, idade=12, tempo_casa=2, defasagem=-1, n_av=3)
    return pd.DataFrame([row])


def test_valid_input_passes_and_orders_columns():
    out = validate_frame(_valid()[FEATURES[::-1]])
    assert list(out.columns) == FEATURES


def test_missing_column_rejected():
    with pytest.raises(InputValidationError, match="Colunas ausentes"):
        validate_frame(_valid().drop(columns=["ieg"]))


def test_out_of_range_rejected():
    df = _valid()
    df["ieg"] = 15
    with pytest.raises(InputValidationError, match="fora da faixa"):
        validate_frame(df)


def test_non_numeric_rejected():
    df = _valid().astype({"ida": object})
    df["ida"] = "abc"
    with pytest.raises(InputValidationError, match="não numéricos"):
        validate_frame(df)


def test_required_null_rejected_but_optional_null_allowed():
    df = _valid()
    df["ing"] = np.nan  # opcional -> imputado
    validate_frame(df)
    df["idade"] = np.nan
    with pytest.raises(InputValidationError, match="obrigatório"):
        validate_frame(df)


def test_empty_rejected():
    with pytest.raises(InputValidationError):
        validate_frame(pd.DataFrame(columns=FEATURES))
