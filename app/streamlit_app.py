"""Interface leve em Streamlit para apoio à equipe pedagógica (Passos Mágicos).

Execução (requer `pip install streamlit`):
    streamlit run app/streamlit_app.py

Consome o endpoint REST configurado por variáveis de ambiente (DATABRICKS_HOST,
DATABRICKS_TOKEN, SERVING_ENDPOINT ou MLFLOW_SERVING_URL) ou, localmente,
o modelo registrado no MLflow (@champion).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config as C
from src.client import explain, predict_rest
from src.model_wrapper import AVISO
from src.predict import load_model

st.set_page_config(page_title="Passos Mágicos — Sinal de Apoio Pedagógico", layout="wide")
st.title("Passos Mágicos — Triagem de Apoio Pedagógico (MLOps)")
st.warning(f"**Uso responsável:** {AVISO}")


def _use_rest() -> bool:
    return bool(
        os.getenv("MLFLOW_SERVING_URL")
        or (os.getenv("DATABRICKS_HOST") and os.getenv("SERVING_ENDPOINT"))
    )


@st.cache_resource
def _get_local_model():
    return load_model()


def _infer(df: pd.DataFrame) -> pd.DataFrame:
    if _use_rest():
        res = predict_rest(df[C.FEATURES].astype(float).to_dict(orient="records"))
        if "erro" in res:
            raise ValueError(f"{res['erro']}: {res.get('detalhe', '')}")
        return pd.DataFrame(res["predictions"])
    return _get_local_model().predict(df[C.FEATURES].astype(float))


tab1, tab2 = st.tabs(["Simulação Individual", "Triagem em Lote (CSV)"])

with tab1:
    st.subheader("Simular perfil pedagógico (sem dados pessoais)")
    cols = st.columns(4)
    values = {
        "fase": cols[0].slider("Fase harmonizada (0=Alfa, 11=Casa Mágica)", 0.0, 11.0, 4.0, 0.5),
        "idade": cols[1].number_input("Idade (anos)", 5.0, 30.0, 12.0, 1.0),
        "tempo_casa": cols[2].number_input("Tempo na associação (anos)", 0.0, 15.0, 2.0, 1.0),
        "defasagem": cols[3].number_input("Defasagem (Fase − Ideal)", -10.0, 5.0, -1.0, 1.0),
        "inde": cols[0].slider("INDE atual", 0.0, 10.0, 6.4, 0.1),
        "ian": cols[1].slider("IAN (Adequação de Nível)", 0.0, 10.0, 5.0, 0.5),
        "ida": cols[2].slider("IDA (Desempenho Acadêmico)", 0.0, 10.0, 5.5, 0.1),
        "ieg": cols[3].slider("IEG (Engajamento)", 0.0, 10.0, 7.2, 0.1),
        "iaa": cols[0].slider("IAA (Autoavaliação)", 0.0, 10.0, 8.0, 0.1),
        "ips": cols[1].slider("IPS (Psicossocial)", 0.0, 10.0, 6.3, 0.1),
        "ipv": cols[2].slider("IPV (Ponto de Virada)", 0.0, 10.0, 6.5, 0.1),
        "n_av": cols[3].number_input("Nº de avaliadores", 0.0, 10.0, 4.0, 1.0),
        "mat": cols[0].slider("Nota Matemática", 0.0, 10.0, 5.0, 0.1),
        "por": cols[1].slider("Nota Português", 0.0, 10.0, 5.8, 0.1),
        "ing": cols[2].slider("Nota Inglês (opcional)", 0.0, 10.0, 5.5, 0.1),
        "pedra_prev": cols[3].selectbox(
            "Pedra no ano anterior (1=Quartzo .. 4=Topázio)", [1.0, 2.0, 3.0, 4.0], index=1
        ),
    }
    if st.button("Avaliar sinal de atenção", type="primary"):
        try:
            pred = _infer(pd.DataFrame([values])).iloc[0].to_dict()
            c1, c2, c3 = st.columns(3)
            c1.metric("Probabilidade estimada", f"{pred['risk_probability']:.1%}")
            c2.metric("Faixa de atenção", pred["risk_tier"])
            c3.metric("Limiar operacional", f"{pred['threshold']:.3f}")
            st.info(explain(pred))
        except Exception as exc:
            st.error(f"Falha na validação/inferência: {exc}")

with tab2:
    st.subheader("Pontuar lote anonimizado (CSV com as 16 colunas de entrada)")
    st.caption(f"Colunas exigidas: {', '.join(C.FEATURES)}")
    up = st.file_uploader("Enviar CSV", type=["csv"])
    if up is not None:
        df_in = pd.read_csv(up)
        try:
            preds = _infer(df_in)
            st.dataframe(preds[["risk_probability", "risk_tier", "risk_flag", "top_factors"]], use_container_width=True)
            st.bar_chart(preds["risk_tier"].value_counts())
        except Exception as exc:
            st.error(f"Entrada inválida: {exc}")
