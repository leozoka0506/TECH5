"""Ingestão, padronização e verificação de qualidade da base PEDE (2022-2025)."""
from __future__ import annotations

import glob
import os
import re
from typing import Dict

import numpy as np
import pandas as pd

from src.config import FEATURES, INDE_QUARTZO_MAX, RANGES, TARGET_COL

SHEETS = {2022: "PEDE2022", 2023: "PEDE2023", 2024: "PEDE2024", 2025: "PEDE2025"}

# nome padronizado -> candidatos de nome de coluna em cada aba
COLMAP = {
    "ra": ["RA"],
    "fase_raw": ["Fase"],
    "data_nasc": ["Data de Nasc"],
    "ano_nasc": ["Ano nasc"],
    "genero": ["Gênero"],
    "ano_ingresso": ["Ano ingresso"],
    "instituicao": ["Instituição de ensino"],
    "inde": ["INDE 22", "INDE 2023", "INDE 2024", "INDE 2025"],
    "ian": ["IAN"], "ida": ["IDA"], "ieg": ["IEG"], "iaa": ["IAA"], "ips": ["IPS"],
    "ipp": ["IPP"], "ipv": ["IPV"],
    "mat": ["Matem", "Mat"], "por": ["Portug", "Por"], "ing": ["Inglês", "Ing"],
    "defasagem": ["Defas", "Defasagem"],
    "n_av": ["Nº Av"],
}
NUMERIC = ["inde", "ian", "ida", "ieg", "iaa", "ips", "ipp", "ipv", "mat", "por", "ing",
           "defasagem", "n_av", "ano_ingresso", "ano_nasc"]
# o INDE do ano certo, por aba (evita pegar "INDE 22" histórico das abas posteriores)
INDE_COL = {2022: "INDE 22", 2023: "INDE 2023", 2024: "INDE 2024", 2025: "INDE 2025"}


def find_data_path(path: str | None = None) -> str:
    """Resolve o caminho do xlsx: argumento > env DATA_PATH > data/raw > raiz do projeto."""
    candidates = [path, os.getenv("DATA_PATH")]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for pattern in ("data/raw/*.xlsx", "*.xlsx"):
        candidates += glob.glob(os.path.join(root, pattern))
    for c in candidates:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError("Base xlsx não encontrada. Defina DATA_PATH ou coloque em data/raw/.")


def load_raw(path: str | None = None) -> Dict[int, pd.DataFrame]:
    xl = pd.read_excel(find_data_path(path), sheet_name=None)
    return {year: xl[name] for year, name in SHEETS.items() if name in xl}


def _pick(df: pd.DataFrame, names: list[str]):
    for n in names:
        if n in df.columns:
            return df[n]
    return pd.Series(np.nan, index=df.index)


def parse_fase(value) -> float:
    """ALFA -> 0; '5', 'FASE 5', '5M' (turma), '11A' -> número da fase."""
    if pd.isna(value):
        return np.nan
    s = str(value).strip().upper()
    if s.startswith("ALFA"):
        return 0.0
    m = re.search(r"(\d+)", s)
    return float(m.group(1)) if m else np.nan


def standardize_snapshot(raw: pd.DataFrame, year: int) -> pd.DataFrame:
    """Converte a aba de um ano para o esquema comum (uma linha por estudante)."""
    d = pd.DataFrame({k: _pick(raw, v) for k, v in COLMAP.items() if k != "inde"})
    d["inde"] = raw[INDE_COL[year]] if INDE_COL[year] in raw.columns else np.nan
    for c in NUMERIC:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")  # ex.: 'INCLUIR' -> NaN
    d["ano"] = year
    d["fase"] = d["fase_raw"].map(parse_fase)
    # A coluna 'Idade' vem corrompida (datas) na aba 2023: derivamos do nascimento.
    birth = pd.to_datetime(d["data_nasc"], errors="coerce", format="mixed").dt.year
    birth = birth.fillna(d["ano_nasc"])
    d["idade"] = (year - birth).astype(float)
    d.loc[(d["idade"] < 5) | (d["idade"] > 30), "idade"] = np.nan
    d["tempo_casa"] = (year - d["ano_ingresso"]).astype(float)
    g = d["genero"].astype(str).str.strip().str.lower()
    d["genero"] = np.where(g.str.startswith(("f", "menina")), "F", np.where(g.str.startswith(("m", "menino")), "M", "NA"))
    for c in ["inde", "ian", "ida", "ieg", "iaa", "ips", "ipp", "ipv", "mat", "por", "ing"]:
        d[c] = d[c].clip(0, 10)  # arredondamentos tipo IPV=10.01 -> 10
    d[[c for c in FEATURES if c in d]] = d[[c for c in FEATURES if c in d]].astype(float)  # contrato de schema: tudo double\n    d = d.drop_duplicates(subset="ra", keep="first")
    keep = ["ra", "ano", "genero", "inde"] + [c for c in FEATURES if c in d] + ["ipp"]
    return d[keep].reset_index(drop=True)


def build_snapshots(raw: Dict[int, pd.DataFrame]) -> Dict[int, pd.DataFrame]:
    return {y: standardize_snapshot(df, y) for y, df in raw.items()}


def build_supervised(snaps: Dict[int, pd.DataFrame], year: int) -> pd.DataFrame:
    """Features no ano `year`; alvo = INDE(year+1) < 6,2 (Quartzo). Sem vazamento temporal.

    Só entram estudantes presentes nos dois anos com INDE do ano seguinte observado.
    Evasão não é observável aqui (viés de sobrevivência, documentado no model card).
    """
    cur, nxt = snaps[year], snaps[year + 1]
    nxt_inde = nxt[["ra", "inde"]].rename(columns={"inde": "inde_next"})
    m = cur.merge(nxt_inde, on="ra", how="inner")
    m = m[m["inde_next"].notna()].copy()
    m[TARGET_COL] = (m["inde_next"] < INDE_QUARTZO_MAX).astype(int)
    return m.drop(columns=["inde_next"]).reset_index(drop=True)


def quality_report(df: pd.DataFrame, target: str | None = TARGET_COL) -> dict:
    """Verificações de tipos, nulos, duplicidades, faixas e distribuição do alvo."""
    rep = {
        "n_rows": int(len(df)),
        "duplicated_ra": int(df["ra"].duplicated().sum()) if "ra" in df else None,
        "non_numeric_features": [c for c in FEATURES if c in df and not pd.api.types.is_numeric_dtype(df[c])],
        "null_pct": {c: round(float(df[c].isna().mean()) * 100, 1) for c in FEATURES if c in df},
        "out_of_range": {c: int(((df[c] < RANGES[c][0]) | (df[c] > RANGES[c][1])).sum()) for c in FEATURES if c in df},
    }
    if target and target in df:
        rep["target_rate"] = round(float(df[target].mean()), 4)
        rep["target_counts"] = {int(k): int(v) for k, v in df[target].value_counts().items()}
    return rep


