"""Ingestão, padronização, harmonização 2025, vinculação longitudinal e qualidade (PEDE 2022–2025)."""
from __future__ import annotations

import glob
import os
import re
import unicodedata
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import (
    FEATURES,
    INDE_QUARTZO_MAX,
    MAX_BASIC_EDU_FASE_2025,
    MAX_BASIC_EDU_FASE_PRE_2025,
    PEDRA_QUARTZO_LEGACY_MAX,
    RANGES,
    TARGET_COL,
)

SHEETS = {2022: "PEDE2022", 2023: "PEDE2023", 2024: "PEDE2024", 2025: "PEDE2025"}

COLMAP = {
    "ra": ["RA"],
    "fase_raw": ["Fase"],
    "turma_raw": ["Turma"],
    "data_nasc": ["Data de Nasc"],
    "ano_nasc": ["Ano nasc"],
    "genero": ["Gênero"],
    "ano_ingresso": ["Ano ingresso"],
    "instituicao": ["Instituição de ensino"],
    "ian": ["IAN"], "ida": ["IDA"], "ieg": ["IEG"], "iaa": ["IAA"], "ips": ["IPS"],
    "ipp": ["IPP"], "ipv": ["IPV"],
    "mat": ["Matem", "Mat"], "por": ["Portug", "Por"], "ing": ["Inglês", "Ing"],
    "defasagem": ["Defas", "Defasagem"],
    "n_av": ["Nº Av"],
}
INDE_COL = {2022: "INDE 22", 2023: "INDE 2023", 2024: "INDE 2024", 2025: "INDE 2025"}
PEDRA_PREV_COL = {2022: "Pedra 21", 2023: "Pedra 22", 2024: "Pedra 23", 2025: "Pedra 24"}
PEDRA_MAP = {
    "quartzo": 1.0,
    "agata": 2.0,
    "ágata": 2.0,
    "ametista": 3.0,
    "topazio": 4.0,
    "topázio": 4.0,
}
# Correspondência oficial 2024 -> 2025 (PEDE - Pontos importantes 2025, pág. 7).
# Quando uma fase antiga foi desdobrada em duas (ex.: Fase 5 -> Fases 6 e 7), usamos o ponto médio.
FASE_PRE_2025_TO_2025 = {
    0: 0.5,   # Alfa -> Alfa e Fase 1
    1: 2.0,   # Fase 1 -> Fase 2
    2: 3.0,   # Fase 2 -> Fase 3
    3: 4.0,   # Fase 3 -> Fase 4
    4: 5.0,   # Fase 4 -> Fase 5
    5: 6.5,   # Fase 5 -> Fases 6 e 7
    6: 8.5,   # Fase 6 -> Fases 8 e 9
    7: 10.0,  # Fase 7 -> Fase 10 (Turma 7E -> Fase 11 Casa Mágica)
}
NUMERIC = [
    "inde", "ian", "ida", "ieg", "iaa", "ips", "ipp", "ipv",
    "mat", "por", "ing", "defasagem", "n_av", "ano_ingresso", "ano_nasc",
]


def find_data_path(path: str | None = None) -> str:
    """Resolve o caminho do xlsx: argumento > env DATA_PATH > data/raw > raiz do projeto."""
    candidates = [path, os.getenv("DATA_PATH")]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for pattern in ("data/raw/*.xlsx", "*.xlsx"):
        candidates += sorted(glob.glob(os.path.join(root, pattern)))
    for c in candidates:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError("Base xlsx não encontrada. Defina DATA_PATH ou coloque em data/raw/.")


def load_raw(path: str | None = None) -> Dict[int, pd.DataFrame]:
    xl = pd.read_excel(find_data_path(path), sheet_name=None)
    return {year: xl[name] for year, name in SHEETS.items() if name in xl}


def sanitize_bronze_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza nomes de colunas para gravação segura em tabelas Delta Lake (Bronze)."""
    seen: dict[str, int] = {}
    new_cols: list[str] = []
    for col in df.columns:
        txt = unicodedata.normalize("NFKD", str(col)).encode("ascii", "ignore").decode("ascii")
        txt = re.sub(r"[^a-zA-Z0-9]+", "_", txt.strip().lower()).strip("_") or "col"
        if txt in seen:
            seen[txt] += 1
            txt = f"{txt}_{seen[txt]}"
        else:
            seen[txt] = 0
        new_cols.append(txt)
    out = df.copy()
    out.columns = new_cols
    return out


def _pick(df: pd.DataFrame, names: list[str]) -> pd.Series:
    for n in names:
        if n in df.columns:
            return df[n]
    return pd.Series(np.nan, index=df.index)


def _parse_dates(series: pd.Series) -> pd.Series:
    """Compatível com pandas 1.5, 2.x e 3.x."""
    try:
        return pd.to_datetime(series, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(series, errors="coerce")


def _normalize_gender(series: pd.Series) -> pd.Series:
    g = series.astype(str).str.strip().str.lower()
    return pd.Series(
        np.where(g.str.startswith(("f", "menina")), "F",
                 np.where(g.str.startswith(("m", "menino")), "M", "NA")),
        index=series.index,
    )


def parse_fase(value) -> float:
    """Extrai o número da fase: ALFA -> 0; '5', 'FASE 5', '5M', '11A' -> float."""
    if pd.isna(value):
        return np.nan
    s = str(value).strip().upper()
    if s.startswith("ALFA"):
        return 0.0
    m = re.search(r"(\d+)", s)
    return float(m.group(1)) if m else np.nan


def harmonize_fase_to_2025(fase_raw, turma_raw, year: int) -> float:
    """Harmoniza fases de 2022–2024 para a escala oficial de 2025 (0..11)."""
    fnum = parse_fase(fase_raw)
    if pd.isna(fnum):
        return np.nan
    if year >= 2025:
        return fnum
    fase_str = "" if pd.isna(fase_raw) else str(fase_raw).strip().upper()
    turma_str = "" if pd.isna(turma_raw) else str(turma_raw).strip().upper()
    if "7E" in fase_str or "7E" in turma_str:
        return 11.0  # Turma 7E virou Fase 11 (Casa Mágica) em 2025
    return float(FASE_PRE_2025_TO_2025.get(int(fnum), fnum))


def link_2024_2025(raw_2024: pd.DataFrame, raw_2025: pd.DataFrame) -> Tuple[dict[str, str], dict]:
    """Reconcilia o RA renumerado de 2025 com o RA canônico de 2024.

    Chave determinística: (Data de Nasc, Gênero, Ano ingresso, INDE 2024 com tol=1e-3).
    Retorna (mapa ra_2025 -> ra_2024, dicionário de auditoria com concordância de INDE 22/23).
    """
    c = pd.DataFrame({
        "ra_24": raw_2024["RA"].astype(str),
        "dob": _parse_dates(_pick(raw_2024, ["Data de Nasc"])),
        "gen": _normalize_gender(_pick(raw_2024, ["Gênero"])),
        "ano_ingresso": pd.to_numeric(_pick(raw_2024, ["Ano ingresso"]), errors="coerce"),
        "inde24": pd.to_numeric(_pick(raw_2024, ["INDE 2024"]), errors="coerce"),
        "inde23": pd.to_numeric(_pick(raw_2024, ["INDE 23"]), errors="coerce"),
        "inde22": pd.to_numeric(_pick(raw_2024, ["INDE 22"]), errors="coerce"),
    }).dropna(subset=["dob", "ano_ingresso", "inde24"])

    d = pd.DataFrame({
        "ra_25": raw_2025["RA"].astype(str),
        "dob": _parse_dates(_pick(raw_2025, ["Data de Nasc"])),
        "gen": _normalize_gender(_pick(raw_2025, ["Gênero"])),
        "ano_ingresso": pd.to_numeric(_pick(raw_2025, ["Ano ingresso"]), errors="coerce"),
        "inde24": pd.to_numeric(_pick(raw_2025, ["INDE 24"]), errors="coerce"),
        "inde23": pd.to_numeric(_pick(raw_2025, ["INDE 23"]), errors="coerce"),
        "inde22": pd.to_numeric(_pick(raw_2025, ["INDE 22"]), errors="coerce"),
    }).dropna(subset=["dob", "ano_ingresso", "inde24"])

    merged = c.merge(d, on=["dob", "gen", "ano_ingresso"], suffixes=("_24", "_25"))
    merged["diff_24"] = (merged["inde24_24"] - merged["inde24_25"]).abs()
    matches = merged[merged["diff_24"] <= 1e-3].sort_values("diff_24")
    matches = matches.drop_duplicates(subset=["ra_24"], keep="first")
    matches = matches.drop_duplicates(subset=["ra_25"], keep="first")

    both23 = matches.dropna(subset=["inde23_24", "inde23_25"])
    both22 = matches.dropna(subset=["inde22_24", "inde22_25"])
    match_23 = float(np.isclose(both23["inde23_24"], both23["inde23_25"], atol=1e-2).mean()) if len(both23) else None
    match_22 = float(np.isclose(both22["inde22_24"], both22["inde22_25"], atol=1e-2).mean()) if len(both22) else None

    mapping = dict(zip(matches["ra_25"], matches["ra_24"]))
    audit = {
        "n_2025_total": int(len(raw_2025)),
        "n_2025_with_inde24": int(len(d)),
        "n_matched_unique": int(len(mapping)),
        "match_rate_vs_with_inde24": round(len(mapping) / max(len(d), 1), 4),
        "inde23_audit_n": int(len(both23)),
        "inde23_agreement_rate": round(match_23, 4) if match_23 is not None else None,
        "inde22_audit_n": int(len(both22)),
        "inde22_agreement_rate": round(match_22, 4) if match_22 is not None else None,
    }
    return mapping, audit


def _ciclo_fase(fase: float) -> str:
    if pd.isna(fase):
        return "NA"
    if fase <= 3.0:
        return "Alfa_F1_3"
    if fase <= 7.0:
        return "Fund2_F4_7"
    return "EM_CasaMagica"


def standardize_snapshot(
    raw: pd.DataFrame,
    year: int,
    id_map: dict[str, str] | None = None,
    basic_edu_only: bool = True,
) -> pd.DataFrame:
    """Converte a aba de um ano para o esquema padronizado (uma linha por estudante)."""
    d = pd.DataFrame({k: _pick(raw, v) for k, v in COLMAP.items()})
    d["ra"] = d["ra"].astype(str)
    if id_map is not None:
        d["student_id"] = d["ra"].map(lambda r: id_map.get(r, f"{year}_{r}"))
    else:
        d["student_id"] = d["ra"]

    d["inde"] = raw[INDE_COL[year]] if INDE_COL[year] in raw.columns else np.nan
    for c in NUMERIC:
        d[c] = pd.to_numeric(d[c], errors="coerce")  # ex.: 'INCLUIR' -> NaN

    d["ano"] = year
    d["fase_orig"] = d["fase_raw"].map(parse_fase)
    if basic_edu_only:
        limit = MAX_BASIC_EDU_FASE_2025 if year >= 2025 else MAX_BASIC_EDU_FASE_PRE_2025
        d = d[d["fase_orig"].notna() & (d["fase_orig"] <= limit)].copy()

    d["fase"] = [
        harmonize_fase_to_2025(fr, tr, year)
        for fr, tr in zip(d["fase_raw"], d["turma_raw"])
    ]

    # A coluna 'Idade' vem corrompida (datas) na aba 2023: derivamos sempre do nascimento.
    birth = _parse_dates(d["data_nasc"]).dt.year
    birth = birth.fillna(d["ano_nasc"])
    d["idade"] = (year - birth).astype(float)
    d.loc[(d["idade"] < 5) | (d["idade"] > 30), "idade"] = np.nan

    d["tempo_casa"] = (year - d["ano_ingresso"]).astype(float)
    d.loc[(d["tempo_casa"] < 0) | (d["tempo_casa"] > 15), "tempo_casa"] = np.nan

    prev_col = PEDRA_PREV_COL[year]
    if prev_col in raw.columns:
        pedra_raw = raw.loc[d.index, prev_col].astype(str).str.strip().str.lower()
        d["pedra_prev"] = pedra_raw.map(PEDRA_MAP).astype(float)
    else:
        d["pedra_prev"] = np.nan

    d["genero"] = _normalize_gender(d["genero"])
    d["ciclo_fase"] = d["fase"].map(_ciclo_fase)
    d["tipo_ingresso"] = np.where(
        d["tempo_casa"].isna(), "NA",
        np.where(d["tempo_casa"] <= 0, "Ingressante", "Veterano"),
    )

    for c in ["inde", "ian", "ida", "ieg", "iaa", "ips", "ipp", "ipv", "mat", "por", "ing"]:
        d[c] = d[c].clip(0, 10)  # arredondamentos tipo IPV=10.01 -> 10
    d["defasagem"] = d["defasagem"].clip(*RANGES["defasagem"])
    d["n_av"] = d["n_av"].clip(*RANGES["n_av"])

    d[FEATURES] = d[FEATURES].astype(float)  # contrato de schema: tudo double (float64)
    d = d.drop_duplicates(subset=["student_id"], keep="first")

    keep = ["student_id", "ra", "ano", "genero", "ciclo_fase", "tipo_ingresso"] + FEATURES + ["ipp"]
    return d[keep].reset_index(drop=True)


def build_snapshots(
    raw: Dict[int, pd.DataFrame],
    basic_edu_only: bool = True,
) -> Tuple[Dict[int, pd.DataFrame], dict]:
    """Padroniza todas as safras disponíveis e realiza a ponte auditada 2024 -> 2025."""
    id_map_2025 = None
    linkage_audit: dict = {}
    if 2024 in raw and 2025 in raw:
        id_map_2025, linkage_audit = link_2024_2025(raw[2024], raw[2025])
    snaps = {
        y: standardize_snapshot(
            df, y,
            id_map=id_map_2025 if y == 2025 else None,
            basic_edu_only=basic_edu_only,
        )
        for y, df in raw.items()
    }
    return snaps, linkage_audit


def build_supervised(snaps: Dict[int, pd.DataFrame], year: int) -> pd.DataFrame:
    """Features no ano `year`; alvo = INDE(year+1) < 6,2 (Quartzo PEDE 2025). Sem vazamento.

    Exige presença do estudante em `t` e `t+1`, com INDE observado em ambos os anos
    (exclui casos sem avaliação escolar registrada; evasão não observável -> documentado).
    """
    cur, nxt = snaps[year], snaps[year + 1]
    id_col = "student_id" if ("student_id" in cur.columns and "student_id" in nxt.columns) else "ra"
    nxt_inde = nxt[[id_col, "inde"]].rename(columns={"inde": "inde_next"})
    m = cur.merge(nxt_inde, on=id_col, how="inner")
    m = m[m["inde"].notna() & m["inde_next"].notna()].copy()
    m[TARGET_COL] = (m["inde_next"] < INDE_QUARTZO_MAX).astype(int)
    m["pedra_next_quartzo_legacy"] = (m["inde_next"] <= PEDRA_QUARTZO_LEGACY_MAX).astype(int)
    return m.reset_index(drop=True)


def quality_report(df: pd.DataFrame, target: str | None = TARGET_COL) -> dict:
    """Verificações de tipos, nulos, duplicidades, faixas e distribuição do alvo."""
    id_col = "student_id" if "student_id" in df.columns else "ra"
    rep = {
        "n_rows": int(len(df)),
        "duplicated_id": int(df[id_col].duplicated().sum()) if id_col in df.columns else None,
        "non_numeric_features": [
            c for c in FEATURES if c in df.columns and not pd.api.types.is_numeric_dtype(df[c])
        ],
        "null_pct": {
            c: round(float(df[c].isna().mean()) * 100, 1) for c in FEATURES if c in df.columns
        },
        "out_of_range": {
            c: int(((df[c] < RANGES[c][0]) | (df[c] > RANGES[c][1])).sum())
            for c in FEATURES if c in df.columns
        },
    }
    if target and target in df.columns:
        rep["target_rate"] = round(float(df[target].mean()), 4)
        rep["target_counts"] = {int(k): int(v) for k, v in df[target].value_counts().sort_index().items()}
    return rep
