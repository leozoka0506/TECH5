"""Treino, comparação (3 baselines x 3 candidatos), análise de erros, gráficos, gate e registro MLflow.

Protocolo zero-leakage:
  - Desenvolvimento: 2022->2023 e 2023->2024 (com GroupKFold por student_id).
    Também reportamos a validação temporal pura: treino 2022->2023 -> validação 2023->2024.
  - Holdout temporal futuro intocado: 2024->2025 (ponte auditada com 100% de concordância em INDE 22/23).
  - Seleção de modelo feita EXCLUSIVAMENTE por cv_pr_auc (nunca pelo teste).
  - Quality gate fixo em src/config.py avaliado no holdout 2024->2025.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src import config as C
from src.data import build_snapshots, build_supervised, load_raw, quality_report
from src.features import make_pipeline_preprocessor
from src.model_wrapper import RiskModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = PROJECT_ROOT / "docs" / "figures"
METRICS_JSON = PROJECT_ROOT / "docs" / "latest_metrics.json"


# ------------------------------------------------------------------ modelos
def _make_logreg(c_val: float, max_iter: int = 2000, random_state: int | None = None) -> LogisticRegression:
    """Compatível com sklearn < 1.10 (C) e >= 1.10 (alpha=1/C) sem FutureWarning."""
    params = inspect.signature(LogisticRegression).parameters
    kw: dict = {"max_iter": max_iter}
    if random_state is not None:
        kw["random_state"] = random_state
    if "alpha" in params:
        kw["alpha"] = 1.0 / c_val
    else:
        kw["C"] = c_val
    return LogisticRegression(**kw)


def _single(col: str) -> ColumnTransformer:
    return ColumnTransformer([(col, SimpleImputer(strategy="median"), [col])], remainder="drop")


def build_models() -> Dict[str, dict]:
    """3 baselines (não elegíveis para promoção) x 3 candidatos."""
    rs = C.RANDOM_STATE
    return {
        "baseline_dummy_prior": {
            "kind": "baseline",
            "pipe": Pipeline([("m", DummyClassifier(strategy="prior"))]),
        },
        "baseline_logreg_ida": {
            "kind": "baseline",
            "pipe": Pipeline([("prep", _single("ida")), ("m", _make_logreg(1.0))]),
        },
        "baseline_logreg_inde": {
            "kind": "baseline",
            "pipe": Pipeline([("prep", _single("inde")), ("m", _make_logreg(1.0))]),
        },
        "cand_logreg_l2": {
            "kind": "candidate",
            "pipe": Pipeline([
                ("prep", make_pipeline_preprocessor(scale=True)),
                ("m", _make_logreg(0.08, random_state=rs)),
            ]),
        },
        "cand_random_forest": {
            "kind": "candidate",
            "pipe": Pipeline([
                ("prep", make_pipeline_preprocessor(scale=False)),
                ("m", RandomForestClassifier(
                    n_estimators=400, max_depth=4, min_samples_leaf=12,
                    random_state=rs, n_jobs=-1,
                )),
            ]),
        },
        "cand_hist_gb": {
            "kind": "candidate",
            "pipe": Pipeline([
                ("prep", make_pipeline_preprocessor(scale=False)),
                ("m", HistGradientBoostingClassifier(
                    max_depth=2, learning_rate=0.04, max_iter=120,
                    min_samples_leaf=20, l2_regularization=5.0, random_state=rs,
                )),
            ]),
        },
    }


# ------------------------------------------------------------------ métricas & análise
def pick_threshold(y: np.ndarray, p: np.ndarray, target_recall: float) -> float:
    """Maior limiar que atinge recall >= target_recall no OOF de desenvolvimento."""
    for t in np.unique(np.round(p, 6))[::-1]:
        if recall_score(y, (p >= t).astype(int), zero_division=0) >= target_recall:
            return float(t)
    return float(np.min(p))


def compute_metrics(y: np.ndarray, p: np.ndarray, thr: float, prefix: str) -> dict[str, float]:
    yhat = (p >= thr).astype(int)
    return {
        f"{prefix}_roc_auc": float(roc_auc_score(y, p)),
        f"{prefix}_pr_auc": float(average_precision_score(y, p)),
        f"{prefix}_brier": float(brier_score_loss(y, p)),
        f"{prefix}_precision": float(precision_score(y, yhat, zero_division=0)),
        f"{prefix}_recall": float(recall_score(y, yhat, zero_division=0)),
        f"{prefix}_f1": float(f1_score(y, yhat, zero_division=0)),
        f"{prefix}_prevalence": float(np.mean(y)),
        f"{prefix}_flag_rate": float(np.mean(yhat)),
    }


def segment_report(df: pd.DataFrame, y: np.ndarray, p: np.ndarray, thr: float, min_pos: int = 15) -> dict:
    """Desempenho por segmento (auditoria de equidade) somente onde há base mínima."""
    out: dict = {}
    for col in C.SEGMENT_COLS:
        if col not in df.columns:
            continue
        for val, grp_idx in df.groupby(col, dropna=False).groups.items():
            ii = df.index.get_indexer(grp_idx)
            yi = y[ii]
            pos = int(yi.sum())
            key = f"{col}={val}"
            if pos < min_pos:
                out[key] = {"n": int(len(ii)), "positives": pos, "note": "base insuficiente"}
                continue
            yh = (p[ii] >= thr).astype(int)
            out[key] = {
                "n": int(len(ii)),
                "positives": pos,
                "roc_auc": round(float(roc_auc_score(yi, p[ii])), 4) if len(np.unique(yi)) > 1 else None,
                "pr_auc": round(float(average_precision_score(yi, p[ii])), 4),
                "recall": round(float(recall_score(yi, yh, zero_division=0)), 4),
                "precision": round(float(precision_score(yi, yh, zero_division=0)), 4),
                "flag_rate": round(float(yh.mean()), 4),
            }
    return out


def error_analysis(df: pd.DataFrame, y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    """Analisa TP, FP, TN e FN no holdout, incluindo recuperação limítrofe dos FPs."""
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat).ravel()
    tmp = df.copy().reset_index(drop=True)
    tmp["y_true"] = y
    tmp["y_pred"] = yhat
    tmp["proba"] = p

    def _med(sub: pd.DataFrame) -> dict:
        if sub.empty:
            return {}
        cols = [c for c in ["inde", "inde_next", "ida", "ieg", "iaa", "ips", "ipv", "defasagem"] if c in sub.columns]
        return {c: round(float(sub[c].median()), 3) for c in cols}

    fp_df = tmp[(tmp["y_true"] == 0) & (tmp["y_pred"] == 1)]
    fn_df = tmp[(tmp["y_true"] == 1) & (tmp["y_pred"] == 0)]
    tp_df = tmp[(tmp["y_true"] == 1) & (tmp["y_pred"] == 1)]
    borderline_fp = int(((fp_df["inde_next"] >= C.INDE_QUARTZO_MAX) & (fp_df["inde_next"] < 6.8)).sum()) if "inde_next" in fp_df.columns else 0
    return {
        "counts": {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)},
        "borderline_fp_6_2_to_6_8": borderline_fp,
        "borderline_fp_share": round(borderline_fp / max(len(fp_df), 1), 4),
        "medians_tp": _med(tp_df),
        "medians_fp": _med(fp_df),
        "medians_fn": _med(fn_df),
    }


def quality_gate(cand: dict, baseline_ida: dict, baseline_inde: dict | None = None) -> dict:
    """Critérios fixos de src/config.py avaliados no holdout temporal futuro (2024->2025)."""
    g = C.GATE
    prev = cand["test_prevalence"]
    checks = {
        "roc_auc": (cand["test_roc_auc"], g["min_roc_auc"], cand["test_roc_auc"] >= g["min_roc_auc"]),
        "pr_auc_lift_vs_prevalence": (
            cand["test_pr_auc"] / prev,
            g["min_pr_auc_lift_vs_prevalence"],
            cand["test_pr_auc"] / prev >= g["min_pr_auc_lift_vs_prevalence"],
        ),
        "pr_auc_gain_vs_ida_baseline": (
            cand["test_pr_auc"] - baseline_ida["test_pr_auc"],
            g["min_pr_auc_gain_vs_ida_baseline"],
            cand["test_pr_auc"] - baseline_ida["test_pr_auc"] >= g["min_pr_auc_gain_vs_ida_baseline"],
        ),
        "recall": (cand["test_recall"], g["min_recall"], cand["test_recall"] >= g["min_recall"]),
        "brier": (cand["test_brier"], g["max_brier"], cand["test_brier"] <= g["max_brier"]),
    }
    if baseline_inde is not None:
        gain_inde = cand["test_pr_auc"] - baseline_inde["test_pr_auc"]
        checks["pr_auc_gain_vs_inde_baseline"] = (
            gain_inde,
            g["min_pr_auc_gain_vs_inde_baseline"],
            gain_inde >= g["min_pr_auc_gain_vs_inde_baseline"],
        )
    return {
        "passed": all(v[2] for v in checks.values()),
        "checks": {
            k: {"value": round(float(v[0]), 4), "required": v[1], "ok": bool(v[2])}
            for k, v in checks.items()
        },
    }


# ------------------------------------------------------------------ gráficos
def _extract_feature_importance(pipe: Pipeline) -> pd.Series:
    est = pipe[-1]
    if hasattr(est, "coef_"):
        vals = est.coef_[0]
    elif hasattr(est, "feature_importances_"):
        vals = est.feature_importances_
    else:
        return pd.Series(dtype=float)
    labels = [C.FEATURE_LABELS.get(f, f) for f in C.ALL_MODEL_FEATURES]
    return pd.Series(vals, index=labels).sort_values(key=np.abs, ascending=True)


def generate_figures(
    y_test: np.ndarray,
    preds_test: Dict[str, np.ndarray],
    best_name: str,
    best_pipe: Pipeline,
    best_thr: float,
    test_df: pd.DataFrame,
    out_dir: Path,
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
    saved: list[str] = []

    palette = {
        "cand_logreg_l2": "#1f77b4",
        "cand_random_forest": "#2ca02c",
        "cand_hist_gb": "#9467bd",
        "baseline_logreg_inde": "#ff7f0e",
        "baseline_logreg_ida": "#7f7f7f",
    }
    nice = {
        "cand_logreg_l2": "LogReg L2 (19 feats)",
        "cand_random_forest": "Random Forest",
        "cand_hist_gb": "HistGradientBoosting",
        "baseline_logreg_inde": "Baseline: só INDE",
        "baseline_logreg_ida": "Baseline: só IDA",
    }

    # 1) ROC & PR curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for k, label in nice.items():
        if k not in preds_test:
            continue
        p = preds_test[k]
        fpr, tpr, _ = roc_curve(y_test, p)
        prec, rec, _ = precision_recall_curve(y_test, p)
        lw = 2.6 if k == best_name else 1.5
        ls = "--" if k.startswith("baseline_") else "-"
        axes[0].plot(fpr, tpr, label=f"{label} ({roc_auc_score(y_test, p):.3f})",
                     color=palette[k], lw=lw, linestyle=ls)
        axes[1].plot(rec, prec, label=f"{label} ({average_precision_score(y_test, p):.3f})",
                     color=palette[k], lw=lw, linestyle=ls)
    axes[0].plot([0, 1], [0, 1], "k:", lw=1, alpha=0.6)
    axes[0].set(title="Curva ROC — Holdout 2024→2025", xlabel="Taxa de Falsos Positivos", ylabel="Recall (TPR)")
    axes[0].legend(fontsize=8.5, loc="lower right")
    prev = float(np.mean(y_test))
    axes[1].axhline(prev, color="k", linestyle=":", lw=1, label=f"Prevalência ({prev:.3f})")
    axes[1].set(title="Curva Precision–Recall — Holdout 2024→2025", xlabel="Recall", ylabel="Precisão")
    axes[1].legend(fontsize=8.5, loc="upper right")
    fig.tight_layout()
    p1 = out_dir / "roc_pr_curves.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2) Calibração + distribuição de probabilidades
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    p_best = preds_test[best_name]
    prob_true, prob_pred = calibration_curve(y_test, p_best, n_bins=8, strategy="quantile")
    axes[0].plot([0, 1], [0, 1], "k:", label="Perfeitamente calibrado")
    axes[0].plot(prob_pred, prob_true, "o-", color="#1f77b4", lw=2.2,
                 label=f"{nice.get(best_name, best_name)} (Brier={brier_score_loss(y_test, p_best):.3f})")
    if "baseline_logreg_inde" in preds_test:
        pb = preds_test["baseline_logreg_inde"]
        bt, bp = calibration_curve(y_test, pb, n_bins=8, strategy="quantile")
        axes[0].plot(bp, bt, "s--", color="#ff7f0e", lw=1.5,
                     label=f"Baseline só INDE (Brier={brier_score_loss(y_test, pb):.3f})")
    axes[0].set(title="Curva de Calibração (Confiabilidade)", xlabel="Probabilidade Predita Média",
                ylabel="Frequência Observada de Risco", xlim=(0, 0.85), ylim=(0, 0.85))
    axes[0].legend(fontsize=8.5)
    axes[1].hist(p_best[y_test == 0], bins=20, alpha=0.65, label="Sem risco em t+1 (y=0)", color="#4c78a8")
    axes[1].hist(p_best[y_test == 1], bins=20, alpha=0.75, label="Risco em t+1 (y=1)", color="#e45756")
    axes[1].axvline(best_thr, color="black", linestyle="--", lw=1.8, label=f"Limiar operacional = {best_thr:.3f}")
    axes[1].set(title="Distribuição das Probabilidades Preditas", xlabel="Probabilidade de Risco", ylabel="Nº de Estudantes")
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    p2 = out_dir / "calibration_curve.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3) Matriz de confusão e análise de erros por INDE(t+1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    yhat = (p_best >= best_thr).astype(int)
    cm = confusion_matrix(y_test, yhat)
    im = axes[0].imshow(cm, cmap="Blues")
    axes[0].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Sem Alerta (0)", "Alerta (1)"],
                yticklabels=["Não Risco (0)", "Risco Real (1)"],
                title=f"Matriz de Confusão (limiar={best_thr:.3f})", xlabel="Predição", ylabel="Real (2025)")
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            axes[0].text(j, i, f"{cm[i, j]}", ha="center", va="center", color=color, fontsize=15, fontweight="bold")
    fig.colorbar(im, ax=axes[0], fraction=0.046)

    if "inde_next" in test_df.columns:
        inde_n = test_df["inde_next"].to_numpy()
        labels_err = ["TN\n(Sem alerta,\nOK)", "FP\n(Alerta,\nINDE≥6,2)", "FN\n(Sem alerta,\nINDE<6,2)", "TP\n(Alerta,\nINDE<6,2)"]
        groups = [
            inde_n[(y_test == 0) & (yhat == 0)],
            inde_n[(y_test == 0) & (yhat == 1)],
            inde_n[(y_test == 1) & (yhat == 0)],
            inde_n[(y_test == 1) & (yhat == 1)],
        ]
        bp = axes[1].boxplot(groups, tick_labels=labels_err, patch_artist=True)
        for patch, c in zip(bp["boxes"], ["#6baed6", "#fdbe85", "#fb6a4a", "#31a354"]):
            patch.set_facecolor(c)
        axes[1].axhline(C.INDE_QUARTZO_MAX, color="crimson", linestyle="--", lw=1.4, label="Corte Risco (INDE = 6,2)")
        axes[1].set(title="INDE Real em 2025 por Tipo de Erro/Acerto", ylabel="INDE em t+1 (2025)")
        axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    p3 = out_dir / "confusion_and_errors.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    # 4) Importância / coeficientes padronizados
    imp = _extract_feature_importance(best_pipe)
    if not imp.empty:
        fig, ax = plt.subplots(figsize=(9.5, 6.2))
        colors = ["#d62728" if v > 0 else "#1f77b4" for v in imp.values]
        ax.barh(imp.index, imp.values, color=colors)
        ax.axvline(0, color="black", lw=0.9)
        ax.set(
            title=f"Coeficientes Padronizados — {nice.get(best_name, best_name)}\n"
                  "(Vermelho = aumenta probabilidade de risco; Azul = reduz risco)",
            xlabel="Peso padronizado",
        )
        fig.tight_layout()
        p4 = out_dir / "feature_importance.png"
        fig.savefig(p4, dpi=150)
        plt.close(fig)
        saved.append(str(p4))

    return saved


# ------------------------------------------------------------------ mlflow helpers
def setup_mlflow() -> None:
    default_uri = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", default_uri))
    if os.getenv("MLFLOW_REGISTRY_URI"):
        mlflow.set_registry_uri(os.environ["MLFLOW_REGISTRY_URI"])
    mlflow.set_experiment(C.EXPERIMENT_NAME)


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(PROJECT_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _log_model(model: RiskModel, **kw):
    try:
        return mlflow.pyfunc.log_model(name="model", python_model=model, **kw)
    except TypeError:  # MLflow < 3
        return mlflow.pyfunc.log_model(artifact_path="model", python_model=model, **kw)


def _log_json(obj, name: str) -> None:
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, name)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        mlflow.log_artifact(p)


def _signature_sample(df: pd.DataFrame) -> pd.DataFrame:
    """Inclui NaN em colunas opcionais (ex.: ing, pedra_prev) para schema opcional no MLflow."""
    sig_df = df[C.FEATURES].head(10).astype(float).copy()
    for col in C.FEATURES:
        if col not in C.REQUIRED_NOT_NULL and not sig_df[col].isna().any():
            sig_df.loc[sig_df.index[-1], col] = np.nan
    return sig_df


# ------------------------------------------------------------------ pipeline principal
def run(data_path: str | None = None, register: bool = True, save_docs: bool = True) -> dict:
    setup_mlflow()
    raw = load_raw(data_path)
    snaps, linkage_audit = build_snapshots(raw, basic_edu_only=True)

    train_22 = build_supervised(snaps, 2022)
    val_23 = build_supervised(snaps, 2023)
    dev = pd.concat([train_22, val_23], ignore_index=True)
    test_24 = build_supervised(snaps, 2024)
    score_25 = snaps[C.SCORING_YEAR]

    X_dev, y_dev, g_dev = dev[C.FEATURES], dev[C.TARGET_COL].to_numpy(), dev["student_id"].to_numpy()
    X_t22, y_t22 = train_22[C.FEATURES], train_22[C.TARGET_COL].to_numpy()
    X_v23, y_v23 = val_23[C.FEATURES], val_23[C.TARGET_COL].to_numpy()
    X_te, y_te = test_24[C.FEATURES], test_24[C.TARGET_COL].to_numpy()

    results: Dict[str, dict] = {}
    run_ids: Dict[str, str] = {}
    preds_test: Dict[str, np.ndarray] = {}
    fitted_pipes: Dict[str, Pipeline] = {}
    thresholds: Dict[str, float] = {}

    src_code_path = str(PROJECT_ROOT / "src")
    sig_X = _signature_sample(test_24)

    with mlflow.start_run(run_name="treino_avaliacao_e_gate") as parent:
        mlflow.set_tags({
            "git_commit": _git_commit(),
            "target": f"INDE(t+1) < {C.INDE_QUARTZO_MAX} (Quartzo PEDE 2025)",
            "population": "Educação Básica (Alfa a Fase 10 + Casa Mágica)",
            "validation": "dev=2022->2023 + 2023->2024 (GroupKFold); holdout=2024->2025",
        })
        dq = {
            "linkage_2024_2025": linkage_audit,
            "train_2022_2023": quality_report(train_22),
            "val_2023_2024": quality_report(val_23),
            "dev_combined": quality_report(dev),
            "test_2024_2025": quality_report(test_24),
            "scoring_2025": quality_report(score_25, target=None),
        }
        _log_json(dq, "data_quality.json")
        mlflow.log_params({
            "dev_years": str(C.DEV_YEARS),
            "test_years": str(C.TEST_YEARS),
            "n_train_22": len(train_22),
            "n_val_23": len(val_23),
            "n_dev": len(dev),
            "n_test_24": len(test_24),
            "n_scoring_25": len(score_25),
            "raw_features": ",".join(C.RAW_FEATURES),
            "engineered_features": ",".join(C.ENGINEERED_FEATURES),
            "target_recall_oof": C.TARGET_RECALL,
            "gate": json.dumps(C.GATE),
        })

        for name, spec in build_models().items():
            with mlflow.start_run(run_name=name, nested=True) as child:
                pipe = spec["pipe"]
                # 1) Validação temporal pura (2022->2023 => 2023->2024)
                p_val_pipe = clone(pipe)
                p_val_pipe.fit(X_t22, y_t22)
                p_v23 = p_val_pipe.predict_proba(X_v23)[:, 1]

                # 2) Cross-validation agrupada por estudante no desenvolvimento (define threshold)
                oof = cross_val_predict(
                    clone(pipe), X_dev, y_dev, groups=g_dev,
                    method="predict_proba", cv=GroupKFold(n_splits=C.CV_SPLITS),
                )[:, 1]
                thr = pick_threshold(y_dev, oof, C.TARGET_RECALL)

                # 3) Treino final no dev e avaliação ÚNICA no holdout futuro 2024->2025
                pipe.fit(X_dev, y_dev)
                p_te = pipe.predict_proba(X_te)[:, 1]

                m = {
                    **compute_metrics(y_v23, p_v23, thr, "val23"),
                    **compute_metrics(y_dev, oof, thr, "cv"),
                    **compute_metrics(y_te, p_te, thr, "test"),
                    "threshold": float(thr),
                }
                mlflow.log_params({"kind": spec["kind"], **{k: str(v) for k, v in pipe[-1].get_params().items()}})
                mlflow.log_metrics(m)
                seg = segment_report(test_24, y_te, p_te, thr)
                err = error_analysis(test_24, y_te, p_te, thr)
                _log_json(seg, "segment_report.json")
                _log_json(err, "error_analysis.json")

                if spec["kind"] == "candidate":
                    wrapper = RiskModel(pipe, thr, feature_names=C.ALL_MODEL_FEATURES)
                    sig_out = wrapper.predict(None, sig_X)
                    _log_model(
                        wrapper,
                        signature=infer_signature(sig_X, sig_out),
                        input_example=test_24[C.FEATURES].head(3).astype(float),
                        code_paths=[src_code_path],
                    )

                results[name] = {**m, "kind": spec["kind"], "segments": seg, "errors": err}
                run_ids[name] = child.info.run_id
                preds_test[name] = p_te
                fitted_pipes[name] = pipe
                thresholds[name] = thr

        # Seleção feita EXCLUSIVAMENTE pela métrica de CV em desenvolvimento
        cands = {k: v for k, v in results.items() if v["kind"] == "candidate"}
        best = max(cands, key=lambda k: cands[k]["cv_pr_auc"])
        gate = quality_gate(
            results[best],
            results["baseline_logreg_ida"],
            results["baseline_logreg_inde"],
        )

        # Geração de gráficos
        out_fig_dir = FIG_DIR if save_docs else Path(tempfile.mkdtemp())
        fig_paths = generate_figures(
            y_te, preds_test, best, fitted_pipes[best], thresholds[best], test_24, out_fig_dir
        )
        for fp in fig_paths:
            mlflow.log_artifact(fp, artifact_path="figures")

        summary = {
            "selected": best,
            "selected_run_id": run_ids[best],
            "git_commit": _git_commit(),
            "gate": gate,
            "threshold": round(thresholds[best], 6),
            "linkage_2024_2025": linkage_audit,
            "dataset_sizes": {
                "train_2022_2023": len(train_22),
                "val_2023_2024": len(val_23),
                "dev_combined": len(dev),
                "test_2024_2025": len(test_24),
                "scoring_2025": len(score_25),
            },
            "metrics": {
                k: {mk: round(mv, 4) for mk, mv in v.items() if isinstance(mv, (int, float))}
                for k, v in results.items()
            },
            "segments_selected": results[best]["segments"],
            "errors_selected": results[best]["errors"],
            "data_quality": dq,
        }
        mlflow.set_tags({
            "selected_model": best,
            "selected_run_id": run_ids[best],
            "quality_gate": "PASSED" if gate["passed"] else "REJECTED",
        })
        _log_json(summary, "gate_summary.json")

        if gate["passed"] and register:
            client = mlflow.MlflowClient()
            uri = f"runs:/{run_ids[best]}/model"
            try:
                mv = mlflow.register_model(uri, C.MODEL_NAME)
            except Exception:  # MLflow 3: modelos logados têm URI models:/<model_id>
                logged = client.search_logged_models(
                    experiment_ids=[parent.info.experiment_id],
                    filter_string=f"source_run_id = '{run_ids[best]}'",
                )
                mv = mlflow.register_model(f"models:/{logged[0].model_id}", C.MODEL_NAME)
            client.set_registered_model_alias(C.MODEL_NAME, C.MODEL_ALIAS, mv.version)
            client.set_model_version_tag(C.MODEL_NAME, mv.version, "source_run_id", run_ids[best])
            client.set_model_version_tag(C.MODEL_NAME, mv.version, "quality_gate", "PASSED")
            client.set_model_version_tag(C.MODEL_NAME, mv.version, "threshold", f"{thresholds[best]:.6f}")
            client.set_model_version_tag(C.MODEL_NAME, mv.version, "validation_split", "holdout_2024_2025")
            client.set_model_version_tag(C.MODEL_NAME, mv.version, "git_commit", _git_commit())
            summary["registered_version"] = str(mv.version)

    if save_docs:
        METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)
        with open(METRICS_JSON, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--no-register", action="store_true")
    a = ap.parse_args()
    out = run(a.data, register=not a.no_register)
    print(json.dumps({k: v for k, v in out.items() if k != "data_quality"}, ensure_ascii=False, indent=2))
