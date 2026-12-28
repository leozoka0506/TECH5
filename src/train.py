"""Treino, comparação baseline x candidatos, quality gate e registro (MLflow).

Uso local:   python -m src.train
Databricks:  MLFLOW_TRACKING_URI=databricks MLFLOW_REGISTRY_URI=databricks-uc
             MODEL_NAME=<catalogo>.<schema>.passos_magicos_risco (ver notebooks/)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from typing import Dict

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src import config as C
from src.data import build_snapshots, build_supervised, load_raw, quality_report
from src.features import make_preprocessor
from src.model_wrapper import RiskModel


# ------------------------------------------------------------------ modelos
def _single(col):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    return ColumnTransformer([(col, SimpleImputer(strategy="median"), [col])])


def build_models() -> Dict[str, dict]:
    """name -> {pipeline, kind}. 'baseline' não é elegível para promoção."""
    rs = C.RANDOM_STATE
    return {
        "baseline_dummy_prior": {"kind": "baseline", "pipe": Pipeline([
            ("m", DummyClassifier(strategy="prior"))])},
        "baseline_logreg_ida": {"kind": "baseline", "pipe": Pipeline([
            ("prep", _single("ida")), ("m", LogisticRegression(class_weight="balanced", max_iter=1000))])},
        "cand_logreg": {"kind": "candidate", "pipe": Pipeline([
            ("prep", make_preprocessor(scale=True)),
            ("m", LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=rs))])},
        "cand_random_forest": {"kind": "candidate", "pipe": Pipeline([
            ("prep", make_preprocessor(scale=False)),
            ("m", RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=10,
                                         class_weight="balanced", random_state=rs, n_jobs=-1))])},
        "cand_hist_gb": {"kind": "candidate", "pipe": Pipeline([
            ("prep", make_preprocessor(scale=False)),
            ("m", HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                                 l2_regularization=1.0, random_state=rs))])},
    }


# ------------------------------------------------------------------ métricas
def pick_threshold(y, p, target_recall: float) -> float:
    """Maior limiar que ainda atinge recall >= target no conjunto (OOF). Falso negativo é
    mais custoso que falso positivo: um aluno em risco não sinalizado perde apoio."""
    for t in np.unique(np.round(p, 6))[::-1]:
        if recall_score(y, (p >= t).astype(int)) >= target_recall:
            return float(t)
    return float(p.min())


def metrics(y, p, thr: float, prefix: str) -> dict:
    yhat = (p >= thr).astype(int)
    return {
        f"{prefix}_roc_auc": float(roc_auc_score(y, p)),
        f"{prefix}_pr_auc": float(average_precision_score(y, p)),
        f"{prefix}_brier": float(brier_score_loss(y, p)),
        f"{prefix}_precision": float(precision_score(y, yhat, zero_division=0)),
        f"{prefix}_recall": float(recall_score(y, yhat)),
        f"{prefix}_f1": float(f1_score(y, yhat)),
        f"{prefix}_prevalence": float(np.mean(y)),
    }


def segment_report(df: pd.DataFrame, y, p, thr: float, min_pos: int = 20) -> dict:
    """Desempenho por segmento só quando há base mínima (>= min_pos positivos)."""
    out = {}
    for col in C.SEGMENT_COLS:
        for val, idx in df.groupby(col).groups.items():
            pos = int(y[df.index.get_indexer(idx)].sum())
            if pos < min_pos:
                out[f"{col}={val}"] = {"n": int(len(idx)), "positives": pos, "note": "base insuficiente"}
                continue
            ii = df.index.get_indexer(idx)
            yh = (p[ii] >= thr).astype(int)
            out[f"{col}={val}"] = {"n": int(len(idx)), "positives": pos,
                                   "recall": float(recall_score(y[ii], yh)),
                                   "precision": float(precision_score(y[ii], yh, zero_division=0)),
                                   "flag_rate": float(yh.mean())}
    return out


def quality_gate(cand: dict, baseline: dict) -> dict:
    """Critérios fixos em config.GATE, avaliados no holdout temporal."""
    g = C.GATE
    checks = {
        "roc_auc": (cand["test_roc_auc"], g["min_roc_auc"], cand["test_roc_auc"] >= g["min_roc_auc"]),
        "pr_auc_lift_vs_prevalence": (cand["test_pr_auc"] / cand["test_prevalence"],
                                      g["min_pr_auc_lift_vs_prevalence"],
                                      cand["test_pr_auc"] / cand["test_prevalence"] >= g["min_pr_auc_lift_vs_prevalence"]),
        "pr_auc_gain_vs_baseline": (cand["test_pr_auc"] - baseline["test_pr_auc"],
                                    g["min_pr_auc_gain_vs_baseline"],
                                    cand["test_pr_auc"] - baseline["test_pr_auc"] >= g["min_pr_auc_gain_vs_baseline"]),
        "recall": (cand["test_recall"], g["min_recall"], cand["test_recall"] >= g["min_recall"]),
    }
    return {"passed": all(v[2] for v in checks.values()),
            "checks": {k: {"value": round(float(v[0]), 4), "required": v[1], "ok": bool(v[2])} for k, v in checks.items()}}


# ------------------------------------------------------------------ mlflow
def setup_mlflow():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    if os.getenv("MLFLOW_REGISTRY_URI"):
        mlflow.set_registry_uri(os.environ["MLFLOW_REGISTRY_URI"])
    mlflow.set_experiment(C.EXPERIMENT_NAME)


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except Exception:
        return "unknown"


def _log_model(model, **kw):
    try:
        return mlflow.pyfunc.log_model(name="model", python_model=model, **kw)
    except TypeError:  # MLflow < 3
        return mlflow.pyfunc.log_model(artifact_path="model", python_model=model, **kw)


def _log_json(obj, name):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, name)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        mlflow.log_artifact(p)


# ------------------------------------------------------------------ pipeline
def run(data_path: str | None = None, register: bool = True) -> dict:
    setup_mlflow()
    snaps = build_snapshots(load_raw(data_path))
    train = pd.concat([build_supervised(snaps, y) for y in C.TRAIN_YEARS], ignore_index=True)
    test = pd.concat([build_supervised(snaps, y) for y in C.TEST_YEARS], ignore_index=True)
    Xtr, ytr, gtr = train[C.FEATURES], train[C.TARGET_COL].values, train["ra"].values
    Xte, yte = test[C.FEATURES], test[C.TARGET_COL].values

    results: Dict[str, dict] = {}
    run_ids: Dict[str, str] = {}
    with mlflow.start_run(run_name="treino_e_gate") as parent:
        mlflow.set_tags({"git_commit": _git_commit(), "target": "INDE(t+1) < 6.2 (Quartzo)",
                         "validation": "temporal: treino 2022->2023, teste 2023->2024"})
        _log_json({"train": quality_report(train), "test": quality_report(test)}, "data_quality.json")
        mlflow.log_params({"train_years": C.TRAIN_YEARS, "test_years": C.TEST_YEARS,
                           "n_train": len(train), "n_test": len(test), "features": ",".join(C.FEATURES),
                           "target_recall": C.TARGET_RECALL, "gate": json.dumps(C.GATE)})

        for name, spec in build_models().items():
            with mlflow.start_run(run_name=name, nested=True) as child:
                pipe = spec["pipe"]
                oof = cross_val_predict(clone(pipe), Xtr, ytr, groups=gtr, method="predict_proba",
                                        cv=GroupKFold(n_splits=C.CV_SPLITS))[:, 1]
                thr = pick_threshold(ytr, oof, C.TARGET_RECALL)
                pipe.fit(Xtr, ytr)
                pte = pipe.predict_proba(Xte)[:, 1]
                m = {**metrics(ytr, oof, thr, "cv"), **metrics(yte, pte, thr, "test"), "threshold": thr}
                mlflow.log_params({"kind": spec["kind"], **{k: str(v) for k, v in pipe[-1].get_params().items()}})
                mlflow.log_metrics(m)
                seg = segment_report(test, yte, pte, thr)
                _log_json(seg, "segment_report.json")
                if spec["kind"] == "candidate":
                    _log_model(RiskModel(pipe, thr), signature=infer_signature(
                        Xte.head(5).astype(float), RiskModel(pipe, thr).predict(None, Xte.head(5))),
                        input_example=Xte.head(3).astype(float), code_paths=["src"])
                results[name] = {**m, "kind": spec["kind"], "segments": seg}
                run_ids[name] = child.info.run_id

        # seleção por CV (nunca pelo teste) entre os candidatos
        cands = {k: v for k, v in results.items() if v["kind"] == "candidate"}
        best = max(cands, key=lambda k: cands[k]["cv_pr_auc"])
        base_name = "baseline_logreg_ida"
        gate = quality_gate(results[best], results[base_name])
        summary = {"selected": best, "selected_run_id": run_ids[best], "gate": gate,
                   "metrics": {k: {m: round(x, 4) for m, x in v.items() if isinstance(x, float)}
                               for k, v in results.items()}}
        mlflow.set_tags({"selected_model": best, "selected_run_id": run_ids[best],
                         "quality_gate": "PASSED" if gate["passed"] else "REJECTED"})
        _log_json(summary, "gate_summary.json")

        if gate["passed"] and register:
            client = mlflow.MlflowClient()
            uri = f"runs:/{run_ids[best]}/model"
            try:
                mv = mlflow.register_model(uri, C.MODEL_NAME)
            except Exception:  # MLflow 3: modelos logados têm URI próprio
                logged = client.search_logged_models(experiment_ids=[parent.info.experiment_id],
                                                     filter_string=f"source_run_id = '{run_ids[best]}'")
                mv = mlflow.register_model(f"models:/{logged[0].model_id}", C.MODEL_NAME)
            client.set_registered_model_alias(C.MODEL_NAME, C.MODEL_ALIAS, mv.version)
            client.set_model_version_tag(C.MODEL_NAME, mv.version, "source_run_id", run_ids[best])
            client.set_model_version_tag(C.MODEL_NAME, mv.version, "quality_gate", "PASSED")
            summary["registered_version"] = mv.version
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--no-register", action="store_true")
    a = ap.parse_args()
    out = run(a.data, register=not a.no_register)
    print(json.dumps(out, ensure_ascii=False, indent=2))


