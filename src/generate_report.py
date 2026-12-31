"""Gera o Relatório Técnico e Apresentação em PDF (Entregável 09) — 10 slides 16:9.

Lê as métricas e figuras reais geradas por `python -m src.train` em `docs/latest_metrics.json`
e `docs/figures/*.png`, produzindo `docs/relatorio_tecnico_apresentacao.pdf`.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = ROOT / "docs" / "latest_metrics.json"
FIG_DIR = ROOT / "docs" / "figures"
OUT_PDF = ROOT / "docs" / "relatorio_tecnico_apresentacao.pdf"

PRIMARY = "#0B2545"
ACCENT = "#1D7874"
WARN = "#C84B31"
MUTED = "#4A5568"
BG_LIGHT = "#F4F7FA"
CARD_BG = "#FFFFFF"


def _new_slide(title: str = "", subtitle: str = "", page_num: int | None = None, dark: bool = False):
    fig = plt.figure(figsize=(13.333, 7.5))
    fig.patch.set_facecolor(PRIMARY if dark else BG_LIGHT)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    if not dark:
        ax.add_patch(plt.Rectangle((0, 0.875), 1, 0.125, facecolor=PRIMARY, edgecolor="none"))
        ax.add_patch(plt.Rectangle((0, 0.868), 1, 0.007, facecolor=ACCENT, edgecolor="none"))
        ax.text(0.04, 0.945, title, color="white", fontsize=19, fontweight="bold", va="center")
        if subtitle:
            ax.text(0.04, 0.902, subtitle, color="#CBD5E1", fontsize=10.5, va="center")
        ax.text(0.04, 0.024, "Pós Tech — Datathon Fase 5 | Passos Mágicos + Databricks MLOps",
                color="#64748B", fontsize=8.2, va="center")
        if page_num is not None:
            ax.text(0.96, 0.024, f"{page_num} / 10", color="#64748B", fontsize=8.5, ha="right", va="center")
    return fig, ax


def _card(ax, x, y, w, h, title="", body="", accent=ACCENT, title_size=11.5, body_size=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.014",
                                facecolor=CARD_BG, edgecolor="#CBD5E1", linewidth=1.0))
    ax.add_patch(plt.Rectangle((x, y + h - 0.010), w, 0.010, facecolor=accent, edgecolor="none"))
    ty = y + h - 0.032
    if title:
        ax.text(x + 0.016, ty, title, color=PRIMARY, fontsize=title_size, fontweight="bold", va="top")
        ty -= 0.042
    if body:
        ax.text(x + 0.016, ty, body, color="#1E293B", fontsize=body_size, va="top", linespacing=1.42)


def _embed_img(fig, path: Path, rect: list[float]):
    if path.exists():
        img = mpimg.imread(str(path))
        iax = fig.add_axes(rect)
        iax.imshow(img)
        iax.axis("off")


def generate(metrics_path: Path = METRICS_PATH, out_pdf: Path = OUT_PDF) -> Path:
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    m = data["metrics"]
    best = data["selected"]
    bm = m[best]
    gate = data["gate"]
    sizes = data["dataset_sizes"]
    link = data["linkage_2024_2025"]
    err = data["errors_selected"]
    segs = data["segments_selected"]
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(str(out_pdf)) as pdf:
        # ---------------- Slide 1: Capa
        fig, ax = _new_slide(dark=True)
        ax.add_patch(plt.Rectangle((0, 0), 0.022, 1, facecolor=ACCENT, edgecolor="none"))
        ax.text(0.08, 0.72, "PÓS TECH — DATATHON FASE 5", color="#64DFDF", fontsize=13, fontweight="bold")
        ax.text(0.08, 0.57, "Case Passos Mágicos\nPipeline Completo de MLOps\nna Plataforma Databricks",
                color="white", fontsize=34, fontweight="bold", linespacing=1.25, va="center")
        ax.text(0.08, 0.34,
                "Sinal de apoio à investigação pedagógica para estudantes em potencial risco de queda\n"
                "(INDE < 6,2 no ano seguinte) — do dado bruto ao deploy, consumo explicável e monitoramento.",
                color="#CBD5E1", fontsize=13, linespacing=1.45, va="center")
        ax.text(0.08, 0.16,
                f"Modelo promovido: {best}  |  ROC-AUC (2024→2025): {bm['test_roc_auc']:.3f}  |  "
                f"PR-AUC: {bm['test_pr_auc']:.3f}  |  Quality Gate: {'APROVADO' if gate['passed'] else 'REPROVADO'}",
                color="#94A3B8", fontsize=10.5, fontweight="bold")
        ax.text(0.08, 0.09, "Repositório: github.com/leozoka0506/TECH5  |  Uso ético: apoio humano, nunca decisão isolada.",
                color="#64748B", fontsize=9.5)
        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- Slide 2: Problema, População e Prevenção de Leakage
        fig, ax = _new_slide(
            "1. Definição do Problema, População e Prevenção de Leakage",
            "Coerência com a metodologia oficial PEDE 2025 e foco em utilidade pedagógica",
            page_num=2,
        )
        _card(ax, 0.04, 0.48, 0.44, 0.34, "Objetivo & Variável-Alvo",
              "• Unidade: estudante-ano | Momento: fim do ano t.\n"
              "• Alvo binário: INDE(t+1) < 6,2 (faixa de risco/Quartzo\n"
              "  da Figura 3 do PEDE 2025).\n"
              "• Por que não 'Atingiu PV'? Existe apenas em 2022 e é\n"
              "  determinístico (equivale a IPV ≥ 8,375).\n"
              "• Corte histórico (Pedra ≤ 6,0) auditado em paralelo.",
              accent=ACCENT)
        _card(ax, 0.52, 0.48, 0.44, 0.34, "População-Alvo & Harmonização 2025",
              "• População: Educação Básica (Alfa–Fase 10 + Fase 11\n"
              "  Casa Mágica). Exclui Universitários (F8) e Formados (F9).\n"
              "• Fases 2022–2024 mapeadas para a escala oficial 2025\n"
              "  (pág. 7 do PDF PEDE 2025; Turma 7E → Fase 11).\n"
              "• Reduz drift artificial causado pela reestruturação.",
              accent="#2B6CB0")
        _card(ax, 0.04, 0.09, 0.92, 0.34, "Controles Estritos contra Vazamento (Data Leakage) e Atributos Sensíveis",
              "• Separação temporal real: apenas indicadores conhecidos até o fim do ano t predizem o INDE do ano t+1.\n"
              "• Variáveis excluídas das features: RA e Nome (identificadores/LGPD), IPP (ausente em 2022), Atingiu PV/Indicado\n"
              "  (somente em 2022), Gênero e Instituição (sensíveis/proxy — usados só na auditoria de equidade por segmento).\n"
              "• Engenharia de domínio (menor indicador, dispersão entre dimensões e gap IAA − IDA), imputação e escala\n"
              "  executados DENTRO do Pipeline scikit-learn, ajustados exclusivamente nos dados de treino.",
              accent=WARN, body_size=9.8)
        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- Slide 3: Arquitetura End-to-End
        fig, ax = _new_slide(
            "2. Arquitetura Técnica End-to-End (Databricks + MLOps)",
            "Ciclo completo reproduzível em camadas Medallion Delta Lake, MLflow, Unity Catalog e Serving",
            page_num=3,
        )
        steps = [
            ("Bronze\n(Delta Lake)", "Abas PEDE 2022–25\nColunas sanitizadas\nbronze_pede_*", "#334155"),
            ("Silver\n(Qualidade)", "Harmonização 2025\nPonte 2024→2025\nsilver_dev / test", "#1E40AF"),
            ("Treino &\nMLflow", "3 Baselines x 3 Cands\nGroupKFold + Holout\nPlots & Artefatos", "#0F766E"),
            ("Quality Gate\n& Registro", "Critérios fixos\nUnity Catalog\nAlias @champion", "#B45309"),
            ("Deploy &\nConsumo", "Model Serving REST\n(ou PyFunc batch)\nApp Streamlit", "#7C3AED"),
            ("Monitoramento\n& Governança", "PSI de features\nDrift de predições\ngold_drift_*", "#BE123C"),
        ]
        xs = [0.035 + i * 0.158 for i in range(6)]
        for i, ((t, b, c), x) in enumerate(zip(steps, xs)):
            ax.add_patch(FancyBboxPatch((x, 0.44), 0.140, 0.34, boxstyle="round,pad=0.008,rounding_size=0.015",
                                        facecolor=CARD_BG, edgecolor=c, linewidth=2.0))
            ax.add_patch(plt.Rectangle((x, 0.67), 0.140, 0.11, facecolor=c, edgecolor="none"))
            ax.text(x + 0.070, 0.725, t, color="white", fontsize=10.2, fontweight="bold", ha="center", va="center")
            ax.text(x + 0.070, 0.56, b, color="#1E293B", fontsize=8.8, ha="center", va="center", linespacing=1.45)
            if i < 5:
                ax.annotate("", xy=(xs[i + 1] - 0.005, 0.61), xytext=(x + 0.145, 0.61),
                            arrowprops=dict(arrowstyle="->", color=PRIMARY, lw=2.2))

        _card(ax, 0.04, 0.09, 0.44, 0.28, "Organização do Código",
              "• src/: config, data, features, validation, model_wrapper,\n"
              "  train, predict, client, monitoring, generate_report\n"
              "• notebooks/: 01_data, 02_train, 03_deploy, 04_monitor\n"
              "• app/: streamlit_app.py (interface de apoio pedagógico)\n"
              "• tests/: pytest cobrindo dados, leakage, wrapper e REST",
              accent=PRIMARY)
        _card(ax, 0.52, 0.09, 0.44, 0.28, "Compatibilidade Free Edition",
              "• Registro prioriza Unity Catalog (databricks-uc) com\n"
              "  fallback limpo para Workspace Model Registry.\n"
              "• Deploy tenta Serverless Model Serving (scale-to-zero);\n"
              "  se indisponível, executa alternativa oficial via\n"
              "  mlflow.pyfunc.load_model e grava tabela Gold Delta.",
              accent=ACCENT)
        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- Slide 4: Qualidade de Dados e Ponte 2024->2025
        fig, ax = _new_slide(
            "3. Qualidade de Dados e Ponte Longitudinal Auditada (2022–2025)",
            "Saneamento das inconsistências reais da planilha e recuperação de 750 alunos entre 2024 e 2025",
            page_num=4,
        )
        _card(ax, 0.04, 0.50, 0.45, 0.32, "Inconsistências Encontradas & Tratadas",
              "• 2023: coluna 'Idade' corrompida (datas 1900-01-XX) →\n"
              "  recalculada via Data de Nascimento.\n"
              "• 2024/2025: 'Fase' traz turma (ex.: '7E', '4M', '11A') →\n"
              "  extraída e harmonizada para a escala oficial 2025.\n"
              "• 2024: texto 'INCLUIR' em INDE → convertido para nulo.\n"
              "• Valores limítrofes (IPV = 10,01) → clip em [0, 10].\n"
              "• Deduplicação ativa por student_id + tipos float64.",
              accent=WARN)
        _card(ax, 0.51, 0.50, 0.45, 0.32, "Descoberta-Chave: Ponte 2024 → 2025",
              f"• Em 2025 o RA foi renumerado (RA-1..RA-1062), mas os\n"
              f"  históricos INDE 22/23/24 permanecem na aba.\n"
              f"• Cruzamento (Data Nasc + Gênero + Ano Ingresso +\n"
              f"  INDE 24 tol=1e-3): {link['n_matched_unique']} alunos únicos.\n"
              f"• Auditoria cruzada independente:\n"
              f"  - INDE 2023: {(link['inde23_agreement_rate'] or 0)*100:.1f}% idêntico (n={link['inde23_audit_n']})\n"
              f"  - INDE 2022: {(link['inde22_agreement_rate'] or 0)*100:.1f}% idêntico (n={link['inde22_audit_n']})",
              accent=ACCENT)

        tbl_data = [
            ["Safra / Split", "Papel no Pipeline", "Nº Linhas", "Duplicados", "Prevalência Risco"],
            ["2022 → 2023", "Desenvolvimento (Treino base)", str(sizes["train_2022_2023"]), "0",
             f"{data['data_quality']['train_2022_2023']['target_rate']*100:.1f}%"],
            ["2023 → 2024", "Desenvolvimento (Validação temporal)", str(sizes["val_2023_2024"]), "0",
             f"{data['data_quality']['val_2023_2024']['target_rate']*100:.1f}%"],
            ["2022–2024 (Dev)", "GroupKFold OOF + Treino final", str(sizes["dev_combined"]), "0",
             f"{data['data_quality']['dev_combined']['target_rate']*100:.1f}%"],
            ["2024 → 2025", "Holdout Temporal Futuro (Gate)", str(sizes["test_2024_2025"]), "0",
             f"{data['data_quality']['test_2024_2025']['target_rate']*100:.1f}%"],
            ["Safra 2025", "Produção (inferência 2026 & drift)", str(sizes["scoring_2025"]), "0", "— (futuro)"],
        ]
        tax = fig.add_axes([0.04, 0.09, 0.92, 0.34])
        tax.axis("off")
        tbl = tax.table(cellText=tbl_data, loc="center", cellLoc="center",
                        colWidths=[0.18, 0.34, 0.14, 0.14, 0.20])
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9.5)
        tbl.scale(1, 1.9)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_edgecolor("#CBD5E1")
            if r == 0:
                cell.set_facecolor(PRIMARY)
                cell.get_text().set_color("white")
                cell.get_text().set_fontweight("bold")
            elif r == 4:
                cell.set_facecolor("#E6FFFA")
                cell.get_text().set_fontweight("bold")
            else:
                cell.set_facecolor("white" if r % 2 else "#F8FAFC")
        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- Slide 5: Baselines vs Candidatos
        fig, ax = _new_slide(
            "4. Modelagem: Baselines vs. Candidatos e Seleção sem Vazamento",
            "Seleção exclusiva por PR-AUC em GroupKFold (Desenvolvimento); teste futuro 2024→2025 intocado",
            page_num=5,
        )
        rows = [["Modelo", "CV PR-AUC", "Val23 PR", "Test ROC", "Test PR", "Brier", "Recall", "Precisão", "F1"]]
        order = [
            "baseline_dummy_prior",
            "baseline_logreg_ida",
            "baseline_logreg_inde",
            "cand_logreg_l2",
            "cand_random_forest",
            "cand_hist_gb",
        ]
        labels_nice = {
            "baseline_dummy_prior": "Baseline: Dummy Prior",
            "baseline_logreg_ida": "Baseline: Só IDA",
            "baseline_logreg_inde": "Baseline: Só INDE",
            "cand_logreg_l2": "Cand: LogReg L2 (★)",
            "cand_random_forest": "Cand: Random Forest",
            "cand_hist_gb": "Cand: HistGradientBoosting",
        }
        for k in order:
            if k not in m:
                continue
            r = m[k]
            rows.append([
                labels_nice.get(k, k) if k == best else labels_nice.get(k, k).replace(" (★)", ""),
                f"{r['cv_pr_auc']:.3f}", f"{r['val23_pr_auc']:.3f}",
                f"{r['test_roc_auc']:.3f}", f"{r['test_pr_auc']:.3f}",
                f"{r['test_brier']:.3f}", f"{r['test_recall']:.3f}",
                f"{r['test_precision']:.3f}", f"{r['test_f1']:.3f}",
            ])
        tax = fig.add_axes([0.035, 0.37, 0.93, 0.44])
        tax.axis("off")
        tbl = tax.table(cellText=rows, loc="center", cellLoc="center",
                        colWidths=[0.24, 0.095, 0.095, 0.095, 0.095, 0.085, 0.095, 0.10, 0.085])
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9.2)
        tbl.scale(1, 2.15)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_edgecolor("#CBD5E1")
            if r == 0:
                cell.set_facecolor(PRIMARY)
                cell.get_text().set_color("white")
                cell.get_text().set_fontweight("bold")
            elif rows[r][0].endswith("(★)"):
                cell.set_facecolor("#DBEAFE")
                cell.get_text().set_fontweight("bold")
            else:
                cell.set_facecolor("white" if r % 2 else "#F8FAFC")

        _card(ax, 0.04, 0.09, 0.92, 0.25, "Por que a Regressão Logística L2 foi selecionada (e supera modelos complexos)?",
              f"• Em bases educacionais pequenas (~1,2k linhas de treino), regularização L2 evita overfitting observado em árvores.\n"
              f"• Sem class_weight='balanced' para preservar calibração probabilística real (Brier = {bm['test_brier']:.3f}).\n"
              f"• Supera o baseline forte 'Só INDE' em PR-AUC (+{bm['test_pr_auc'] - m['baseline_logreg_inde']['test_pr_auc']:.3f}) "
              f"e em ROC-AUC (+{bm['test_roc_auc'] - m['baseline_logreg_inde']['test_roc_auc']:.3f}), além de ser 100% interpretável.\n"
              f"• Limiar operacional ({data['threshold']:.3f}) definido exclusivamente no OOF de desenvolvimento (recall-alvo = 0,75).",
              accent=ACCENT, body_size=9.5)
        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- Slide 6: Curvas ROC, PR e Calibração
        fig, ax = _new_slide(
            "5. Desempenho no Holdout Temporal Futuro (2024 → 2025)",
            "Curvas ROC, Precision–Recall e confiabilidade das probabilidades preditas",
            page_num=6,
        )
        _embed_img(fig, FIG_DIR / "roc_pr_curves.png", [0.03, 0.45, 0.94, 0.39])
        _embed_img(fig, FIG_DIR / "calibration_curve.png", [0.03, 0.06, 0.94, 0.38])
        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- Slide 7: Quality Gate, Erros e Segmentos
        fig, ax = _new_slide(
            "6. Quality Gate, Análise de Erros e Equidade por Segmento",
            f"Decisão automática: {'APROVADO E PROMOVIDO (@champion)' if gate['passed'] else 'REPROVADO'}",
            page_num=7,
        )
        _embed_img(fig, FIG_DIR / "confusion_and_errors.png", [0.03, 0.42, 0.62, 0.42])

        g_lines = []
        for k, v in gate["checks"].items():
            mark = "OK" if v["ok"] else "FALHA"
            op = "≤" if "brier" in k else "≥"
            g_lines.append(f"[{mark}] {k}: {v['value']:.3f} ({op} {v['required']})")
        _card(ax, 0.67, 0.44, 0.29, 0.38, "Checklist Quality Gate", "\n".join(g_lines),
              accent="#16A34A" if gate["passed"] else WARN, body_size=8.6)

        c = err["counts"]
        _card(ax, 0.04, 0.08, 0.44, 0.31, "Análise Pedagógica de Erros (Holdout 2024→2025)",
              f"• TP={c['tp']} | FP={c['fp']} | TN={c['tn']} | FN={c['fn']}\n"
              f"• {err['borderline_fp_6_2_to_6_8']} de {c['fp']} FPs ({err['borderline_fp_share']*100:.1f}%) terminaram 2025\n"
              f"  na faixa limítrofe Ágata (6,2 ≤ INDE < 6,8) — alertas benignos.\n"
              f"• Mediana INDE(t) nos FNs: {err['medians_fn'].get('inde', 0):.2f} vs TPs: {err['medians_tp'].get('inde', 0):.2f}\n"
              f"  (FNs são quedas bruscas inesperadas de um ano para o outro).",
              accent="#2B6CB0", body_size=9.0)

        seg_lines = []
        for sk, sv in segs.items():
            if "recall" in sv:
                seg_lines.append(f"• {sk} (n={sv['n']}, pos={sv['positives']}): Rec={sv['recall']:.2f} | Prec={sv['precision']:.2f}")
            else:
                seg_lines.append(f"• {sk} (n={sv['n']}, pos={sv['positives']}): {sv.get('note', 'n/a')}")
        _card(ax, 0.51, 0.08, 0.45, 0.31, "Auditoria de Equidade por Segmento", "\n".join(seg_lines[:6]),
              accent=ACCENT, body_size=8.6)
        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- Slide 8: Explicabilidade, Deploy e Consumo
        fig, ax = _new_slide(
            "7. Deploy, Explicabilidade Individual e Cliente de Consumo",
            "Cada previsão explica os principais indicadores pedagógicos e reforça revisão humana",
            page_num=8,
        )
        _embed_img(fig, FIG_DIR / "feature_importance.png", [0.03, 0.09, 0.53, 0.74])
        _card(ax, 0.58, 0.48, 0.38, 0.34, "Contrato da API / Wrapper PyFunc",
              "Entrada (16 doubles validados):\n"
              "• fase, idade (obrigatórios); demais opcionais\n"
              "  com validação de faixa e tipo -> HTTP 400.\n\n"
              "Saída estruturada:\n"
              "• risk_probability, risk_flag, threshold\n"
              "• risk_tier: Baixo / Atenção / Prioritário\n"
              "• top_factors: top 3 indicadores do aluno\n"
              "• aviso: alerta ético de apoio humano",
              accent=ACCENT, body_size=9.0)
        _card(ax, 0.58, 0.09, 0.38, 0.35, "Formas de Consumo Demonstradas",
              "• Endpoint REST Databricks Model Serving\n"
              "  (notebook 03 + src/client.py).\n"
              "• Alternativa oficial Free Edition:\n"
              "  mlflow.pyfunc.load_model('@champion')\n"
              "  -> tabela gold_predictions_2025.\n"
              "• Interface leve Streamlit:\n"
              "  app/streamlit_app.py (individual + CSV).\n"
              "• Credenciais somente via env vars/Secrets.",
              accent="#7C3AED", body_size=9.0)
        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- Slide 9: Monitoramento & Governança
        fig, ax = _new_slide(
            "8. Monitoramento Contínuo, Drift (PSI) e Governança (LGPD)",
            "Acompanhamento operacional, estatístico e anual sem exposição de dados pessoais",
            page_num=9,
        )
        _card(ax, 0.04, 0.48, 0.44, 0.34, "Monitoramento Operacional & Drift (PSI)",
              "• Operacional: volume, erros 4xx (entrada inválida),\n"
              "  latência e taxa diária de risk_flag / risk_tier.\n"
              "• Drift de entrada (PSI por feature, ref. 2022–2023):\n"
              "  < 0,10 ok | 0,10–0,25 atenção | ≥ 0,25 ALERTA.\n"
              "• Drift de saída: comparação da distribuição de\n"
              "  risk_probability e flag_rate (2024 vs 2025).\n"
              "• Tabelas Delta: gold_predictions_2025 e\n"
              "  gold_drift_monitoring (notebook 04).",
              accent=ACCENT, body_size=9.2)
        _card(ax, 0.52, 0.48, 0.44, 0.34, "Gatilhos de Reavaliação e Retreino",
              "• Fechamento anual (quando INDE real fica disponível):\n"
              "  - Recalcular PR-AUC, ROC-AUC, Recall e Brier.\n"
              "  - Acionar retreinamento se:\n"
              "    * PR-AUC cair > 0,05 vs holdout;\n"
              "    * Recall cair abaixo de 0,60;\n"
              "    * ≥ 3 features em ALERTA de PSI persistente.\n"
              "• Atenção especial a mudanças metodológicas (como\n"
              "  Casa Mágica / ITP / OE introduzidos em 2025).",
              accent=WARN, body_size=9.2)
        _card(ax, 0.04, 0.09, 0.92, 0.34, "Privacidade, Segurança e Boas Práticas de Engenharia",
              "• Nenhum dado pessoal identificável (Nome, RA ou Data de Nascimento) entra nas features, nos logs de inferência\n"
              "  ou na interface de consumo. A planilha original e os PDFs do enunciado ficam fora do repositório Git.\n"
              "• Nenhuma credencial, token ou senha no código: acesso REST utiliza exclusivamente DATABRICKS_TOKEN / Secrets.\n"
              "• Reprodutibilidade garantida: requirements.txt, seeds fixas, commit registrado como tag no MLflow e suíte pytest.",
              accent=PRIMARY, body_size=9.6)
        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- Slide 10: Uso Responsável, Limitações e Próximos Passos
        fig, ax = _new_slide(
            "9. Uso Responsável, Limitações e Próximos Passos (2026)",
            "Sinal de apoio pedagógico — transparência sobre limites e evolução do produto",
            page_num=10,
        )
        _card(ax, 0.04, 0.46, 0.44, 0.36, "Limitações Conhecidas",
              "• Viés de sobrevivência: só entram alunos observados\n"
              "  em t e t+1 (evasão não possui motivo registrado).\n"
              "• Volume amostral moderado (~128 positivos no teste):\n"
              "  intervalos de confiança ainda relevantes.\n"
              "• Correlação ≠ causalidade: o modelo sinaliza risco,\n"
              "  não diagnostica causa nem prescreve intervenção.\n"
              "• Mudanças metodológicas em 2025 (Casa Mágica,\n"
              "  escala do IPS) exigem cautela na safra ativa.",
              accent=WARN, body_size=9.2)
        _card(ax, 0.52, 0.46, 0.44, 0.36, "Roadmap — Próximos Passos (2026)",
              "• Coletar motivo de desligamento/evasão para incluir\n"
              "  alvo complementar de risco de evasão.\n"
              "• Incorporar IPP, ITP e OE (2023+) assim que houver\n"
              "  histórico suficiente de safras comparáveis.\n"
              "• Integrar feedback dos pedagogos sobre utilidade\n"
              "  dos alertas (human-in-the-loop).\n"
              "• Automatizar retreinamento e monitoramento via\n"
              "  Databricks Workflows / Jobs anuais e CI/CD.",
              accent=ACCENT, body_size=9.2)
        ax.add_patch(FancyBboxPatch((0.04, 0.12), 0.92, 0.25, boxstyle="round,pad=0.01,rounding_size=0.016",
                                    facecolor=PRIMARY, edgecolor=ACCENT, linewidth=2.0))
        ax.text(0.50, 0.275, "Princípio Ético Fundamental", color="#64DFDF",
                fontsize=12.5, fontweight="bold", ha="center", va="center")
        ax.text(0.50, 0.195,
                "As previsões deste sistema existem exclusivamente para apoiar educadores e psicólogos\n"
                "a priorizar escuta e acolhimento. Nunca devem rotular um estudante nem substituir a avaliação humana.",
                color="white", fontsize=12, ha="center", va="center", linespacing=1.45)
        pdf.savefig(fig)
        plt.close(fig)

    return out_pdf


if __name__ == "__main__":
    p = generate()
    print(f"Relatório PDF gerado: {p} ({p.stat().st_size / 1024:.1f} KB)")
