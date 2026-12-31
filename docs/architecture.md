# Arquitetura Técnica End-to-End

```mermaid
flowchart LR
  X[Planilha PEDE 2022–2025] --> B["Delta Bronze\nbronze_pede_2022..2025\n(colunas sanitizadas)"]
  B --> S["Delta Silver\nEducação Básica + Fases harmonizadas 2025\nPonte auditada 2024→2025 (100% INDE 22/23)"]
  S --> D["Divisão Temporal Zero-Leakage\nDev: 2022→2023 + 2023→2024 (GroupKFold)\nHoldout: 2024→2025"]
  D --> T["Treino & Avaliação (MLflow)\n3 Baselines vs. 3 Candidatos\nGráficos + Calibração + Erros + Segmentos"]
  T --> G{Quality Gate fixo}
  G -- Aprovado --> R["Unity Catalog / Model Registry\npassos_magicos_risco @champion\n(assinatura estrita float64)"]
  G -- Reprovado --> X2[Não promove]
  R --> E["Deploy & Consumo\nModel Serving REST (scale-to-zero)\nou PyFunc Registry -> gold_predictions_2025"]
  E --> C["Clientes\nsrc/client.py + app/streamlit_app.py\n(aviso ético + top 3 fatores)"]
  E --> M["Monitoramento (Notebook 04)\nPSI features + drift predições\ngold_drift_monitoring"]
```

## Mapeamento de Módulos
| Camada | Arquivo(s) | Responsabilidade |
|---|---|---|
| Configuração | `src/config.py` | Alvo, população, features, faixas de validação, `TARGET_RECALL` e `GATE` fixo |
| Dados & Qualidade | `src/data.py` | Sanitização Bronze, harmonização 2025 (PDF p.7), ponte longitudinal 2024→2025, `quality_report` |
| Engenharia de Features | `src/features.py` | `PedagogicalFeatureEngineer` (`min_ind`, `std_ind`, `gap_iaa_ida`), imputação e escala dentro do Pipeline |
| Validação de Entrada | `src/validation.py` | Contrato `float64`, colunas obrigatórias, tipos e faixas plausíveis (`InputValidationError`) |
| Wrapper Explicável | `src/model_wrapper.py` | `RiskModel` pyfunc: probabilidade calibrada, `risk_tier`, top 3 indicadores pedagógicos e aviso ético |
| Treino, Gate & Registro | `src/train.py` | 3 baselines vs 3 candidatos, gráficos PNG, análise de erros, auditoria por segmento e registro `@champion` |
| Inferência & Consumo | `src/predict.py`, `src/client.py`, `app/streamlit_app.py` | Batch local/Delta, cliente REST (Databricks / MLflow Serving), interface leve Streamlit |
| Monitoramento | `src/monitoring.py` | PSI pós-harmonização (2022–2023 vs 2024/2025), drift de probabilidades preditas e alertas |
| Relatório Técnico | `src/generate_report.py` | Gera `docs/relatorio_tecnico_apresentacao.pdf` (10 slides 16:9 com dados e gráficos reais) |
| Notebooks Databricks | `notebooks/01..04_*.py` | Pipeline Medallion completo na plataforma Databricks |

## Estratégia de Compatibilidade com Databricks Free Edition
- **Registro**: prioriza **Unity Catalog** (`databricks-uc`); se houver restrição de permissão, registra automaticamente no Workspace Model Registry (`databricks`).
- **Deploy**: tenta criar/atualizar endpoint **Serverless Model Serving** (`scale_to_zero_enabled=True`). Se o workspace Free Edition não disponibilizar Serving, o notebook 03 registra a limitação explicitamente sem alegar endpoint e executa a alternativa oficial via `mlflow.pyfunc.load_model("models:/...@champion")` gravando `gold_predictions_2025` no Delta Lake.
- **Segurança**: nenhum token/credencial no código ou notebooks; chamadas REST leem apenas `DATABRICKS_HOST`, `DATABRICKS_TOKEN` e `SERVING_ENDPOINT` (ou `MLFLOW_SERVING_URL`).
