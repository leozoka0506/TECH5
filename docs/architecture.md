# Arquitetura

```mermaid
flowchart LR
  X[Excel PEDE 2022-2025] --> B[(Delta bronze: pede_raw)]
  B --> S[(Delta silver: snapshots padronizados + qualidade)]
  S --> F[Pares t -> t+1 / alvo INDE t+1 < 6,2]
  F --> T[Treino: baselines + candidatos<br/>CV agrupado + holdout temporal]
  T --> M[(MLflow runs)]
  M --> G{Quality gate}
  G -- aprovado --> R[(Registro de modelo<br/>Unity Catalog / Model Registry<br/>alias champion)]
  G -- reprovado --> X2[Não promove]
  R --> E[Model Serving endpoint<br/>ou inferência em batch/notebook]
  E --> C[Cliente: notebook / script REST]
  E --> L[(Log de previsões)] --> D[Monitoramento: PSI, qualidade, desempenho anual]
```

## Componentes
| Camada | Código | Observação |
|---|---|---|
| Dados | `src/data.py` | padroniza as 4 abas, trata `INCLUIR`, idade corrompida, fase vs turma |
| Features | `src/features.py` | imputação por mediana + indicador de nulo, escala (logreg) dentro do Pipeline (sem vazamento) |
| Validação | `src/validation.py` | tipos, faixas, obrigatórios; usada no treino e dentro do modelo servido |
| Treino/gate | `src/train.py`, `src/config.py` | baselines (prior, IDA) + 3 candidatos; gate fixo |
| Modelo servido | `src/model_wrapper.py` | pyfunc: valida entrada → probabilidade, flag, limiar, aviso |
| Inferência | `src/predict.py`, `src/client.py` | local (registry) e REST (Model Serving) |
| Monitoramento | `src/monitoring.py` | PSI e qualidade |

## Ambientes
Local: MLflow com SQLite (`mlflow.db`). Databricks: `MLFLOW_TRACKING_URI=databricks`, `MLFLOW_REGISTRY_URI=databricks-uc`,
`MODEL_NAME=<catalogo>.<schema>.passos_magicos_risco` (ver `notebooks/`). Se Model Serving não estiver disponível no Free Edition,
usar inferência via `mlflow.pyfunc.load_model` (não alegar endpoint).
