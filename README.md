# Passos Mágicos – MLOps (Datathon Fase 5)

Pipeline de ML reproduzível que sinaliza estudantes que **podem precisar de acompanhamento adicional** no ano seguinte
(INDE do próximo ano < 6,2, pedra Quartzo). As previsões são **sinais de apoio à investigação pedagógica**, nunca decisões
sobre um estudante nem substitutos da avaliação humana.

## Problema
| Item | Definição |
|---|---|
| Unidade / momento | estudante-ano; previsão no fim do ano *t* com indicadores de *t* |
| Alvo | `INDE(t+1) < 6,2` (prevalência ~13–14%) |
| Validação | temporal: treino 2022→2023 (CV agrupado por RA), teste 2023→2024 |
| 2025 | RA não vinculável aos anos anteriores → só inferência e monitoramento de drift |
| Por que não `Atingiu PV`? | só existe em 2022 e equivale a `IPV ≥ ~8,4` (determinístico) |

## Resultado (holdout 2023→2024) – ver `docs/model_card.md`
| Modelo | ROC-AUC | PR-AUC | Recall |
|---|---|---|---|
| Baseline prior | 0,50 | 0,14 | 1,00 (flag em todos) |
| Baseline logreg só IDA | 0,72 | 0,34 | 0,74 |
| **Candidato logreg (promovido)** | 0,78 | 0,42 | 0,66 |
| Random forest | 0,81 | 0,44 | 0,61 |
| Hist-GB | 0,79 | 0,42 | 0,60 |

Quality gate (definido antes do treino, `src/config.py`): ROC-AUC ≥ 0,70, PR-AUC ≥ 1,5×prevalência, PR-AUC ≥ baseline+0,02, recall ≥ 0,60 → **aprovado**.
Histórico honesto (primeira tentativa reprovada, mudança de problema, ajuste do recall-alvo do limiar): `docs/model_card.md`.

## Estrutura
```
src/        config, data, features, validation, model_wrapper, train, predict, client, monitoring
tests/      validação de entrada, alvo sem vazamento, limiar, quality gate
docs/       architecture.md, model_card.md, monitoring_plan.md
notebooks/  01_data_quality_and_features, 02_train_and_evaluate, 03_register_and_inference (Databricks)
```

## Executar localmente
```
pip install -r requirements.txt
# base em data/raw/ ou DATA_PATH=<caminho do xlsx>  (https://github.com/FIAP/Pos_Tech_DTAT/tree/main/Fase%205/Datathon)
python -m src.train        # treina, aplica o gate e registra (MLflow local em mlflow.db, alias champion)
python -m src.predict      # inferência válida + entrada inválida
python -m src.monitoring   # PSI/qualidade 2022 x 2023/24/25
pytest
mlflow ui --backend-store-uri sqlite:///mlflow.db   # inspecionar runs e modelo registrado
```

## Executar na Databricks (Free Edition)
1. Crie a conta em https://www.databricks.com/learn/free-edition e importe este repo como *Git folder*.
2. Suba o xlsx para um Volume e ajuste os widgets `catalog`, `schema`, `data_path`.
3. Rode `notebooks/01…`, `02…`, `03…`. O registro usa Unity Catalog (`MLFLOW_REGISTRY_URI=databricks-uc`).
4. **Limitações a registrar aqui após verificar no seu workspace**: disponibilidade de Unity Catalog, Model Serving e jobs
   (se Serving não existir, use a alternativa `mlflow.pyfunc.load_model` do notebook 03 e não alegue endpoint).
5. Consumo REST: `src/client.py` com `DATABRICKS_HOST`, `DATABRICKS_TOKEN` (secrets/variáveis de ambiente, nunca no repo) e `SERVING_ENDPOINT`.
   Envie números como decimais (ex.: `-1.0`), pois o schema do modelo é `double`.

## Privacidade e segurança
Sem nomes/RA nas features e nos logs; xlsx e PDFs fora do Git; sem tokens no repositório.
