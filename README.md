# Passos Mágicos — MLOps (Datathon Fase 5)

Pipeline completo e reproduzível de Machine Learning para apoiar a ONG **Passos Mágicos** na identificação antecipada de estudantes da Educação Básica que podem precisar de **acompanhamento adicional** no ano seguinte (`INDE < 6,2`, faixa Quartzo PEDE 2025).

> **Uso responsável:** as previsões são exclusivamente **sinais de apoio à investigação pedagógica**. Nunca devem ser usadas como rótulos definitivos nem substituir a avaliação humana.

## Destaques Técnicos
- **Ponte longitudinal auditada (`2024 → 2025`)**: reconciliação determinística dos RAs renumerados de 2025 (`750` alunos únicos, **100,0% de concordância** em `INDE 2022` e `INDE 2023`), viabilizando **3 safras completas** e holdout temporal futuro 100% intocado.
- **Harmonização metodológica PEDE 2025**: fases 2022–2024 convertidas para a escala oficial de 2025 (PDF p.7, incluindo `Turma 7E → Fase 11 Casa Mágica`), reduzindo o PSI de `fase` de `0,569` para `0,149`.
- **Explicabilidade por estudante**: o wrapper `RiskModel` (`mlflow.pyfunc`) valida entradas (`InputValidationError` / `HTTP 400`), devolve probabilidade calibrada, faixa (`Baixo`, `Atenção`, `Prioritário`), **top 3 indicadores pedagógicos** e aviso ético.
- **Comparação rigorosa**: 3 baselines (`Dummy Prior`, `LogReg só IDA`, `LogReg só INDE`) vs. 3 candidatos (`LogReg L2`, `Random Forest`, `HistGradientBoosting`), gráficos automáticos, calibração, análise de erros e auditoria de equidade por segmento.

## Resultados no Holdout Temporal Futuro (`2024 → 2025`, $n=750$)
| Modelo | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Brier | Recall | Precisão | F1 |
|---|---|---|---|---|---|---|---|
| Baseline: Dummy Prior | 0,117 | 0,500 | 0,171 | 0,143 | 1,000 | 0,171 | 0,292 |
| Baseline: Só IDA | 0,306 | 0,765 | 0,367 | 0,127 | 0,813 | 0,298 | 0,436 |
| Baseline: Só INDE | 0,427 | 0,870 | 0,570 | 0,111 | 0,734 | 0,495 | 0,591 |
| **Candidato: LogReg L2 (`@champion`)** | **0,458** | **0,876** | **0,601** | **0,109** | **0,711** | **0,535** | **0,611** |
| Candidato: Random Forest | 0,423 | 0,850 | 0,535 | 0,111 | 0,805 | 0,460 | 0,585 |
| Candidato: HistGradientBoosting | 0,414 | 0,858 | 0,532 | 0,110 | 0,719 | 0,489 | 0,582 |

**Quality Gate** (definido em `src/config.py`, pré-treino): **APROVADO nos 6 critérios** (`ROC-AUC ≥ 0,75`, `PR-AUC lift ≥ 1,5×`, `PR-AUC ≥ IDA+0,05`, `PR-AUC ≥ INDE+0,01`, `Recall ≥ 0,60`, `Brier ≤ 0,15`).
Detalhes completos: [`docs/model_card.md`](docs/model_card.md) e [`docs/relatorio_tecnico_apresentacao.pdf`](docs/relatorio_tecnico_apresentacao.pdf).

## Estrutura do Repositório
```text
├── README.md
├── requirements.txt
├── ENTREGA_DATATHON.txt                 # Checklist dos 10 entregáveis obrigatórios
├── app/
│   └── streamlit_app.py                 # Interface leve de consumo pedagógico
├── notebooks/                           # Pipeline Databricks (Medallion + MLOps)
│   ├── 01_data_quality_and_features.py
│   ├── 02_train_and_evaluate.py
│   ├── 03_register_and_inference.py
│   └── 04_monitoring_and_governance.py
├── src/
│   ├── config.py                        # Alvo, features, faixas e Quality Gate
│   ├── data.py                          # Ingestão, sanitização, harmonização e ponte 24->25
│   ├── features.py                      # Engenharia de domínio dentro do Pipeline
│   ├── validation.py                    # Validação de schema, tipos e faixas
│   ├── model_wrapper.py                 # PyFunc explicável (@champion)
│   ├── train.py                         # Treino, gráficos, erros, gate e MLflow
│   ├── predict.py                       # Inferência em lote e validação
│   ├── client.py                        # Cliente REST (Databricks / MLflow Serving) + local
│   ├── monitoring.py                    # PSI de features e drift de predições
│   └── generate_report.py               # Gerador do relatório técnico em PDF (10 slides)
├── tests/                               # Suíte pytest (dados, leakage, wrapper, REST, sintaxe)
└── docs/
    ├── architecture.md
    ├── model_card.md
    ├── monitoring_plan.md
    ├── guia_databricks_e_video.md       # Passo a passo Free Edition + roteiro de 5 min
    ├── relatorio_tecnico_apresentacao.pdf
    ├── latest_metrics.json
    └── figures/                         # Curvas ROC/PR, calibração, matriz/erros, importância
```

## Como Executar Localmente
```bash
pip install -r requirements.txt
# Baixe a base em https://github.com/FIAP/Pos_Tech_DTAT/tree/main/Fase%205/Datathon
# e coloque em data/raw/ (ou defina DATA_PATH)

python -m src.train              # treina, gera gráficos, valida gate e registra @champion
python -m src.generate_report    # gera docs/relatorio_tecnico_apresentacao.pdf
python -m src.predict            # inferência na safra 2025 + teste inválido (ieg=15.0)
python -m src.client --mode local
python -m src.monitoring         # PSI pós-harmonização e drift das predições
pytest                           # executa todos os testes automatizados

# Interface web opcional:
pip install streamlit
streamlit run app/streamlit_app.py

# UI do MLflow local:
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Como Executar no Databricks (Free Edition)
Siga o guia completo em [`docs/guia_databricks_e_video.md`](docs/guia_databricks_e_video.md):
1. Importe este repositório como **Git folder**.
2. Suba o `.xlsx` para `/Volumes/workspace/passos_magicos/raw/`.
3. Execute os notebooks `01` → `02` → `03` → `04`.
4. **Limitações do ambiente**: documente aqui após a execução no seu workspace se Unity Catalog e Serverless Model Serving estiverem habilitados ou se foi utilizada a alternativa oficial em lote (`mlflow.pyfunc.load_model("@champion")`).

## Segurança e Privacidade
Nenhum token, senha, chave, dado pessoal identificável (`Nome`, `RA`), PDF do enunciado ou planilha `.xlsx` é versionado neste repositório.
