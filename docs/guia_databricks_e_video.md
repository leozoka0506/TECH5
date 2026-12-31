# Guia Passo a Passo — Databricks Free Edition & Roteiro do Vídeo (5 min)

## Parte A — Executar e Evidenciar na Databricks Free Edition

1. **Criar / acessar o workspace**: https://www.databricks.com/learn/free-edition
2. **Importar este repositório como Git folder**:
   - Menu lateral: **Workspace** → **Create** → **Git folder**
   - URL: `https://github.com/leozoka0506/TECH5.git`
   - Clique em **Create Git folder**.
3. **Criar Volume e subir a planilha original**:
   - Menu lateral: **Catalog** → `workspace` → **Create schema** → `passos_magicos`
   - Dentro de `passos_magicos`: **Create** → **Volume** → nome `raw`
   - Faça upload de `BASE DE DADOS PEDE - DATATHON.xlsx` para `/Volumes/workspace/passos_magicos/raw/`.
4. **Executar os 4 notebooks na ordem** (eles ficam em `TECH5/notebooks/`):
   - **`01_data_quality_and_features`**: cria tabelas `bronze_pede_*`, `silver_snapshot_*`, `silver_dev_2022_2024`, `silver_test_2024_2025` e valida qualidade + ponte 2024→2025 (750 alunos).
   - **`02_train_and_evaluate`**: treina os 6 modelos, registra runs/gráficos/JSONs no **MLflow Experiments**, aplica o Quality Gate e registra `@champion` no **Unity Catalog** (`workspace.passos_magicos.passos_magicos_risco`) — com fallback automático para Workspace Model Registry se necessário.
   - **`03_register_and_inference`**: tenta publicar o endpoint **Serverless Model Serving** `passos-magicos-risco` e testa entrada válida e inválida (`ieg=15.0`). Caso o Free Edition restrinja Model Serving, registra claramente a limitação e executa a alternativa oficial via `mlflow.pyfunc.load_model`, salvando `gold_predictions_2025`.
   - **`04_monitoring_and_governance`**: calcula PSI pós-harmonização e drift das predições 2024 vs 2025, gravando `gold_drift_monitoring`.
5. **Links e capturas para colar no `ENTREGA_DATATHON.txt`**:
   - URL e print das tabelas no **Catalog Explorer** (Bronze, Silver, Gold).
   - URL e print dos runs e gráficos em **Experiments (MLflow)**.
   - URL e print do modelo registrado `@champion` + aba de **Schema/Signature**.
   - Print do `gate_summary.json` (Quality Gate **PASSED**).
   - URL e print do **Endpoint de Model Serving** (ou print da limitação + execução `@champion` em lote se Serving não existir no Free Edition).
   - Print do notebook `04` com a tabela `gold_drift_monitoring`.

> **Atenção:** nunca inclua tokens, senhas ou chaves no TXT, nos prints ou no vídeo.

---

## Parte B — Roteiro Cronometrado do Vídeo Demonstrativo (máx. 5:00)

| Tempo | O que mostrar na tela | O que falar (objetivo e direto) |
|---|---|---|
| **0:00 – 0:40** | Slide 1–2 de `docs/relatorio_tecnico_apresentacao.pdf` | Contexto da ONG Passos Mágicos, alvo defensável (`INDE(t+1) < 6,2`), por que não usamos `Atingiu PV`, população (Educação Básica) e compromisso ético (sinal de apoio, nunca decisão isolada). |
| **0:40 – 1:35** | Databricks **Notebook 01** + tabelas no Catalog Explorer | Camadas Bronze (colunas sanitizadas) e Silver (harmonização oficial 2025 + ponte auditada 2024→2025 com 750 alunos e 100% de concordância em INDE 22/23) + checagens de qualidade e zero leakage. |
| **1:35 – 2:35** | Databricks **Experiments (MLflow)** + **Notebook 02** | Comparação de 3 baselines (Dummy, IDA, INDE) vs 3 candidatos (LogReg L2, RF, HistGB). Seleção por CV (`GroupKFold`), curvas ROC/PR/calibração logadas no MLflow e aprovação nos **6 critérios do Quality Gate** no holdout futuro `2024→2025` (`ROC=0,876`, `PR=0,601`, `Brier=0,109`). |
| **2:35 – 3:15** | **Catalog Explorer → Modelo `@champion`** | Nome, versão, alias `@champion`, tags de linhagem (`source_run_id`, `quality_gate`, `git_commit`) e assinatura estrita (`16 doubles`, colunas opcionais com `NaN`). |
| **3:15 – 4:15** | **Notebook 03** (e/ou `app/streamlit_app.py`) | Demonstração ao vivo: **1) entrada válida** retornando probabilidade calibrada, faixa (`Baixo/Atenção/Prioritário`), top 3 indicadores pedagógicos e aviso ético; **2) entrada inválida (`ieg=15.0`)** sendo rejeitada (`HTTP 400` / `InputValidationError`). Mencionar com transparência se usou Model Serving REST ou alternativa `@champion` do Free Edition. |
| **4:15 – 5:00** | **Notebook 04** + fechamento no Repositório GitHub | Monitoramento de drift (PSI caiu de `0,57` para `0,15` em `fase` após harmonização; alertas reais em `n_av`/`ips`/`iaa`/`ipv`), privacidade (zero PII), repositório reproduzível com `pytest` e próximos passos para 2026. |
