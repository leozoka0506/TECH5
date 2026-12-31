# Plano de Monitoramento, Drift e Governança

## 1. Métricas Operacionais
Registradas nas inferências em lote (`gold_predictions_2025` no Delta Lake / `predictions_log.csv` local) e no Model Serving:
- Volume de inferências por execução / dia.
- Taxa de erros `4xx` (`InputValidationError` — colunas ausentes, tipos inválidos ou valores fora de faixa).
- Latência p50/p95 (quando em endpoint REST).
- Distribuição das faixas de atenção (`Baixo` / `Atenção` / `Prioritário`) e taxa de `risk_flag`.

## 2. Qualidade de Dados e Drift Estatístico (`src/monitoring.py` / `notebooks/04_monitoring_and_governance.py`)
Referência: `2022–2023` (Educação Básica, fases harmonizadas para a escala 2025).
Critério PSI: **`< 0,10` ok** | **`0,10–0,25` atenção** | **`≥ 0,25` ALERTA**.

### Diagnóstico Real — Safra 2025 vs. Referência 2022–2023
- **Impacto da harmonização de fases**: antes da harmonização oficial (PDF p.7), `fase` apresentava PSI `0,569` (**ALERTA**). Após harmonizar, caiu para **`0,149` (atenção)** — comprovando que grande parte do drift aparente era apenas renumeração de turmas!
- **4 features em ALERTA (`PSI ≥ 0,25`)**: `n_av` (`2,119`, mudança operacional no número de avaliadores por aluno), `ips` (`0,624`, alteração na dispersão da avaliação psicossocial), `iaa` (`0,297`) e `ipv` (`0,265`).
- **6 features em atenção (`0,10–0,25`)**: `tempo_casa` (`0,159`), `ieg` (`0,154`), `fase` (`0,149`), `defasagem` (`0,131`), `inde` (`0,112`) e `por` (`0,101`).
- **Drift de saída (predições `2024 → 2025`)**: `PSI = 0,170` (atenção), média da probabilidade predita estável (`0,135` → `0,130`), taxa de sinalização estável (`29,3%` → `27,8%`, delta `-1,54 p.p.`).
- **Qualidade 2025 ($n=1.062$)**: `0` duplicados, `0` tipos inválidos, `0` fora de faixa; nulos restritos a `ing` (`55,2%`), `pedra_prev` (`29,0%`, ingressantes) e `mat/por/n_av` (`2,8%`) — todos tratados por imputação dentro do Pipeline.

## 3. Degradação Anual e Gatilhos de Retreinamento
Como o rótulo real só é observado no fechamento do ano seguinte:
1. A cada novo fechamento (ex.: 2026), recalcular `PR-AUC`, `ROC-AUC`, `Recall`, `Brier` e métricas por segmento contra o holdout `2024→2025`.
2. **Acionar reavaliação/retreino** se ocorrer qualquer gatilho:
   - Queda de `PR-AUC > 0,05` vs. holdout de referência;
   - `Recall < 0,60` no ciclo anual;
   - `≥ 3` features em `ALERTA` persistente de PSI (excluindo mudanças de coleta já mitigadas);
   - Alteração metodológica oficial do INDE (como `ITP`/`OE` na Casa Mágica em 2025).

## 4. Governança, Privacidade (LGPD) e Segurança
- **Zero PII**: `Nome`, `RA` e `Data de Nascimento` não entram nas features, nem nos logs de previsão, nem na interface de consumo.
- **Segredos**: credenciais/tokens apenas via Databricks Secrets ou variáveis de ambiente; nunca no repositório nem nos notebooks.
- **Higiene do repositório**: planilha `.xlsx`, PDFs do enunciado, banco `mlflow.db` e `predictions_log.csv` estão no `.gitignore`.
- **Human-in-the-loop**: toda resposta inclui o aviso ético explícito e os 3 indicadores pedagógicos que motivaram o sinal, apoiando a revisão humana.
