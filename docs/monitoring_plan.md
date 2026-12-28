# Plano de monitoramento e governança

## Métricas operacionais (logadas por `src/predict.py` em `predictions_log.csv` / tabela Delta no Databricks)
Volume de requisições, taxa de erros 4xx (entradas inválidas), latência (Model Serving), taxa de `risk_flag`, distribuição de `risk_probability`.

## Qualidade e drift (`python -m src.monitoring`)
- **PSI** por feature entre a base de treino (2022) e cada lote novo: `<0,10` ok; `0,10–0,25` atenção; `≥0,25` alerta.
- Checagens por lote: nulos por coluna, valores fora de faixa, duplicidade de RA, mudança de estrutura de fases.
- Estado atual (2025 vs 2022): 9 de 14 features em atenção/alerta (ex.: `n_av` PSI 2,26; `fase` 0,57; `ips` 0,48), em parte pela
  reestruturação de fases de 2025 e mudança de escala/coleta do IPS. **Conclusão: a inferência em 2025 deve ser tratada com cautela extra.**

## Degradação de desempenho
O alvo só é observável após o ano seguinte. A cada fechamento de ano: calcular recall/precisão/PR-AUC do ano anterior com o INDE real
e comparar com o gate. Reavaliar/retreinar se PR-AUC cair >0,05 vs. teste, se recall < 0,60, ou se ≥3 features em alerta de PSI.

## Governança, privacidade e segurança
- Sem identificadores diretos (nome/RA) nas features nem nos logs de previsão; repositório sem dados pessoais (xlsx fora do Git).
- Tokens/credenciais apenas via secrets do Databricks / variáveis de ambiente; nunca no código.
- Uso restrito a triagem pedagógica com revisão humana; proibido uso isolado para decisões sobre o estudante.
- Segmentos (ex.: gênero) monitorados quando houver base mínima; revisão de viés a cada ciclo.
