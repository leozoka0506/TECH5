# Passos Mágicos – MLOps (Datathon Fase 5)

Pipeline de ML para sinalizar estudantes que podem precisar de **acompanhamento adicional** no ano seguinte.
As previsões são sinais de apoio à investigação pedagógica, nunca decisões sobre um estudante.

## Problema (resumo)
- **Unidade**: estudante-ano. **Momento da previsão**: fim do ano *t*.
- **Alvo**: `INDE(t+1) < 6,2` (pedra Quartzo) – definido a partir da base e do documento PEDE.
- **Validação temporal**: treino 2022→2023, teste 2023→2024. 2025 não é usado no treino (RA não é vinculável aos anos anteriores); serve para inferência e monitoramento de drift.
- **Por que não "Atingiu PV"?** Só existe em 2022 e equivale a `IPV ≥ ~8,4` (determinístico) – não é um alvo preditivo defensável.

## Estrutura
```
src/        config, data, features, validation, model_wrapper, train
tests/      testes de validação de entrada e de dados/alvo/gate
docs/       (em construção) arquitetura, model card, plano de monitoramento
notebooks/  (em construção) versões para Databricks
```

## Executar localmente
```
pip install -r requirements.txt
# coloque a base em data/raw/ (ou defina DATA_PATH)
python -m src.train          # treina, aplica quality gate e registra se aprovado
pytest
```

## Status
Ver `docs/` conforme evoluir. Credenciais nunca são versionadas (use secrets do Databricks / variáveis de ambiente).
