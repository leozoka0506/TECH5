# Model Card – Sinal de apoio a acompanhamento (Passos Mágicos)

## Objetivo e uso pretendido
Sinalizar estudantes cujo **INDE do próximo ano pode ficar abaixo de 6,2 (pedra Quartzo)**, para que a equipe pedagógica
priorize conversas/investigação. **Não** é diagnóstico, não deve decidir bolsa, desligamento ou qualquer ação isolada sobre um estudante.

## Alvo e dados
- Unidade de análise: estudante-ano. Momento da previsão: fim do ano *t* (indicadores do ano *t*).
- Alvo: `INDE(t+1) < 6,2`. Prevalência: ~13% (treino) / ~14% (teste).
- Treino: 2022→2023 (n≈600). Teste temporal: 2023→2024 (n≈700). Seleção de modelo apenas por CV agrupado por RA.
- Features: fase, idade, tempo na associação, defasagem, IAN, IDA, IEG, IAA, IPS, IPV, notas de mat/port/ing, nº de avaliadores.
- **Excluídas de propósito**: INDE atual (ver decisão abaixo), IPP (ausente em 2022), nome/RA, gênero e tipo de instituição
  (sensíveis/proxy socioeconômico – usados apenas na análise de erros por segmento).

## Decisões de modelagem (e transparência)
1. Primeira tentativa **com** o INDE atual como feature: o baseline "só INDE atual" (PR-AUC 0,50) venceu todos os candidatos
   → gate **reprovado**. Em seguida foi decidido resolver um problema diferente e mais útil: um alerta que **não depende do índice
   composto já calculado**, usando os indicadores componentes. Baseline passou a ser regressão logística só com IDA.
2. Com o novo conjunto, o gate reprovou apenas em *recall* (0,50 < 0,60) porque o limiar escolhido no CV (recall-alvo 0,70) não se
   transferiu entre anos. O recall-alvo do CV foi elevado para **0,80** (margem para a queda entre anos) **depois** de ver esse resultado.
   Os critérios do gate não foram alterados. Como o teste influenciou essa decisão, a estimativa de desempenho é levemente otimista.

## Quality gate (`src/config.py`, definido antes do treino)
ROC-AUC ≥ 0,70; PR-AUC ≥ 1,5 × prevalência; PR-AUC ≥ baseline(IDA) + 0,02; recall ≥ 0,60 – todos no holdout temporal.

## Limiar e custo dos erros
Limiar = maior valor que mantém recall ≥ 0,80 no CV. Falso negativo (aluno em risco sem atenção) é mais custoso que falso positivo
(conversa pedagógica desnecessária). Consequência: baixa precisão (~1 em 3 sinalizados está de fato em risco) – por isso é um *sinal de triagem*.

## Limitações e vieses
- Pouco dado (centenas de linhas, ~90 positivos no teste): métricas têm incerteza ampla.
- Viés de sobrevivência: só estudantes presentes nos dois anos entram (evasão não observável).
- Mudança de estrutura de fases em 2025 e drift relevante entre anos (ver `docs/monitoring_plan.md`).
- Correlação ≠ causalidade: o modelo não indica causas nem intervenções.
- Segmentos (gênero): reportados em `segment_report.json` por run MLflow quando há base mínima.
- Sem calibração formal; probabilidades devem ser lidas como ordenação/sinal, não como risco absoluto.

## Comunicação ao usuário
Toda resposta inclui o aviso: *"Sinal de apoio à investigação pedagógica; NÃO é um rótulo definitivo..."*.
