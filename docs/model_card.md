# Model Card — Sinal de Apoio Pedagógico (Passos Mágicos)

## 1. Objetivo e Uso Pretendido
Estimativa de probabilidade de um estudante da **Educação Básica** apresentar **`INDE < 6,2` no ano seguinte** (faixa de risco/Quartzo da Figura 3 do documento *PEDE — Pontos importantes 2025*), servindo exclusivamente como **sinal de triagem e apoio à investigação pedagógica**.

> **Uso proibido:** nunca utilizar a saída isoladamente para aprovar/reprovar, conceder/retirar bolsas, desligar ou rotular um estudante. Toda decisão deve ser humana.

## 2. População, Alvo e Protocolo Temporal (Zero Leakage)
- **População-alvo**: estudantes da Educação Básica (Alfa a Fase 10 + Fase 11 Casa Mágica; excluídos Universitários/Fase 8 e Formados/Fase 9 em 2023–2024).
- **Unidade de análise**: estudante-ano. **Momento da previsão**: encerramento do ano *t*, com indicadores observáveis até *t*.
- **Nota sobre o corte do alvo**: usamos `INDE(t+1) < 6,2` (PEDE 2025, Figura 3). A coluna histórica `Pedra` das planilhas usa `≤ 6,0` para Quartzo; ambos são auditados em `src/data.py`.
- **Reconciliação longitudinal 2024 → 2025**: em 2025 os RAs foram renumerados (`RA-1..RA-1062`), mas a aba `PEDE2025` preserva `Data de Nasc`, `Gênero`, `Ano ingresso` e `INDE 22/23/24`. O cruzamento determinístico recuperou **750 alunos únicos** (`99,5%` dos 754 com `INDE 24`), com auditoria cruzada independente de **100,0% de concordância** em `INDE 2023` ($n=499$) e `INDE 2022` ($n=328$).
- **Splits**:
  - **Desenvolvimento**: `2022→2023` ($n=570$) + `2023→2024` ($n=678$) = **$n=1.248$** (prevalência `13,4%`), com `GroupKFold(5)` por `student_id`. Validação temporal pura (`2022→2023` → `2023→2024`) também registrada no MLflow.
  - **Holdout Temporal Futuro (intocado)**: `2024→2025` (**$n=750$**, prevalência `17,1%`).
  - **Safra ativa (produção)**: `2025` (**$n=1.062$**) para geração dos sinais de 2026 e monitoramento de drift.
- **Por que não prever `Atingiu PV`?** A coluna só existe em 2022 e é determinística (`IPV ≥ 8,375`), não constituindo um alvo preditivo defensável.

## 3. Features e Exclusões Éticas/Técnicas
- **Entrada externa (16 doubles)**: `fase` (harmonizada para escala 2025 conforme PDF p.7), `idade`, `tempo_casa`, `defasagem`, `ian`, `ida`, `ieg`, `iaa`, `ips`, `ipv`, `mat`, `por`, `ing`, `n_av`, `inde`, `pedra_prev`.
- **Engenharia interna ao Pipeline (3 features derivadas)**: `min_ind` (menor entre IDA/IEG/IAA/IPS/IPV), `std_ind` (dispersão entre dimensões) e `gap_iaa_ida` (diferença entre autoavaliação e desempenho acadêmico).
- **Excluídas de propósito**: `IPP` (ausente em 2022), `RA` e `Nome` (identificadores diretos / LGPD), `Gênero` e `Instituição` (atributos sensíveis / proxy socioeconômico — usados apenas na auditoria de equidade), `Atingiu PV` e `Indicado` (presentes apenas em 2022).

## 4. Comparativo de Modelos e Decisão do Quality Gate
Seleção de candidato feita **exclusivamente por `cv_pr_auc`** no desenvolvimento. Limiar escolhido **a priori** no OOF de desenvolvimento (`TARGET_RECALL = 0,75`, resultando em `threshold = 0,135`). Sem `class_weight="balanced"` para preservar calibração probabilística real.

| Modelo | CV PR-AUC | Val23 PR-AUC | Test ROC-AUC | Test PR-AUC | Brier | Recall | Precisão | F1 |
|---|---|---|---|---|---|---|---|---|
| Baseline: Dummy Prior | 0,117 | 0,137 | 0,500 | 0,171 | 0,143 | 1,000 | 0,171 | 0,292 |
| Baseline: LogReg só IDA | 0,306 | 0,332 | 0,765 | 0,367 | 0,127 | 0,813 | 0,298 | 0,436 |
| Baseline: LogReg só INDE | 0,427 | 0,513 | 0,870 | 0,570 | 0,111 | 0,734 | 0,495 | 0,591 |
| **Cand: LogReg L2 (promovido)** | **0,458** | 0,463 | **0,876** | **0,601** | **0,109** | **0,711** | **0,535** | **0,611** |
| Cand: Random Forest | 0,423 | 0,472 | 0,850 | 0,535 | 0,111 | 0,805 | 0,460 | 0,585 |
| Cand: HistGradientBoosting | 0,414 | 0,454 | 0,858 | 0,532 | 0,110 | 0,719 | 0,489 | 0,582 |

**Quality Gate (`src/config.py`, holdout `2024→2025`): APROVADO em todos os 6 critérios**
- ROC-AUC: `0,876` (mín. `0,75`)
- PR-AUC lift vs. prevalência: `3,52×` (mín. `1,5×`)
- PR-AUC ganho vs. baseline IDA: `+0,234` (mín. `+0,05`)
- PR-AUC ganho vs. baseline INDE: `+0,031` (mín. `+0,01`)
- Recall: `0,711` (mín. `0,60`)
- Brier Score: `0,109` (máx. `0,15`)

## 5. Custo dos Erros, Análise de Erros e Equidade por Segmento
Em triagem pedagógica, um **falso negativo** (não sinalizar estudante em risco) é mais custoso do que um **falso positivo** (priorizar uma conversa acolhedora com quem acabou ficando acima do corte). Por isso priorizamos recall com probabilidades calibradas.
- **Matriz de confusão (`2024→2025`)**: `TP=91`, `FP=79`, `TN=543`, `FN=37`.
- **FPs benignos**: **30 de 79 FPs (38,0%)** terminaram 2025 na faixa limítrofe Ágata (`6,2 ≤ INDE < 6,8`).
- **Perfil dos FNs**: mediana de `INDE(t) = 7,44` (vs. `6,40` nos TPs) — representam quedas bruscas inesperadas de um ano para o outro.
- **Segmentos com base mínima (≥15 positivos no holdout)**:
  - `genero=F` ($n=406$, pos=`59`): ROC `0,871` | Recall `0,627` | Precisão `0,500`
  - `genero=M` ($n=344$, pos=`69`): ROC `0,876` | Recall `0,783` | Precisão `0,563`
  - `ciclo_fase=Alfa_F1_3` ($n=427$, pos=`95`): ROC `0,876` | Recall `0,684` | Precisão `0,644`
  - `ciclo_fase=Fund2_F4_7` ($n=294$, pos=`32`): ROC `0,891` | Recall `0,813` | Precisão `0,388`
  - `tipo_ingresso=Ingressante` ($n=240$, pos=`38`): ROC `0,866` | Recall `0,684` | Precisão `0,542`
  - `tipo_ingresso=Veterano` ($n=510$, pos=`90`): ROC `0,880` | Recall `0,722` | Precisão `0,533`
  - `ciclo_fase=EM_CasaMagica` ($n=29$, pos=`1`): base insuficiente para métricas estáveis.

> **Nota de equidade**: a diferença de recall entre `M` (`0,783`) e `F` (`0,627`) deve ser monitorada anualmente (gênero não entra no modelo; a diferença decorre da distribuição de indicadores e taxas base).

## 6. Limitações e Transparência
- **Viés de sobrevivência**: somente estudantes presentes em `t` e `t+1` com `INDE` observado entram no treino/teste (evasão não possui motivo registrado na base).
- **Mudança metodológica 2025**: Fase 11 (Casa Mágica) introduz novos indicadores (`ITP`, `OE`) e altera pesos do `INDE`; a safra 2025 apresenta drift moderado/alto em parte dos indicadores (`docs/monitoring_plan.md`).
- **Correlação ≠ causalidade**: os `top_factors` explicam quais indicadores contribuíram matematicamente para o score do aluno, não causas definitivas nem prescrições pedagógicas.
