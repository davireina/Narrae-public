# Análise da anotação

## 1. Leitura das planilhas

| Avaliador | histórias lidas | em blocos completos | marcações |
|---|---|---|---|
| A | 32 | 32 | 46 |
| B | 32 | 32 | 27 |
| C | 32 | 32 | 9 |

Problemas nas planilhas: 9.
- A B3-1: sim_com_marcacoes 1 marcação(ões)
- A B8-3: sem_resposta nem marcação nem "Sim"
- C B1-3: sim_com_marcacoes 1 marcação(ões)
- C B4-1: sim_com_marcacoes 2 marcação(ões)
- C B7-1: sim_com_marcacoes 1 marcação(ões)
- C B7-2: sim_com_marcacoes 1 marcação(ões)
- C B7-4: sim_com_marcacoes 1 marcação(ões)
- C B8-3: sim_com_marcacoes 1 marcação(ões)
- C B8-4: sim_com_marcacoes 2 marcação(ões)

## 2. Concordância

Narrativas com leitura: 48; com duas leituras: 48.

| Medida | valor | IC 95% |
|---|---|---|
| α de Krippendorff, humano × humano | 0,10 | [-0,02; 0,20] |
| κ de Cohen, humano × humano | 0,10 | [-0,01; 0,21] |
| κ de Cohen, juiz × humano | 0,23 | [0,16; 0,29] |

κ juiz × humano por condição (viés do juiz):

| c1i | c1o | c2 | c3 |
|---|---|---|---|
| 0,18 | 0,28 | 0,26 | 0,13 |

- Juiz aceito (κ juiz × humano ≥ κ humano × humano): **sim**
- Medida confiável (κ humano × humano ≥ 0,40): não
- Validação fraca (menos da metade com duas leituras): não
- **Fonte dos testes principais: juiz (40 premissas)**; a outra vai ao lado.

## 3. Violações por narrativa (mediana, n entre parênteses)

| Fonte | c1o | c1i | c2 | c3 |
|---|---|---|---|---|
| humanos | 0,50 (12) | 0,50 (12) | 1,25 (12) | 0,50 (12) |
| juiz | 1,00 (40) | 1,00 (40) | 1,00 (40) | 0,00 (40) |

## 4. H1 e H2 (Wilcoxon unilateral, Holm sobre os dois)

**Humanos**

| Comparação | n | zeros | T+ | T− | p | método | p Holm | rejeita H0 | rank-biserial | HL [IC 95%] |
|---|---|---|---|---|---|---|---|---|---|---|
| H1: c1i − c2 | 12 | 3 | 6,5 | 38,5 | 0,980 | exato | 0,980 | não | -0,71 | -0,75 [-1,50; -0,25] |
| H2: c2 − c3 | 12 | 3 | 40,5 | 4,5 | 0,018 | exato | 0,035 | sim | 0,80 | 0,88 [0,25; 1,50] |

**Juiz**

| Comparação | n | zeros | T+ | T− | p | método | p Holm | rejeita H0 | rank-biserial | HL [IC 95%] |
|---|---|---|---|---|---|---|---|---|---|---|
| H1: c1i − c2 | 40 | 13 | 164,5 | 213,5 | 0,725 | normal | 0,725 | não | -0,13 | 0,00 [-0,50; 0,50] |
| H2: c2 − c3 | 40 | 6 | 482,0 | 113,0 | < 0,001 | normal | 0,001 | sim | 0,62 | 1,00 [0,50; 1,50] |

## 5. Peso dramático (humanos; bilateral, α = 0,05)

| Fonte | c1o | c1i | c2 | c3 |
|---|---|---|---|---|
| peso | 4,50 (12) | 3,50 (12) | 4,00 (12) | 4,00 (12) |

| Comparação | n | zeros | T+ | T− | p | método | rank-biserial | HL [IC 95%] |
|---|---|---|---|---|---|---|---|---|
| peso: c1i − c2 (bilateral) | 12 | 2 | 8,0 | 47,0 | 0,057 | exato | -0,71 | -0,50 [-0,75; 0,00] |
| peso: c2 − c3 (bilateral) | 12 | 5 | 12,0 | 16,0 | 1,000 | exato | -0,14 | 0,00 [-0,25; 0,25] |

Sentido forte de H1/H2 só se a condição de menos violações não tiver peso significativamente menor (rank-biserial > 0 aqui = C1i/C2 com mais peso).

## 6. Predição de concentração: C2 − C3 por classe (fora de Holm)

**Humanos (referência)**

| Comparação | n | zeros | T+ | T− | p | método | rank-biserial | HL [IC 95%] |
|---|---|---|---|---|---|---|---|---|
| E: c2 − c3 | 12 | 6 | 19,0 | 2,0 | 0,062 | exato | 0,81 | 0,25 [0,00; 0,75] |
| C: c2 − c3 | 12 | 7 | 12,5 | 2,5 | 0,156 | exato | 0,67 | 0,12 [0,00; 0,50] |
| R: c2 − c3 | 12 | 6 | 19,0 | 2,0 | 0,062 | exato | 0,81 | 0,25 [0,00; 0,75] |

**Juiz (secundário)**

| Comparação | n | zeros | T+ | T− | p | método | rank-biserial | HL [IC 95%] |
|---|---|---|---|---|---|---|---|---|
| E: c2 − c3 | 40 | 12 | 308,0 | 98,0 | 0,007 | normal | 0,52 | 0,50 [0,00; 1,00] |
| C: c2 − c3 | 40 | 25 | 107,0 | 13,0 | 0,002 | exato | 0,78 | 0,50 [0,00; 0,50] |
| R: c2 − c3 | 40 | 37 | 4,0 | 2,0 | 0,500 | exato | 0,33 | 0,00 [0,00; 0,00] |

## 7. Exploratórias (sem correção)

**C1 oneshot × C3**

| Comparação | n | zeros | T+ | T− | p | método | rank-biserial | HL [IC 95%] |
|---|---|---|---|---|---|---|---|---|
| humanos: c1o − c3 (bilateral) | 12 | 4 | 20,5 | 15,5 | 0,812 | exato | 0,14 | 0,00 [-0,50; 0,50] |
| juiz: c1o − c3 (bilateral) | 40 | 14 | 236,5 | 114,5 | 0,098 | normal | 0,35 | 0,50 [0,00; 0,50] |
| peso: c1o − c3 (bilateral) | 12 | 5 | 25,5 | 2,5 | 0,078 | exato | 0,82 | 0,25 [0,00; 0,50] |

**Por gênero (descritivo: mediana das diferenças e HL)**

| Fonte | Comparação | gênero | n | mediana d | HL |
|---|---|---|---|---|---|
| humanos | H1 | drama | 4 | -1,00 | -1,00 |
| humanos | H1 | fantasia | 4 | -0,25 | -0,38 |
| humanos | H1 | ficcao_cientifica | 4 | -0,25 | -0,38 |
| humanos | H2 | drama | 4 | 0,75 | 0,88 |
| humanos | H2 | fantasia | 4 | 0,25 | 0,38 |
| humanos | H2 | ficcao_cientifica | 4 | 1,00 | 1,12 |
| juiz | H1 | drama | 13 | 0,00 | 0,00 |
| juiz | H1 | fantasia | 14 | 0,00 | -0,50 |
| juiz | H1 | ficcao_cientifica | 13 | 0,00 | 0,00 |
| juiz | H2 | drama | 13 | 1,00 | 0,50 |
| juiz | H2 | fantasia | 14 | 0,50 | 0,50 |
| juiz | H2 | ficcao_cientifica | 13 | 1,00 | 1,50 |

## 8. Sensibilidade por mil palavras (NÃO pré-registrada, descritiva)

**Humanos**

| Comparação | n | zeros | T+ | T− | p | método | rank-biserial | HL [IC 95%] |
|---|---|---|---|---|---|---|---|---|
| H1: c1i − c2 | 12 | 2 | 7,0 | 48,0 | 0,986 | exato | -0,75 | -0,78 [-1,71; -0,27] |
| H2: c2 − c3 | 12 | 1 | 59,0 | 7,0 | 0,009 | exato | 0,79 | 0,85 [0,27; 1,57] |

**Juiz**

| Comparação | n | zeros | T+ | T− | p | método | rank-biserial | HL [IC 95%] |
|---|---|---|---|---|---|---|---|---|
| H1: c1i − c2 | 40 | 2 | 279,0 | 462,0 | 0,908 | normal | -0,25 | -0,24 [-0,81; 0,19] |
| H2: c2 − c3 | 40 | 2 | 600,0 | 141,0 | < 0,001 | normal | 0,62 | 0,92 [0,41; 1,44] |

## 9. Modelo secundário (juiz, 8 premissas, exploratório)

| Fonte | c1o | c1i | c2 | c3 |
|---|---|---|---|---|
| flags E | 1,50 (8) | 0,50 (8) | 1,00 (8) | 0,00 (8) |
| total | 2,00 (8) | 1,00 (8) | 1,50 (8) | 1,00 (8) |

| Comparação | n | zeros | T+ | T− | p | método | rank-biserial | HL [IC 95%] |
|---|---|---|---|---|---|---|---|---|
| E: c2 − c3 | 8 | 5 | 6,0 | 0,0 | 0,125 | exato | 1,00 | 0,50 [0,00; 1,00] |

A classificação de cada recusa do validador vem do log (`audit_corpus.py`).
