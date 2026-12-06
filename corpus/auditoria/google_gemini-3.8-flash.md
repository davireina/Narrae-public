# Auditoria: google_gemini-3.8-flash

| condição | narrativas | eventos | aceitos de 1ª | tentativas recusadas | recusa C/R | recusa E | erro de construção | erro de formato | erro de referência | fallback | transporte | integridade |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C1o | 40 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | n/a |
| C1i | 40 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | n/a |
| C2 | 40 | 400 | 397 | 2 | 0 | n/a | 2 | 1 | 0 | 0 | 0 | 0 |
| C3 | 40 | 400 | 389 | 8 | 0 | 7 | 1 | 4 | 0 | 0 | 0 | 0 |

Tentativas recusadas = recusa por invariante + erro de construção (o validador rodou e disse não). Erro de formato/referência é tentativa que nem chegou ao validador. Recusa C/R e E contam tentativas (uma com as duas classes conta nas duas).

## Recusas por invariante (tentativas)

- **C3** (7 narrativa(s)): `epistemic_accessibility` 1, `epistemic_disclosure_source` 1, `relational_epistemic_coupling` 5

## Acoplamento: recusas atribuíveis só a ele

Tentativa recusada só por acoplamento = passaria sem esse check; com acoplamento e outro invariante = recusada de qualquer modo. Erro de construção fica fora (os invariantes nem rodam).

- **C1o**: n/a (o check não roda nesta condição)
- **C1i**: n/a (o check não roda nesta condição)
- **C2**: n/a (o check não roda nesta condição)
- **C3**: 7 tentativa(s) recusada(s) por invariante; **5 só por acoplamento**, 0 com acoplamento e outro, 2 sem acoplamento
  - desfecho das 5: aceito na tentativa seguinte 5

| narrativa | evento | tentativa | invariantes | desfecho |
|---|---|---|---|---|
| c02-c3 | 6 | 1 | só acoplamento | aceito na tentativa seguinte |
| c03-c3 | 5 | 2 | só acoplamento | aceito na tentativa seguinte |
| c04-c3 | 10 | 1 | só acoplamento | aceito na tentativa seguinte |
| c11-c3 | 6 | 1 | só acoplamento | aceito na tentativa seguinte |
| c30-c3 | 9 | 1 | só acoplamento | aceito na tentativa seguinte |


## Outras falhas de chamada

- **C2**: {'empty_prose': 1}

## Logs de rodadas interrompidas (refeitas): 0

