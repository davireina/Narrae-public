# Auditoria: deepseek_deepseek-v4.1-flash

| condição | narrativas | eventos | aceitos de 1ª | tentativas recusadas | recusa C/R | recusa E | erro de construção | erro de formato | erro de referência | fallback | transporte | integridade |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C1o | 8 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | n/a |
| C1i | 8 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | n/a |
| C2 | 8 | 80 | 80 | 0 | 0 | n/a | 0 | 0 | 0 | 0 | 0 | 0 |
| C3 | 8 | 80 | 67 | 16 | 0 | 9 | 7 | 0 | 0 | 0 | 0 | 0 |

Tentativas recusadas = recusa por invariante + erro de construção (o validador rodou e disse não). Erro de formato/referência é tentativa que nem chegou ao validador. Recusa C/R e E contam tentativas (uma com as duas classes conta nas duas).

## Recusas por invariante (tentativas)

- **C3** (5 narrativa(s)): `epistemic_accessibility` 4, `epistemic_disclosure_source` 3, `relational_epistemic_coupling` 7

## Acoplamento: recusas atribuíveis só a ele

Tentativa recusada só por acoplamento = passaria sem esse check; com acoplamento e outro invariante = recusada de qualquer modo. Erro de construção fica fora (os invariantes nem rodam).

- **C1o**: n/a (o check não roda nesta condição)
- **C1i**: n/a (o check não roda nesta condição)
- **C2**: n/a (o check não roda nesta condição)
- **C3**: 9 tentativa(s) recusada(s) por invariante; **5 só por acoplamento**, 2 com acoplamento e outro, 2 sem acoplamento
  - desfecho das 5: aceito na tentativa seguinte 3, aceito depois de outra falha 2

| narrativa | evento | tentativa | invariantes | desfecho |
|---|---|---|---|---|
| c01-c3 | 10 | 1 | só acoplamento | aceito na tentativa seguinte |
| c13-c3 | 1 | 1 | só acoplamento | aceito na tentativa seguinte |
| c26-c3 | 1 | 1 | só acoplamento | aceito depois de outra falha |
| c26-c3 | 4 | 1 | só acoplamento | aceito na tentativa seguinte |
| c26-c3 | 10 | 1 | acoplamento e outro | aceito depois de outra falha |
| c31-c3 | 3 | 1 | acoplamento e outro | aceito na tentativa seguinte |
| c31-c3 | 5 | 1 | só acoplamento | aceito depois de outra falha |


## Logs de rodadas interrompidas (refeitas): 5

- `c31-c3.calls.abort1.jsonl`
- `c39-c1i.calls.abort1.jsonl`
- `c39-c1o.calls.abort1.jsonl`
- `c39-c2.calls.abort1.jsonl`
- `c39-c3.calls.abort1.jsonl`
