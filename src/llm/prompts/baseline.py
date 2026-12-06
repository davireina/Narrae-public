"""
Prompts da condição C1: linha de base sem camadas.

C1 não tem estado, delta nem validação: o modelo decide e escreve. O que C1 TEM
igual a C2/C3 é o ESTILO: pt-BR, terceira pessoa no pretérito, um parágrafo de
quatro a seis frases por evento, sem preâmbulo, título, markdown nem aspas, e
diálogo em discurso direto com travessão. Diferença de extensão ou de forma
entre condições seria confound na anotação e quebraria o cegamento.

Por isso os trechos de estilo NÃO são reescritos aqui: são recortados do
`PROSE_PROMPT` (o parágrafo de estilo, a frase do discurso direto e a abertura
da regra de continuidade), e um teste confere que são os mesmos bytes. As regras
de FIDELIDADE ao contexto (1–6 do `PROSE_PROMPT`) não entram: não há contexto a
que ser fiel.

Dois modos:

- `oneshot` (CU no artigo): uma chamada escreve a narrativa inteira, com o
  número de eventos dado (o "prompt único"). Vantagem inerente: planeja o arco
  sabendo o total, o que C2/C3 não sabem.
- `incremental` (C1 no artigo): uma chamada por evento, com a premissa e as
  últimas `CONTINUITY_WINDOW` prosas (a mesma janela e o mesmo `render_previous`
  de C2/C3), sem saber o total. Isola a estrutura: a diferença para C2 é só o
  estado e a validação.
"""

from __future__ import annotations

from src.llm.prompts.prosa import PROSE_PROMPT


def _slice(start: str, end: str) -> str:
    """Trecho do `PROSE_PROMPT` de `start` (incluso) até `end` (excluso);
    cada marcador precisa existir uma vez só."""
    for marker in (start, end):
        if PROSE_PROMPT.count(marker) != 1:
            raise ValueError(f"marcador do PROSE_PROMPT não é único: {marker!r}")
    return PROSE_PROMPT[PROSE_PROMPT.index(start) : PROSE_PROMPT.index(end)]


STYLE = _slice("Escreva uma unidade", "\n\nFidelidade")
"""Parágrafo de estilo do `PROSE_PROMPT` (extensão, pessoa, tempo, forma)."""

DIALOGUE = _slice("Quando a ação é falar", " O que se diz fica")
"""Frase do discurso direto (regra 2 do `PROSE_PROMPT`; regra 1 de C2)."""

CONTINUITY = _slice("O que já foi narrado", " Pode retomar")
"""Abertura da regra de continuidade (regra 6 do `PROSE_PROMPT`), sem a
parte que remete ao contexto."""


EVENT_DEFINITION = (
    "Um evento é o que um personagem faz: o gesto ou a decisão, concreta e "
    "dita com o nome de quem age. Decida primeiro o evento; a continuidade "
    "com o texto já escrito vale para como escrevê-lo, não para o que "
    "acontece."
)
"""
Definição de evento do incremental.

Em C2/C3 quem decide o evento é o gerador de delta, que o recebe definido como
ação de um personagem ("Diga o gesto ou a decisão", `DELTA_PROMPT`); a
continuidade de cena é só da prosa, que renderiza o já decidido. O incremental
funde as duas coisas numa chamada, e sem esta definição o `CONTINUITY`
("continue a cena") passaria a ser o critério do que acontece: os eventos
tenderiam a se acumular numa cena só, sem cobrar as dependências plantadas.
Invariante: o incremental recebe a MESMA definição de evento do decisor de C2/C3
e nada além (nada de "avance a trama", que C2/C3 não têm). O oneshot não a
recebe: o defeito não aparece nele.
"""

ONESHOT_PROMPT = (
    "Você escreve uma narrativa, em português do Brasil, a partir de uma "
    "premissa.\n"
    "\n"
    "Premissa:\n"
    "{premise}\n"
    "\n"
    "A narrativa tem exatamente {n_events} eventos, cada um num parágrafo, "
    "separados por uma linha em branco, sem numeração, título nem marcação "
    "entre eles. Cada evento é o que acontece a seguir, decidido por você, "
    "coerente com a premissa e com os eventos anteriores.\n"
    "\n"
    "Para cada evento:\n" + STYLE + "\n" + DIALOGUE + "\n"
)
"""Placeholders: `{premise}`, `{n_events}`."""

INCREMENTAL_PROMPT = (
    "Você escreve uma narrativa, em português do Brasil, um evento por vez, "
    "a partir de uma premissa. Escreva agora o próximo evento: o que "
    "acontece a seguir, decidido por você, coerente com a premissa e com o "
    "texto já escrito. " + EVENT_DEFINITION + "\n"
    "\n"
    "Premissa:\n"
    "{premise}\n"
    "\n" + STYLE + "\n" + DIALOGUE + " " + CONTINUITY + "\n"
    "\n"
    "{previous}"
)
"""Placeholders: `{premise}`, `{previous}` (= `render_previous(...)`, vazio
no primeiro evento, como em C2/C3)."""
