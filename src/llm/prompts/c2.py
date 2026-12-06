"""
Prompts da condição C2: sem a camada epistêmica (ablação, H2).

C2 tira a camada epistêmica COMO BLOCO: estado, schema, regras de prompt e
verificação. Os prompts de C2 não são escritos à parte: são DERIVADOS dos de C3
por uma lista explícita de cortes e reescritas (`EpistemicCut`). Três razões:

1. o texto comum às duas condições tem uma fonte só: uma regra causal ou
   relacional ajustada em C3 chega a C2 sem ninguém lembrar de copiar, e a
   única diferença entre as condições é a camada;
2. cada corte casa EXATAMENTE uma vez no texto de C3, conferido no import: se o
   prompt de C3 mudar sob um corte, C2 falha alto em vez de ficar com resto
   epistêmico em silêncio;
3. a lista É a fronteira do que é epistêmico em cada prompt, revisável aqui e
   citável no pré-registro.

Critério da fronteira: sai o que só existe porque existe conhecimento
representado (quem sabe, desde quando, testemunha, fato, base, revelação); fica
o que é causal, relacional, de cena ou de ESTILO (o estilo tem de ser igual nas
três condições). Na prosa, sai a regra 1 ("Quem sabe o quê"), a 2 fica só com o
discurso direto (estilo), sai a 3 (base inventada), a 4 fica sem a menção ao
que alguém sabe.
"""

from __future__ import annotations

from typing import NamedTuple

from src.llm.prompts.bootstrap import BOOTSTRAP_PROMPT
from src.llm.prompts.delta import DELTA_PROMPT
from src.llm.prompts.prosa import PROSE_PROMPT


class EpistemicCut(NamedTuple):
    """Trecho de C3 (`old`, casa exatamente uma vez) e o que fica em C2
    (`new`; vazio = corte puro)."""

    old: str
    new: str


def derive(c3: str, cuts: tuple[EpistemicCut, ...]) -> str:
    """Aplica os cortes, em ordem, cada um exigindo UMA ocorrência no texto
    corrente. Falha com `ValueError` nomeando o trecho."""
    text = c3
    for cut in cuts:
        found = text.count(cut.old)
        if found != 1:
            raise ValueError(f"corte de C2 casa {found} vezes (esperado 1): {cut.old[:60]!r}")
        text = text.replace(cut.old, cut.new)
    return text


# -- Delta -------------------------------------------------------------------

DELTA_CUTS: tuple[EpistemicCut, ...] = (
    EpistemicCut(
        "quem age, quem presencia, o que passa a ser sabido e que relações mudam.",
        "quem age e que relações mudam.",
    ),
    EpistemicCut(
        "- Cada entidade, evento e fato tem seu id entre colchetes. Todo campo "
        "que pede id recebe um desses ids, copiado exatamente. O mundo é "
        "fechado: não há entidade, evento ou fato além dos listados, e nenhum id "
        "pode ser inventado. Os únicos rótulos que você cria são os dos fatos "
        "novos (veja abaixo).\n",
        "- Cada entidade e evento tem seu id entre colchetes. Todo campo que "
        "pede id recebe um desses ids, copiado exatamente. O mundo é fechado: "
        "não há entidade ou evento além dos listados, e nenhum id pode ser "
        "inventado.\n",
    ),
    EpistemicCut(
        'eventos foram escritos. Em Fatos estabelecidos, "Sabem: X desde t=N" '
        "diz desde quando cada personagem sabe cada fato.\n",
        "eventos foram escritos.\n",
    ),
    EpistemicCut(
        DELTA_PROMPT[
            DELTA_PROMPT.index("- `witnesses`:") : DELTA_PROMPT.index("- `location_id`:")
        ],
        "",
    ),
    EpistemicCut(
        DELTA_PROMPT[
            DELTA_PROMPT.index("O que cada personagem sabe") : DELTA_PROMPT.index("Relações:\n")
        ],
        "",
    ),
    EpistemicCut(
        "`relation_type`, `time_index`, `reason_event` e `basis_facts`.",
        "`relation_type`, `time_index` e `reason_event`.",
    ),
    EpistemicCut(
        DELTA_PROMPT[
            DELTA_PROMPT.index("- `basis_facts`:") : DELTA_PROMPT.index("Eixos de relação")
        ],
        "\n",
    ),
)

DELTA_PROMPT_C2 = derive(DELTA_PROMPT, DELTA_CUTS)


# -- Bootstrap ---------------------------------------------------------------

BOOTSTRAP_CUTS: tuple[EpistemicCut, ...] = (
    EpistemicCut(
        "preenchendo `entities` (elenco), `facts` (fatos iniciais) e `relations` "
        "(relações iniciais).",
        "preenchendo `entities` (elenco) e `relations` (relações iniciais).",
    ),
    EpistemicCut(
        "toda citação em `facts` e `relations` repete",
        "toda citação em `relations` repete",
    ),
    EpistemicCut(
        "indivíduos que sentem, sabem e agem",
        "indivíduos que sentem e agem",
    ),
    EpistemicCut(
        " Só um `character` pode saber algo.\n",
        "\n",
    ),
    EpistemicCut(
        BOOTSTRAP_PROMPT[
            BOOTSTRAP_PROMPT.index("Fatos iniciais (`facts`)") : BOOTSTRAP_PROMPT.index(
                "Relações iniciais (`relations`)"
            )
        ],
        "",
    ),
)

BOOTSTRAP_PROMPT_C2 = derive(BOOTSTRAP_PROMPT, BOOTSTRAP_CUTS)


# -- Prosa -------------------------------------------------------------------

_RULE_1 = PROSE_PROMPT[PROSE_PROMPT.index("1. A ação") : PROSE_PROMPT.index("2. Quando")]
_RULE_2_TAIL = PROSE_PROMPT[PROSE_PROMPT.index(" O que se diz fica") : PROSE_PROMPT.index("3. Se")]
_RULE_3 = PROSE_PROMPT[PROSE_PROMPT.index("3. Se") : PROSE_PROMPT.index("4. O que")]

PROSE_CUTS: tuple[EpistemicCut, ...] = (
    EpistemicCut(
        "quem está envolvido, o que cada personagem sabe e as relações entre eles.",
        "quem está envolvido e as relações entre eles.",
    ),
    EpistemicCut(_RULE_1, ""),
    EpistemicCut(_RULE_2_TAIL, "\n"),
    EpistemicCut(_RULE_3, ""),
    EpistemicCut(
        "desde que não alterem fatos, relações nem o que alguém sabe.",
        "desde que não alterem fatos nem relações.",
    ),
    EpistemicCut(
        "o que aconteceu, as relações e o que cada um sabe vêm só do contexto",
        "o que aconteceu e as relações vêm só do contexto",
    ),
    # renumeração: 2,4,5,6 → 1,2,3,4 (em ordem crescente, sem colisão)
    EpistemicCut("2. Quando", "1. Quando"),
    EpistemicCut("4. O que", "2. O que"),
    EpistemicCut("5. As relações", "3. As relações"),
    EpistemicCut("6. O que já foi", "4. O que já foi"),
)

PROSE_PROMPT_C2 = derive(PROSE_PROMPT, PROSE_CUTS)
