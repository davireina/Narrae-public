"""
Texto compartilhado entre os prompts de bootstrap e de delta: o guia dos eixos
relacionais. Um lugar só, porque os dois prompts pedem `relation_type` ao modelo
e duplicar o texto deixa os dois divergirem.

**Os tipos abaixo são EXEMPLOS, não vocabulário.** `relation_type` fica `str`
livre dentro de cada eixo (o `axis` é que é enum fechado), porque o vocabulário
depende do gênero e verificá-lo exigiria semântica fechada. O guia dá uma lista
curta de tipos sugeridos, com kinship livre, como mitigação de dois problemas
que o validador não pega:

- sinônimos no mesmo par, eixo e `time_index` (`allied_with`/`ally_of`) são
  acusados como estados distintos (falso positivo restrito): reusar o exemplo
  quando ele serve reduz a chance;
- a prosa recebe o `relation_type` sem tradução (regra 5 do `PROSE_PROMPT`),
  então o formato precisa ser previsível: inglês, `snake_case`.

Mitigado, não verificado. O texto diz expressamente que a lista não é fechada, e
`tests/test_prompts.py` pina isso, para ela não virar vocabulário fechado sem
ninguém decidir.
"""

from src.graph import RelationAxis

AXIS_DESCRIPTION: dict[RelationAxis, str] = {
    RelationAxis.KINSHIP: "parentesco",
    RelationAxis.BOND: "vínculo formal",
    RelationAxis.ALLIANCE: "aliança prática",
    RelationAxis.AFFECTION: "afeto privado",
    RelationAxis.HIERARCHY: "poder e dever",
}
"""Descrição curta de cada eixo, em português (mesma partição de
`RelationAxis`)."""

RELATION_TYPE_EXAMPLES: dict[RelationAxis, tuple[str, ...]] = {
    RelationAxis.KINSHIP: (),  # livre: sem lista sugerida
    RelationAxis.BOND: ("married_to", "divorced_from"),
    RelationAxis.ALLIANCE: ("allied_with", "rival_of"),
    RelationAxis.AFFECTION: ("trusts", "distrusts", "loves", "resents"),
    RelationAxis.HIERARCHY: ("commands", "serves", "owes_to"),
}
"""Exemplos por eixo. NÃO exaustivos. Chaves = todos os `RelationAxis`
(teste estrutural: eixo novo sem entrada aqui falha)."""


def _axis_line(axis: RelationAxis) -> str:
    examples = RELATION_TYPE_EXAMPLES[axis]
    shown = ", ".join(examples) if examples else "sem exemplos sugeridos"
    return f"- {axis.value} ({AXIS_DESCRIPTION[axis]}): {shown}"


RELATION_GUIDE = (
    "Eixos de relação (`axis` é um destes cinco, e dentro de um eixo um par "
    "ordenado ocupa um só estado de cada vez):\n"
    + "\n".join(_axis_line(axis) for axis in RelationAxis)
    + "\n"
    "`relation_type` é texto livre, em inglês e snake_case. Os tipos acima "
    "são exemplos, não é uma lista fechada: se a história pedir outro tipo "
    "dentro do eixo, use outro. Quando um exemplo serve, prefira-o, porque "
    "sinônimos (allied_with e ally_of) contam como estados diferentes."
)
"""Bloco de texto que os prompts de bootstrap e de delta inserem. Sem
chaves: entra em templates `str.format`."""
