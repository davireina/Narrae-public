"""Prompt do gerador de prosa: contexto enriquecido -> prosa do evento em texto livre.

O prompt recebe o bloco de `EnrichedContext.to_prose_prompt()`: nomes, não
UUIDs; o que o evento significa, não os campos do `Delta`. UUID e nome de campo
não chegam ao modelo por construção (`generate_prosa` só recebe o contexto).

Tudo abaixo é MITIGAÇÃO, não verificação: o validador vê o delta, não o texto,
e os testes conferem só o template. O ESTILO (idioma, pessoa, tempo, formato,
extensão) é espelhado em C1; as regras epistêmicas (1-6) só fazem sentido onde
há contexto, ou seja, C2/C3.

- extensão: "um parágrafo de quatro a seis frases", igual em C1; moderado de
  propósito, porque encher é onde a prosa inventa. Sem preâmbulo, markdown ou
  aspas, pt-BR, 3ª pessoa no pretérito: a prosa não é normalizada depois.
- regra 1: a ação prevalece sobre "Quem sabe o quê", se o bloco a contradisser.
- regra 2: diálogo em discurso direto quando a ação é fala; a base da ação
  (`facts_referenced`) não implica revelar, e dizê-la tornaria o fato
  conhecido a quem o grafo diz que não sabe.
- regra 3: base ausente não se inventa.
- regra 4: ausência não é informação (`witnesses: []` não é "sem
  testemunhas"), sem personagem novo nem atributo ou intensidade inventados.
- regra 5: `relation_type` não é traduzido; a transição retroativa é descoberta.
- regra 6: o texto anterior é continuidade de cena, nunca fonte de fatos nem
  de relações; o estado vem só do contexto, que vale em caso de conflito.

Janela: `{previous}` traz as últimas prosas em ordem de GERAÇÃO
(`render_previous`), vazio no primeiro evento, sem instrução de "início de
cena" (empurraria a prosa a inventar). Quem corta a janela é `generate_prosa`.
"""

from __future__ import annotations

from collections.abc import Sequence

PROSE_PROMPT = (
    "Você escreve a prosa de um evento de uma narrativa, em português do "
    "Brasil. Abaixo está o contexto do evento: o que acontece, quem está "
    "envolvido, o que cada personagem sabe e as relações entre eles. É "
    "matéria-prima, não texto a copiar: não repita os cabeçalhos, as listas "
    "nem as setas do bloco.\n"
    "\n"
    "Escreva uma unidade narrativa curta: um parágrafo de quatro a seis "
    "frases, em "
    "terceira pessoa e no pretérito. Responda só com a prosa: sem preâmbulo "
    '(nada de "Aqui está..."), sem título, sem markdown, sem aspas '
    "envolvendo a resposta inteira (diálogos usam travessão) e sem "
    "comentário depois.\n"
    "\n"
    "Fidelidade ao contexto:\n"
    "1. A ação do evento é o que acontece, e a prosa a narra. A seção "
    '"Quem sabe o quê" só impede que um personagem demonstre saber algo '
    "ALÉM do que a própria ação já implica (se a ação é ler um documento, "
    "ele sabe o que o documento diz).\n"
    "2. Quando a ação é falar (contar, pedir, exigir, ameaçar, confrontar), "
    "mostre a fala em discurso direto, com travessão. O que se diz fica "
    'dentro do que a ação e "O que é revelado neste evento" trazem: a fala '
    "não acrescenta fato. O que o personagem já sabia e motiva a ação pode "
    "transparecer nos atos, mas ele não o diz em voz alta nem o revela a "
    "quem não sabe, a menos que a ação diga que ele fala disso.\n"
    "3. Se o contexto não traz base para a ação (por exemplo, desconfiança "
    "sem motivo estabelecido), não invente uma: nenhuma prova, motivo ou "
    "fato novo que mude o que alguém sabe. A suspeita continua suspeita.\n"
    "4. O que o contexto não menciona não se afirma nem se nega: sem "
    "indicação de quem presencia a cena, não diga que havia ou que não "
    "havia ninguém, e não crie personagem nomeado novo. As relações valem "
    "como o contexto as dá, sem intensidade nem duração a mais: se ele diz "
    "que um confia no outro, não escreva que confia cegamente nem que "
    "sempre confiou. Também não atribua idade, aparência ou passado que o "
    "contexto não traz. Detalhes de "
    "ambiente, gestos e sensações são bem-vindos, desde que não alterem "
    "fatos, relações nem o que alguém sabe.\n"
    "5. As relações chegam com rótulos em inglês (como allied_with ou "
    "uncle_of): expresse-as em português natural e nunca copie o rótulo. "
    '"passa de X a Y" é uma mudança que a cena mostra ou provoca; "revela-se '
    'que, antes, já..." é a descoberta de algo que já existia, não uma '
    "mudança que ocorre agora.\n"
    "6. O que já foi narrado é continuidade, não matéria nova. Se há texto "
    "já escrito, continue a cena a partir dele, sem repetir o que ele já "
    "contou, e mantenha o tom. Pode retomar seus detalhes de ambiente, "
    "gestos e falas para a cena não se contradizer, mas não os trate como "
    "fatos: o que aconteceu, as relações e o que cada um sabe vêm só do "
    "contexto, que vale se houver conflito. O antecedente do evento também "
    "já foi narrado: não o reconte. Se a ação indica que o evento é "
    'anterior (um flashback, como "anos antes"), narre-o como passado ou '
    "lembrança, não como continuação imediata do texto anterior.\n"
    "\n"
    "{previous}"
    "Contexto do evento:\n"
    "{context}"
)
"""Placeholders (`str.format`): `{previous}` = `render_previous(...)` (vazio
ou um bloco que termina em linha em branco) e `{context}` =
`EnrichedContext.to_prose_prompt()`, sempre o último trecho. O texto acima
não pode ter outras chaves."""

PREVIOUS_HEADER = "Texto já escrito (do mais antigo ao mais recente):"


def render_previous(previous: Sequence[str]) -> str:
    """
    Bloco do texto anterior para `{previous}`. Vazio -> `""`: o primeiro evento não
    tem bloco, cabeçalho nem linha em branco sobrando. As prosas entram verbatim,
    uma por parágrafo-bloco, SEM numeração (número convida a citar "o evento 2").
    Não corta: o corte da janela é de `generate_prosa`.
    """
    if not previous:
        return ""
    return PREVIOUS_HEADER + "\n" + "\n\n".join(previous) + "\n\n"
