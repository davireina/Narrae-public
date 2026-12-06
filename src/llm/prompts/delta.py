"""Prompt do gerador de delta: premissa + estado serializado das camadas
(`WorldState.to_delta_prompt()`) -> `Delta` por function calling forçado.

`compose_delta_prompt` (`src/loop`) faz `DELTA_PROMPT.format(premise=..., state=...)`;
instrução extra (cenário forçado, feedback) entra por CONCATENAÇÃO. O bloco de
estado descreve o MUNDO (ids entre colchetes, sem nome de campo); este prompt
ensina o SCHEMA: qual id vai em qual campo. Um teste confere que todo campo do
`Delta` e de seus submodelos aparece aqui.

Redação como LÓGICA DO MUNDO, não como ameaça: o validador só verifica o que o
modelo DECLARA, e dizer "isto é rejeitado" incentiva a omitir a declaração, o
que reduz o que C3 detecta. Por isso o prompt não fala de validador, rejeição
ou invariante (pinado por teste) e pede a base COMPLETA.

O que o prompt MITIGA e o validador não verifica:
- `action` concreta e com nomes; `witnesses` completo (ser alvo não basta para
  saber; testemunha é quem percebe);
- suspeita não é fato e não entra em `facts_referenced`; conteúdo de fato nunca
  é "X sabe que Y"; fato que revela outro introduz também o subjacente;
- descoberta de fato que o descobridor não sabia é fato NOVO, mesmo que o
  conteúdo já exista (duplicação, limitação declarada);
- simetria e precedência de `relation_type` (guia em `_shared.py`); em transição
  retroativa, `reason_event` é o evento passado em que a relação começou;
- `basis_facts` só do que a ORIGEM sabe, vazio quando é palpite.

O que o validador verifica e o prompt só ENSINA, para gastar menos retry: ids do
elenco, ordem temporal causal, acessibilidade de `facts_referenced`, quem
revela precisa saber, acoplamento sobre a base declarada. Limite: o estado só
mostra o corte relacional mais recente, então uma transição retroativa pode
colidir com aresta passada que o gerador não vê.
"""

from src.graph import RELATION_ENDED, CausalEdgeType
from src.llm.prompts._shared import RELATION_GUIDE
from src.schemas import AGENT_LABEL_PREFIX, EVENT_LABEL

EDGE_TYPE_MEANING: dict[CausalEdgeType, str] = {
    CausalEdgeType.CAUSES: "o antecedente provocou este evento",
    CausalEdgeType.ENABLES: "o antecedente tornou este evento possível, sem provocá-lo",
    CausalEdgeType.PRECEDES: "o antecedente só veio antes e ajuda a entendê-lo, sem causá-lo",
}
"""Significado de cada `edge_type`. Chaves = todos os `CausalEdgeType`
(teste estrutural)."""

_EDGE_LINES = "; ".join(f"{edge.value}: {meaning}" for edge, meaning in EDGE_TYPE_MEANING.items())

DELTA_PROMPT = (
    "Você decide o próximo evento de uma narrativa e o registra de forma "
    "estruturada. A prosa é escrita depois, por outro passo, a partir do seu "
    "registro: aqui você decide o que acontece, quem age, quem presencia, o "
    "que passa a ser sabido e que relações mudam.\n"
    "\n"
    "Premissa:\n"
    "{premise}\n"
    "\n"
    "Estado atual do mundo:\n"
    "{state}\n"
    "\n"
    "Como usar o estado:\n"
    "- Cada entidade, evento e fato tem seu id entre colchetes. Todo campo "
    "que pede id recebe um desses ids, copiado exatamente. O mundo é "
    "fechado: não há entidade, evento ou fato além dos listados, e nenhum id "
    "pode ser inventado. Os únicos rótulos que você cria são os dos fatos "
    "novos (veja abaixo).\n"
    "- Os instantes (t=) são do tempo da história, não da ordem em que os "
    'eventos foram escritos. Em Fatos estabelecidos, "Sabem: X desde t=N" '
    "diz desde quando cada personagem sabe cada fato.\n"
    "- As relações mostram o estado de agora. Cada uma vai de uma entidade "
    "para outra, num eixo.\n"
    "\n"
    "O evento:\n"
    "- `actor_id`: quem age, uma entidade marcada como personagem no "
    "Elenco.\n"
    "- `action`: o que ele faz, numa frase curta e concreta, em português, "
    "com os nomes do Elenco. Diga o gesto ou a decisão, não uma descrição "
    'genérica ("reage ao que aconteceu" não diz o quê; "o personagem" não '
    "diz quem).\n"
    "- `target_ids`: a quem ou a que a ação se dirige, se a alguém (ids do "
    "Elenco).\n"
    "- `witnesses`: os personagens presentes, além do ator, que veem ou ouvem "
    "o evento (ids de personagens do Elenco). Só quem está presente fica "
    "sabendo do que o evento torna conhecido, e o ator já conta como "
    "presente. Ser alvo não basta: se o alvo está na cena, liste-o também "
    "aqui. Se não está (uma ordem dada sobre alguém ausente), ele não fica "
    "sabendo, e só pode agir sobre isso depois de um evento em que veja ou "
    "em que alguém lhe conte. Quem está perto mas não percebe (é seguido ou "
    "observado em segredo) não é testemunha.\n"
    "- `location_id`: o id do lugar, no Elenco, onde o evento ocorre, ou "
    "null se o lugar não está no Elenco.\n"
    "- `time_index`: o instante do evento na história. Normalmente é o "
    "instante mais recente mais um. Um instante igual ao de outro evento é "
    "simultaneidade. Um instante menor só se o próprio evento for um "
    "flashback, algo que aconteceu antes do que já foi contado.\n"
    "- `causal_links`: os Eventos anteriores que levam a este, cada um com "
    "`from_event` (o id do evento), `edge_type` e `reason` (opcional, uma "
    "frase). Um antecedente sempre tem instante estritamente menor que o "
    "deste evento. `edge_type`: " + _EDGE_LINES + ". Ligue o evento às suas "
    "causas reais; sem antecedente, a lista fica vazia.\n"
    "\n"
    "O que cada personagem sabe (só sabe o que viveu, presenciou ou ouviu de "
    "quem sabia):\n"
    "- Um fato é algo verdadeiro no mundo, numa afirmação completa que se "
    "entende sozinha. O conteúdo fala do mundo, nunca de quem sabe o quê "
    '("o cofre está vazio", não "Ana sabe que o cofre está vazio"): quem '
    "sabe é registrado pelos campos abaixo.\n"
    "- `facts_introduced`: fatos NOVOS que o evento cria ou expõe. Cada um "
    "tem `id` (um rótulo curto criado por você, como \"f_cofre_vazio\", "
    f'único no evento, que não pode ser "{EVENT_LABEL}" nem começar com '
    f'"{AGENT_LABEL_PREFIX}"), `content` e `about_ids` (ids do Elenco de que '
    "o fato trata). O ator e as testemunhas passam a saber.\n"
    "- `facts_disclosed`: fatos que JÁ estão em Fatos estabelecidos e que o "
    "ator conta, mostra ou entrega a outros neste evento. O ator só revela o "
    "que ele mesmo já sabe naquele instante; quem passa a saber são as "
    "testemunhas.\n"
    "- `facts_referenced`: os fatos que o ator já sabe e nos quais baseia a "
    "ação: ids de Fatos estabelecidos que ele conhece até o instante do "
    "evento, ou o `id` de um fato introduzido neste mesmo evento, quando ele "
    "age na hora sobre o que acabou de descobrir. Usar um fato não o revela "
    "a ninguém. Declare toda a base: antes de fechar a ação, veja o que ela "
    "pressupõe (uma dívida, um lugar, um segredo, quem está envolvido) e "
    "cite o fato de cada pressuposto. Se o ator não sabe esse fato, ele não "
    "pode agir sobre ele: mude a ação, ou mostre antes, num evento, como ele "
    "soube.\n"
    "- Suspeita não é fato: se o personagem age por desconfiança, palpite ou "
    "boato, a base fica vazia e o palpite não vira fato. Só é fato o que o "
    "evento estabelece como verdade.\n"
    "- Descoberta: quando um personagem descobre por conta própria (lendo, "
    "vendo, encontrando) algo que não sabia, registre em `facts_introduced`, "
    "mesmo que um fato com esse conteúdo já esteja no estado, sabido por "
    "outros ou por ninguém. `facts_disclosed` é só para quando quem já sabe "
    "conta a outro. Se o que se descobre comprova outra coisa (um recibo que "
    "prova um pagamento escondido), introduza as duas: o que se encontrou e o que isso "
    "comprova.\n"
    "\n"
    "Relações:\n"
    "- `relational_changes`: as relações que este evento muda. Cada mudança "
    "vai de `source_id` para `target_id` (ids do Elenco), com `axis`, "
    "`relation_type`, `time_index`, `reason_event` e `basis_facts`. Não "
    "declare o que já vigora: só mudança. Para encerrar uma relação (ele "
    "deixa de comandá-la, a sociedade se desfaz), o `relation_type` é "
    f"exatamente {RELATION_ENDED}: o par deixa de ter estado naquele eixo.\n"
    "- Uma relação vai numa direção. Se a mudança vale para os dois (uma "
    "aliança selada entre ambos), declare as duas direções; se é de um só "
    "(ele passa a desconfiar dela), só uma.\n"
    "- Um tipo que pressupõe outro só entra se o estado mostrar o "
    "pressuposto (divorced_from só depois de married_to vigente). Voltar "
    "atrás (de distrusts a trusts) precisa de motivo no evento.\n"
    "- `time_index` e `reason_event`: no caso normal a mudança acontece "
    f'agora; use o instante do evento e "{EVENT_LABEL}" (este evento) como '
    "causa. Se o evento REVELA que a relação já existia antes (descobre-se "
    "que os dois eram aliados desde t=1), use o instante em que ela começou "
    "e, como causa, o id do evento anterior em que ela começou, nunca um "
    "evento posterior à mudança.\n"
    "- `basis_facts`: os fatos em que a origem (`source_id`) baseia a "
    "mudança: ids de Fatos estabelecidos que ela já sabe no instante da "
    "mudança, ou o `id` de um fato introduzido neste evento. Mudança por "
    "palpite ou impressão fica sem base. O alvo não precisa saber de nada.\n"
    "\n" + RELATION_GUIDE + "\n"
    "\n"
    "Gere agora um único evento, o próximo da história, coerente com a "
    "premissa e com o estado."
)
"""`{premise}` = a premissa; `{state}` = `WorldState.to_delta_prompt()`.
Únicos placeholders (`str.format`): o texto acima não pode ter outras
chaves. Instrução extra entra por concatenação, depois do template."""
