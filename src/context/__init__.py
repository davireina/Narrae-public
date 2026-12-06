"""`EnrichedContext`: única representação estruturada (Pydantic) que sai do grafo
em direção ao LLM (nunca o grafo cru), no lado da prosa: o contexto composto
depois do commit, que condiciona a geração da prosa.

Invariante protegido: o contexto de prosa é livre de identificadores por
construção. Nenhum campo é `UUID`; toda entidade aparece pelo nome, todo fato
pelo texto. Um id só chega à prosa se alguém o converter explicitamente em
`str`, e a extração (`enrich_context`) só converte via resolvedor que levanta
erro. Pelo mesmo motivo nenhum campo espelha nome de campo do `Delta` (um
`witnesses: []` viraria "sem testemunhas para julgá-lo" na prosa): o que o
renderizador recebe é o que o evento significa, não o schema.

Fora do modelo, de propósito: `time_index` numérico. A prosa não tem o que
fazer com "t=7"; o "desde quando" que importa aparece como estrutura
(`RelationTransition.retroactive`, `causes`). Só entra com consumidor nomeado.

Imutável (`frozen`, sequências como `tuple`): o contexto é derivação
determinística do grafo, e mesma entrada -> mesmo contexto só é verificável se
ninguém puder mexer nele depois de construído.
"""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.graph import RELATION_ENDED, CausalEdgeType, NarraeGraph, RelationAxis
from src.registry import EntityRegistry, EntityType
from src.schemas import CausalLink, Delta


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class PriorEvent(_Frozen):
    """
    Evento anterior ligado ao evento corrente por `causal_links`. A prosa precisa
    da descrição do evento anterior, não do seu UUID. `edge_type` existe para o
    renderizador diferenciar "por causa de" de "o que permitiu".
    """

    actor: str = Field(min_length=1)
    action: str = Field(min_length=1)
    edge_type: CausalEdgeType


class RelationState(_Frozen):
    """
    Estado relacional corrente de `source -> target` num eixo, no
    `time_index` do evento (`relational_state_at`). Dirigido, como a
    aresta: vínculo não correspondido aparece como uma direção só.
    """

    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    axis: RelationAxis
    relation_type: str = Field(min_length=1)


class RelationTransition(_Frozen):
    """
    Transição relacional deste delta, com o estado anterior do eixo.

    `before` é `relational_state_at(source, target, change.time_index - 1)`: o `t`
    é o da transição, não o do evento (revelação retroativa). `None` = não havia
    estado naquele eixo (relação estabelecida agora).

    `retroactive` = `change.time_index < delta.time_index`: a mudança é revelada
    agora mas aconteceu antes. Retroativa superada (aresta posterior no mesmo eixo)
    é mantida: `relations` já mostra o estado vigente, e os dois blocos respondem a
    perguntas diferentes.

    Transição nula (`before == after`) não é construível: não houve mudança, e
    deixá-la passar faria a prosa narrar uma virada que não aconteceu. A extração a
    omite; o modelo garante.

    Fim de relação: `after == RELATION_ENDED` com `before` = X é "deixa de ser X".
    Sem `before`, o fim encerra o que não existia: é transição nula pelo mesmo
    motivo, e também não é construível.

    Transições de eventos passados ficam com a janela de continuidade, não aqui:
    um mecanismo só de memória recente.
    """

    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    axis: RelationAxis
    before: str | None
    after: str = Field(min_length=1)
    retroactive: bool

    @model_validator(mode="after")
    def _not_null_transition(self) -> RelationTransition:
        if self.before == self.after:
            raise ValueError(f"transição nula: '{self.after}' -> '{self.after}'")
        if self.before is None and self.after == RELATION_ENDED:
            raise ValueError("transição nula: fim de relação sem estado anterior")
        return self


class Asymmetry(_Frozen):
    """
    Assimetria epistêmica: um fato em que os personagens ativos se dividem entre
    quem sabe e quem não sabe no `time_index` do evento (`knowledge_at` iterado
    sobre os ativos). Sem juízo de tensão: o contexto diz quem sabe, o LLM
    interpreta.

    Degenerada não é construível: se todos sabem ou ninguém sabe, não há
    assimetria; e um nome nos dois lados seria contradição. Os nomes são únicos
    porque o `EntityRegistry` é indexado por nome exato.
    """

    fact: str = Field(min_length=1)
    aware: tuple[str, ...] = Field(min_length=1)
    unaware: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _sides_disjoint(self) -> Asymmetry:
        both = set(self.aware) & set(self.unaware)
        if both:
            raise ValueError(f"nomes dos dois lados da assimetria: {sorted(both)}")
        return self


class EnrichedContext(_Frozen):
    """
    Contexto de prosa de um evento já comitado.

    Entidades ativas: ator ∪ alvos ∪ testemunhas ∪ `about_ids` dos fatos do evento
    ∪ pontas das `relational_changes`. O local entra só como nome, não como entidade
    ativa.

    `relations` cobre todo par ordenado de ativos com estado em algum eixo, não só
    os tensos (sem juízo de tensão).
    """

    actor: str = Field(min_length=1)
    action: str = Field(min_length=1)
    targets: tuple[str, ...] = ()
    location: str | None = None
    witnesses: tuple[str, ...] = ()
    causes: tuple[PriorEvent, ...] = ()
    facts_introduced: tuple[str, ...] = ()
    facts_disclosed: tuple[str, ...] = ()
    facts_referenced: tuple[str, ...] = ()
    relations: tuple[RelationState, ...] = ()
    transitions: tuple[RelationTransition, ...] = ()
    asymmetries: tuple[Asymmetry, ...] = ()

    def to_prose_prompt(self) -> str:
        """
        Bloco de contexto em linguagem natural para o gerador de prosa. Ver `_render`.
        """
        return _render(self)


# -- Renderização ------------------------------------------------------------

_AXIS_PT: dict[RelationAxis, str] = {
    RelationAxis.KINSHIP: "parentesco",
    RelationAxis.BOND: "vínculo formal",
    RelationAxis.ALLIANCE: "aliança",
    RelationAxis.AFFECTION: "afeto",
    RelationAxis.HIERARCHY: "hierarquia",
}
"""
Eixo -> português. Mapa fechado legítimo: `RelationAxis` é enum fechado, não há
valor fora da lista. `relation_type`, livre, NÃO é traduzido (a interpretação é
do LLM).
"""

_EDGE_PT: dict[CausalEdgeType, str] = {
    CausalEdgeType.CAUSES: "por causa de",
    CausalEdgeType.ENABLES: "o que tornou possível",
    CausalEdgeType.PRECEDES: "depois de",
}
"""Tipo de aresta causal -> conector em português; enum fechado."""


def _clause(text: str) -> str:
    """
    Texto livre (do LLM ou do fixture) sem pontuação final, para ser encaixado numa
    frase do renderizador: `action` e `fact` chegam com ou sem ponto, e
    concatená-los às cegas daria "quarto..".
    """
    return text.rstrip().rstrip(".!?…;:").rstrip()


def _join(names: tuple[str, ...]) -> str:
    if len(names) <= 1:
        return "".join(names)
    return f"{', '.join(names[:-1])} e {names[-1]}"


def _render(ctx: EnrichedContext) -> str:
    """
    Bloco de contexto em português, determinístico, sem ids e sem nome de campo de
    schema. Só o bloco: as instruções de geração (unidade curta, sem preâmbulo)
    moram em `src/llm/prompts/prosa.py`.

    Seção vazia não é renderizada: nunca "Testemunhas: nenhuma" (um
    `witnesses: []` viraria "sem testemunhas para julgá-lo" na prosa).

    Redundância fundida aqui, não no modelo: o estado corrente de um par/eixo que
    tem transição não retroativa neste evento sai só como transição ("passa de X a
    Y"). Retroativa não funde: o estado vigente pode ser outro (retroativa
    superada), e os dois são informação.

    Assimetria em mundo fechado ("não sabem"): a mesma leitura da ausência de aresta
    que o invariante de acessibilidade e `knowledge_at` usam. Mantém a prosa
    conservadora: personagem nunca sabe mais que o grafo, a classe de incoerência
    que o Narrae previne; "não consta que saibam" abriria vazamento epistêmico na
    prosa, que o validador (que vê o delta, não o texto) não pega. Custo conhecido:
    com fatos que se implicam ("a carta registra o desvio" vs. "Bruno desviou"), o
    contexto afirma um não-saber falso, herança da limitação de primeira ordem sem
    inferência entre fatos. Mitigação no prompt do delta: fato que revela outro
    introduz também o subjacente.
    """
    lines = [f"Ação de {ctx.actor}: {_clause(ctx.action)}."]
    if ctx.targets:
        lines.append(f"Dirigida a: {_join(ctx.targets)}.")
    if ctx.location:
        lines.append(f"Local: {ctx.location}.")
    if ctx.witnesses:
        lines.append(f"Presenciam a cena: {_join(ctx.witnesses)}.")
    for cause in ctx.causes:
        lines.append(
            f"Antecedente ({_EDGE_PT[cause.edge_type]}): {cause.actor} — {_clause(cause.action)}."
        )

    for title, facts in (
        ("O que se torna conhecido neste evento", ctx.facts_introduced),
        ("O que é revelado neste evento", ctx.facts_disclosed),
        (f"O que {ctx.actor} já sabia e motiva a ação", ctx.facts_referenced),
    ):
        if facts:
            lines.append(f"{title}:")
            lines.extend(f"- {fact}" for fact in facts)

    changed_now = {(tr.source, tr.target, tr.axis) for tr in ctx.transitions if not tr.retroactive}
    if ctx.transitions:
        lines.append("Mudanças de relação neste evento:")
        for tr in ctx.transitions:
            head = f"- {tr.source} → {tr.target} ({_AXIS_PT[tr.axis]}): "
            if tr.after == RELATION_ENDED:  # fim de relação; `before` existe
                change = f"deixa de ser {tr.before}"
                past = f"deixara de ser {tr.before}"
            elif tr.before:
                change = f"passa de {tr.before} a {tr.after}"
                past = f"passara de {tr.before} a {tr.after}"
            else:
                change = f"passa a ser {tr.after}"
                past = f"passara a ser {tr.after}"
            if tr.retroactive:
                change = f"revela-se que, antes, já {past}"
            lines.append(head + change + ".")

    standing = [r for r in ctx.relations if (r.source, r.target, r.axis) not in changed_now]
    if standing:
        lines.append("Relações vigentes:")
        lines.extend(
            f"- {r.source} → {r.target} ({_AXIS_PT[r.axis]}): {r.relation_type}." for r in standing
        )

    if ctx.asymmetries:
        lines.append("Quem sabe o quê:")
        lines.extend(
            f"- {_clause(a.fact)}: sabem {_join(a.aware)}; não sabem {_join(a.unaware)}."
            for a in ctx.asymmetries
        )
    return "\n".join(lines)


# -- Extração --------------------------------------------------------------


class ContextError(Exception):
    """
    O contexto não pode ser composto sem expor um identificador: entidade fora do
    registry, fato sem texto, evento causal sem ação, ou `event_id` que não
    corresponde ao delta. Levantar é o comportamento definido: cair num rótulo
    genérico mascararia exatamente o vazamento que o `EnrichedContext` existe para
    impedir, e um bug de bootstrap apareceria longe do ponto de origem.
    """


def enrich_context(
    graph: NarraeGraph, event_id: UUID, delta: Delta, registry: EntityRegistry
) -> EnrichedContext:
    """
    Compõe o contexto de prosa de um evento já comitado.

    Divisão de fontes: o delta diz quais coisas o evento envolve (ator, alvos,
    testemunhas, local, `causal_links`, `relational_changes`; os três últimos o
    grafo não guarda ou não identifica por delta); o grafo diz o que elas são e o
    estado em `delta.time_index` (texto dos fatos, ação dos eventos anteriores,
    `relational_state_at`, `knowledge_at`). Os fatos tocados vêm todos do grafo:
    depois do commit, `FactSpec` e rótulos locais de `facts_referenced` só existem
    como UUID.

    Invariantes protegidos:
        1. determinismo: o que vem do grafo é ordenado por nome/texto, nunca pela
           ordem de inserção das arestas;
        2. nenhum id sem nome passa: `ContextError`;
        3. fidelidade: `relations` e `asymmetries` batem com `relational_state_at`
           e `knowledge_at`;
        4. coerência evento↔delta: `actor_of(event_id)` é o ator do delta.
    """
    _check_event_matches_delta(graph, event_id, delta)
    t = delta.time_index
    active = _active_entities(graph, event_id, delta)

    return EnrichedContext(
        actor=_name(registry, delta.actor_id),
        action=delta.action,
        targets=tuple(_name(registry, e) for e in delta.target_ids),
        location=(_name(registry, delta.location_id) if delta.location_id is not None else None),
        witnesses=tuple(_name(registry, e) for e in delta.witnesses),
        causes=tuple(_prior_event(graph, registry, link) for link in delta.causal_links),
        facts_introduced=_fact_texts(graph, graph.facts_introduced_by(event_id)),
        facts_disclosed=_fact_texts(graph, graph.facts_disclosed_by(event_id)),
        facts_referenced=_fact_texts(graph, graph.facts_referenced_by(event_id)),
        relations=_relations(graph, registry, active, t),
        transitions=_transitions(graph, registry, delta),
        asymmetries=_asymmetries(graph, registry, event_id, active, t),
    )


# -- Lógica com peso teórico ----------------------------------------------


def _active_entities(graph: NarraeGraph, event_id: UUID, delta: Delta) -> frozenset[UUID]:
    """
    Entidades ativas do evento: ator ∪ alvos ∪ testemunhas ∪ pontas das
    `relational_changes` ∪ entidades de que tratam os fatos tocados (introduzidos,
    revelados e referenciados).

    Referenciados entram: o sujeito de um fato que motiva a ação é parte da
    motivação, mesmo ausente da cena; sem ele a prosa não recebe o estado
    relacional nem a assimetria que explicam o ato. Custo: `relations` cresce O(n²)
    nos ativos, e este é o primeiro corte se estourar.

    O local fica fora: entra só como nome. NON_CHARACTER (objetos) entram:
    participam de `relations`, nunca de `aware`/`unaware` (gate em `_asymmetries`).
    Conteúdo dos fatos lido do grafo (`fact_content`), pela regra de fontes de
    `enrich_context`.
    """
    active = {delta.actor_id, *delta.target_ids, *delta.witnesses}
    for change in delta.relational_changes:
        active |= {change.source_id, change.target_id}
    for fact in _touched_facts(graph, event_id):
        active.update(graph.fact_content(fact))
    return frozenset(active)


def _relations(
    graph: NarraeGraph, registry: EntityRegistry, active: frozenset[UUID], t: int
) -> tuple[RelationState, ...]:
    """
    Estado relacional corrente de todo par ordenado de ativos, por eixo, em `t` =
    `time_index` do evento (tempo da história, não ordem de geração: um flashback em
    `t=2` recebe o estado de `t=2`, como em `knowledge_at`). Inclui as transições
    deste delta: o contexto é composto depois do commit.

    Dirigido como a aresta: vínculo não correspondido aparece numa direção só; nada
    de simetria inferida. Pares reflexivos ficam fora.

    Fidelidade literal (invariante 3): é exatamente `relational_state_at` sobre os
    pares de ativos, sem deduplicar contra `transitions`: a redundância do `after`
    não retroativo é fundida no renderizador, onde custa tokens; aqui só tornaria o
    invariante condicional.
    """
    states = [
        RelationState(
            source=_name(registry, source),
            target=_name(registry, target),
            axis=axis,
            relation_type=relation_type,
        )
        for source in active
        for target in active
        if source != target
        for axis, relation_type in graph.relational_state_at(source, target, t).items()
    ]
    return tuple(sorted(states, key=lambda r: (r.source, r.target, r.axis)))


def _transitions(
    graph: NarraeGraph, registry: EntityRegistry, delta: Delta
) -> tuple[RelationTransition, ...]:
    """
    Transições relacionais deste delta, cada uma com o estado anterior do eixo.

    `before` = `relational_state_at(par, change.time_index - 1)[axis]`: a consulta
    devolve a aresta mais recente com `at <= t`, então `t - 1` é "estritamente antes
    da transição" (`time_index` é `int`), qualquer que seja o intervalo até a aresta
    anterior. O `t` é o da transição, não o do evento: na revelação retroativa os
    dois diferem.

    - Duplicata exata no delta (aceita pelo schema: aresta paralela inócua) vira
      uma transição só.
    - Transição nula (`before == after`, ou fim sem estado anterior) é omitida; o
      modelo a recusa.
    - Duas mudanças no mesmo par e eixo em `t` distintos formam cadeia
      (`None -> trusts -> distrusts`); a ordenação termina em `time_index` para que
      a cadeia saia cronológica, não na ordem em que o LLM listou.
    - `after` vem do delta: é a transição que ele comitou; reler do grafo seria
      consulta redundante.
    """
    # `RelationalChange` não é hashable (não é `frozen`): dedupe pela tupla
    # dos campos, sem mexer no schema.
    unique = {
        (c.source_id, c.target_id, c.relation_type, c.axis, c.time_index, c.reason_event): c
        for c in delta.relational_changes
    }
    ordered = sorted(
        unique.values(),
        key=lambda c: (
            _name(registry, c.source_id),
            _name(registry, c.target_id),
            c.axis,
            c.time_index,
        ),
    )
    transitions = []
    for change in ordered:
        before = graph.relational_state_at(
            change.source_id, change.target_id, change.time_index - 1
        ).get(change.axis)
        if before == change.relation_type or (
            before is None and change.relation_type == RELATION_ENDED
        ):
            continue
        transitions.append(
            RelationTransition(
                source=_name(registry, change.source_id),
                target=_name(registry, change.target_id),
                axis=change.axis,
                before=before,
                after=change.relation_type,
                retroactive=change.time_index < delta.time_index,
            )
        )
    return tuple(transitions)


def _asymmetries(
    graph: NarraeGraph,
    registry: EntityRegistry,
    event_id: UUID,
    active: frozenset[UUID],
    t: int,
) -> tuple[Asymmetry, ...]:
    """
    Assimetrias epistêmicas entre os personagens ativos em `t`: fatos que algum
    ativo CHARACTER conhece, tocados pelo evento ou sobre um ativo, e em que os
    ativos CHARACTER se dividem entre quem sabe e quem não sabe.

    - Só CHARACTER (tipo do registry): NON_CHARACTER não ocupa papel de crente e
      nunca "não sabe". Personagem sem AgentNode tem `knowledge_at` vazio e entra
      como `unaware`, a mesma leitura do invariante de acessibilidade.
    - `t` inclui o próprio evento: fato introduzido agora já é conhecido pelas
      testemunhas, então a assimetria aparece no evento em que nasce.
    - Candidatos partem do conhecimento dos ativos, não de um leitor reverso
      `facts_about`: fato que nenhum ativo conhece teria `aware` vazio e não seria
      assimetria de qualquer forma.
    - Primeira ordem apenas ("Bruno não sabe X", nunca "Ana não sabe que Bruno sabe
      X"): limitação declarada.
    - Custo: inclui fatos antigos sobre qualquer ativo, somado ao O(n²) de
      `relations`.
    """
    characters = [e for e in active if _entity_type(registry, e) is EntityType.CHARACTER]
    knowledge = {c: graph.knowledge_at(c, t) for c in characters}
    touched = _touched_facts(graph, event_id)
    candidates = {
        fact
        for known in knowledge.values()
        for fact in known
        if fact in touched or active & set(graph.fact_content(fact))
    }
    result = []
    for fact in candidates:
        aware = sorted(_name(registry, c) for c in characters if fact in knowledge[c])
        unaware = sorted(_name(registry, c) for c in characters if fact not in knowledge[c])
        if aware and unaware:
            result.append(Asymmetry(fact=_fact_text(graph, fact), aware=aware, unaware=unaware))
    return tuple(sorted(result, key=lambda a: (a.fact, a.aware, a.unaware)))


# -- Resolvedores (mecânicos) ------------------------------------------------


def _check_event_matches_delta(graph: NarraeGraph, event_id: UUID, delta: Delta) -> None:
    """Guarda barata contra `event_id` errado: o grafo e o delta precisam
    concordar sobre quem agiu."""
    actor = graph.actor_of(event_id) if event_id in graph.graph else None
    if actor != delta.actor_id:
        raise ContextError(
            f"evento {event_id} não corresponde ao delta (ator {actor} != {delta.actor_id})"
        )


def _touched_facts(graph: NarraeGraph, event_id: UUID) -> frozenset[UUID]:
    """Fatos que o evento introduz, revela ou referencia."""
    return frozenset(
        graph.facts_introduced_by(event_id)
        + graph.facts_disclosed_by(event_id)
        + graph.facts_referenced_by(event_id)
    )


def _name(registry: EntityRegistry, entity_id: UUID) -> str:
    record = registry.get_by_id(entity_id)
    if record is None:
        raise ContextError(f"entidade {entity_id} sem nome no registry")
    return record.name


def _entity_type(registry: EntityRegistry, entity_id: UUID) -> EntityType:
    record = registry.get_by_id(entity_id)
    if record is None:
        raise ContextError(f"entidade {entity_id} sem nome no registry")
    return record.entity_type


def _fact_text(graph: NarraeGraph, fact: UUID) -> str:
    text = graph.fact_text(fact)
    if not text:
        raise ContextError(f"fato {fact} sem texto")
    return text


def _fact_texts(graph: NarraeGraph, facts: list[UUID]) -> tuple[str, ...]:
    """Textos ordenados — a ordem das arestas no `MultiDiGraph` é de
    inserção, não semântica (invariante 1)."""
    return tuple(sorted(_fact_text(graph, f) for f in facts))


def _prior_event(graph: NarraeGraph, registry: EntityRegistry, link: CausalLink) -> PriorEvent:
    action = graph.action_of(link.from_event)
    if not action:
        raise ContextError(f"evento causal {link.from_event} sem ação")
    actor = graph.actor_of(link.from_event)
    return PriorEvent(actor=_name(registry, actor), action=action, edge_type=link.edge_type)

# == Lado do delta =========================================================
#
# `WorldState` é o estado serializado das camadas que o gerador de delta
# recebe. Modelo SEPARADO do `EnrichedContext`: os dois protegem invariantes
# opostos. A prosa é composta
# DEPOIS do commit, sobre um evento, e é livre de ids por construção; o
# estado do delta é composto ANTES do evento, sobre o mundo inteiro, e
# PRECISA de ids, porque o `Delta` cita entidades, eventos e fatos por UUID
# completo.
#
# Recorte temporal: o gerador escolhe o `time_index`, então não há
# instante em que cortar o conhecimento. Ele recebe, por fato, DESDE QUANDO
# cada personagem o conhece — o dado exato que decide a acessibilidade
# (`known_at <= t`), a revelação e o acoplamento. Relações saem só no corte
# mais recente: nenhum invariante valida o delta contra o estado relacional
# passado; histórico relacional para flashback é limitação declarada.


class EntityEntry(_Frozen):
    """Entidade citável em `actor_id`, `target_ids`, `location_id`,
    `witnesses`, `about_ids` e nas pontas de `relational_changes`."""

    id: UUID
    name: str = Field(min_length=1)
    entity_type: EntityType


class EventEntry(_Frozen):
    """
    Evento citável por `causal_links.from_event` e `reason_event`. Nunca a gênese:
    nenhum `causal_link` parte dela.

    `targets`: consumidor nomeado é a escolha de `causal_links`/`reason_event`. O
    caso mais comum de causa é a reação a algo dirigido a si, e sem os alvos o
    gerador não sabe quem foi atingido. Testemunhas não entram: o grafo não as
    guarda; o que importa delas (quem passou a saber o quê) chega pelo `known_by`.
    """

    id: UUID
    time_index: int
    actor: str = Field(min_length=1)
    action: str = Field(min_length=1)
    targets: tuple[str, ...] = ()


class Knower(_Frozen):
    """Personagem que conhece um fato e o instante a partir do qual o
    conhece (a aresta mais cedo, `knowledge_since`)."""

    name: str = Field(min_length=1)
    since: int


class FactEntry(_Frozen):
    """Fato citável por `facts_disclosed`, `facts_referenced` e
    `basis_facts`. `about` e `known_by` por nome: o id de cada entidade já
    está em `WorldState.entities`."""

    id: UUID
    text: str = Field(min_length=1)
    about: tuple[str, ...] = ()
    known_by: tuple[Knower, ...] = ()


class WorldState(_Frozen):
    """
    Estado das camadas para o gerador de delta.

    Invariantes protegidos:
        1. fechamento: ids citáveis = entidades do registry ∪ fatos do grafo ∪
           (eventos do grafo − {gênese}), nos dois sentidos;
        2. a gênese nunca aparece (nem id, nem a ação "estado inicial");
        3. fidelidade: `relations` = `relational_state_at` em `latest_time_index`;
           `known_by` = `knowledge_since`;
        4. determinismo;
        5. renderização: nenhum id sem nome ao lado.

    O modelo só garante forma (ids únicos); 1–3 são da composição.
    """

    entities: tuple[EntityEntry, ...] = Field(min_length=1)
    events: tuple[EventEntry, ...] = ()
    facts: tuple[FactEntry, ...] = ()
    relations: tuple[RelationState, ...] = ()
    latest_time_index: int

    @model_validator(mode="after")
    def _ids_unique(self) -> WorldState:
        ids = [e.id for e in self.entities] + [e.id for e in self.events]
        ids += [f.id for f in self.facts]
        if len(ids) != len(set(ids)):
            raise ValueError("id repetido no estado")
        return self

    def to_delta_prompt(self, *, facts: bool = True) -> str:
        """
        Bloco de estado para o gerador de delta. Ver `_render_world`. Par de
        `EnrichedContext.to_prose_prompt()`.

        `facts=False` (C2, sem a camada epistêmica): a seção de fatos não é
        renderizada, nem "(nenhum)", que nomearia o conceito. Só vale para estado sem
        fatos: um grafo de C2 com fato é defeito do sistema (a projeção do `DeltaC2`
        não gera op epistêmica) e levanta `ContextError`, em vez de esconder fatos que
        o validador não veria.
        """
        if not facts and self.facts:
            raise ContextError("estado com fatos renderizado sem a seção de fatos")
        return _render_world(self, facts=facts)


def compose_world_state(
    graph: NarraeGraph, registry: EntityRegistry, genesis_event: UUID
) -> WorldState:
    """
    Compõe o estado do mundo para o gerador de delta, antes do próximo evento.
    `genesis_event` explícito: vem de `BootstrapState.refs[BOOTSTRAP_EVENT_LABEL]` e
    o loop o carrega.

    Fontes: elenco do registry (nomes e tipos; ids = EntityNodes por construção);
    eventos, fatos, conhecimento e relações do grafo.
    """
    if genesis_event not in graph.events():
        raise ContextError(f"gênese {genesis_event} não é evento do grafo")
    entities = tuple(
        EntityEntry(id=r.id, name=r.name, entity_type=r.entity_type) for r in registry
    )
    events = _event_entries(graph, registry, genesis_event)
    latest = max(
        (graph.time_index_of(e) for e in graph.events() if graph.time_index_of(e) is not None),
        default=0,
    )
    return WorldState(
        entities=entities,
        events=events,
        facts=_fact_entries(graph, registry),
        relations=_relations(graph, registry, frozenset(r.id for r in registry), latest),
        latest_time_index=latest,
    )


def _event_entries(
    graph: NarraeGraph, registry: EntityRegistry, genesis_event: UUID
) -> tuple[EventEntry, ...]:
    """
    Eventos citáveis: todo EventNode do grafo menos a gênese, metade do invariante
    de fechamento. Um a menos deixa uma causa real fora do alcance do gerador; um a
    mais expõe a gênese, e com ela a ação `"estado inicial"` chegaria à prosa via
    `PriorEvent`.

    Evento sem `time_index` ou sem ação levanta `ContextError` (erro, nunca rótulo
    genérico): sem `t` o gerador não respeita a ordem causal ao citá-lo. No loop
    não ocorre: o `Delta` exige os dois.

    Ordem da história (`time_index`), não de geração: um flashback gerado depois
    aparece entre os eventos do seu `t`. Desempate por ator, ação e id:
    determinístico, independente da ordem de inserção.
    """
    entries = []
    for event in graph.events():
        if event == genesis_event:
            continue
        time_index = graph.time_index_of(event)
        action = graph.action_of(event)
        if time_index is None or not action:
            raise ContextError(f"evento {event} sem time_index ou sem ação")
        entries.append(
            EventEntry(
                id=event,
                time_index=time_index,
                actor=_name(registry, graph.actor_of(event)),
                action=action,
                targets=tuple(sorted(_name(registry, e) for e in graph.targets_of(event))),
            )
        )
    return tuple(sorted(entries, key=lambda e: (e.time_index, e.actor, e.action, str(e.id))))


def _fact_entries(graph: NarraeGraph, registry: EntityRegistry) -> tuple[FactEntry, ...]:
    """
    Fatos citáveis: todo FactNode do grafo, inclusive os do bootstrap (sem evento
    introdutor), a outra metade do fechamento. Cada um com o texto, as entidades de
    que trata e quem o conhece desde quando (`knowledge_since`).

    - `since is None` levanta `ContextError`, como evento sem `t`: o gerador não
      saberia a partir de quando pode usar o fato. No loop não ocorre.
    - Sem filtro por CHARACTER: o registry inteiro é iterado e o grafo decide.
      NON_CHARACTER nunca tem AgentNode (gate), então `knowledge_since` devolve
      `{}`; filtrar aqui seria segunda fonte de verdade para a mesma regra.
    - Fato que ninguém sabe entra, com `known_by` vazio: o gerador vê a verdade do
      mundo, o que permite uma descoberta coerente. Ponto cego: nenhum delta dá
      acesso a um fato existente que ninguém conhece (`facts_disclosed` exige que o
      ator saiba; `facts_introduced` cria nó novo), então a descoberta só é
      expressável como fato novo de mesmo conteúdo (instrução no prompt do delta;
      limitação declarada).
    """
    since_by_name = {r.name: graph.knowledge_since(r.id) for r in registry}
    entries = []
    for fact in graph.facts():
        knowers = []
        for name, since in since_by_name.items():
            if fact not in since:
                continue
            if since[fact] is None:
                raise ContextError(f"conhecimento de {name} sobre {fact} sem time_index")
            knowers.append(Knower(name=name, since=since[fact]))
        entries.append(
            FactEntry(
                id=fact,
                text=_fact_text(graph, fact),
                about=tuple(sorted(_name(registry, e) for e in graph.fact_content(fact))),
                known_by=tuple(sorted(knowers, key=lambda k: (k.since, k.name))),
            )
        )
    return tuple(sorted(entries, key=lambda f: (f.text, str(f.id))))


# -- Renderização do estado para o delta ----------------------------------

_ENTITY_TYPE_PT: dict[EntityType, str] = {
    EntityType.CHARACTER: "personagem",
    EntityType.NON_CHARACTER: "objeto/local",
}
"""Tipo de entidade -> português; enum fechado."""

_NONE = "- (nenhum)"


def _render_world(state: WorldState, *, facts: bool = True) -> str:
    """
    Bloco de estado em português, determinístico, para o gerador de delta. Só o
    bloco: ensinar qual campo do `Delta` recebe qual id é da instrução do prompt; o
    bloco descreve o mundo, não o schema.

    Invariantes protegidos:
        1. fechamento no texto: os UUIDs que aparecem são exatamente os citáveis,
           cada um uma vez (um id esquecido aqui fica fora do alcance do LLM, mesmo
           estando no modelo);
        2. todo id na mesma linha do seu nome ou texto (`[id] nome`);
        3. determinismo.

    Escolhas de formato:
        - eixo como valor do enum (`[affection]`), não traduzido, ao contrário da
          prosa: o `Delta` exige o valor do enum, e traduzir obrigaria o LLM a
          traduzir de volta (`ValidationError`). `relation_type` literal.
        - as quatro seções sempre renderizadas, com "(nenhum)" quando vazias (a de
          fatos não existe em C2), ao contrário da prosa, onde a seção vazia vira
          narrativa. Aqui a omissão convida o LLM a inventar um id
          (`ConstructionError`, retry gasto); no primeiro evento, diz
          explicitamente que não há causa citável.
        - fato sem conhecedor sai como "ninguém sabe ainda".
    """
    lines = ["Elenco:"]
    lines += [
        f"- [{e.id}] {e.name} ({_ENTITY_TYPE_PT[e.entity_type]})" for e in state.entities
    ]

    lines.append("Eventos anteriores, em ordem da história (citáveis como causa):")
    for e in state.events:
        targets = f" → {_join(e.targets)}" if e.targets else ""
        lines.append(f"- [{e.id}] t={e.time_index} · {e.actor}{targets}: {_clause(e.action)}.")
    if not state.events:
        lines.append(_NONE)

    if facts:
        _render_facts(state, lines)

    lines.append(f"Relações vigentes em t={state.latest_time_index} (dirigidas, por eixo):")
    lines += [
        f"- {r.source} → {r.target} [{r.axis.value}]: {r.relation_type}" for r in state.relations
    ]
    if not state.relations:
        lines.append(_NONE)

    lines.append(f"Instante mais recente da história: t={state.latest_time_index}.")
    return "\n".join(lines)


def _render_facts(state: WorldState, lines: list[str]) -> None:
    """Seção de fatos de `_render_world`. Fora dela só em C2."""
    lines.append("Fatos estabelecidos e quem os conhece:")
    for f in state.facts:
        about = f" (sobre {_join(f.about)})" if f.about else ""
        knowers = (
            "; ".join(f"{k.name} desde t={k.since}" for k in f.known_by)
            if f.known_by
            else "ninguém sabe ainda"
        )
        lines.append(f"- [{f.id}] {_clause(f.text)}{about}. Sabem: {knowers}.")
    if not state.facts:
        lines.append(_NONE)
