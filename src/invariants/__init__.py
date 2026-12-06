"""Invariantes formais do grafo único tipado.

O validador determinístico verifica os invariantes antes de consolidar o delta.
Em violação o delta é descartado e a geração reiniciada, até três tentativas;
depois, fallback mínimo-seguro.

Cobertura:
    - causal:     ausência de ciclos; ordem temporal das dependências
    - relacional: mudança-com-causa; consistência temporal das transições;
                  boa-definição por eixo
    - epistêmica: acessibilidade prévia do fato; papel de crente exclusivo de
                  CHARACTER; quem revela precisa ter sabido
    - acoplamento relacional↔epistêmico

Contrato: cada invariante recebe um `NarraeGraph` e devolve `list[Violation]`;
lista vazia é grafo válido. Nunca bool nem exceção: a lista alimenta as
mensagens de retry e a análise de violações por classe.

Todo invariante é sólido (nunca acusa violação que não existe) mas não
necessariamente completo: silêncio significa "nenhuma violação demonstrável com
o que existe", não "validado como coerente". Solidez é o que o loop precisa, já
que um falso positivo dispararia retry/fallback sobre um delta correto.

Nenhum invariante usa ordem de inserção, que é ordem de discurso (revelação
retroativa, flashback); a ordem narrativa vem só de `time_index`. As guardas
`add_*_edge` validam integridade referencial (`ValueError`) e os invariantes,
regras de domínio (`Violation`); a redundância é proposital: os invariantes não
presumem que o grafo passou pelas guardas e valem também para grafo montado fora
delas.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import StrEnum
from uuid import UUID

import networkx as nx
from pydantic import BaseModel

from src.graph import LayerType, NarraeGraph, NodeKind, edge_grants_knowledge
from src.registry import EntityType


class InvariantType(StrEnum):
    """
    Identificador de invariante, no mesmo padrão de `LayerType`/`NodeKind`: evita
    comparação por string solta e dá ao log e à auditoria uma chave estável para
    estratificar violações por classe.
    """

    CAUSAL_ACYCLIC = "causal_acyclic"
    CAUSAL_TEMPORAL_ORDER = "causal_temporal_order"
    RELATIONAL_CHANGE_WITH_CAUSE = "relational_change_with_cause"
    RELATIONAL_TEMPORAL_ORDER = "relational_temporal_order"
    RELATIONAL_AXIS_CONSISTENCY = "relational_axis_consistency"
    EPISTEMIC_ACCESSIBILITY = "epistemic_accessibility"
    EPISTEMIC_AGENT_IS_CHARACTER = "epistemic_agent_is_character"
    EPISTEMIC_DISCLOSURE_SOURCE = "epistemic_disclosure_source"
    RELATIONAL_EPISTEMIC_COUPLING = "relational_epistemic_coupling"


class Violation(BaseModel):
    """Uma violação de invariante detectada no grafo."""

    layer: LayerType
    invariant: InvariantType
    reason: str


def _causal_subgraph(graph: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """
    Subview só das arestas causais.

    Necessário porque o grafo é único e acumula arestas de outras camadas: a
    aciclicidade não pode enxergá-las. Não filtra por `layer` de nó:
    `add_causal_edge` já garante que os dois lados são nós CAUSAL.
    """

    def filter_edge(u: object, v: object, k: object) -> bool:
        return graph.edges[u, v, k].get("layer") == LayerType.CAUSAL

    return nx.subgraph_view(graph, filter_edge=filter_edge)


def _edges_in_layer(graph: nx.MultiDiGraph, layer: LayerType):
    """Itera `(source, target, key, data)` das arestas de uma camada."""
    for u, v, key, data in graph.edges(keys=True, data=True):
        if data.get("layer") == layer:
            yield u, v, key, data


def check_causal_acyclic(narrae_graph: NarraeGraph) -> list[Violation]:
    """
    Invariante central da camada causal: o subgrafo de arestas causais precisa ser
    um DAG.

    Reporta um ciclo de exemplo via `nx.find_cycle`, não todos: a enumeração
    exaustiva não tem consumidor nomeado, e com `time_index` todo ciclo já gera ao
    menos uma violação de `check_causal_temporal_order`. No loop delta-first o
    grafo chega validado, então uma violação nova tipicamente introduz um único
    ciclo (o caminho de volta que a aresta proposta fechou).

    Quando todo evento tem `time_index`, `check_causal_temporal_order` é
    estritamente mais forte (um ciclo exigiria `t < t`). Os dois coexistem porque as
    violações são estratificadas por classe e porque um grafo montado fora das
    guardas pode não ter `time_index`, caso em que só a aciclicidade dispara.
    """
    causal_view = _causal_subgraph(narrae_graph.graph)
    if nx.is_directed_acyclic_graph(causal_view):
        return []
    cycle = nx.find_cycle(causal_view)
    return [
        Violation(
            layer=LayerType.CAUSAL,
            invariant=InvariantType.CAUSAL_ACYCLIC,
            reason=f"causal cycle: {cycle}",
        )
    ]


def check_causal_temporal_order(narrae_graph: NarraeGraph) -> list[Violation]:
    """
    Ordem temporal da camada causal: toda aresta causal `e1 -> e2` exige
    `e1.time_index < e2.time_index`. Causa antes do efeito.

    Vale para os três `CausalEdgeType`, todos relações de ordenação. Sólido por
    construção: nenhuma dependência aponta para trás no tempo.

    Não verifica que `time_index` cresce com a ordem de geração: um flashback
    gerado no turno 9 tem legitimamente `time_index` menor que o do evento
    anterior. Verifica a coerência entre dependências declaradas e índices, não a
    sequência de emissão.
    """
    graph = narrae_graph.graph
    violations: list[Violation] = []

    for u, v, _key, data in _edges_in_layer(graph, LayerType.CAUSAL):
        source_time = graph.nodes[u].get("time_index")
        target_time = graph.nodes[v].get("time_index")
        if source_time is None or target_time is None:
            continue

        if source_time >= target_time:
            violations.append(
                Violation(
                    layer=LayerType.CAUSAL,
                    invariant=InvariantType.CAUSAL_TEMPORAL_ORDER,
                    reason=(
                        f"causal edge {u} -> {v} ({data.get('edge_type')}) "
                        f"requires source before target, but source is at "
                        f"time_index {source_time} and target at {target_time}"
                    ),
                )
            )
    return violations


def check_relational_has_cause(narrae_graph: NarraeGraph) -> list[Violation]:
    """
    Invariante mudança-com-causa: toda alteração no estado de uma relação está
    associada a um evento causal que a justifique.

    Cada aresta relacional precisa de `reason_event` apontando para um EventNode
    existente na camada causal. Sólido: só acusa aresta comprovadamente desancorada
    (sem o campo, ou apontando para nó inexistente ou não causal). Independe da
    semântica de `relation_type`.
    """
    graph = narrae_graph.graph
    violations: list[Violation] = []

    for u, v, _key, data in _edges_in_layer(graph, LayerType.RELATIONAL):
        relation_type = data.get("relation_type")
        reason_event = data.get("reason_event")

        if reason_event is None:
            detail = "no reason_event"
        elif reason_event not in graph:
            detail = f"reason_event {reason_event} does not exist"
        elif graph.nodes[reason_event].get("layer") != LayerType.CAUSAL:
            detail = f"reason_event {reason_event} is not a causal event"
        else:
            continue

        violations.append(
            Violation(
                layer=LayerType.RELATIONAL,
                invariant=InvariantType.RELATIONAL_CHANGE_WITH_CAUSE,
                reason=(
                    f"relational change {u}->{v} ({relation_type}) "
                    f"is not anchored to a causal event: {detail}"
                ),
            )
        )
    return violations


def check_relational_temporal_consistency(
    narrae_graph: NarraeGraph,
) -> list[Violation]:
    """
    Consistência temporal das transições relacionais: a transição não pode vigorar
    antes do evento que a causou.

    Acusa quando `edge.time_index < reason_event.time_index` (efeito antes da
    causa). Sólido por construção. Revelação retroativa ("essa aliança vinha de
    antes") insere tarde uma aresta de `time_index` baixo cujo `reason_event`
    também é baixo: consistente, e corretamente não acusada. Foreshadowing é o caso
    simétrico; nenhum dos dois é detectável, nem deve ser.

    Não modela conflito semântico entre tipos de relação (divórcio exige casamento
    anterior), que exigiria vocabulário fechado de `relation_type`; limitação
    declarada (`relation_type_semantics_unchecked`).

    Não reporta arestas já acusadas por `check_relational_has_cause`: sem
    `reason_event` válido não há o que comparar, e duplicar a aresta em duas
    classes distorceria a estratificação por classe.
    """
    graph = narrae_graph.graph
    violations: list[Violation] = []

    for u, v, _key, data in _edges_in_layer(graph, LayerType.RELATIONAL):
        reason_event = data.get("reason_event")
        if reason_event is None or reason_event not in graph:
            continue
        if graph.nodes[reason_event].get("layer") != LayerType.CAUSAL:
            continue

        edge_time = data.get("time_index")
        cause_time = graph.nodes[reason_event].get("time_index")
        if edge_time is None or cause_time is None:
            continue

        if edge_time < cause_time:
            violations.append(
                Violation(
                    layer=LayerType.RELATIONAL,
                    invariant=InvariantType.RELATIONAL_TEMPORAL_ORDER,
                    reason=(
                        f"relational change {u}->{v} "
                        f"({data.get('relation_type')}) at time_index "
                        f"{edge_time} precedes its cause, event "
                        f"{reason_event} at time_index {cause_time}"
                    ),
                )
            )
    return violations


def check_relational_axis_consistency(
    narrae_graph: NarraeGraph,
) -> list[Violation]:
    """
    Boa-definição do estado relacional: um par ordenado não pode ocupar dois
    estados distintos no mesmo eixo no mesmo `time_index`.

    Dentro de um eixo os estados são mutuamente exclusivos (`RelationAxis`), então
    "Ana ama Bruno" e "Ana odeia Bruno" simultâneos no eixo AFFECTION são estado
    indefinido, não ambivalência. Isso garante que `relational_state_at` tenha
    resposta única, sem desempate por ordem de inserção.

    Sólido e independente de semântica: só precisa saber que os tipos estão no
    mesmo eixo. A precedência entre tipos de um eixo (divórcio exige casamento
    antes) não é verificada (limitação declarada).

    Consequência aceita: dois sinônimos no mesmo par, eixo e `time_index`
    (`allied_with` e `ally_of`) são acusados como estados distintos. Em instantes
    diferentes não há conflito, porque vale o mais recente. Falso positivo
    restrito, declarado.

    Estados em eixos diferentes coexistem: irmãos e rivais ao mesmo tempo é
    legítimo, e é por isso que o eixo existe.
    """
    graph = narrae_graph.graph
    seen: dict[tuple[object, object, object], dict[int, str]] = {}
    violations: list[Violation] = []

    for u, v, _key, data in _edges_in_layer(graph, LayerType.RELATIONAL):
        axis, at = data.get("axis"), data.get("time_index")
        relation = data.get("relation_type")
        if axis is None or at is None:
            continue

        bucket = seen.setdefault((u, v, axis), {})
        if at in bucket and bucket[at] != relation:
            violations.append(
                Violation(
                    layer=LayerType.RELATIONAL,
                    invariant=InvariantType.RELATIONAL_AXIS_CONSISTENCY,
                    reason=(
                        f"relation {u}->{v} holds two states on axis "
                        f"'{axis}' at time_index {at}: "
                        f"'{bucket[at]}' and '{relation}'"
                    ),
                )
            )
        else:
            bucket[at] = relation
    return violations


def check_epistemic_accessibility(narrae_graph: NarraeGraph) -> list[Violation]:
    """
    Invariante da camada epistêmica: todo fato usado como base de ação por um
    personagem tenha sido previamente acessível a ele.

    Para cada evento, cada fato em `facts_referenced` exige uma aresta de
    conhecimento do AgentNode do `actor_id` até o FactNode, com `time_index` não
    posterior ao do evento. É a classe de violação que H2 mede: personagem agindo
    sobre conhecimento que formalmente não possui.

    A comparação é `<=`, não `<`: quem testemunha um fato no evento 5 pode agir
    sobre ele ainda no evento 5 (reação imediata); exigir ordem estrita produziria
    falso positivo e quebraria a solidez. Isso afrouxa a leitura literal de
    "eventos anteriores".

    Três formas de violação, todas sólidas: o ator não tem AgentNode (não ocupa
    papel de crente, logo não sabe nada), o nó referenciado não é um fato, ou
    nenhuma aresta de conhecimento o torna acessível a tempo. Aresta existente sem
    `time_index` é ignorada: sem o dado não há como provar violação.

    Lê `facts_referenced` e `actor_id` pelas arestas inter-camada
    EVENT_REFERENCES_FACT e EVENT_ACTOR, não por atributos: a travessia
    causal → epistêmica e causal → relacional é o que caracteriza esta checagem
    como cross-layer.
    """
    graph = narrae_graph.graph
    violations: list[Violation] = []

    for event_id, attrs in graph.nodes(data=True):
        if attrs.get("kind") != NodeKind.EVENT:
            continue
        referenced = narrae_graph.facts_referenced_by(event_id)
        for detail in _inaccessible_to_actor(narrae_graph, event_id, referenced):
            violations.append(
                Violation(
                    layer=LayerType.EPISTEMIC,
                    invariant=InvariantType.EPISTEMIC_ACCESSIBILITY,
                    reason=(
                        f"event {event_id} references a fact its actor "
                        f"cannot access: {detail}"
                    ),
                )
            )
    return violations


def check_epistemic_disclosure_source(narrae_graph: NarraeGraph) -> list[Violation]:
    """
    Invariante da camada epistêmica: quem revela um fato precisa tê-lo sabido. Todo
    fato ligado ao evento por EVENT_DISCLOSES_FACT exige do ator o mesmo que
    `check_epistemic_accessibility` exige de um fato usado como base de ação:
    AgentNode e aresta de conhecimento com `time_index` não posterior ao do evento.

    É o caso particular em que o fato é o objeto da ação e não a base dela. A regra
    mora num só lugar, `_inaccessible_to_actor`: duas cópias poderiam divergir e
    acusar um ator por revelar o que o outro invariante deixa ele usar.

    Depende de a propagação (`src/propagation`) não dar aresta ao ator por
    `facts_disclosed`; se desse, o grafo pós-propagação sempre satisfaria esta
    checagem.
    """
    violations: list[Violation] = []

    for event_id, attrs in narrae_graph.graph.nodes(data=True):
        if attrs.get("kind") != NodeKind.EVENT:
            continue
        disclosed = narrae_graph.facts_disclosed_by(event_id)
        for detail in _inaccessible_to_actor(narrae_graph, event_id, disclosed):
            violations.append(
                Violation(
                    layer=LayerType.EPISTEMIC,
                    invariant=InvariantType.EPISTEMIC_DISCLOSURE_SOURCE,
                    reason=(
                        f"event {event_id} discloses a fact its actor "
                        f"never knew: {detail}"
                    ),
                )
            )
    return violations


def check_relational_epistemic_coupling(narrae_graph: NarraeGraph) -> list[Violation]:
    """Acoplamento relacional↔epistêmico: toda base declarada de uma mudança
    relacional precisa estar acessível à origem da mudança no `time_index` da
    transição.

    É o único invariante que liga duas camadas derivadas sem mediação da causal:
    parte da aresta relacional (`basis_facts`), chega ao AgentNode da origem pelo
    acoplamento de identidade AGENT_OF_ENTITY (Kivelä et al., 2014) e confere as
    arestas de conhecimento. É o análogo relacional do vazamento que H2 mede: o
    personagem também não muda de posição em relação a alguém com base no que não
    sabe.

    Só a dependência declarada é verificada. Mudança sem base (palpite, ou canal que
    o grafo não modela) é legítima: exigir conhecimento sem declaração quebraria a
    solidez. O alvo não é verificado: vínculo não correspondido e desconfiança
    secreta são legítimos (ser odiado sem saber).

    O instante é o da transição, não o do evento que a declara: numa revelação
    retroativa, a aliança datada em t=1 com base num fato que a origem só aprendeu
    em t=3 é acusada.

    Uma violação por fato inacessível, independente de `check_relational_has_cause`.
    A regra de acessibilidade mora em `_inaccessible_to`, compartilhada com os
    invariantes epistêmicos.
    """
    violations: list[Violation] = []

    for source, target, _key, data in _edges_in_layer(
        narrae_graph.graph, LayerType.RELATIONAL
    ):
        at = data.get("time_index")
        basis = data.get("basis_facts", ())
        for detail in _inaccessible_to(narrae_graph, source, at, basis, role="source"):
            violations.append(
                Violation(
                    layer=LayerType.RELATIONAL,
                    invariant=InvariantType.RELATIONAL_EPISTEMIC_COUPLING,
                    reason=(
                        f"relational change {source}->{target} "
                        f"({data.get('relation_type')}) at time_index {at} rests "
                        f"on a fact its source cannot access: {detail}"
                    ),
                )
            )
    return violations


def _inaccessible_to_actor(
    narrae_graph: NarraeGraph, event_id: UUID, fact_ids: list[UUID]
) -> list[str]:
    """
    `_inaccessible_to` com sujeito e instante tirados do evento (o ator e o
    `time_index` do evento). Usado por `check_epistemic_accessibility` e
    `check_epistemic_disclosure_source`, com `role="actor"`.
    """
    return _inaccessible_to(
        narrae_graph,
        narrae_graph.actor_of(event_id),
        narrae_graph.graph.nodes[event_id].get("time_index"),
        fact_ids,
        role="actor",
    )


def _inaccessible_to(
    narrae_graph: NarraeGraph,
    entity_id: UUID | None,
    at: int | None,
    fact_ids: Sequence[UUID],
    role: str,
) -> list[str]:
    """
    Para cada fato de `fact_ids` que `entity_id` não tem acessível até `at`, um
    texto com a causa. Lista vazia quando todos são acessíveis (ou não há fatos).

    Fonte única da regra "a entidade conhecia o fato a tempo". Três consumidores,
    que diferem só no sujeito e no instante: o ator do evento no `time_index` do
    evento (acessibilidade e revelação) e a origem de uma mudança relacional no
    `time_index` da transição (acoplamento). Duas cópias poderiam divergir, e o
    validador acusaria numa camada o que permite na outra.

    Três causas, todas com prova: o nó não é fato, a entidade não tem AgentNode, ou
    nenhuma aresta de conhecimento o torna acessível até `at` (regra em
    `edge_grants_knowledge`, inclusive o silêncio quando falta `time_index`).
    `role` só nomeia o sujeito no texto.
    """
    if not fact_ids:
        return []

    graph = narrae_graph.graph
    agent_node = narrae_graph.find_agent_node(entity_id) if entity_id is not None else None

    details: list[str] = []
    for fact_id in fact_ids:
        if graph.nodes[fact_id].get("kind") != NodeKind.FACT:
            details.append(f"referenced node {fact_id} is not a fact")
        elif agent_node is None:
            details.append(
                f"{role} {entity_id} has no epistemic agent node, so it knows no facts"
            )
        elif not _knows_by(graph, agent_node, fact_id, at):
            details.append(
                f"{role} {entity_id} has no knowledge edge to fact "
                f"{fact_id} at or before time_index {at}"
            )
    return details


def check_epistemic_agent_is_character(narrae_graph: NarraeGraph) -> list[Violation]:
    """
    Gate estrutural da camada epistêmica: o papel de crente (AgentNode) é exclusivo
    de entidades CHARACTER.

    Para cada AgentNode, resolve a entidade relacional acoplada via AGENT_OF_ENTITY
    e lê seu `entity_type`, armazenado no EntityNode por `add_entity_node` e não
    consultado no EntityRegistry: isso mantém a checagem computável só com o
    grafo, inclusive quando ele é montado fora do pipeline de geração.

    Só acusa quando o tipo é conhecido e é NON_CHARACTER. `entity_type is None` (nó
    criado sem essa informação, ou entidade inexistente) não produz violação:
    silêncio por falta de dado, nunca acusação por ausência de prova.

    Sem esta checagem nada impediria `add_agent_node` de criar um AgentNode para
    uma entidade NON_CHARACTER (uma espada), que passaria a "conhecer" fatos e agir
    sobre eles sem nenhum invariante reclamar.
    """
    graph = narrae_graph.graph
    violations: list[Violation] = []

    for agent_id, attrs in graph.nodes(data=True):
        if attrs.get("kind") != NodeKind.AGENT:
            continue
        entity_id = narrae_graph.entity_of_agent(agent_id)
        if entity_id is None:
            continue  # AgentNode sem acoplamento — estrutura incompleta,
            # não é a violação que esta checagem mede

        entity_type = narrae_graph.entity_type_of(entity_id)
        if entity_type == EntityType.NON_CHARACTER:
            violations.append(
                Violation(
                    layer=LayerType.EPISTEMIC,
                    invariant=InvariantType.EPISTEMIC_AGENT_IS_CHARACTER,
                    reason=(
                        f"agent node {agent_id} is coupled to entity "
                        f"{entity_id}, whose entity_type is NON_CHARACTER; "
                        "only CHARACTER entities may hold the believer role"
                    ),
                )
            )
    return violations


def _knows_by(
    graph: nx.MultiDiGraph, agent: object, fact: object, event_time: int | None
) -> bool:
    """
    Existe aresta de conhecimento `agent -> fact` acessível até `event_time`? Basta
    uma: uma tardia não esconde uma cedo, em qualquer ordem de inserção. A regra de
    acessibilidade (inclusive o silêncio por falta de `time_index`) mora em
    `edge_grants_knowledge` (`src/graph`), compartilhada com
    `NarraeGraph.knowledge_at`.
    """
    edges = graph.get_edge_data(agent, fact)
    if not edges:
        return False
    return any(edge_grants_knowledge(data, event_time) for data in edges.values())


InvariantCheck = Callable[[NarraeGraph], list[Violation]]

INVARIANTS: list[InvariantCheck] = [
    check_causal_acyclic,
    check_causal_temporal_order,
    check_relational_has_cause,
    check_relational_temporal_consistency,
    check_relational_axis_consistency,
    check_epistemic_accessibility,
    check_epistemic_agent_is_character,
    check_epistemic_disclosure_source,
    check_relational_epistemic_coupling,
]

_C, _R, _E = LayerType.CAUSAL, LayerType.RELATIONAL, LayerType.EPISTEMIC

INVARIANT_READS: dict[InvariantCheck, frozenset[LayerType]] = {
    check_causal_acyclic: frozenset({_C}),
    check_causal_temporal_order: frozenset({_C}),
    check_relational_has_cause: frozenset({_R, _C}),
    check_relational_temporal_consistency: frozenset({_R, _C}),
    check_relational_axis_consistency: frozenset({_R}),
    check_epistemic_accessibility: frozenset({_E, _C, _R}),
    check_epistemic_agent_is_character: frozenset({_E, _R}),
    check_epistemic_disclosure_source: frozenset({_E, _C, _R}),
    check_relational_epistemic_coupling: frozenset({_R, _E}),
}
"""
Camadas que cada invariante lê, não a `layer` da `Violation` que ele emite. A
diferença importa no acoplamento: acusa como RELATIONAL, mas só existe sobre a
camada epistêmica (arestas de conhecimento via `AGENT_OF_ENTITY`).
Mudança-com-causa e ordem relacional leem o `time_index` do `reason_event`, que
é nó causal; acessibilidade e revelação leem ator e evento
(causal → relacional) além do bipartido.
"""


def invariants_for(layers: frozenset[LayerType]) -> tuple[InvariantCheck, ...]:
    """
    Invariantes de uma configuração de camadas: os de `INVARIANTS` cujas camadas
    lidas estão todas presentes, na ordem de `INVARIANTS`. Uma condição
    experimental é um conjunto de camadas (C2 = causal + relacional, C3 = as três;
    o mapa mora em `src/loop`): sem uma camada, nenhum check que a leia roda. É o
    que faz C2→C3 ser a ablação da camada epistêmica como bloco (H2), e não de um
    invariante solto.

    Check sem entrada em `INVARIANT_READS` é `KeyError`, nunca omissão silenciosa.
    """
    return tuple(check for check in INVARIANTS if INVARIANT_READS[check] <= layers)