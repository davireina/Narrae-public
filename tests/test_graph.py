"""Testes da rede multicamada tipada e das arestas intra e
inter-camada.

Sem dependência do EntityRegistry real — `entity_id` é tratado como um
UUID opaco, exatamente como o NarraeGraph o enxerga. Não testa invariantes
(isso é `src/invariants`) nem o invariante de acoplamento; testa
estrutura de criação e as guardas de integridade referencial.
"""

from __future__ import annotations

from uuid import uuid4

import networkx as nx
import pytest

from src.graph import (
    CausalEdgeType,
    InterLayerType,
    LayerType,
    NarraeGraph,
    NodeKind,
    RelationAxis,
)

# -- Camada relacional ----------------------------------------------------


def test_add_entity_node_uses_entity_id_as_node_id():
    graph = NarraeGraph()
    entity_id = uuid4()

    node_id = graph.add_entity_node(entity_id)

    assert node_id == entity_id
    attrs = graph.graph.nodes[entity_id]
    assert attrs["layer"] == LayerType.RELATIONAL
    assert attrs["kind"] == NodeKind.ENTITY


def test_add_entity_node_is_idempotent():
    graph = NarraeGraph()
    entity_id = uuid4()

    graph.add_entity_node(entity_id)
    graph.add_entity_node(entity_id)

    assert graph.graph.number_of_nodes() == 1


def test_add_entity_node_raises_on_id_collision_with_other_kind():
    graph = NarraeGraph()
    colliding_id = uuid4()
    graph.graph.add_node(colliding_id, layer=LayerType.CAUSAL, kind=NodeKind.EVENT)

    with pytest.raises(ValueError):
        graph.add_entity_node(colliding_id)


def test_add_relational_edge_stores_type_cause_and_time_index():
    graph = NarraeGraph()
    a = graph.add_entity_node(uuid4())
    b = graph.add_entity_node(uuid4())
    event = graph.add_event_node(actor_id=a, time_index=3)

    graph.add_relational_edge(
        a,
        b,
        relation_type="rival_of",
        axis=RelationAxis.ALLIANCE,
        reason_event=event,
        time_index=9,
    )

    edge_data = graph.graph.get_edge_data(a, b)
    assert any(
        d["relation_type"] == "rival_of"
        and d["reason_event"] == event
        and d["time_index"] == 9
        and d["layer"] == LayerType.RELATIONAL
        for d in edge_data.values()
    )


def test_add_relational_edge_allows_multiple_relations_between_same_pair():
    graph = NarraeGraph()
    a = graph.add_entity_node(uuid4())
    b = graph.add_entity_node(uuid4())
    event = graph.add_event_node(actor_id=a, time_index=0)

    graph.add_relational_edge(
        a,
        b,
        relation_type="sibling_of",
        axis=RelationAxis.KINSHIP,
        reason_event=event,
        time_index=0,
    )
    graph.add_relational_edge(
        a,
        b,
        relation_type="rival_of",
        axis=RelationAxis.ALLIANCE,
        reason_event=event,
        time_index=0,
    )

    assert graph.graph.number_of_edges(a, b) == 2


def test_add_relational_edge_raises_on_missing_endpoint():
    graph = NarraeGraph()
    b = graph.add_entity_node(uuid4())
    event = graph.add_event_node(actor_id=b, time_index=0)
    with pytest.raises(ValueError, match="not found"):
        graph.add_relational_edge(
            uuid4(),
            b,
            relation_type="x",
            axis=RelationAxis.ALLIANCE,
            reason_event=event,
            time_index=0,
        )


def test_add_relational_edge_raises_on_non_entity_endpoint():
    graph = NarraeGraph()
    a = graph.add_entity_node(uuid4())
    event = graph.add_event_node(actor_id=a, time_index=0)
    with pytest.raises(ValueError, match="not a ENTITY node"):
        graph.add_relational_edge(
            a,
            event,
            relation_type="x",
            axis=RelationAxis.ALLIANCE,
            reason_event=event,
            time_index=0,
        )


def test_add_relational_edge_raises_on_non_event_reason():
    graph = NarraeGraph()
    a = graph.add_entity_node(uuid4())
    b = graph.add_entity_node(uuid4())
    with pytest.raises(ValueError, match="not a EVENT node"):
        graph.add_relational_edge(
            a,
            b,
            relation_type="x",
            axis=RelationAxis.ALLIANCE,
            reason_event=b,
            time_index=0,
        )


def test_add_relational_edge_stores_basis_facts_as_tuple():
    """A base declarada fica como atributo da aresta (mesma exceção
    de `reason_event`); sem base, tupla vazia."""
    graph = NarraeGraph()
    a = graph.add_entity_node(uuid4())
    b = graph.add_entity_node(uuid4())
    event = graph.add_event_node(actor_id=a, time_index=1)
    fact = graph.add_fact_node([b], introduced_by=event)

    graph.add_relational_edge(
        a, b, relation_type="distrusts", axis=RelationAxis.AFFECTION,
        reason_event=event, time_index=1, basis_facts=[fact],
    )
    graph.add_relational_edge(
        a, b, relation_type="rival_of", axis=RelationAxis.ALLIANCE,
        reason_event=event, time_index=1,
    )

    by_type = {d["relation_type"]: d for d in graph.graph.get_edge_data(a, b).values()}
    assert by_type["distrusts"]["basis_facts"] == (fact,)
    assert by_type["rival_of"]["basis_facts"] == ()


def test_add_relational_edge_basis_is_not_an_edge():
    """A base não cria aresta relacional → fato: o NetworkX não liga aresta
    a nó, e uma aresta partindo da entidade não identificaria a transição."""
    graph = NarraeGraph()
    a = graph.add_entity_node(uuid4())
    b = graph.add_entity_node(uuid4())
    event = graph.add_event_node(actor_id=a, time_index=1)
    fact = graph.add_fact_node([b], introduced_by=event)
    before = graph.graph.number_of_edges()

    graph.add_relational_edge(
        a, b, relation_type="distrusts", axis=RelationAxis.AFFECTION,
        reason_event=event, time_index=1, basis_facts=[fact],
    )

    assert graph.graph.number_of_edges() == before + 1
    assert not graph.graph.has_edge(a, fact)


@pytest.mark.parametrize("bad", ["missing", "event"])
def test_add_relational_edge_raises_on_non_fact_basis(bad):
    graph = NarraeGraph()
    a = graph.add_entity_node(uuid4())
    b = graph.add_entity_node(uuid4())
    event = graph.add_event_node(actor_id=a, time_index=1)
    basis = uuid4() if bad == "missing" else event
    with pytest.raises(ValueError, match="basis fact"):
        graph.add_relational_edge(
            a, b, relation_type="x", axis=RelationAxis.AFFECTION,
            reason_event=event, time_index=1, basis_facts=[basis],
        )


def test_relational_state_keeps_latest_per_axis():
    """Aliança evolui; parentesco permanece. Eixos diferentes coexistem —
    é por isso que a partição por eixo existe, em vez de 'a última
    aresta do par vence'."""
    graph = NarraeGraph()
    ana = graph.add_entity_node(uuid4())
    bruno = graph.add_entity_node(uuid4())
    e0 = graph.add_event_node(actor_id=ana, time_index=0)
    e9 = graph.add_event_node(actor_id=ana, time_index=9)

    graph.add_relational_edge(
        ana,
        bruno,
        relation_type="sibling_of",
        axis=RelationAxis.KINSHIP,
        reason_event=e0,
        time_index=0,
    )
    graph.add_relational_edge(
        ana,
        bruno,
        relation_type="allied_with",
        axis=RelationAxis.ALLIANCE,
        reason_event=e0,
        time_index=2,
    )
    graph.add_relational_edge(
        ana,
        bruno,
        relation_type="estranged_from",
        axis=RelationAxis.ALLIANCE,
        reason_event=e9,
        time_index=9,
    )

    assert graph.relational_state_at(ana, bruno, 10) == {
        RelationAxis.KINSHIP: "sibling_of",
        RelationAxis.ALLIANCE: "estranged_from",
    }


def test_relational_state_is_read_at_the_queried_instant():
    """Consultar t=5 devolve o estado de então, não o final — é o que
    permite reconstruir a cena de um evento antigo."""
    graph = NarraeGraph()
    ana = graph.add_entity_node(uuid4())
    bruno = graph.add_entity_node(uuid4())
    event = graph.add_event_node(actor_id=ana, time_index=0)

    graph.add_relational_edge(
        ana,
        bruno,
        relation_type="allied_with",
        axis=RelationAxis.ALLIANCE,
        reason_event=event,
        time_index=2,
    )
    graph.add_relational_edge(
        ana,
        bruno,
        relation_type="estranged_from",
        axis=RelationAxis.ALLIANCE,
        reason_event=event,
        time_index=9,
    )

    assert graph.relational_state_at(ana, bruno, 5) == {
        RelationAxis.ALLIANCE: "allied_with"
    }
    assert graph.relational_state_at(ana, bruno, 1) == {}


def test_relational_state_is_directed():
    """Vínculo não correspondido é material dramático: a aresta afirma
    uma direção e nada é inferido na outra."""
    graph = NarraeGraph()
    ana = graph.add_entity_node(uuid4())
    bruno = graph.add_entity_node(uuid4())
    event = graph.add_event_node(actor_id=ana, time_index=0)

    graph.add_relational_edge(
        ana,
        bruno,
        relation_type="loves",
        axis=RelationAxis.AFFECTION,
        reason_event=event,
        time_index=1,
    )

    assert graph.relational_state_at(ana, bruno, 5) == {
        RelationAxis.AFFECTION: "loves"
    }
    assert graph.relational_state_at(bruno, ana, 5) == {}


# -- Camada causal ------------------------------------------------------


def test_add_event_node_sets_layer_kind_and_time_index():
    graph = NarraeGraph()
    actor = graph.add_entity_node(uuid4())

    node_id = graph.add_event_node(actor_id=actor, time_index=7)

    attrs = graph.graph.nodes[node_id]
    assert attrs["layer"] == LayerType.CAUSAL
    assert attrs["kind"] == NodeKind.EVENT
    assert attrs["time_index"] == 7


def test_add_event_node_links_actor_and_target_across_layers():
    graph = NarraeGraph()
    actor = graph.add_entity_node(uuid4())
    target = graph.add_entity_node(uuid4())

    event = graph.add_event_node(actor_id=actor, time_index=0, target_ids=[target])

    assert graph.actor_of(event) == actor
    assert graph.targets_of(event) == [target]


def test_add_event_node_accepts_several_targets():
    """Recepção é plural; agência não. Um evento pode atingir vários
    alvos, mas o invariante epistêmico exige um ator identificável."""
    graph = NarraeGraph()
    actor = graph.add_entity_node(uuid4())
    t1 = graph.add_entity_node(uuid4())
    t2 = graph.add_entity_node(uuid4())

    event = graph.add_event_node(actor_id=actor, time_index=0, target_ids=[t1, t2])

    assert set(graph.targets_of(event)) == {t1, t2}
    assert graph.actor_of(event) == actor


def test_add_event_node_target_and_facts_are_optional():
    graph = NarraeGraph()
    actor = graph.add_entity_node(uuid4())

    event = graph.add_event_node(actor_id=actor, time_index=0)

    assert graph.targets_of(event) == []
    assert graph.facts_referenced_by(event) == []


def test_add_event_node_links_referenced_facts():
    graph = NarraeGraph()
    actor = graph.add_entity_node(uuid4())
    f1 = graph.add_fact_node(content_entities=[])
    f2 = graph.add_fact_node(content_entities=[])

    event = graph.add_event_node(
        actor_id=actor, time_index=2, facts_referenced=[f1, f2]
    )

    assert set(graph.facts_referenced_by(event)) == {f1, f2}


def test_facts_introduced_by_is_inverse_of_introducing_event():
    graph = NarraeGraph()
    actor = graph.add_entity_node(uuid4())
    event = graph.add_event_node(actor_id=actor, time_index=1)
    other = graph.add_event_node(actor_id=actor, time_index=2)
    f1 = graph.add_fact_node(content_entities=[], introduced_by=event)
    f2 = graph.add_fact_node(content_entities=[], introduced_by=event)
    graph.add_fact_node(content_entities=[], introduced_by=other)
    graph.add_fact_reference(other, f1)

    assert set(graph.facts_introduced_by(event)) == {f1, f2}
    assert all(graph.introducing_event(f) == event for f in (f1, f2))
    # referenciar não é introduzir
    assert f1 not in graph.facts_introduced_by(other)


def test_facts_introduced_by_empty_when_event_introduces_nothing():
    graph = NarraeGraph()
    actor = graph.add_entity_node(uuid4())
    event = graph.add_event_node(actor_id=actor, time_index=0)
    assert graph.facts_introduced_by(event) == []


def test_add_event_node_raises_when_actor_is_not_a_known_entity():
    graph = NarraeGraph()
    with pytest.raises(ValueError, match="not found"):
        graph.add_event_node(actor_id=uuid4(), time_index=0)


def test_add_event_node_raises_when_referenced_fact_is_not_a_fact():
    graph = NarraeGraph()
    actor = graph.add_entity_node(uuid4())
    with pytest.raises(ValueError, match="not a FACT node"):
        graph.add_event_node(
            actor_id=actor, time_index=0, facts_referenced=[actor]
        )


def test_add_causal_edge_stores_edge_type_and_reason():
    graph = NarraeGraph()
    actor = graph.add_entity_node(uuid4())
    a = graph.add_event_node(actor_id=actor, time_index=0)
    b = graph.add_event_node(actor_id=actor, time_index=1)

    graph.add_causal_edge(a, b, CausalEdgeType.CAUSES, reason="A leva a B")

    edge_data = graph.graph.get_edge_data(a, b)
    assert any(
        d["edge_type"] == CausalEdgeType.CAUSES and d["reason"] == "A leva a B"
        for d in edge_data.values()
    )


def test_add_causal_edge_reason_is_optional():
    graph = NarraeGraph()
    actor = graph.add_entity_node(uuid4())
    a = graph.add_event_node(actor_id=actor, time_index=0)
    b = graph.add_event_node(actor_id=actor, time_index=1)

    graph.add_causal_edge(a, b, CausalEdgeType.PRECEDES)

    assert any(d["reason"] is None for d in graph.graph.get_edge_data(a, b).values())


def test_add_causal_edge_accepts_every_edge_type():
    graph = NarraeGraph()
    actor = graph.add_entity_node(uuid4())
    a = graph.add_event_node(actor_id=actor, time_index=0)
    b = graph.add_event_node(actor_id=actor, time_index=1)

    for edge_type in CausalEdgeType:
        graph.add_causal_edge(a, b, edge_type)

    stored = {d["edge_type"] for d in graph.graph.get_edge_data(a, b).values()}
    assert stored == set(CausalEdgeType)


def test_add_causal_edge_raises_on_non_event_endpoint():
    graph = NarraeGraph()
    actor = graph.add_entity_node(uuid4())
    event = graph.add_event_node(actor_id=actor, time_index=0)
    with pytest.raises(ValueError, match="not a EVENT node"):
        graph.add_causal_edge(actor, event, CausalEdgeType.CAUSES)


# -- Camada epistêmica ----------------------------------------------------


def test_add_fact_node_sets_layer_and_kind():
    graph = NarraeGraph()

    node_id = graph.add_fact_node(content_entities=[])

    attrs = graph.graph.nodes[node_id]
    assert attrs["layer"] == LayerType.EPISTEMIC
    assert attrs["kind"] == NodeKind.FACT
    assert graph.introducing_event(node_id) is None


def test_add_fact_node_links_content_entities_across_layers():
    graph = NarraeGraph()
    character = graph.add_entity_node(uuid4())
    object_ = graph.add_entity_node(uuid4())

    fact = graph.add_fact_node(content_entities=[character, object_])

    assert set(graph.fact_content(fact)) == {character, object_}


def test_add_fact_node_links_introducing_event():
    graph = NarraeGraph()
    actor = graph.add_entity_node(uuid4())
    event = graph.add_event_node(actor_id=actor, time_index=3)

    fact = graph.add_fact_node(content_entities=[], introduced_by=event)

    assert graph.introducing_event(fact) == event


def test_add_fact_node_raises_when_introduced_by_is_not_an_event():
    graph = NarraeGraph()
    entity = graph.add_entity_node(uuid4())

    with pytest.raises(ValueError, match="not a EVENT node"):
        graph.add_fact_node(content_entities=[], introduced_by=entity)


def test_add_agent_node_is_idempotent():
    """Dois AgentNodes para a mesma entidade dividiriam o conhecimento do
    personagem em dois nós; como `find_agent_node` devolve um só, o
    invariante de acessibilidade acusaria violação em quem de fato
    conhece o fato — falso positivo, que quebraria a solidez declarada."""
    graph = NarraeGraph()
    entity_id = graph.add_entity_node(uuid4())

    first = graph.add_agent_node(entity_id)
    second = graph.add_agent_node(entity_id)

    assert first == second
    agents = [
        n
        for n, attrs in graph.graph.nodes(data=True)
        if attrs.get("kind") == NodeKind.AGENT
    ]
    assert len(agents) == 1


def test_add_agent_node_couples_to_the_relational_node_of_the_same_entity():
    graph = NarraeGraph()
    entity_id = uuid4()
    relational_id = graph.add_entity_node(entity_id)

    agent_id = graph.add_agent_node(entity_id)

    assert agent_id != relational_id
    attrs = graph.graph.nodes[agent_id]
    assert attrs["layer"] == LayerType.EPISTEMIC
    assert attrs["kind"] == NodeKind.AGENT
    # acoplamento de identidade: aresta, não atributo
    assert graph.entity_of_agent(agent_id) == relational_id
    assert graph.find_agent_node(entity_id) == agent_id


def test_add_agent_node_raises_without_the_relational_node():
    graph = NarraeGraph()
    with pytest.raises(ValueError, match="not found"):
        graph.add_agent_node(uuid4())


def test_find_agent_node_returns_none_before_the_role_exists():
    graph = NarraeGraph()
    entity_id = graph.add_entity_node(uuid4())
    assert graph.find_agent_node(entity_id) is None
    assert graph.find_agent_node(uuid4()) is None


def test_add_knowledge_edge_links_agent_to_fact_with_time_index():
    graph = NarraeGraph()
    agent = graph.add_agent_node(graph.add_entity_node(uuid4()))
    fact = graph.add_fact_node(content_entities=[])

    graph.add_knowledge_edge(agent, fact, time_index=5)

    edge_data = graph.graph.get_edge_data(agent, fact)
    assert any(
        d["layer"] == LayerType.EPISTEMIC and d["time_index"] == 5
        for d in edge_data.values()
    )


def test_add_knowledge_edge_rejects_reversed_direction():
    """Bipartido: fato -> agente não é aresta de conhecimento. `layer` não
    detecta isso (ambos são EPISTEMIC) — quem detecta é `kind`."""
    graph = NarraeGraph()
    agent = graph.add_agent_node(graph.add_entity_node(uuid4()))
    fact = graph.add_fact_node(content_entities=[])

    with pytest.raises(ValueError, match="not a AGENT node"):
        graph.add_knowledge_edge(fact, agent, time_index=0)


def test_add_knowledge_edge_rejects_two_agents():
    graph = NarraeGraph()
    a = graph.add_agent_node(graph.add_entity_node(uuid4()))
    b = graph.add_agent_node(graph.add_entity_node(uuid4()))

    with pytest.raises(ValueError, match="not a FACT node"):
        graph.add_knowledge_edge(a, b, time_index=0)


# -- Leitura do estado epistêmico -----------------------------------


def _character_with_agent(graph: NarraeGraph):
    entity_id = graph.add_entity_node(uuid4())
    return entity_id, graph.add_agent_node(entity_id)


def test_knowledge_at_returns_only_facts_accessible_by_the_instant():
    """Corte temporal do bipartido: aresta com `time_index <= t`, fronteira
    inclusive (a mesma semântica do invariante de acessibilidade)."""
    graph = NarraeGraph()
    entity_id, agent = _character_with_agent(graph)
    early = graph.add_fact_node(content_entities=[])
    late = graph.add_fact_node(content_entities=[])
    graph.add_knowledge_edge(agent, early, time_index=1)
    graph.add_knowledge_edge(agent, late, time_index=5)

    assert graph.knowledge_at(entity_id, 0) == frozenset()
    assert graph.knowledge_at(entity_id, 1) == {early}
    assert graph.knowledge_at(entity_id, 4) == {early}
    assert graph.knowledge_at(entity_id, 5) == {early, late}


def test_knowledge_at_is_a_frozenset():
    graph = NarraeGraph()
    entity_id, _agent = _character_with_agent(graph)

    assert isinstance(graph.knowledge_at(entity_id, 0), frozenset)


def test_knowledge_at_of_entity_without_agent_node_is_empty():
    """Quem não ocupa o papel de crente não sabe nada — a mesma leitura do
    invariante de acessibilidade. Não é erro: NON_CHARACTER nunca terá
    AgentNode (gate CHARACTER)."""
    graph = NarraeGraph()
    entity_id = graph.add_entity_node(uuid4())

    assert graph.knowledge_at(entity_id, 99) == frozenset()


def test_knowledge_at_rejects_a_node_that_is_not_in_the_graph():
    graph = NarraeGraph()

    with pytest.raises(ValueError, match="not found"):
        graph.knowledge_at(uuid4(), 0)


def test_knowledge_at_rejects_a_node_that_is_not_an_entity():
    graph = NarraeGraph()
    fact = graph.add_fact_node(content_entities=[])

    with pytest.raises(ValueError, match="not a ENTITY node"):
        graph.knowledge_at(fact, 0)


def test_knowledge_at_does_not_leak_knowledge_between_agents():
    graph = NarraeGraph()
    knower, knower_agent = _character_with_agent(graph)
    other, _other_agent = _character_with_agent(graph)
    fact = graph.add_fact_node(content_entities=[])
    graph.add_knowledge_edge(knower_agent, fact, time_index=0)

    assert graph.knowledge_at(knower, 3) == {fact}
    assert graph.knowledge_at(other, 3) == frozenset()


@pytest.mark.parametrize("times", [(2, 9), (9, 2)])
def test_knowledge_at_uses_the_earliest_of_several_edges_whatever_the_order(times):
    """Várias arestas agente->fato (revelar o que já se sabe): vale a
    mais cedo, e a ordem de inserção não importa."""
    graph = NarraeGraph()
    entity_id, agent = _character_with_agent(graph)
    fact = graph.add_fact_node(content_entities=[])
    for at in times:
        graph.add_knowledge_edge(agent, fact, time_index=at)

    assert graph.knowledge_at(entity_id, 1) == frozenset()
    assert graph.knowledge_at(entity_id, 2) == {fact}
    assert graph.knowledge_at(entity_id, 9) == {fact}


def test_knowledge_at_counts_an_edge_without_time_index_as_known():
    """Mesmo predicado do invariante: sem o dado não há como provar que o
    fato ainda não era acessível. Só alcançável fora das guardas."""
    graph = NarraeGraph()
    entity_id, agent = _character_with_agent(graph)
    fact = graph.add_fact_node(content_entities=[])
    graph.graph.add_edge(agent, fact, layer=LayerType.EPISTEMIC)

    assert graph.knowledge_at(entity_id, 0) == {fact}


# -- Estrutura multicamada ------------------------------------------------


def test_interlayer_edges_carry_no_layer_and_a_link_type():
    """Aresta inter-camada não pertence a camada nenhuma — é o que
    faz as subviews por camada a ignorarem automaticamente."""
    graph = NarraeGraph()
    actor = graph.add_entity_node(uuid4())
    graph.add_event_node(actor_id=actor, time_index=0)

    interlayer = [
        d
        for _u, _v, d in graph.graph.edges(data=True)
        if d.get("layer") is None
    ]
    assert len(interlayer) == 1
    assert interlayer[0]["link_type"] == InterLayerType.EVENT_ACTOR


def test_every_pair_of_layers_is_connected():
    """A propriedade que distingue uma rede multicamada de grafos
    separados: existe aresta ligando cada par de camadas."""
    graph = NarraeGraph()
    actor = graph.add_entity_node(uuid4())
    agent = graph.add_agent_node(actor)
    event = graph.add_event_node(actor_id=actor, time_index=0)
    fact = graph.add_fact_node(content_entities=[actor], introduced_by=event)
    graph.add_knowledge_edge(agent, fact, time_index=0)

    pairs = set()
    for u, v, data in graph.graph.edges(data=True):
        if data.get("layer") is not None:
            continue
        pairs.add(
            frozenset(
                (graph.graph.nodes[u]["layer"], graph.graph.nodes[v]["layer"])
            )
        )

    assert frozenset((LayerType.CAUSAL, LayerType.RELATIONAL)) in pairs
    assert frozenset((LayerType.CAUSAL, LayerType.EPISTEMIC)) in pairs
    assert frozenset((LayerType.EPISTEMIC, LayerType.RELATIONAL)) in pairs


def test_epistemic_reachability_traverses_the_causal_layer():
    """O `has_path` cross-layer que justifica o grafo único: de um evento
    até o fato que ele introduziu, e daí até a entidade sobre a qual o
    fato versa — atravessando as três camadas."""
    graph = NarraeGraph()
    actor = graph.add_entity_node(uuid4())
    subject = graph.add_entity_node(uuid4())
    event = graph.add_event_node(actor_id=actor, time_index=0)
    fact = graph.add_fact_node(content_entities=[subject], introduced_by=event)

    assert nx.has_path(graph.graph, event, fact)
    assert nx.has_path(graph.graph, event, subject)


def test_graph_property_exposes_underlying_multidigraph():
    graph = NarraeGraph()

    assert graph.graph is graph._graph
    assert graph.graph.is_directed()
    assert graph.graph.is_multigraph()

# -- texto de evento/fato e referência a fato ------------------------


def test_action_and_fact_text_stored_and_optional():
    graph = NarraeGraph()
    ana = graph.add_entity_node(uuid4())
    with_text = graph.add_event_node(ana, time_index=1, action="esconde a carta")
    without = graph.add_event_node(ana, time_index=2)
    fact = graph.add_fact_node([ana], introduced_by=with_text, content="a carta está na gaveta")

    assert graph.action_of(with_text) == "esconde a carta"
    assert graph.action_of(without) is None
    assert graph.fact_text(fact) == "a carta está na gaveta"
    assert graph.fact_text(graph.add_fact_node([ana])) is None


def test_add_fact_reference_reaches_fact_born_after_event():
    """Fato introduzido pelo próprio evento só nasce depois dele; a
    referência precisa poder ser criada depois."""
    graph = NarraeGraph()
    ana = graph.add_entity_node(uuid4())
    event = graph.add_event_node(ana, time_index=1)
    fact = graph.add_fact_node([ana], introduced_by=event)

    graph.add_fact_reference(event, fact)

    assert graph.facts_referenced_by(event) == [fact]


def test_add_event_node_facts_referenced_uses_same_edge():
    graph = NarraeGraph()
    ana = graph.add_entity_node(uuid4())
    fact = graph.add_fact_node([ana])
    event = graph.add_event_node(ana, time_index=1, facts_referenced=[fact])

    edges = [data for _u, v, data in graph.graph.out_edges(event, data=True) if v == fact]
    assert [e["link_type"] for e in edges] == [InterLayerType.EVENT_REFERENCES_FACT]


def test_add_fact_reference_requires_event_and_fact():
    graph = NarraeGraph()
    ana = graph.add_entity_node(uuid4())
    event = graph.add_event_node(ana, time_index=1)
    fact = graph.add_fact_node([ana])

    with pytest.raises(ValueError, match="EVENT"):
        graph.add_fact_reference(fact, fact)
    with pytest.raises(ValueError, match="FACT"):
        graph.add_fact_reference(event, ana)

# -- Leitores do estado para o gerador de delta ------------------------


def test_knowledge_since_is_the_earliest_edge_in_any_insertion_order():
    """Várias arestas pelo mesmo fato valem pela mais cedo, como em
    `knowledge_at` — a propagação não deduplica."""
    graph = NarraeGraph()
    entity_id, agent = _character_with_agent(graph)
    fact = graph.add_fact_node(content_entities=[])
    graph.add_knowledge_edge(agent, fact, time_index=7)
    graph.add_knowledge_edge(agent, fact, time_index=2)
    graph.add_knowledge_edge(agent, fact, time_index=4)

    assert graph.knowledge_since(entity_id) == {fact: 2}


def test_knowledge_since_of_entity_without_agent_node_is_empty():
    graph = NarraeGraph()
    entity_id = graph.add_entity_node(uuid4())

    assert graph.knowledge_since(entity_id) == {}


def test_knowledge_since_rejects_a_node_that_is_not_an_entity():
    graph = NarraeGraph()
    fact = graph.add_fact_node(content_entities=[])

    with pytest.raises(ValueError, match="not a ENTITY node"):
        graph.knowledge_since(fact)


@pytest.mark.parametrize("none_first", [True, False])
def test_knowledge_since_edge_without_time_index_dominates(none_first):
    """Aresta sem `time_index` (só fora das guardas) vale em qualquer
    instante para `edge_grants_knowledge`, então domina qualquer `int`, em
    qualquer ordem de inserção — senão os dois leitores discordariam."""
    graph = NarraeGraph()
    entity_id, agent = _character_with_agent(graph)
    fact = graph.add_fact_node(content_entities=[])

    def add_untimed():
        before = set(graph.graph.get_edge_data(agent, fact) or {})
        graph.add_knowledge_edge(agent, fact, time_index=3)
        (key,) = set(graph.graph.get_edge_data(agent, fact)) - before
        del graph.graph.edges[agent, fact, key]["time_index"]

    if none_first:
        add_untimed()
        graph.add_knowledge_edge(agent, fact, time_index=1)
    else:
        graph.add_knowledge_edge(agent, fact, time_index=1)
        add_untimed()

    assert graph.knowledge_since(entity_id) == {fact: None}
    assert fact in graph.knowledge_at(entity_id, -100)


@pytest.mark.parametrize("t", range(-1, 8))
def test_knowledge_since_agrees_with_knowledge_at(t):
    """Concordância por construção: `f ∈ knowledge_at(e, t)` ⇔ `since[f]
    <= t`. É o que garante que o "desde quando" do estado do delta é o
    mesmo instante que o invariante de acessibilidade usa."""
    graph = NarraeGraph()
    entity_id, agent = _character_with_agent(graph)
    facts = [graph.add_fact_node(content_entities=[]) for _ in range(4)]
    for fact, times in zip(facts, ([0], [3, 1], [5], [6, 6]), strict=True):
        for at in times:
            graph.add_knowledge_edge(agent, fact, time_index=at)

    since = graph.knowledge_since(entity_id)
    derived = {f for f, at in since.items() if at is None or at <= t}
    assert derived == graph.knowledge_at(entity_id, t)


def test_events_facts_and_time_index_of():
    graph = NarraeGraph()
    actor = graph.add_entity_node(uuid4())
    e1 = graph.add_event_node(actor, time_index=4)
    e2 = graph.add_event_node(actor, time_index=1)
    fact = graph.add_fact_node(content_entities=[actor])

    assert graph.events() == [e1, e2]
    assert graph.facts() == [fact]
    assert graph.time_index_of(e1) == 4
    with pytest.raises(ValueError, match="not a EVENT node"):
        graph.time_index_of(fact)
