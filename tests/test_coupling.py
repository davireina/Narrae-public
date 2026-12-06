"""Invariante de acoplamento relacional↔epistêmico:
`check_relational_epistemic_coupling`. Toda base declarada (`basis_facts`)
de uma mudança relacional precisa estar acessível à ORIGEM no `time_index`
da transição. Grafos montados à mão; o caminho pelo `Delta` e pelo replay
fica em `test_narratives.py` (n09).
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from src.graph import InterLayerType, LayerType, NarraeGraph, RelationAxis
from src.invariants import (
    INVARIANTS,
    InvariantType,
    check_epistemic_accessibility,
    check_relational_epistemic_coupling,
    check_relational_has_cause,
)


def _world(known_at: int | None = 0):
    """Origem com AgentNode e um fato; alvo sem AgentNode. `known_at=None`:
    a origem tem agente mas não conhece o fato."""
    graph = NarraeGraph()
    source = graph.add_entity_node(uuid4())
    target = graph.add_entity_node(uuid4())
    agent = graph.add_agent_node(source)
    event = graph.add_event_node(actor_id=target, time_index=0)
    fact = graph.add_fact_node([target], introduced_by=event)
    if known_at is not None:
        graph.add_knowledge_edge(agent, fact, time_index=known_at)
    return graph, source, target, event, fact


def _change(graph, source, target, event, at, basis=(), relation="distrusts"):
    graph.add_relational_edge(
        source,
        target,
        relation_type=relation,
        axis=RelationAxis.AFFECTION,
        reason_event=event,
        time_index=at,
        basis_facts=basis,
    )


def test_is_registered_in_invariants():
    assert check_relational_epistemic_coupling in INVARIANTS


def test_change_without_basis_is_silent_even_if_source_knows_nothing():
    """Palpite, ou canal fora do grafo: dependência não declarada não é
    verificada."""
    graph, source, target, event, _fact = _world(known_at=None)
    _change(graph, source, target, event, at=1)
    assert check_relational_epistemic_coupling(graph) == []


@pytest.mark.parametrize("known_at", [0, 3])
def test_basis_known_at_or_before_the_transition_is_valid(known_at):
    """`<=`, mesma regra dos invariantes epistêmicos: saber e mudar no
    mesmo instante é reação imediata."""
    graph, source, target, event, fact = _world(known_at=known_at)
    _change(graph, source, target, event, at=3, basis=[fact])
    assert check_relational_epistemic_coupling(graph) == []


def test_basis_learned_after_the_transition_is_detected():
    """Revelação retroativa: a mudança vale em t=1, a origem só soube em t=3.
    No momento da alteração ela não sabia."""
    graph, source, target, event, fact = _world(known_at=3)
    _change(graph, source, target, event, at=1, basis=[fact])

    (violation,) = check_relational_epistemic_coupling(graph)
    assert violation.invariant == InvariantType.RELATIONAL_EPISTEMIC_COUPLING
    assert violation.layer == LayerType.RELATIONAL
    assert f"source {source} has no knowledge edge to fact {fact}" in violation.reason
    assert "at or before time_index 1" in violation.reason


def test_basis_the_source_never_knew_is_detected():
    graph, source, target, event, fact = _world(known_at=None)
    _change(graph, source, target, event, at=1, basis=[fact])
    assert len(check_relational_epistemic_coupling(graph)) == 1


def test_source_without_agent_node_is_detected():
    """A origem sem papel de crente não sabe nada, logo não fundamenta nada."""
    graph, source, target, event, fact = _world()
    _change(graph, target, source, event, at=1, basis=[fact])

    (violation,) = check_relational_epistemic_coupling(graph)
    assert f"source {target} has no epistemic agent node" in violation.reason


def test_only_the_source_is_checked_not_the_target():
    """Vínculo não correspondido e desconfiança secreta são legítimos: o alvo
    não precisa saber de nada."""
    graph, source, target, event, fact = _world(known_at=0)
    _change(graph, source, target, event, at=1, basis=[fact])
    assert graph.find_agent_node(target) is None
    assert check_relational_epistemic_coupling(graph) == []


def test_one_violation_per_inaccessible_fact():
    graph, source, target, event, known = _world(known_at=0)
    unknown_a = graph.add_fact_node([target], introduced_by=event)
    unknown_b = graph.add_fact_node([target], introduced_by=event)
    _change(graph, source, target, event, at=1, basis=[known, unknown_a, unknown_b])
    assert len(check_relational_epistemic_coupling(graph)) == 2


def test_each_change_is_checked_at_its_own_time_index():
    """Duas transições do mesmo par: a anterior ao conhecimento é acusada,
    a posterior não."""
    graph, source, target, event, fact = _world(known_at=5)
    _change(graph, source, target, event, at=2, basis=[fact], relation="distrusts")
    _change(graph, source, target, event, at=7, basis=[fact], relation="resents")

    (violation,) = check_relational_epistemic_coupling(graph)
    assert "(distrusts) at time_index 2" in violation.reason


def test_knowledge_of_another_entity_does_not_count():
    """A acessibilidade é lida pelo AgentNode da PRÓPRIA origem
    (AGENT_OF_ENTITY): outro personagem saber não basta."""
    graph, source, target, event, fact = _world(known_at=None)
    other = graph.add_entity_node(uuid4())
    graph.add_knowledge_edge(graph.add_agent_node(other), fact, time_index=0)
    _change(graph, source, target, event, at=1, basis=[fact])
    assert len(check_relational_epistemic_coupling(graph)) == 1


def test_independent_of_change_with_cause():
    """Sem causa válida e com base desconhecida: as duas classes acusam —
    regras sem relação entre si. Só alcançável fora das
    guardas (grafo cru)."""
    graph, source, target, _event, fact = _world(known_at=None)
    graph.graph.add_edge(
        source,
        target,
        layer=LayerType.RELATIONAL,
        relation_type="distrusts",
        axis=RelationAxis.AFFECTION,
        reason_event=None,
        time_index=1,
        basis_facts=(fact,),
    )
    assert len(check_relational_has_cause(graph)) == 1
    assert len(check_relational_epistemic_coupling(graph)) == 1


def test_raw_edge_without_basis_attribute_or_time_index_is_silent():
    """Grafo cru: aresta sem `basis_facts` é sem base; sem
    `time_index`, a comparação é impossível e a aresta de conhecimento conta
    como suficiente (`edge_grants_knowledge`)."""
    graph, source, target, event, fact = _world(known_at=4)
    graph.graph.add_edge(
        source, target, layer=LayerType.RELATIONAL, relation_type="x",
        axis=RelationAxis.AFFECTION, reason_event=event, time_index=1,
    )
    graph.graph.add_edge(
        source, target, layer=LayerType.RELATIONAL, relation_type="y",
        axis=RelationAxis.ALLIANCE, reason_event=event, basis_facts=(fact,),
    )
    assert check_relational_epistemic_coupling(graph) == []


def test_basis_node_that_is_not_a_fact_is_detected():
    """Só alcançável fora da guarda de `add_relational_edge`."""
    graph, source, target, event, _fact = _world()
    graph.graph.add_edge(
        source, target, layer=LayerType.RELATIONAL, relation_type="x",
        axis=RelationAxis.AFFECTION, reason_event=event, time_index=1,
        basis_facts=(event,),
    )
    (violation,) = check_relational_epistemic_coupling(graph)
    assert "is not a fact" in violation.reason


def test_does_not_leak_into_the_epistemic_accessibility_class():
    """A base relacional não é `facts_referenced` do evento: a violação fica
    só na classe de acoplamento, sem duplicar a estratificação."""
    graph, source, target, event, fact = _world(known_at=None)
    _change(graph, source, target, event, at=1, basis=[fact])
    assert check_epistemic_accessibility(graph) == []
    assert not any(
        d.get("link_type") == InterLayerType.EVENT_REFERENCES_FACT
        for *_e, d in graph.graph.edges(data=True)
    )
