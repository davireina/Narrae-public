"""Testes dos invariantes: aciclicidade causal, ordem temporal causal,
mudança-com-causa, consistência temporal das transições relacionais,
boa-definição por eixo e acessibilidade epistêmica.

Alguns testes constroem arestas malformadas escrevendo direto no
`nx.MultiDiGraph` subjacente, contornando as guardas de `add_*` de
propósito: no caminho de geração a guarda impede esse estado, mas os
invariantes não presumem que o grafo passou por ela. É esse cenário que eles
reproduzem.
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from src.graph import CausalEdgeType, LayerType, NarraeGraph, RelationAxis
from src.invariants import (
    INVARIANTS,
    InvariantType,
    check_causal_acyclic,
    check_causal_temporal_order,
    check_epistemic_accessibility,
    check_relational_axis_consistency,
    check_relational_has_cause,
    check_relational_temporal_consistency,
)


def _event(graph: NarraeGraph, time_index: int, **kwargs) -> object:
    """EventNode com um ator descartável — a maioria dos testes causais e
    relacionais não se importa com quem agiu."""
    actor = graph.add_entity_node(uuid4())
    return graph.add_event_node(actor_id=actor, time_index=time_index, **kwargs)


# -- Aciclicidade causal --------------------------------------------------


def test_empty_graph_has_no_causal_violation():
    graph = NarraeGraph()
    assert check_causal_acyclic(graph) == []


def test_linear_chain_is_valid():
    graph = NarraeGraph()
    a = _event(graph, 0)
    b = _event(graph, 1)
    c = _event(graph, 2)
    graph.add_causal_edge(a, b, CausalEdgeType.CAUSES)
    graph.add_causal_edge(b, c, CausalEdgeType.ENABLES)
    assert check_causal_acyclic(graph) == []


def test_two_node_cycle_is_detected():
    graph = NarraeGraph()
    a = _event(graph, 0)
    b = _event(graph, 1)
    graph.add_causal_edge(a, b, CausalEdgeType.CAUSES)
    graph.add_causal_edge(b, a, CausalEdgeType.CAUSES)

    violations = check_causal_acyclic(graph)
    assert len(violations) == 1
    assert violations[0].invariant == InvariantType.CAUSAL_ACYCLIC
    assert violations[0].layer == LayerType.CAUSAL


def test_three_node_cycle_is_detected():
    graph = NarraeGraph()
    a = _event(graph, 0)
    b = _event(graph, 1)
    c = _event(graph, 2)
    graph.add_causal_edge(a, b, CausalEdgeType.CAUSES)
    graph.add_causal_edge(b, c, CausalEdgeType.CAUSES)
    graph.add_causal_edge(c, a, CausalEdgeType.CAUSES)
    assert len(check_causal_acyclic(graph)) == 1


def test_relational_edges_do_not_trigger_causal_check():
    graph = NarraeGraph()
    a = graph.add_entity_node(uuid4())
    b = graph.add_entity_node(uuid4())
    event = graph.add_event_node(actor_id=a, time_index=0)
    graph.add_relational_edge(
        a,
        b,
        relation_type="rival_of",
        axis=RelationAxis.ALLIANCE,
        reason_event=event,
        time_index=0,
    )
    graph.add_relational_edge(
        b,
        a,
        relation_type="rival_of",
        axis=RelationAxis.ALLIANCE,
        reason_event=event,
        time_index=1,
    )
    assert check_causal_acyclic(graph) == []


def test_interlayer_edges_do_not_trigger_causal_check():
    """Arestas inter-camada têm `layer=None` e não podem entrar na subview
    causal — senão evento→entidade→... falsearia ciclos."""
    graph = NarraeGraph()
    actor = graph.add_entity_node(uuid4())
    e0 = graph.add_event_node(actor_id=actor, time_index=0)
    e1 = graph.add_event_node(actor_id=actor, time_index=1)
    graph.add_causal_edge(e0, e1, CausalEdgeType.CAUSES)
    assert check_causal_acyclic(graph) == []


def test_self_loop_is_a_cycle():
    """`add_causal_edge` não barra `source == target` (só exige EVENT nos
    dois lados), então a autoaresta é alcançável e precisa ser acusada.
    Quebra também a ordem temporal, porque `t >= t`."""
    graph = NarraeGraph()
    a = _event(graph, 3)
    graph.add_causal_edge(a, a, CausalEdgeType.CAUSES)

    assert len(check_causal_acyclic(graph)) == 1
    assert len(check_causal_temporal_order(graph)) == 1


def test_diamond_is_not_a_cycle():
    """Dois caminhos distintos de A até D não formam ciclo: convergência
    causal legítima (duas causas independentes de um mesmo efeito)."""
    graph = NarraeGraph()
    a = _event(graph, 0)
    b = _event(graph, 1)
    c = _event(graph, 1)
    d = _event(graph, 2)
    graph.add_causal_edge(a, b, CausalEdgeType.CAUSES)
    graph.add_causal_edge(a, c, CausalEdgeType.CAUSES)
    graph.add_causal_edge(b, d, CausalEdgeType.CAUSES)
    graph.add_causal_edge(c, d, CausalEdgeType.ENABLES)
    assert check_causal_acyclic(graph) == []
    assert check_causal_temporal_order(graph) == []


def test_parallel_edges_of_different_types_are_not_a_cycle():
    """O grafo é `MultiDiGraph`: o mesmo par pode ter `causes` e `enables`
    na MESMA direção. Isso é multiplicidade, não ciclo."""
    graph = NarraeGraph()
    a = _event(graph, 0)
    b = _event(graph, 1)
    graph.add_causal_edge(a, b, CausalEdgeType.CAUSES)
    graph.add_causal_edge(a, b, CausalEdgeType.ENABLES)
    assert check_causal_acyclic(graph) == []
    assert check_causal_temporal_order(graph) == []


def test_cycle_without_time_index_only_triggers_acyclicity():
    """Grafo montado fora das guardas pode não ter `time_index`. Aí a ordem
    temporal silencia e a aciclicidade é a única defesa — é por isso que as duas
    coexistem."""
    graph = NarraeGraph()
    a = _event(graph, 0)
    b = _event(graph, 1)
    c = _event(graph, 2)
    for node in (a, b, c):
        del graph.graph.nodes[node]["time_index"]
    graph.add_causal_edge(a, b, CausalEdgeType.CAUSES)
    graph.add_causal_edge(b, c, CausalEdgeType.CAUSES)
    graph.add_causal_edge(c, a, CausalEdgeType.CAUSES)

    assert len(check_causal_acyclic(graph)) == 1
    assert check_causal_temporal_order(graph) == []


def test_cycle_with_time_index_also_violates_temporal_order():
    """Com `time_index` em todos os eventos, todo ciclo tem ao menos uma
    aresta que não sobe, então `causal_temporal_order` também dispara.
    Por isso este invariante NÃO enumera ciclos: o defeito já é contado por aresta
    ofensora, e `find_cycle` basta como ciclo concreto pra mensagem."""
    graph = NarraeGraph()
    a = _event(graph, 0)
    b = _event(graph, 1)
    c = _event(graph, 2)
    graph.add_causal_edge(a, b, CausalEdgeType.CAUSES)
    graph.add_causal_edge(b, c, CausalEdgeType.CAUSES)
    graph.add_causal_edge(c, a, CausalEdgeType.CAUSES)

    assert len(check_causal_acyclic(graph)) == 1
    temporal = check_causal_temporal_order(graph)
    assert len(temporal) == 1  # só c -> a volta no tempo
    assert temporal[0].invariant == InvariantType.CAUSAL_TEMPORAL_ORDER


# -- Ordem temporal causal ------------------------------------------------


def test_causal_edge_forward_in_time_is_valid():
    graph = NarraeGraph()
    a = _event(graph, 2)
    b = _event(graph, 5)
    graph.add_causal_edge(a, b, CausalEdgeType.CAUSES)
    assert check_causal_temporal_order(graph) == []


def test_causal_edge_backward_in_time_is_detected():
    graph = NarraeGraph()
    a = _event(graph, 8)
    b = _event(graph, 3)
    graph.add_causal_edge(a, b, CausalEdgeType.CAUSES)

    violations = check_causal_temporal_order(graph)
    assert len(violations) == 1
    assert violations[0].invariant == InvariantType.CAUSAL_TEMPORAL_ORDER
    assert violations[0].layer == LayerType.CAUSAL


def test_causal_edge_between_simultaneous_events_is_detected():
    """Dependência exige ordem estrita: dois eventos no mesmo `time_index`
    não podem ter um causando o outro."""
    graph = NarraeGraph()
    a = _event(graph, 4)
    b = _event(graph, 4)
    graph.add_causal_edge(a, b, CausalEdgeType.PRECEDES)
    assert len(check_causal_temporal_order(graph)) == 1


def test_temporal_order_applies_to_every_edge_type():
    graph = NarraeGraph()
    late = _event(graph, 9)
    early = _event(graph, 1)
    for edge_type in CausalEdgeType:
        graph.add_causal_edge(late, early, edge_type)
    assert len(check_causal_temporal_order(graph)) == len(CausalEdgeType)


def test_flashback_ordering_is_not_a_violation_by_itself():
    """Um evento gerado depois pode ter `time_index` menor (flashback).
    Sem aresta causal apontando pra trás, não há violação."""
    graph = NarraeGraph()
    present = _event(graph, 10)
    flashback = _event(graph, 2)
    graph.add_causal_edge(flashback, present, CausalEdgeType.CAUSES)
    assert check_causal_temporal_order(graph) == []


def test_temporal_order_skips_events_without_time_index():
    graph = NarraeGraph()
    a = _event(graph, 0)
    b = _event(graph, 1)
    del graph.graph.nodes[b]["time_index"]
    graph.add_causal_edge(a, b, CausalEdgeType.CAUSES)
    assert check_causal_temporal_order(graph) == []


# -- Mudança-com-causa ----------------------------------------------------


def _unanchored_relational_edge(graph: NarraeGraph, **extra) -> tuple:
    """Aresta relacional criada sem passar pela guarda de construção,
    simulando um grafo montado fora das guardas."""
    a = graph.add_entity_node(uuid4())
    b = graph.add_entity_node(uuid4())
    graph.graph.add_edge(
        a, b, layer=LayerType.RELATIONAL, relation_type="allied_with", **extra
    )
    return a, b


def test_well_formed_relational_edge_has_cause():
    graph = NarraeGraph()
    a = graph.add_entity_node(uuid4())
    b = graph.add_entity_node(uuid4())
    event = graph.add_event_node(actor_id=a, time_index=2)
    graph.add_relational_edge(
        a,
        b,
        relation_type="allied_with",
        axis=RelationAxis.ALLIANCE,
        reason_event=event,
        time_index=2,
    )
    assert check_relational_has_cause(graph) == []


def test_relational_edge_without_reason_event_is_detected():
    graph = NarraeGraph()
    _unanchored_relational_edge(graph, time_index=0)

    violations = check_relational_has_cause(graph)
    assert len(violations) == 1
    assert violations[0].invariant == InvariantType.RELATIONAL_CHANGE_WITH_CAUSE
    assert violations[0].layer == LayerType.RELATIONAL
    assert "no reason_event" in violations[0].reason


def test_relational_edge_with_nonexistent_reason_event_is_detected():
    graph = NarraeGraph()
    _unanchored_relational_edge(graph, reason_event=uuid4(), time_index=0)

    violations = check_relational_has_cause(graph)
    assert len(violations) == 1
    assert "does not exist" in violations[0].reason


def test_relational_edge_pointing_at_non_causal_node_is_detected():
    graph = NarraeGraph()
    fact = graph.add_fact_node(content_entities=[])
    _unanchored_relational_edge(graph, reason_event=fact, time_index=0)

    violations = check_relational_has_cause(graph)
    assert len(violations) == 1
    assert "is not a causal event" in violations[0].reason


def test_other_layers_do_not_trigger_has_cause():
    graph = NarraeGraph()
    entity = graph.add_entity_node(uuid4())
    graph.add_event_node(actor_id=entity, time_index=0)
    graph.add_fact_node(content_entities=[entity])
    graph.add_agent_node(entity)
    assert check_relational_has_cause(graph) == []


# -- Consistência temporal relacional -------------------------------------


def test_transition_after_its_cause_is_valid():
    graph = NarraeGraph()
    a = graph.add_entity_node(uuid4())
    b = graph.add_entity_node(uuid4())
    betrayal = graph.add_event_node(actor_id=b, time_index=3)
    # rompimento no evento 9 causado pela traição no evento 3
    graph.add_relational_edge(
        a,
        b,
        relation_type="estranged_from",
        axis=RelationAxis.ALLIANCE,
        reason_event=betrayal,
        time_index=9,
    )
    assert check_relational_temporal_consistency(graph) == []


def test_transition_simultaneous_with_its_cause_is_valid():
    graph = NarraeGraph()
    a = graph.add_entity_node(uuid4())
    b = graph.add_entity_node(uuid4())
    event = graph.add_event_node(actor_id=a, time_index=4)
    graph.add_relational_edge(
        a,
        b,
        relation_type="married_to",
        axis=RelationAxis.BOND,
        reason_event=event,
        time_index=4,
    )
    assert check_relational_temporal_consistency(graph) == []


def test_transition_before_its_cause_is_detected():
    graph = NarraeGraph()
    a = graph.add_entity_node(uuid4())
    b = graph.add_entity_node(uuid4())
    later = graph.add_event_node(actor_id=b, time_index=8)
    # efeito em 2 causado por evento em 8 — impossível
    graph.add_relational_edge(
        a,
        b,
        relation_type="estranged_from",
        axis=RelationAxis.ALLIANCE,
        reason_event=later,
        time_index=2,
    )

    violations = check_relational_temporal_consistency(graph)
    assert len(violations) == 1
    assert violations[0].invariant == InvariantType.RELATIONAL_TEMPORAL_ORDER
    assert violations[0].layer == LayerType.RELATIONAL


def test_retroactive_revelation_is_not_flagged():
    """Revelação retroativa: a aresta é inserida DEPOIS de outra do mesmo
    par, mas com `time_index` e causa anteriores. Legítimo (central no
    gênero mistério) — a checagem não pode usar ordem de inserção."""
    graph = NarraeGraph()
    a = graph.add_entity_node(uuid4())
    b = graph.add_entity_node(uuid4())
    recent = graph.add_event_node(actor_id=a, time_index=7)
    old = graph.add_event_node(actor_id=a, time_index=1)

    graph.add_relational_edge(
        a,
        b,
        relation_type="rival_of",
        axis=RelationAxis.ALLIANCE,
        reason_event=recent,
        time_index=7,
    )
    # revelado depois, mas vigora desde o evento 1
    graph.add_relational_edge(
        a,
        b,
        relation_type="allied_with",
        axis=RelationAxis.ALLIANCE,
        reason_event=old,
        time_index=1,
    )

    assert check_relational_temporal_consistency(graph) == []


def test_foreshadowing_is_not_flagged():
    """Caso simétrico: aresta inserida antes, com causa e vigência
    posteriores."""
    graph = NarraeGraph()
    a = graph.add_entity_node(uuid4())
    b = graph.add_entity_node(uuid4())
    early = graph.add_event_node(actor_id=a, time_index=2)
    late = graph.add_event_node(actor_id=a, time_index=11)

    graph.add_relational_edge(
        a,
        b,
        relation_type="allied_with",
        axis=RelationAxis.ALLIANCE,
        reason_event=early,
        time_index=2,
    )
    graph.add_relational_edge(
        a,
        b,
        relation_type="estranged_from",
        axis=RelationAxis.ALLIANCE,
        reason_event=late,
        time_index=11,
    )

    assert check_relational_temporal_consistency(graph) == []


def test_temporal_check_skips_edges_already_flagged_by_has_cause():
    """Sem `reason_event` válido não há o que comparar, e duplicar a mesma
    aresta em duas classes distorceria a estratificação."""
    graph = NarraeGraph()
    _unanchored_relational_edge(graph, time_index=0)
    assert check_relational_has_cause(graph) != []
    assert check_relational_temporal_consistency(graph) == []


# -- Boa-definição por eixo -----------------------------------------------


def _pair_with_event(graph: NarraeGraph) -> tuple:
    a = graph.add_entity_node(uuid4())
    b = graph.add_entity_node(uuid4())
    return a, b, graph.add_event_node(actor_id=a, time_index=0)


def test_two_states_on_different_axes_at_the_same_time_are_valid():
    """Irmãos e rivais ao mesmo tempo — é exatamente o que o eixo existe
    pra permitir."""
    graph = NarraeGraph()
    a, b, event = _pair_with_event(graph)
    graph.add_relational_edge(
        a,
        b,
        relation_type="sibling_of",
        axis=RelationAxis.KINSHIP,
        reason_event=event,
        time_index=4,
    )
    graph.add_relational_edge(
        a,
        b,
        relation_type="rival_of",
        axis=RelationAxis.ALLIANCE,
        reason_event=event,
        time_index=4,
    )
    assert check_relational_axis_consistency(graph) == []


def test_two_states_on_the_same_axis_at_the_same_time_are_detected():
    """Amar e odiar no mesmo instante no mesmo eixo não é ambivalência —
    é estado indefinido, e `relational_state_at` não teria resposta."""
    graph = NarraeGraph()
    a, b, event = _pair_with_event(graph)
    graph.add_relational_edge(
        a,
        b,
        relation_type="loves",
        axis=RelationAxis.AFFECTION,
        reason_event=event,
        time_index=4,
    )
    graph.add_relational_edge(
        a,
        b,
        relation_type="resents",
        axis=RelationAxis.AFFECTION,
        reason_event=event,
        time_index=4,
    )

    violations = check_relational_axis_consistency(graph)
    assert len(violations) == 1
    assert violations[0].invariant == InvariantType.RELATIONAL_AXIS_CONSISTENCY
    assert violations[0].layer == LayerType.RELATIONAL


def test_same_axis_at_different_times_is_a_transition_not_a_conflict():
    graph = NarraeGraph()
    a, b, event = _pair_with_event(graph)
    graph.add_relational_edge(
        a,
        b,
        relation_type="allied_with",
        axis=RelationAxis.ALLIANCE,
        reason_event=event,
        time_index=2,
    )
    graph.add_relational_edge(
        a,
        b,
        relation_type="estranged_from",
        axis=RelationAxis.ALLIANCE,
        reason_event=event,
        time_index=9,
    )
    assert check_relational_axis_consistency(graph) == []


def test_axis_check_skips_edges_without_axis():
    """Aresta sem eixo (só fora das guardas): sem o dado não há como provar
    conflito."""
    graph = NarraeGraph()
    _unanchored_relational_edge(graph, time_index=0)
    assert check_relational_axis_consistency(graph) == []


# -- Acessibilidade epistêmica --------------------------------------------


def _informed_actor(graph: NarraeGraph, known_at: int) -> tuple:
    """Ator com AgentNode e um fato já acessível em `known_at`."""
    entity_id = graph.add_entity_node(uuid4())
    agent = graph.add_agent_node(entity_id)
    fact = graph.add_fact_node(content_entities=[])
    graph.add_knowledge_edge(agent, fact, time_index=known_at)
    return entity_id, fact


def test_event_without_referenced_facts_is_valid():
    graph = NarraeGraph()
    _event(graph, 0)
    assert check_epistemic_accessibility(graph) == []


def test_actor_acting_on_previously_known_fact_is_valid():
    graph = NarraeGraph()
    actor, fact = _informed_actor(graph, known_at=2)
    graph.add_event_node(actor_id=actor, time_index=6, facts_referenced=[fact])
    assert check_epistemic_accessibility(graph) == []


def test_actor_acting_on_fact_learned_in_the_same_event_is_valid():
    """Reação imediata: testemunha e age no mesmo `time_index`. `<=`, não
    `<` — ordem estrita produziria falso positivo aqui."""
    graph = NarraeGraph()
    actor, fact = _informed_actor(graph, known_at=5)
    graph.add_event_node(actor_id=actor, time_index=5, facts_referenced=[fact])
    assert check_epistemic_accessibility(graph) == []


def test_actor_acting_on_fact_known_only_later_is_detected():
    """Vazamento de conhecimento — a classe de violação que H2 mede."""
    graph = NarraeGraph()
    actor, fact = _informed_actor(graph, known_at=9)
    graph.add_event_node(actor_id=actor, time_index=4, facts_referenced=[fact])

    violations = check_epistemic_accessibility(graph)
    assert len(violations) == 1
    assert violations[0].invariant == InvariantType.EPISTEMIC_ACCESSIBILITY
    assert violations[0].layer == LayerType.EPISTEMIC


def test_actor_without_agent_node_cannot_reference_any_fact():
    graph = NarraeGraph()
    actor = graph.add_entity_node(uuid4())
    fact = graph.add_fact_node(content_entities=[])
    graph.add_event_node(actor_id=actor, time_index=1, facts_referenced=[fact])

    violations = check_epistemic_accessibility(graph)
    assert len(violations) == 1
    assert "no epistemic agent node" in violations[0].reason


def test_knowledge_of_another_agent_does_not_transfer():
    """O fato é conhecido por outro personagem, não pelo ator — é
    exatamente o vazamento que a camada existe pra pegar."""
    graph = NarraeGraph()
    _other, fact = _informed_actor(graph, known_at=0)

    uninformed = graph.add_entity_node(uuid4())
    graph.add_agent_node(uninformed)
    graph.add_event_node(actor_id=uninformed, time_index=3, facts_referenced=[fact])

    assert len(check_epistemic_accessibility(graph)) == 1


def test_each_inaccessible_fact_is_reported_separately():
    graph = NarraeGraph()
    actor, known = _informed_actor(graph, known_at=0)
    unknown_a = graph.add_fact_node(content_entities=[])
    unknown_b = graph.add_fact_node(content_entities=[])
    graph.add_event_node(
        actor_id=actor, time_index=4, facts_referenced=[known, unknown_a, unknown_b]
    )

    assert len(check_epistemic_accessibility(graph)) == 2


def test_reference_to_a_node_that_is_not_a_fact_is_detected():
    """Só alcançável em grafo montado fora das guardas."""
    from src.graph import InterLayerType

    graph = NarraeGraph()
    actor, _fact = _informed_actor(graph, known_at=0)
    event = graph.add_event_node(actor_id=actor, time_index=1)
    graph.graph.add_edge(
        event, actor, layer=None, link_type=InterLayerType.EVENT_REFERENCES_FACT
    )

    violations = check_epistemic_accessibility(graph)
    assert len(violations) == 1
    assert "is not a fact" in violations[0].reason


def test_accessibility_violation_text_names_the_actor():
    """A regra é `_inaccessible_to`, compartilhada com o
    acoplamento (que usa `role="source"`). Os textos dos invariantes
    antigos continuam nomeando o ATOR — é o que o retry mostra ao LLM."""
    graph = NarraeGraph()
    actor, fact = _informed_actor(graph, known_at=5)
    no_agent = graph.add_entity_node(uuid4())
    graph.add_event_node(actor_id=actor, time_index=2, facts_referenced=[fact])
    graph.add_event_node(actor_id=no_agent, time_index=6, facts_referenced=[fact])

    reasons = sorted(v.reason for v in check_epistemic_accessibility(graph))
    assert len(reasons) == 2
    assert any(
        f"actor {actor} has no knowledge edge to fact {fact} at or before time_index 2" in r
        for r in reasons
    )
    assert any(f"actor {no_agent} has no epistemic agent node" in r for r in reasons)


@pytest.mark.parametrize("times", [(2, 9), (9, 2)])
def test_an_earlier_knowledge_edge_is_enough_whatever_the_insertion_order(times):
    """Várias arestas agente->fato: basta uma acessível a tempo, e uma
    tardia não a esconde."""
    graph = NarraeGraph()
    entity_id = graph.add_entity_node(uuid4())
    agent = graph.add_agent_node(entity_id)
    fact = graph.add_fact_node(content_entities=[])
    for at in times:
        graph.add_knowledge_edge(agent, fact, time_index=at)
    graph.add_event_node(actor_id=entity_id, time_index=6, facts_referenced=[fact])

    assert check_epistemic_accessibility(graph) == []


def test_several_knowledge_edges_all_later_than_the_event_still_violate():
    graph = NarraeGraph()
    entity_id = graph.add_entity_node(uuid4())
    agent = graph.add_agent_node(entity_id)
    fact = graph.add_fact_node(content_entities=[])
    graph.add_knowledge_edge(agent, fact, time_index=8)
    graph.add_knowledge_edge(agent, fact, time_index=9)
    graph.add_event_node(actor_id=entity_id, time_index=6, facts_referenced=[fact])

    assert len(check_epistemic_accessibility(graph)) == 1


def test_knowledge_edge_without_time_index_is_not_accused():
    """Silêncio por falta de dado (docstring de `_knows_by`). Só alcançável
    fora das guardas: `add_knowledge_edge` exige `time_index`."""
    graph = NarraeGraph()
    entity_id = graph.add_entity_node(uuid4())
    agent = graph.add_agent_node(entity_id)
    fact = graph.add_fact_node(content_entities=[])
    graph.graph.add_edge(agent, fact, layer=LayerType.EPISTEMIC)
    graph.add_event_node(actor_id=entity_id, time_index=1, facts_referenced=[fact])

    assert check_epistemic_accessibility(graph) == []


def test_event_without_time_index_is_not_accused():
    """Evento sem `time_index` (só fora das guardas): sem o dado
    não há como provar que o fato ainda não era acessível."""
    graph = NarraeGraph()
    entity_id = graph.add_entity_node(uuid4())
    agent = graph.add_agent_node(entity_id)
    fact = graph.add_fact_node(content_entities=[])
    graph.add_knowledge_edge(agent, fact, time_index=5)
    event = graph.add_event_node(
        actor_id=entity_id, time_index=0, facts_referenced=[fact]
    )
    graph.graph.nodes[event]["time_index"] = None

    assert check_epistemic_accessibility(graph) == []


@pytest.mark.parametrize("known_at", range(5))
@pytest.mark.parametrize("event_time", range(5))
def test_reader_and_invariant_agree_on_what_the_actor_may_reference(
    known_at, event_time
):
    """Elo entre `knowledge_at` e `check_epistemic_accessibility`: o evento
    em `t` referencia `f` sem violação se e somente se
    `f in knowledge_at(ator, t)`. Se divergirem, o `enrich_context` diria ao
    LLM que alguém sabe o que o validador acusa."""
    graph = NarraeGraph()
    actor, fact = _informed_actor(graph, known_at=known_at)
    graph.add_event_node(
        actor_id=actor, time_index=event_time, facts_referenced=[fact]
    )

    accessible = fact in graph.knowledge_at(actor, event_time)
    assert (check_epistemic_accessibility(graph) == []) is accessible


# -- Registro -------------------------------------------------------------


def test_invariants_registry_covers_all_three_layers():
    assert check_causal_acyclic in INVARIANTS
    assert check_relational_axis_consistency in INVARIANTS
    assert check_causal_temporal_order in INVARIANTS
    assert check_relational_has_cause in INVARIANTS
    assert check_relational_temporal_consistency in INVARIANTS
    assert check_epistemic_accessibility in INVARIANTS


def test_valid_graph_passes_every_registered_invariant():
    graph = NarraeGraph()
    a = graph.add_entity_node(uuid4())
    b = graph.add_entity_node(uuid4())
    agent_a = graph.add_agent_node(a)

    e0 = graph.add_event_node(actor_id=a, time_index=0, target_ids=[b])
    fact = graph.add_fact_node(content_entities=[b], introduced_by=e0)
    graph.add_knowledge_edge(agent_a, fact, time_index=0)

    e1 = graph.add_event_node(
        actor_id=a, time_index=1, target_ids=[b], facts_referenced=[fact]
    )
    graph.add_causal_edge(e0, e1, CausalEdgeType.ENABLES, reason="e0 habilita e1")
    graph.add_relational_edge(
        a,
        b,
        relation_type="allied_with",
        axis=RelationAxis.ALLIANCE,
        reason_event=e0,
        time_index=1,
    )

    assert [v for check in INVARIANTS for v in check(graph)] == []
    assert graph.relational_state_at(a, b, 5) == {RelationAxis.ALLIANCE: "allied_with"}