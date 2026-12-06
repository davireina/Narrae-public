"""Testa src/loop: `commit_delta`
(delta_to_ops -> dry_run_validate -> commit / DeltaRejected) e `generate_prosa`.

`call_llm` já tem cobertura própria de transporte/schema em test_llm.py
 — aqui ele é monkeypatchado. A conversão em si é testada em
test_conversion.py; aqui só o que o loop faz com ela: decisão
aceito/rejeitado, o que cada função repassa adiante.
"""

from __future__ import annotations

from uuid import UUID, uuid4

import pytest

from src.context import EnrichedContext
from src.graph import CausalEdgeType, NarraeGraph
from src.loop import (
    DeltaRejected,
    commit_delta,
    generate_prosa,
)
from src.registry import EntityRegistry, EntityType
from src.schemas import CausalLink, Delta, FactSpec


def _graph_with_two_entities() -> tuple[NarraeGraph, UUID, UUID]:
    graph = NarraeGraph()
    actor = uuid4()
    target = uuid4()
    graph.add_entity_node(actor)
    graph.add_entity_node(target)
    return graph, actor, target


def _registered_world() -> tuple[NarraeGraph, EntityRegistry, UUID, UUID]:
    """Entidades nascem no registry e o grafo adota o id (o que o contexto
    exige para compor a prosa com nomes)."""
    graph, registry = NarraeGraph(), EntityRegistry()
    ana = registry.register("Ana", EntityType.CHARACTER).id
    bruno = registry.register("Bruno", EntityType.CHARACTER).id
    graph.add_entity_node(ana, EntityType.CHARACTER)
    graph.add_entity_node(bruno, EntityType.CHARACTER)
    return graph, registry, ana, bruno


def _delta(actor: UUID, time_index: int, **fields) -> Delta:
    return Delta(actor_id=actor, action="age", time_index=time_index, **fields)


def _caused_by(event: UUID, edge_type: CausalEdgeType = CausalEdgeType.CAUSES, reason=None):
    return [CausalLink(from_event=event, edge_type=edge_type, reason=reason)]


# -- commit_delta: caminho feliz --------------------------------------------


def test_commit_delta_creates_event_in_real_graph():
    graph, actor, target = _graph_with_two_entities()
    delta = _delta(actor, 1, target_ids=[target])

    event_id = commit_delta(graph, delta)

    assert graph.actor_of(event_id) == actor
    assert graph.targets_of(event_id) == [target]
    assert graph.action_of(event_id) == "age"


def test_commit_delta_adds_causal_edge_to_previous_event():
    graph, actor, _target = _graph_with_two_entities()
    first = commit_delta(graph, _delta(actor, 1))

    delta = _delta(actor, 2, causal_links=_caused_by(first, reason="consequência direta"))
    second = commit_delta(graph, delta)

    edge_data = graph.graph.get_edge_data(first, second)
    assert edge_data is not None
    assert any(d.get("edge_type") == CausalEdgeType.CAUSES for d in edge_data.values())


def test_commit_delta_propagates_knowledge_to_witnesses():
    """Fato introduzido chega ao ator e às testemunhas pela propagação."""
    graph, actor, witness = _graph_with_two_entities()
    delta = _delta(
        actor,
        1,
        witnesses=[witness],
        facts_introduced=[FactSpec(id="f", content="segredo")],
    )

    event_id = commit_delta(graph, delta)

    (fact,) = graph.knowledge_at(witness, 1)
    assert graph.introducing_event(fact) == event_id
    assert graph.knowledge_at(actor, 1) == {fact}


# -- commit_delta: caminho infeliz (DeltaRejected) --------------------------


def test_commit_delta_raises_delta_rejected_on_invariant_violation():
    graph, actor, _target = _graph_with_two_entities()
    first = commit_delta(graph, _delta(actor, 10))

    # aresta causal exige time_index CRESCENTE (check_causal_temporal_order);
    # 5 < 10 viola.
    bad_delta = _delta(actor, 5, causal_links=_caused_by(first))

    with pytest.raises(DeltaRejected) as exc_info:
        commit_delta(graph, bad_delta)

    assert exc_info.value.result.violations
    assert exc_info.value.result.construction_error is None


def test_commit_delta_never_mutates_graph_on_rejection():
    graph, actor, _target = _graph_with_two_entities()
    first = commit_delta(graph, _delta(actor, 10))
    nodes_before = set(graph.graph.nodes)

    with pytest.raises(DeltaRejected):
        commit_delta(graph, _delta(actor, 5, causal_links=_caused_by(first)))

    assert set(graph.graph.nodes) == nodes_before


def test_commit_delta_raises_delta_rejected_on_construction_error():
    graph, actor, _target = _graph_with_two_entities()
    nonexistent_event = uuid4()

    delta = _delta(actor, 1, causal_links=_caused_by(nonexistent_event))

    with pytest.raises(DeltaRejected) as exc_info:
        commit_delta(graph, delta)

    assert exc_info.value.result.construction_error is not None
    assert not exc_info.value.result.violations


# -- generate_prosa: wiring com call_llm mockado ---------------------------


def test_generate_prosa_renders_context_into_prompt(monkeypatch):
    captured = {}

    def fake_call_llm(prompt, response_schema=None, *, client=None, model=None):
        captured["prompt"] = prompt
        captured["response_schema"] = response_schema
        return "prosa gerada"

    monkeypatch.setattr("src.loop.call_llm", fake_call_llm)

    context = EnrichedContext(actor="Ana", action="abre a carta")
    text = generate_prosa(context)

    assert text == "prosa gerada"
    assert captured["response_schema"] is None
    assert context.to_prose_prompt() in captured["prompt"]
