"""Schema `Bootstrap` (forma) e `bootstrap_to_ops`. A conversão é
exercitada pelo mesmo caminho dos deltas: `dry_run_validate` sobre um grafo
vazio; o veredito vem de `INVARIANTS`, nunca de checagem nova.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.conversion import BOOTSTRAP_ACTION, bootstrap_to_ops
from src.graph import NarraeGraph, NodeKind, RelationAxis
from src.invariants import InvariantType
from src.loop import (
    BootstrapRejected,
    BootstrapState,
    run_bootstrap,
)
from src.propagation import agent_ref
from src.registry import EntityRegistry, EntityType
from src.schemas import (
    BOOTSTRAP_EVENT_LABEL,
    BOOTSTRAP_TIME_INDEX,
    Bootstrap,
)
from src.validator import (
    AddAgent,
    AddEntity,
    AddEvent,
    AddFact,
    AddKnowledgeEdge,
    AddRelationalEdge,
    Ref,
    commit,
    dry_run_validate,
)

CHAR = EntityType.CHARACTER
THING = EntityType.NON_CHARACTER


def _bootstrap(**overrides) -> Bootstrap:
    data = {
        "entities": [
            {"name": "Ana", "entity_type": CHAR},
            {"name": "Bruno", "entity_type": CHAR},
            {"name": "Carta", "entity_type": THING},
        ],
        "facts": [
            {"id": "f_carta", "content": "A carta existe.", "about": ["Carta"],
             "known_by": ["Ana"]},
        ],
        "relations": [
            {"source": "Ana", "target": "Bruno", "relation_type": "trusts",
             "axis": RelationAxis.AFFECTION},
        ],
    }
    data.update(overrides)
    return Bootstrap.model_validate(data)


def _registry_for(bootstrap: Bootstrap) -> EntityRegistry:
    registry = EntityRegistry()
    for entity in bootstrap.entities:
        registry.register(entity.name, entity.entity_type)
    return registry


# -- Schema: forma ----------------------------------------------------------


def test_minimal_bootstrap_is_valid():
    boot = _bootstrap(facts=[], relations=[])
    assert [e.name for e in boot.entities] == ["Ana", "Bruno", "Carta"]


def test_empty_cast_is_rejected():
    with pytest.raises(ValidationError):
        _bootstrap(entities=[], facts=[], relations=[])


def test_cast_without_character_is_rejected():
    with pytest.raises(ValidationError, match="CHARACTER"):
        _bootstrap(entities=[{"name": "Carta", "entity_type": THING}], facts=[], relations=[])


def test_repeated_entity_name_is_rejected():
    with pytest.raises(ValidationError, match="repetido"):
        _bootstrap(
            entities=[{"name": "Ana", "entity_type": CHAR}, {"name": "Ana", "entity_type": CHAR}],
            facts=[],
            relations=[],
        )


def test_repeated_fact_id_is_rejected():
    fact = {"id": "f", "content": "x"}
    with pytest.raises(ValidationError, match="repetido"):
        _bootstrap(facts=[fact, fact])


@pytest.mark.parametrize("fact_id", [BOOTSTRAP_EVENT_LABEL, "agent:x"])
def test_reserved_fact_ids_are_rejected(fact_id):
    with pytest.raises(ValidationError):
        _bootstrap(facts=[{"id": fact_id, "content": "x"}])


@pytest.mark.parametrize(
    "overrides",
    [
        {"facts": [{"id": "f", "content": "x", "about": ["Zé"]}]},
        {"facts": [{"id": "f", "content": "x", "known_by": ["Zé"]}]},
        {"relations": [{"source": "Zé", "target": "Ana", "relation_type": "r",
                        "axis": RelationAxis.BOND}]},
        {"relations": [{"source": "Ana", "target": "Zé", "relation_type": "r",
                        "axis": RelationAxis.BOND}]},
    ],
)
def test_undeclared_entity_citations_are_rejected(overrides):
    with pytest.raises(ValidationError, match="não declarada"):
        _bootstrap(**overrides)


def test_fact_lists_are_normalized():
    boot = _bootstrap(
        facts=[{"id": "f", "content": "x", "about": ["Ana", "Ana"], "known_by": ["Bruno", "Bruno"]}]
    )
    assert boot.facts[0].about == ["Ana"]
    assert boot.facts[0].known_by == ["Bruno"]


def test_genesis_actor_is_first_declared_character():
    boot = _bootstrap(
        entities=[
            {"name": "Carta", "entity_type": THING},
            {"name": "Bruno", "entity_type": CHAR},
            {"name": "Ana", "entity_type": CHAR},
        ]
    )
    assert boot.genesis_actor == "Bruno"


def test_non_character_knower_is_not_a_schema_error():
    """Crente NON_CHARACTER é do gate CHARACTER, não da forma."""
    _bootstrap(facts=[{"id": "f", "content": "x", "known_by": ["Carta"]}])


# -- Conversão: ordem e conteúdo -------------------------------------------


def test_ops_follow_guard_order():
    boot = _bootstrap()
    ops = bootstrap_to_ops(boot, _registry_for(boot))
    kinds = [type(op) for op in ops]
    assert kinds == [
        AddEntity, AddEntity, AddEntity,
        AddEvent,
        AddFact,
        AddAgent,
        AddKnowledgeEdge,
        AddRelationalEdge,
    ]


def test_entities_take_id_and_type_from_registry():
    boot = _bootstrap(facts=[], relations=[])
    registry = _registry_for(boot)
    ops = bootstrap_to_ops(boot, registry)
    entity_ops = [op for op in ops if isinstance(op, AddEntity)]
    assert [(op.entity_id, op.entity_type) for op in entity_ops] == [
        (registry.get_by_name(e.name).id, registry.get_by_name(e.name).entity_type)
        for e in boot.entities
    ]


def test_genesis_event_shape():
    boot = _bootstrap()
    registry = _registry_for(boot)
    (event,) = [op for op in bootstrap_to_ops(boot, registry) if isinstance(op, AddEvent)]
    assert event.ref == BOOTSTRAP_EVENT_LABEL
    assert event.time_index == BOOTSTRAP_TIME_INDEX
    assert event.actor_id == registry.get_by_name("Ana").id
    assert event.action == BOOTSTRAP_ACTION
    assert event.target_ids == [] and event.facts_referenced == []


def test_relations_are_anchored_in_genesis_at_time_zero():
    boot = _bootstrap()
    registry = _registry_for(boot)
    (rel,) = [op for op in bootstrap_to_ops(boot, registry) if isinstance(op, AddRelationalEdge)]
    assert rel.reason_event == Ref(BOOTSTRAP_EVENT_LABEL)
    assert rel.time_index == BOOTSTRAP_TIME_INDEX
    assert (rel.source, rel.target) == (
        registry.get_by_name("Ana").id,
        registry.get_by_name("Bruno").id,
    )


def test_one_agent_per_knower_across_facts():
    boot = _bootstrap(
        facts=[
            {"id": "f1", "content": "a", "known_by": ["Ana", "Bruno"]},
            {"id": "f2", "content": "b", "known_by": ["Ana"]},
        ]
    )
    registry = _registry_for(boot)
    ops = bootstrap_to_ops(boot, registry)
    agents = [op.entity_id for op in ops if isinstance(op, AddAgent)]
    assert agents == [registry.get_by_name("Ana").id, registry.get_by_name("Bruno").id]
    edges = [(op.agent, op.fact) for op in ops if isinstance(op, AddKnowledgeEdge)]
    ana, bruno = (Ref(agent_ref(registry.get_by_name(n).id)) for n in ("Ana", "Bruno"))
    assert edges == [(ana, Ref("f1")), (bruno, Ref("f1")), (ana, Ref("f2"))]


def test_entity_missing_from_registry_is_caller_bug():
    boot = _bootstrap()
    with pytest.raises(ValueError, match="registry"):
        bootstrap_to_ops(boot, EntityRegistry())


# -- Conversão pelo validador ----------------------------------------------


def test_valid_bootstrap_is_accepted_and_commits():
    boot = _bootstrap()
    registry = _registry_for(boot)
    graph = NarraeGraph()
    ops = bootstrap_to_ops(boot, registry)
    result = dry_run_validate(graph, ops)
    assert result.accepted, result
    refs = commit(graph, ops)

    ana = registry.get_by_name("Ana").id
    assert refs["f_carta"] in graph.knowledge_at(ana, BOOTSTRAP_TIME_INDEX)
    assert graph.relational_state_at(ana, registry.get_by_name("Bruno").id,
                                     BOOTSTRAP_TIME_INDEX) == {RelationAxis.AFFECTION: "trusts"}
    entity_nodes = {
        node for node, data in graph.graph.nodes(data=True) if data.get("kind") == NodeKind.ENTITY
    }
    assert entity_nodes == {registry.get_by_name(e.name).id for e in boot.entities}


def test_non_character_knower_is_rejected_by_character_gate():
    boot = _bootstrap(facts=[{"id": "f", "content": "x", "known_by": ["Carta"]}], relations=[])
    result = dry_run_validate(NarraeGraph(), bootstrap_to_ops(boot, _registry_for(boot)))
    assert not result.accepted
    assert {v.invariant for v in result.violations} == {
        InvariantType.EPISTEMIC_AGENT_IS_CHARACTER
    }


def test_conflicting_initial_relations_are_rejected_by_axis_invariant():
    rel = {"source": "Ana", "target": "Bruno", "axis": RelationAxis.AFFECTION}
    boot = _bootstrap(
        facts=[],
        relations=[{**rel, "relation_type": "trusts"}, {**rel, "relation_type": "distrusts"}],
    )
    result = dry_run_validate(NarraeGraph(), bootstrap_to_ops(boot, _registry_for(boot)))
    assert not result.accepted
    assert {v.invariant for v in result.violations} == {
        InvariantType.RELATIONAL_AXIS_CONSISTENCY
    }


# -- run_bootstrap (src/loop) ----------------------------------------------


def _entity_nodes(graph: NarraeGraph) -> set:
    return {n for n, d in graph.graph.nodes(data=True) if d.get("kind") == NodeKind.ENTITY}


def test_run_bootstrap_registry_and_graph_share_the_cast():
    boot = _bootstrap()
    state = run_bootstrap(boot)

    assert isinstance(state, BootstrapState)
    registry_ids = {state.registry.get_by_name(e.name).id for e in boot.entities}
    assert len(state.registry) == len(boot.entities)
    assert _entity_nodes(state.graph) == registry_ids
    for entity in boot.entities:
        record = state.registry.get_by_name(entity.name)
        assert record.entity_type == entity.entity_type
        assert state.graph.graph.nodes[record.id]["entity_type"] == entity.entity_type


def test_run_bootstrap_returns_real_refs():
    state = run_bootstrap(_bootstrap())
    ana = state.registry.get_by_name("Ana").id

    assert state.graph.graph.nodes[state.refs[BOOTSTRAP_EVENT_LABEL]]["kind"] == NodeKind.EVENT
    assert state.refs["f_carta"] in state.graph.knowledge_at(ana, BOOTSTRAP_TIME_INDEX)
    assert state.refs[agent_ref(ana)] == state.graph.find_agent_node(ana)


def test_run_bootstrap_rejection_raises_with_result():
    boot = _bootstrap(facts=[{"id": "f", "content": "x", "known_by": ["Carta"]}], relations=[])
    with pytest.raises(BootstrapRejected) as info:
        run_bootstrap(boot)
    assert {v.invariant for v in info.value.result.violations} == {
        InvariantType.EPISTEMIC_AGENT_IS_CHARACTER
    }


def test_run_bootstrap_is_the_only_register_caller_in_src():
    """O invariante do `BootstrapState` (elenco igual no registry e no grafo)
    vale por construção só enquanto ninguém mais em `src/` registra
    entidade. Pina isso: um segundo chamador reabre a dessincronização."""
    src = Path(__file__).resolve().parent.parent / "src"
    callers = sorted(
        str(path.relative_to(src))
        for path in src.rglob("*.py")
        if ".register(" in path.read_text(encoding="utf-8")
    )
    assert callers == ["loop/__init__.py"]




