"""
Fim de relação: `RELATION_ENDED` como transição para o estado
vazio de um eixo.

Invariante protegido: fim de relação nunca aparece como estado vigente —
`relational_state_at` o filtra, e todo consumidor de estado (contexto de
prosa, `WorldState`) herda isso sem filtro próprio. A aresta de fim continua
sendo aresta: passa pelos mesmos invariantes que qualquer mudança.
"""

from __future__ import annotations

from uuid import uuid4

import pytest
from pydantic import ValidationError

from src.context import (
    EnrichedContext,
    RelationTransition,
    _transitions,
    compose_world_state,
    enrich_context,
)
from src.graph import RELATION_ENDED, NarraeGraph, RelationAxis
from src.invariants import InvariantType
from src.llm.prompts.bootstrap import BOOTSTRAP_PROMPT
from src.llm.prompts.delta import DELTA_PROMPT
from src.loop import DeltaRejected, commit_delta
from src.registry import EntityRegistry, EntityType
from src.schemas import Bootstrap, Delta, RelationalChange

HIER = RelationAxis.HIERARCHY
KIN = RelationAxis.KINSHIP


# -- Grafo: relational_state_at ---------------------------------------------


def _pair():
    graph = NarraeGraph()
    a, b = graph.add_entity_node(uuid4()), graph.add_entity_node(uuid4())
    e = graph.add_event_node(actor_id=a, time_index=0)
    return graph, a, b, e


def _edge(graph, a, b, relation, axis, t, e):
    graph.add_relational_edge(a, b, relation_type=relation, axis=axis, reason_event=e, time_index=t)


def test_ended_axis_leaves_the_state_and_other_axes_stay():
    graph, a, b, e = _pair()
    _edge(graph, a, b, "sibling_of", KIN, 0, e)
    _edge(graph, a, b, "commands", HIER, 1, e)
    _edge(graph, a, b, RELATION_ENDED, HIER, 4, e)

    assert graph.relational_state_at(a, b, 3) == {KIN: "sibling_of", HIER: "commands"}
    assert graph.relational_state_at(a, b, 4) == {KIN: "sibling_of"}


def test_new_relation_after_an_end_is_the_state():
    """O filtro vem DEPOIS de escolher a mais recente: um fim antigo não
    esconde uma relação nova no mesmo eixo."""
    graph, a, b, e = _pair()
    _edge(graph, a, b, "commands", HIER, 1, e)
    _edge(graph, a, b, RELATION_ENDED, HIER, 2, e)
    _edge(graph, a, b, "serves", HIER, 5, e)

    assert graph.relational_state_at(a, b, 3) == {}
    assert graph.relational_state_at(a, b, 5) == {HIER: "serves"}


def test_end_is_directed():
    graph, a, b, e = _pair()
    _edge(graph, a, b, "trusts", RelationAxis.AFFECTION, 1, e)
    _edge(graph, b, a, "trusts", RelationAxis.AFFECTION, 1, e)
    _edge(graph, a, b, RELATION_ENDED, RelationAxis.AFFECTION, 2, e)

    assert graph.relational_state_at(a, b, 2) == {}
    assert graph.relational_state_at(b, a, 2) == {RelationAxis.AFFECTION: "trusts"}


# -- Validador: o fim é aresta como qualquer outra --------------------------


def _world(*names):
    registry, graph = EntityRegistry(), NarraeGraph()
    ids = {}
    for name in names:
        ids[name] = registry.register(name, EntityType.CHARACTER).id
        graph.add_entity_node(ids[name], EntityType.CHARACTER)
        graph.add_agent_node(ids[name])
    return registry, graph, ids


def _change(ids, source, target, relation, t, axis=HIER):
    return RelationalChange(
        source_id=ids[source], target_id=ids[target], relation_type=relation, axis=axis,
        time_index=t,
    )


def _commit(graph, ids, t, *changes, actor="Ana"):
    delta = Delta(actor_id=ids[actor], action="age", time_index=t, relational_changes=list(changes))
    return delta, commit_delta(graph, delta)


def test_end_and_another_state_in_the_same_instant_conflict():
    """Fim é um estado do eixo para a consistência por eixo: fim e outro
    tipo no mesmo par, eixo e instante continuam sendo dois estados."""
    _reg, graph, ids = _world("Ana", "Bruno")
    _commit(graph, ids, 1, _change(ids, "Ana", "Bruno", "commands", 1))
    delta = Delta(
        actor_id=ids["Ana"], action="age", time_index=2,
        relational_changes=[
            _change(ids, "Ana", "Bruno", RELATION_ENDED, 2),
            _change(ids, "Ana", "Bruno", "serves", 2),
        ],
    )
    with pytest.raises(DeltaRejected) as exc:
        commit_delta(graph, delta)
    kinds = {v.invariant for v in exc.value.result.violations}
    assert InvariantType.RELATIONAL_AXIS_CONSISTENCY in kinds


# -- Contexto de prosa ------------------------------------------------------


def test_end_is_a_transition_and_leaves_standing_relations():
    reg, graph, ids = _world("Ana", "Bruno")
    _commit(graph, ids, 1, _change(ids, "Ana", "Bruno", "commands", 1))
    delta, event = _commit(graph, ids, 2, _change(ids, "Ana", "Bruno", RELATION_ENDED, 2))

    ctx = enrich_context(graph, event, delta, reg)
    assert [(t.before, t.after) for t in ctx.transitions] == [("commands", RELATION_ENDED)]
    assert all(r.axis != HIER for r in ctx.relations if r.source == "Ana")

    text = ctx.to_prose_prompt()
    assert "deixa de ser commands" in text
    assert RELATION_ENDED not in text.replace("deixa de ser", "")  # o rótulo nunca aparece cru


def test_end_without_previous_state_is_omitted():
    reg, graph, ids = _world("Ana", "Bruno")
    delta, _ = _commit(graph, ids, 1, _change(ids, "Ana", "Bruno", RELATION_ENDED, 1))
    assert _transitions(graph, reg, delta) == ()


def test_end_without_previous_state_is_not_constructible():
    with pytest.raises(ValidationError, match="fim de relação"):
        RelationTransition(
            source="Ana", target="Bruno", axis=HIER, before=None, after=RELATION_ENDED,
            retroactive=False,
        )


def test_retroactive_end_renders_as_past_discovery():
    ctx = EnrichedContext(
        actor="Ana",
        action="descobre",
        transitions=(
            RelationTransition(
                source="Ana", target="Bruno", axis=HIER, before="commands",
                after=RELATION_ENDED, retroactive=True,
            ),
        ),
    )
    assert "revela-se que, antes, já deixara de ser commands" in ctx.to_prose_prompt()


def test_existing_transition_wording_is_unchanged():
    """O suporte a fim de relação não muda o texto das transições comuns."""
    def render(before, retro):
        return EnrichedContext(
            actor="Ana", action="age",
            transitions=(RelationTransition(
                source="Ana", target="Bruno", axis=HIER, before=before, after="serves",
                retroactive=retro,
            ),),
        ).to_prose_prompt()

    assert "passa de commands a serves" in render("commands", False)
    assert "passa a ser serves" in render(None, False)
    assert "revela-se que, antes, já passara de commands a serves" in render("commands", True)
    assert "revela-se que, antes, já passara a ser serves" in render(None, True)


# -- Estado para o gerador de delta -----------------------------------------


def test_world_state_omits_ended_relations():
    reg, graph, ids = _world("Ana", "Bruno")
    genesis = graph.add_event_node(ids["Ana"], time_index=0, action="estado inicial")
    _commit(graph, ids, 1, _change(ids, "Ana", "Bruno", "commands", 1),
            _change(ids, "Ana", "Bruno", "sibling_of", 1, axis=KIN))
    _commit(graph, ids, 2, _change(ids, "Ana", "Bruno", RELATION_ENDED, 2))

    state = compose_world_state(graph, reg, genesis)
    assert {(r.axis, r.relation_type) for r in state.relations} == {(KIN, "sibling_of")}
    assert f": {RELATION_ENDED}" not in state.to_delta_prompt()


# -- Bootstrap e prompts ----------------------------------------------------


def test_bootstrap_rejects_an_initial_end():
    with pytest.raises(ValidationError, match="fim de relação"):
        Bootstrap.model_validate({
            "entities": [
                {"name": "Ana", "entity_type": EntityType.CHARACTER},
                {"name": "Bruno", "entity_type": EntityType.CHARACTER},
            ],
            "relations": [
                {"source": "Ana", "target": "Bruno", "relation_type": RELATION_ENDED,
                 "axis": HIER},
            ],
        })


def test_end_is_taught_in_the_delta_prompt_only():
    """Só o delta pode encerrar relação; no bootstrap a regra seria inútil
    e contraditória com a recusa do schema."""
    assert f"`relation_type` é exatamente {RELATION_ENDED}" in DELTA_PROMPT
    assert f"exatamente {RELATION_ENDED}" not in BOOTSTRAP_PROMPT
