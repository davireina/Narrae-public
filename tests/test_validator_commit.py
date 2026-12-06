"""Testa `commit()` (`src/validator`) — mesmo dispatch de
`dry_run_validate`, mas MUTANDO o grafo real em vez de uma cópia
descartável.
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from src.graph import CausalEdgeType, NarraeGraph
from src.validator import AddCausalEdge, AddEntity, AddEvent, Ref, commit, dry_run_validate


def test_commit_mutates_the_real_graph():
    graph = NarraeGraph()
    actor = uuid4()
    graph.add_entity_node(actor)

    ops = [AddEvent(actor_id=actor, time_index=1, ref="event")]
    result = dry_run_validate(graph, ops)
    assert result.accepted

    refs = commit(graph, ops)

    assert refs["event"] in graph.graph.nodes
    assert graph.actor_of(refs["event"]) == actor


def test_commit_resolves_ref_across_ops():
    # AddEntity não tem `ref`: entity_id já é conhecido de quem chama (vem
    # do EntityRegistry), diferente de AddEvent/AddFact/AddAgent, cujo id é
    # gerado internamente pelo grafo — é aí que Ref existe para resolver.
    graph = NarraeGraph()
    entity_id = uuid4()

    ops = [
        AddEntity(entity_id=entity_id),
        AddEvent(actor_id=entity_id, time_index=1, ref="event"),
    ]
    refs = commit(graph, ops)

    assert "entity" not in refs  # AddEntity não popula refs (sem `ref`)
    assert refs["event"] in graph.graph.nodes


def test_commit_raises_value_error_on_invalid_ops():
    graph = NarraeGraph()
    nonexistent_actor = uuid4()

    ops = [AddEvent(actor_id=nonexistent_actor, time_index=1)]

    with pytest.raises(ValueError):
        commit(graph, ops)


def test_commit_does_not_rerun_invariants():
    """
    `commit()` aplica; não revalida. Um delta que `dry_run_validate`
    rejeitaria por VIOLAÇÃO (não por erro de construção) ainda assim é
    aplicado por `commit()` — quem chama (o loop) é responsável por
    só comitar delta já aceito. Este teste documenta o contrato — não é
    recomendação de uso.
    """
    graph = NarraeGraph()
    actor = uuid4()
    graph.add_entity_node(actor)

    refs = commit(graph, [AddEvent(actor_id=actor, time_index=10, ref="first")])

    bad_ops = [
        AddEvent(actor_id=actor, time_index=5, ref="second"),
        AddCausalEdge(
            source=refs["first"],
            target=Ref("second"),
            edge_type=CausalEdgeType.CAUSES,
        ),
    ]
    # dry_run_validate rejeitaria isso (ordem temporal causal); commit() não checa.
    new_refs = commit(graph, bad_ops)

    assert new_refs["second"] in graph.graph.nodes