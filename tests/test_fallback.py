"""
Delta mínimo-seguro (`src/fallback`).

Invariante protegido: válido por construção. Conferido pelo caminho real
(`delta_to_ops` -> `dry_run_validate` -> `commit`) sobre o estado de TODA
fixture depois do bootstrap e depois de cada evento, e em sequência (vários
fallbacks seguidos). O resto pina a forma: o delta não afirma nada além do
ator, da espera e do instante seguinte.
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from src.conversion import delta_to_ops
from src.fallback import FALLBACK_ACTION, FallbackError, fallback_delta
from src.graph import NarraeGraph
from src.invariants import INVARIANTS
from src.registry import EntityRegistry, EntityType
from src.schemas import EVENT_LABEL
from src.validator import commit, dry_run_validate
from tests.narrative_fixtures import apply_bootstrap, load_all, replay

FIXTURES = load_all()


def _prefix_states():
    for fixture in FIXTURES:
        boot = apply_bootstrap(fixture)
        yield pytest.param(boot.graph, boot.registry, id=f"{fixture.id}-bootstrap")
        for event in fixture.events:
            run = replay(fixture, until=event.label)
            yield pytest.param(run.graph, run.registry, id=f"{fixture.id}-{event.label}")


def _latest_by_story_time(graph: NarraeGraph):
    """Oráculo independente: maior `time_index`, empate = último inserido."""
    events = graph.events()
    at = max(graph.time_index_of(e) for e in events)
    last = [e for e in events if graph.time_index_of(e) == at][-1]
    return last, at


@pytest.mark.parametrize(("graph", "registry"), list(_prefix_states()))
def test_fallback_is_accepted_on_every_state(graph, registry):
    delta = fallback_delta(graph, registry)
    result = dry_run_validate(graph, delta_to_ops(delta))
    assert result.accepted, result


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda f: f.id)
def test_consecutive_fallbacks_stay_valid(fixture):
    run = replay(fixture)
    graph, registry = run.graph, run.registry
    for _ in range(3):
        delta = fallback_delta(graph, registry)
        ops = delta_to_ops(delta)
        assert dry_run_validate(graph, ops).accepted
        commit(graph, ops)
    assert [v for check in INVARIANTS for v in check(graph)] == []


@pytest.mark.parametrize(("graph", "registry"), list(_prefix_states()))
def test_fallback_asserts_nothing_but_actor_wait_and_next_instant(graph, registry):
    delta = fallback_delta(graph, registry)
    latest, at = _latest_by_story_time(graph)
    actor = graph.actor_of(latest)

    assert delta.actor_id == actor
    assert delta.action == FALLBACK_ACTION.format(name=registry.get_by_id(actor).name)
    assert delta.time_index == at + 1
    assert delta.target_ids == []
    assert delta.location_id is None
    assert delta.witnesses == []
    assert delta.causal_links == []
    assert delta.facts_introduced == []
    assert delta.facts_disclosed == []
    assert delta.facts_referenced == []
    assert delta.relational_changes == []


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda f: f.id)
def test_first_event_actor_is_the_genesis_actor(fixture):
    """Sem evento ainda, o ator é o da gênese: o 1º CHARACTER declarado."""
    boot = apply_bootstrap(fixture)
    delta = fallback_delta(boot.graph, boot.registry)
    first_character = next(
        r for r in boot.registry if r.entity_type is EntityType.CHARACTER
    )
    assert delta.actor_id == first_character.id
    assert delta.time_index == 1


def test_flashback_does_not_set_the_actor():
    """n05: logo depois do flashback, o último evento GERADO não é o mais
    recente da história; vale o tempo da história (o grafo não guarda a
    ordem de geração)."""
    (n05,) = [f for f in FIXTURES if f.id.startswith("n05")]
    cases = 0
    for event in n05.events:
        run = replay(n05, until=event.label)
        inserted_last = run.graph.events()[-1]
        latest, at = _latest_by_story_time(run.graph)
        if run.graph.time_index_of(inserted_last) < at:
            cases += 1
            delta = fallback_delta(run.graph, run.registry)
            assert delta.time_index == at + 1
            assert delta.actor_id == run.graph.actor_of(latest)
    assert cases >= 1  # o caso existe na fixture


def test_tie_goes_to_the_last_inserted_event():
    registry = EntityRegistry()
    ana = registry.register("Ana", EntityType.CHARACTER)
    bruno = registry.register("Bruno", EntityType.CHARACTER)
    graph = NarraeGraph()
    for record in (ana, bruno):
        graph.add_entity_node(record.id, entity_type=record.entity_type)
    graph.add_event_node(actor_id=ana.id, time_index=4)
    graph.add_event_node(actor_id=bruno.id, time_index=4)
    graph.add_event_node(actor_id=ana.id, time_index=2)

    delta = fallback_delta(graph, registry)
    assert (delta.actor_id, delta.time_index) == (bruno.id, 5)
    assert delta.action == "Bruno espera, sem agir."


def test_is_deterministic():
    run = replay(FIXTURES[0])
    assert fallback_delta(run.graph, run.registry) == fallback_delta(run.graph, run.registry)


def test_empty_graph_is_a_system_defect():
    with pytest.raises(FallbackError, match="sem eventos"):
        fallback_delta(NarraeGraph(), EntityRegistry())


def test_actor_outside_registry_is_a_system_defect():
    run = replay(FIXTURES[0])
    with pytest.raises(FallbackError, match="fora do registry"):
        fallback_delta(run.graph, EntityRegistry())


def test_event_without_time_index_is_a_system_defect():
    graph = NarraeGraph()
    entity = uuid4()
    graph.add_entity_node(entity)
    event = graph.add_event_node(actor_id=entity, time_index=1)
    del graph.graph.nodes[event]["time_index"]  # só fora das guardas
    with pytest.raises(FallbackError, match="sem time_index"):
        fallback_delta(graph, EntityRegistry())


def test_committed_fallback_is_an_event_with_the_wait_action():
    run = replay(FIXTURES[0])
    delta = fallback_delta(run.graph, run.registry)
    event = commit(run.graph, delta_to_ops(delta))[EVENT_LABEL]
    assert run.graph.action_of(event) == delta.action
    assert run.graph.facts_introduced_by(event) == []
