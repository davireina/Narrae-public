"""
Estado das camadas para o gerador de delta: `WorldState`,
`compose_world_state` e os pedaços que a compõem.
"""

from __future__ import annotations

import re
from uuid import UUID, uuid4

import pytest

from src.context import ContextError, _clause, _event_entries, _fact_entries, compose_world_state
from src.graph import NarraeGraph
from src.registry import EntityRegistry, EntityType
from src.schemas import BOOTSTRAP_EVENT_LABEL
from tests.narrative_fixtures import apply_bootstrap, load_all, replay

FIXTURES = load_all()
IDS = [f.id for f in FIXTURES]


# -- Eventos citáveis --------------------------------------------------------


@pytest.mark.parametrize("fixture", FIXTURES, ids=IDS)
def test_event_entries_are_exactly_the_graph_events_minus_genesis(fixture):
    """Metade do fechamento: nada citável fica escondido, nada a mais
    aparece."""
    run = replay(fixture)
    genesis = run.refs[BOOTSTRAP_EVENT_LABEL]

    entries = _event_entries(run.graph, run.registry, genesis)

    assert {e.id for e in entries} == set(run.graph.events()) - {genesis}
    assert genesis not in {e.id for e in entries}
    assert all(e.action != "estado inicial" for e in entries)


@pytest.mark.parametrize("fixture", FIXTURES, ids=IDS)
def test_event_entries_match_the_graph(fixture):
    run = replay(fixture)
    genesis = run.refs[BOOTSTRAP_EVENT_LABEL]
    names = {r.id: r.name for r in run.registry}

    for entry in _event_entries(run.graph, run.registry, genesis):
        assert entry.time_index == run.graph.time_index_of(entry.id)
        assert entry.action == run.graph.action_of(entry.id)
        assert entry.actor == names[run.graph.actor_of(entry.id)]
        assert set(entry.targets) == {names[t] for t in run.graph.targets_of(entry.id)}


def _world():
    registry = EntityRegistry()
    ana = registry.register("Ana", EntityType.CHARACTER).id
    bruno = registry.register("Bruno", EntityType.CHARACTER).id
    graph = NarraeGraph()
    for record in registry:
        graph.add_entity_node(record.id, entity_type=record.entity_type)
    genesis = graph.add_event_node(ana, time_index=0, action="estado inicial")
    return graph, registry, genesis, ana, bruno


def test_event_entries_follow_story_order_not_generation_order():
    """Flashback gerado depois aparece no seu `t`."""
    graph, registry, genesis, ana, bruno = _world()
    graph.add_event_node(ana, time_index=5, action="parte", target_ids=[bruno])
    graph.add_event_node(bruno, time_index=2, action="lembra")

    entries = _event_entries(graph, registry, genesis)

    assert [(e.time_index, e.action) for e in entries] == [(2, "lembra"), (5, "parte")]
    assert entries[1].targets == ("Bruno",)


def test_event_entries_tie_break_is_independent_of_insertion_order():
    def build(order):
        graph, registry, genesis, ana, bruno = _world()
        events = {"a": (bruno, "grita"), "b": (ana, "chora"), "c": (ana, "abre")}
        for key in order:
            actor, action = events[key]
            graph.add_event_node(actor, time_index=3, action=action)
        return [(e.actor, e.action) for e in _event_entries(graph, registry, genesis)]

    assert build("abc") == build("cba") == [("Ana", "abre"), ("Ana", "chora"), ("Bruno", "grita")]


@pytest.mark.parametrize("missing", ["time_index", "action"])
def test_event_entries_reject_event_without_time_index_or_action(missing):
    graph, registry, genesis, ana, _bruno = _world()
    event = graph.add_event_node(ana, time_index=1, action="age")
    del graph.graph.nodes[event][missing]

    with pytest.raises(ContextError, match="sem time_index ou sem ação"):
        _event_entries(graph, registry, genesis)


def test_event_entries_reject_actor_outside_the_registry():
    graph, registry, genesis, _ana, _bruno = _world()
    stranger = graph.add_entity_node(uuid4())
    graph.add_event_node(stranger, time_index=1, action="age")

    with pytest.raises(ContextError, match="sem nome no registry"):
        _event_entries(graph, registry, genesis)


# -- Fatos citáveis ----------------------------------------------------------


@pytest.mark.parametrize("fixture", FIXTURES, ids=IDS)
def test_fact_entries_are_exactly_the_graph_facts(fixture):
    """Outra metade do fechamento: inclusive fatos do bootstrap."""
    run = replay(fixture)

    entries = _fact_entries(run.graph, run.registry)

    assert {f.id for f in entries} == set(run.graph.facts())


@pytest.mark.parametrize("fixture", FIXTURES, ids=IDS)
def test_known_by_agrees_with_knowledge_at_at_every_instant(fixture):
    """O "desde quando" do estado é o instante que o invariante de
    acessibilidade usa: para todo fato, personagem e `t`, `since <= t` ⇔
    `f ∈ knowledge_at`."""
    run = replay(fixture)
    by_name = {r.name: r.id for r in run.registry}
    latest = max(run.graph.time_index_of(e) for e in run.graph.events())

    for entry in _fact_entries(run.graph, run.registry):
        since = {k.name: k.since for k in entry.known_by}
        for name, entity in by_name.items():
            for t in range(-1, latest + 2):
                knows = entry.id in run.graph.knowledge_at(entity, t)
                assert knows == (name in since and since[name] <= t), (entry.text, name, t)


def test_fact_nobody_knows_is_included_with_empty_known_by():
    graph, registry, genesis, ana, bruno = _world()
    graph.add_fact_node(content_entities=[bruno], content="Bruno desviou o dinheiro")

    (entry,) = _fact_entries(graph, registry)

    assert entry.text == "Bruno desviou o dinheiro"
    assert entry.about == ("Bruno",)
    assert entry.known_by == ()


def test_known_by_is_ordered_by_since_then_name():
    graph, registry, genesis, ana, bruno = _world()
    clara = registry.register("Clara", EntityType.CHARACTER).id
    graph.add_entity_node(clara, entity_type=EntityType.CHARACTER)
    fact = graph.add_fact_node(content_entities=[], content="a carta")
    for entity, at in ((clara, 1), (bruno, 4), (ana, 1)):
        graph.add_knowledge_edge(graph.add_agent_node(entity), fact, time_index=at)

    (entry,) = _fact_entries(graph, registry)

    assert [(k.name, k.since) for k in entry.known_by] == [("Ana", 1), ("Clara", 1), ("Bruno", 4)]


def test_fact_entries_reject_knowledge_without_time_index():
    graph, registry, genesis, ana, bruno = _world()
    fact = graph.add_fact_node(content_entities=[], content="a carta")
    agent = graph.add_agent_node(ana)
    graph.add_knowledge_edge(agent, fact, time_index=1)
    for data in graph.graph.get_edge_data(agent, fact).values():
        del data["time_index"]

    with pytest.raises(ContextError, match="sem time_index"):
        _fact_entries(graph, registry)


def test_fact_entries_reject_fact_without_text():
    graph, registry, genesis, ana, bruno = _world()
    graph.add_fact_node(content_entities=[ana])

    with pytest.raises(ContextError, match="sem texto"):
        _fact_entries(graph, registry)


# -- Composição inteira ------------------------------------------------------


@pytest.mark.parametrize("fixture", FIXTURES, ids=IDS)
def test_world_state_closure(fixture):
    """Fechamento, nos dois sentidos: ids citáveis = entidades do registry
    ∪ fatos do grafo ∪ (eventos − gênese)."""
    run = replay(fixture)
    genesis = run.refs[BOOTSTRAP_EVENT_LABEL]

    state = compose_world_state(run.graph, run.registry, genesis)

    cited = {e.id for e in state.entities} | {e.id for e in state.events}
    cited |= {f.id for f in state.facts}
    expected = {r.id for r in run.registry} | set(run.graph.facts())
    expected |= set(run.graph.events()) - {genesis}
    assert cited == expected


@pytest.mark.parametrize("fixture", FIXTURES, ids=IDS)
def test_world_state_relations_are_the_latest_cut(fixture):
    run = replay(fixture)
    state = compose_world_state(run.graph, run.registry, run.refs[BOOTSTRAP_EVENT_LABEL])
    names = {r.id: r.name for r in run.registry}

    expected = {
        (names[a], names[b], axis, rel)
        for a in names
        for b in names
        if a != b
        for axis, rel in run.graph.relational_state_at(a, b, state.latest_time_index).items()
    }
    assert {(r.source, r.target, r.axis, r.relation_type) for r in state.relations} == expected
    assert state.latest_time_index == max(run.graph.time_index_of(e) for e in run.graph.events())


def test_world_state_rejects_genesis_that_is_not_an_event():
    graph, registry, _genesis, ana, _bruno = _world()

    with pytest.raises(ContextError, match="não é evento"):
        compose_world_state(graph, registry, ana)


def test_world_state_on_bootstrap_has_no_events():
    """Primeiro estado, logo depois de `run_bootstrap`: nenhum evento
    citável — a gênese é o único evento e não é exposta."""
    boot = apply_bootstrap(FIXTURES[0])
    state = compose_world_state(boot.graph, boot.registry, boot.refs[BOOTSTRAP_EVENT_LABEL])

    assert state.events == ()
    assert state.latest_time_index == 0
    assert len(state.entities) == len(boot.registry)


# -- Renderização ---------------------------------------------------

_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def _state(fixture):
    run = replay(fixture)
    return run, compose_world_state(run.graph, run.registry, run.refs[BOOTSTRAP_EVENT_LABEL])


@pytest.mark.parametrize("fixture", FIXTURES, ids=IDS)
def test_delta_prompt_closure_holds_in_the_text(fixture):
    """Os UUIDs do texto são exatamente os citáveis, cada um uma vez."""
    _run, state = _state(fixture)
    found = [UUID(m) for m in _UUID.findall(state.to_delta_prompt())]
    citable = [e.id for e in state.entities] + [e.id for e in state.events]
    citable += [f.id for f in state.facts]

    assert len(found) == len(set(found))
    assert set(found) == set(citable)


@pytest.mark.parametrize("fixture", FIXTURES, ids=IDS)
def test_delta_prompt_puts_every_id_beside_its_name_or_text(fixture):
    _run, state = _state(fixture)
    labels = {e.id: e.name for e in state.entities}
    labels |= {e.id: _clause(e.action) for e in state.events}
    labels |= {f.id: _clause(f.text) for f in state.facts}

    for line in state.to_delta_prompt().splitlines():
        for match in _UUID.findall(line):
            assert line.startswith(f"- [{match}] ")
            assert labels[UUID(match)] in line


@pytest.mark.parametrize("fixture", FIXTURES, ids=IDS)
def test_delta_prompt_shows_axis_as_enum_value_and_since(fixture):
    _run, state = _state(fixture)
    text = state.to_delta_prompt()

    for r in state.relations:
        assert f"{r.source} → {r.target} [{r.axis.value}]: {r.relation_type}" in text
    for f in state.facts:
        for k in f.known_by:
            assert f"{k.name} desde t={k.since}" in text


@pytest.mark.parametrize("fixture", FIXTURES, ids=IDS)
def test_delta_prompt_is_deterministic(fixture):
    """Dois replays (UUIDs diferentes) dão o mesmo texto a menos dos ids."""
    _run, a = _state(fixture)
    _run, b = _state(fixture)

    assert _UUID.sub("ID", a.to_delta_prompt()) == _UUID.sub("ID", b.to_delta_prompt())
    assert a.to_delta_prompt() == a.to_delta_prompt()


def test_delta_prompt_on_bootstrap_renders_empty_sections_explicitly():
    """Primeiro evento: "(nenhum)" diz que não há causa citável."""
    boot = apply_bootstrap(FIXTURES[0])
    state = compose_world_state(boot.graph, boot.registry, boot.refs[BOOTSTRAP_EVENT_LABEL])
    lines = state.to_delta_prompt().splitlines()

    events_header = lines.index("Eventos anteriores, em ordem da história (citáveis como causa):")
    assert lines[events_header + 1] == "- (nenhum)"
    assert "estado inicial" not in state.to_delta_prompt()
    assert lines[-1] == "Instante mais recente da história: t=0."


def test_delta_prompt_marks_fact_nobody_knows():
    graph, registry, genesis, _ana, bruno = _world()
    graph.add_fact_node(content_entities=[bruno], content="Bruno desviou o dinheiro.")

    text = compose_world_state(graph, registry, genesis).to_delta_prompt()

    assert "Bruno desviou o dinheiro (sobre Bruno). Sabem: ninguém sabe ainda." in text
    assert "Relações vigentes em t=0 (dirigidas, por eixo):\n- (nenhum)" in text
