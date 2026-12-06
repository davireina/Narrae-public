"""
Serialização do grafo: `NarraeGraph.to_node_link` / `from_node_link`.

Invariante protegido — fidelidade da gravação: o grafo recarregado é
indistinguível do original para qualquer leitor. "Indistinguível" é mais que
igualdade de valor: os enums são `StrEnum` (`"causal" == LayerType.CAUSAL`),
então a comparação aqui é também por TIPO.
"""

from __future__ import annotations

import copy
import json
from itertools import permutations
from uuid import UUID, uuid4

import pytest

from src.context import compose_world_state
from src.graph import (
    _ATTR_CODECS,
    GRAPH_FORMAT,
    GRAPH_FORMAT_VERSION,
    CausalEdgeType,
    GraphFormatError,
    NarraeGraph,
    RelationAxis,
)
from src.invariants import INVARIANTS
from src.registry import EntityType
from src.schemas import BOOTSTRAP_EVENT_LABEL
from tests.narrative_fixtures import load_all, replay

FIXTURES = load_all()


def _through_json(graph: NarraeGraph) -> NarraeGraph:
    return NarraeGraph.from_node_link(json.loads(json.dumps(graph.to_node_link())))


def _typed(attrs: dict) -> dict:
    """Atributos com o tipo exato de cada valor (e de cada item de tupla)."""
    out = {}
    for name, value in attrs.items():
        if isinstance(value, tuple):
            out[name] = (tuple, tuple((type(x), x) for x in value))
        else:
            out[name] = (type(value), value)
    return out


def _assert_identical(original: NarraeGraph, loaded: NarraeGraph) -> None:
    a, b = original.graph, loaded.graph
    assert list(a.nodes) == list(b.nodes)
    assert all(type(node) is UUID for node in b.nodes)
    for node in a.nodes:
        assert _typed(a.nodes[node]) == _typed(b.nodes[node])
    edges_a = [(u, v, k, _typed(d)) for u, v, k, d in a.edges(keys=True, data=True)]
    edges_b = [(u, v, k, _typed(d)) for u, v, k, d in b.edges(keys=True, data=True)]
    assert edges_a == edges_b
    assert all(type(u) is UUID and type(v) is UUID for u, v, *_ in edges_b)


# -- Ida e volta sobre o caminho real do loop ---------------------------------


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda f: f.id)
def test_round_trip_through_json_is_identical(fixture):
    original = replay(fixture).graph
    _assert_identical(original, _through_json(original))


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda f: f.id)
def test_readers_agree_on_reloaded_graph(fixture):
    run = replay(fixture)
    original, loaded = run.graph, _through_json(run.graph)

    assert [check(loaded) for check in INVARIANTS] == [
        check(original) for check in INVARIANTS
    ]

    entities = [record.id for record in run.registry]
    for entity in entities:
        assert loaded.knowledge_since(entity) == original.knowledge_since(entity)
    times = sorted({original.time_index_of(e) for e in original.events()})
    for source, target in permutations(entities, 2):
        for t in times:
            assert loaded.relational_state_at(source, target, t) == (
                original.relational_state_at(source, target, t)
            )

    genesis = run.refs[BOOTSTRAP_EVENT_LABEL]
    assert compose_world_state(loaded, run.registry, genesis).to_delta_prompt() == (
        compose_world_state(original, run.registry, genesis).to_delta_prompt()
    )


def test_serialized_form_has_only_json_types():
    graph = replay(FIXTURES[0]).graph
    data = graph.to_node_link()
    assert data == json.loads(json.dumps(data))
    assert data["format"] == GRAPH_FORMAT
    assert data["version"] == GRAPH_FORMAT_VERSION


def test_every_attribute_in_fixtures_is_in_the_table_and_vice_versa():
    """Tabela fechada e exaustiva: atributo novo no grafo exige entrada, e
    entrada sem uso nas fixtures não fica sem cobertura de ida e volta."""
    seen: set[str] = set()
    for fixture in FIXTURES:
        raw = replay(fixture).graph.graph
        for _n, data in raw.nodes(data=True):
            seen |= set(data)
        for _u, _v, data in raw.edges(data=True):
            seen |= set(data)
    assert seen == set(_ATTR_CODECS)


def test_round_trip_preserves_none_and_empty_values():
    """Os nuláveis que as fixtures podem não exercitar."""
    g = NarraeGraph()
    a = g.add_entity_node(uuid4())  # entity_type None
    b = g.add_entity_node(uuid4(), EntityType.CHARACTER)
    e1 = g.add_event_node(a, time_index=1)  # action None
    e2 = g.add_event_node(b, time_index=2, action="age")
    g.add_causal_edge(e1, e2, CausalEdgeType.ENABLES)  # reason None
    g.add_fact_node([a])  # content None
    g.add_relational_edge(a, b, "rival_of", RelationAxis.ALLIANCE, e1, 1)  # basis ()
    loaded = _through_json(g)
    _assert_identical(g, loaded)
    assert loaded.graph.edges[a, b, 0]["basis_facts"] == ()


def test_parallel_edges_keep_their_keys():
    g = NarraeGraph()
    a, b = g.add_entity_node(uuid4()), g.add_entity_node(uuid4())
    e1 = g.add_event_node(a, time_index=1)
    e2 = g.add_event_node(a, time_index=2, target_ids=[a])  # ator e alvo: 2 arestas
    g.add_causal_edge(e1, e2, CausalEdgeType.CAUSES)
    g.add_causal_edge(e1, e2, CausalEdgeType.ENABLES)
    g.add_relational_edge(a, b, "allied_with", RelationAxis.ALLIANCE, e1, 1)
    g.add_relational_edge(a, b, "loves", RelationAxis.AFFECTION, e1, 1)
    _assert_identical(g, _through_json(g))


def test_empty_graph_round_trips():
    _assert_identical(NarraeGraph(), _through_json(NarraeGraph()))


# -- Rejeição ----------------------------------------------------------------


@pytest.fixture
def data():
    return replay(FIXTURES[0]).graph.to_node_link()


def _first_with(records: list[dict], attr: str) -> dict:
    return next(r for r in records if attr in r)


def test_unknown_attribute_fails_on_write():
    g = NarraeGraph()
    node = g.add_entity_node(uuid4())
    g.graph.nodes[node]["mood"] = "tense"
    with pytest.raises(GraphFormatError, match="mood"):
        g.to_node_link()


def test_wrong_type_fails_on_write():
    """`str` cru no lugar do enum: igual por valor, perdido na volta."""
    g = NarraeGraph()
    node = g.add_entity_node(uuid4())
    g.graph.nodes[node]["layer"] = "relational"
    with pytest.raises(GraphFormatError, match="LayerType"):
        g.to_node_link()


def test_graph_level_attributes_fail_on_write():
    g = NarraeGraph()
    g.graph.graph["note"] = "x"
    with pytest.raises(GraphFormatError):
        g.to_node_link()


def test_unknown_attribute_fails_on_read(data):
    data["edges"][0]["weight"] = 1
    with pytest.raises(GraphFormatError, match="weight"):
        NarraeGraph.from_node_link(data)


@pytest.mark.parametrize(
    ("section", "attr", "bad"),
    [
        ("nodes", "kind", "evento"),
        ("nodes", "layer", "causal_layer"),
        ("edges", "link_type", "event_witness"),
        ("nodes", "time_index", True),
        ("nodes", "time_index", "3"),
        ("nodes", "kind", None),
        ("edges", "reason_event", "not-a-uuid"),
    ],
)
def test_invalid_values_fail_on_read(data, section, attr, bad):
    _first_with(data[section], attr)[attr] = bad
    with pytest.raises(GraphFormatError):
        NarraeGraph.from_node_link(data)


def test_invalid_node_id_fails_on_read(data):
    data["nodes"][0]["id"] = "e1"
    with pytest.raises(GraphFormatError, match="UUID"):
        NarraeGraph.from_node_link(data)


def test_dangling_edge_fails_on_read(data):
    data["edges"][0]["target"] = str(uuid4())
    with pytest.raises(GraphFormatError, match="inexistente"):
        NarraeGraph.from_node_link(data)


def test_duplicate_edge_key_fails_on_read(data):
    data["edges"].append(copy.deepcopy(data["edges"][0]))
    with pytest.raises(GraphFormatError, match="repetida"):
        NarraeGraph.from_node_link(data)


@pytest.mark.parametrize(
    "patch",
    [
        {"format": "networkx"},
        {"version": 2},
        {"version": True},
        {"links": []},
    ],
)
def test_other_format_or_version_fails_on_read(data, patch):
    data.update(patch)
    with pytest.raises(GraphFormatError):
        NarraeGraph.from_node_link(data)


def test_format_error_is_a_value_error():
    assert issubclass(GraphFormatError, ValueError)
