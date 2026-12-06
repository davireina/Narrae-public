"""
Registro da narrativa: `src/runlog` e
`EntityRegistry.from_records`.

Invariante protegido: o arquivo gravado fecha com o próprio grafo — ids do
registry = `EntityNode`s (com o mesmo tipo), gênese é evento do grafo, e os
eventos registrados são exatamente os do grafo menos a gênese. E a releitura
devolve objetos com que os leitores do sistema produzem o mesmo resultado.
"""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest

from src.context import compose_world_state
from src.graph import GraphFormatError
from src.registry import EntityRecord, EntityRegistry, EntityType
from src.runlog import (
    NARRATIVE_FORMAT,
    NarrativeEvent,
    NarrativeFormatError,
    build_record,
    read_narrative,
    write_narrative,
)
from src.schemas import BOOTSTRAP_EVENT_LABEL
from tests.narrative_fixtures import load_all, replay

FIXTURES = load_all()


def _run(fixture):
    """Grafo do replay + eventos aceitos em ordem de geração, com a prosa da
    fixture — o que o laço vai entregar ao gravador."""
    run = replay(fixture)
    events = [
        NarrativeEvent(event_id=run.refs[event.label], prose=event.prose)
        for event in fixture.events
        if event.label in run.refs
    ]
    return run, events


def _record(fixture, ran=None, **overrides):
    """`ran` reaproveita um `_run` já feito: cada `replay` atribui UUIDs
    novos, então registry e grafo de replays diferentes nunca fecham."""
    run, events = ran or _run(fixture)
    fields = {
        "narrative_id": fixture.id,
        "condition": "C3",
        "model": "moonshotai/kimi-k3",
        "premise": fixture.premise,
        "genre": fixture.genre,
        "detail": "curta",
        "graph": run.graph,
        "registry": run.registry,
        "genesis_event": run.refs[BOOTSTRAP_EVENT_LABEL],
        "events": events,
    }
    fields.update(overrides)
    return run, build_record(**fields)


# -- Ida e volta ---------------------------------------------------------------


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda f: f.id)
def test_write_then_read_round_trips(fixture, tmp_path):
    run, record = _record(fixture)
    path = tmp_path / f"{fixture.id}.json"
    write_narrative(path, record)
    loaded = read_narrative(path)

    assert loaded.record == record
    assert list(loaded.registry) == list(run.registry)  # mesma ordem, mesmos ids
    assert list(loaded.graph.graph.nodes) == list(run.graph.graph.nodes)

    genesis = loaded.record.genesis_event
    assert compose_world_state(loaded.graph, loaded.registry, genesis).to_delta_prompt() == (
        compose_world_state(run.graph, run.registry, genesis).to_delta_prompt()
    )


def test_generation_order_is_kept_not_story_order():
    """n05 tem flashback: a ordem de geração difere da do `time_index`, e só
    o registro a guarda."""
    fixture = next(f for f in FIXTURES if f.id.startswith("n05"))
    run, record = _record(fixture)
    generation = [event.event_id for event in record.events]
    by_story = sorted(generation, key=run.graph.time_index_of)
    assert generation != by_story


def test_file_is_utf8_json_without_escapes(tmp_path):
    _, record = _record(FIXTURES[0])
    path = tmp_path / "n.json"
    write_narrative(path, record)
    text = path.read_text(encoding="utf-8")
    assert json.loads(text)["format"] == NARRATIVE_FORMAT
    assert "\\u00" not in text  # acentos da prosa gravados como texto


def test_write_replaces_atomically_and_leaves_no_temp(tmp_path):
    _, first = _record(FIXTURES[0])
    _, second = _record(FIXTURES[1])
    path = tmp_path / "n.json"
    write_narrative(path, first)
    write_narrative(path, second)
    assert read_narrative(path).record == second
    assert sorted(p.name for p in tmp_path.iterdir()) == ["n.json"]


# -- Consistência ----------------------------------------------------------------


def test_valid_record_builds():
    """Controle dos testes de rejeição abaixo: com o MESMO replay, fecha."""
    _record(FIXTURES[0], _run(FIXTURES[0]))


def test_registry_missing_an_entity_is_rejected():
    ran = _run(FIXTURES[0])
    partial = EntityRegistry.from_records(list(ran[0].registry)[1:])
    with pytest.raises(NarrativeFormatError, match="só no grafo \\['"):
        _record(FIXTURES[0], ran, registry=partial)


def test_registry_with_foreign_entity_is_rejected():
    ran = _run(FIXTURES[0])
    extra = EntityRecord(id=uuid4(), name="Intrusa", entity_type=EntityType.CHARACTER)
    registry = EntityRegistry.from_records([*ran[0].registry, extra])
    with pytest.raises(NarrativeFormatError, match=str(extra.id)):
        _record(FIXTURES[0], ran, registry=registry)


def test_entity_type_divergence_is_rejected():
    ran = _run(FIXTURES[0])
    records = list(ran[0].registry)
    flipped = records[0].model_copy(
        update={
            "entity_type": EntityType.NON_CHARACTER
            if records[0].entity_type == EntityType.CHARACTER
            else EntityType.CHARACTER
        }
    )
    registry = EntityRegistry.from_records([flipped, *records[1:]])
    with pytest.raises(NarrativeFormatError, match=f"entidade {records[0].id}"):
        _record(FIXTURES[0], ran, registry=registry)


def test_genesis_must_be_an_event_of_the_graph():
    with pytest.raises(NarrativeFormatError, match="gênese"):
        _record(FIXTURES[0], genesis_event=uuid4())


def test_missing_event_is_rejected():
    ran = _run(FIXTURES[0])
    with pytest.raises(NarrativeFormatError, match="faltam"):
        _record(FIXTURES[0], ran, events=ran[1][:-1])


def test_genesis_listed_as_event_is_rejected():
    ran = _run(FIXTURES[0])
    run, events = ran
    genesis = run.refs[BOOTSTRAP_EVENT_LABEL]
    with pytest.raises(NarrativeFormatError, match="sobram"):
        _record(FIXTURES[0], ran, events=[NarrativeEvent(event_id=genesis, prose="x"), *events])


def test_repeated_event_is_rejected():
    ran = _run(FIXTURES[0])
    events = ran[1]
    with pytest.raises(NarrativeFormatError, match="repetido"):
        _record(FIXTURES[0], ran, events=[*events, events[0]])


def test_rejected_events_of_the_fixture_are_not_in_the_record():
    """n03 tem evento rejeitado: não está no grafo, então não pode estar no
    registro — e o registro fecha sem ele."""
    fixture = next(f for f in FIXTURES if f.id.startswith("n03"))
    run, record = _record(fixture)
    assert len(record.events) < len(fixture.events)
    assert {e.event_id for e in record.events} == set(run.graph.events()) - {
        record.genesis_event
    }


# -- Leitura de arquivo ruim -------------------------------------------------------


def _written(tmp_path) -> tuple[Path, dict]:
    _, record = _record(FIXTURES[0])
    path = tmp_path / "n.json"
    write_narrative(path, record)
    return path, json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "patch", [{"format": "narrae-graph"}, {"version": 2}, {"version": True}]
)
def test_other_format_or_version_is_rejected(tmp_path, patch):
    path, data = _written(tmp_path)
    data.update(patch)
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(NarrativeFormatError, match="formato"):
        read_narrative(path)


def test_tampered_events_are_rejected_on_read(tmp_path):
    path, data = _written(tmp_path)
    data["events"] = data["events"][:-1]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(NarrativeFormatError, match="faltam"):
        read_narrative(path)


def test_corrupted_graph_surfaces_as_graph_format_error(tmp_path):
    path, data = _written(tmp_path)
    data["graph"]["nodes"][0]["kind"] = "evento"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(GraphFormatError):
        read_narrative(path)


def test_unknown_field_is_rejected(tmp_path):
    path, data = _written(tmp_path)
    data["git_commit"] = "abc123"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(NarrativeFormatError):
        read_narrative(path)


def test_invalid_json_is_rejected(tmp_path):
    path = tmp_path / "n.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(NarrativeFormatError, match="JSON"):
        read_narrative(path)


# -- EntityRegistry.from_records -------------------------------------------------


def test_from_records_adopts_ids_and_keeps_order():
    records = [
        EntityRecord(id=uuid4(), name="Bruno", entity_type=EntityType.CHARACTER),
        EntityRecord(id=uuid4(), name="Ana", entity_type=EntityType.CHARACTER),
        EntityRecord(id=uuid4(), name="Carta", entity_type=EntityType.NON_CHARACTER),
    ]
    registry = EntityRegistry.from_records(records)
    assert list(registry) == records
    assert registry.get_by_name("Ana") == records[1]
    assert registry.get_by_id(records[2].id) == records[2]
    # get-or-create continua valendo sobre o registry reconstruído
    assert registry.register("Ana", EntityType.CHARACTER) == records[1]


def test_from_records_rejects_repeated_id_or_name():
    shared = uuid4()
    with pytest.raises(ValueError, match="id"):
        EntityRegistry.from_records(
            [
                EntityRecord(id=shared, name="A", entity_type=EntityType.CHARACTER),
                EntityRecord(id=shared, name="B", entity_type=EntityType.CHARACTER),
            ]
        )
    with pytest.raises(ValueError, match="name"):
        EntityRegistry.from_records(
            [
                EntityRecord(id=uuid4(), name="A", entity_type=EntityType.CHARACTER),
                EntityRecord(id=uuid4(), name="A", entity_type=EntityType.CHARACTER),
            ]
        )


def test_from_records_is_only_called_by_runlog_in_src():
    """Par do teste estrutural para `register`: adotar id existente é
    leitura de corpus, nunca caminho de criação dentro do loop."""
    src = Path(__file__).resolve().parent.parent / "src"
    callers = sorted(
        str(path.relative_to(src))
        for path in src.rglob("*.py")
        if ".from_records(" in path.read_text(encoding="utf-8")
    )
    assert callers == ["runlog/__init__.py"]
