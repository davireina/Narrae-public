"""Loader das micro-narrativas canônicas: o ground truth do validador e das
projeções do grafo.

Formato (JSON em `tests/fixtures/narratives/`, `schema_version` 1):

    entities            rótulo -> "character" | "non_character"
    bootstrap           estado de partida: fatos, quem os conhece, relações
    events[]            {label, prose, delta}; `delta` na forma `Delta`, mas
                        com RÓTULOS legíveis no lugar de UUID
    validator_expected  por evento: aceito, ou rejeitado + `InvariantType`;
                        `bootstrap_accepted`; `final_state` (grafo do validador
                        sem o que os rejeitados criariam, obrigatório se e só
                        se há rejeitado)
    analyzer_expected   projeções do grafo com TUDO aplicado e as violações
    blind_spots[]       limitações conhecidas que a fixture pina de propósito

Rótulos: sem `refs`, todo rótulo vira `uuid5(NAMESPACE, "<tipo>:<rótulo>")`, só
para validar a FORMA contra `Delta`. Com `refs`, `resolve_delta` usa o mapa
rótulo -> UUID real do `replay`. Permanecem `str`, como no schema,
`reason_event == EVENT_LABEL` e `facts_referenced` que cita um `FactSpec.id` do
MESMO delta.

Bootstrap: a fixture vira o `Bootstrap` de produção e passa por `run_bootstrap`.
Cada replay tem ids próprios (`uuid4`), e todo teste endereça entidades pelos
`refs` do replay que consulta. O ator da gênese é o primeiro CHARACTER.

Replay: cada evento passa por `resolve_delta` -> `delta_to_ops` ->
`dry_run_validate` -> `commit` (só se aceito), e o veredito é devolvido. As
arestas de conhecimento vêm da propagação; só o conhecimento inicial é posto à
mão.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, NamedTuple
from uuid import NAMESPACE_DNS, UUID, uuid5

from pydantic import BaseModel, Field, model_validator

from src.conversion import delta_to_ops
from src.graph import CausalEdgeType, NarraeGraph, RelationAxis
from src.invariants import InvariantType
from src.loop import BootstrapRejected, run_bootstrap
from src.registry import EntityRegistry, EntityType
from src.schemas import (
    BOOTSTRAP_EVENT_LABEL,
    EVENT_LABEL,
    Bootstrap,
    BootstrapEntity,
    BootstrapFact,
    BootstrapRelation,
    Delta,
)
from src.validator import DryRunResult, commit, dry_run_validate

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "narratives"
NAMESPACE = uuid5(NAMESPACE_DNS, "narrae.fixtures")


class FixtureError(ValueError):
    """Fixture internamente inconsistente (rótulo desconhecido, ordem
    errada). Distinto de `ValidationError` do `Delta`: aqui o defeito é da
    fixture, não da forma do delta."""


# -- Modelos da fixture ---------------------------------------------------


class FixtureBootstrap(BaseModel):
    """Estado de partida da fixture. As entidades estão em
    `NarrativeFixture.entities`; `to_bootstrap` junta as duas partes no
    `Bootstrap` de produção. Sem `actor`: o ator da gênese é o primeiro
    CHARACTER de `entities`, como em produção."""

    model_config = {"extra": "forbid"}

    facts: list[BootstrapFact] = Field(default_factory=list)
    relations: list[BootstrapRelation] = Field(default_factory=list)


class FixtureEvent(BaseModel):
    label: str = Field(min_length=1)
    prose: str = Field(min_length=1)
    delta: dict[str, Any]


class ExpectedEvent(BaseModel):
    """Aceito, ou rejeitado por um conjunto de `InvariantType`. Erro de
    integridade referencial (`ConstructionError`) é outra categoria e não é
    expectativa de fixture."""

    accepted: bool
    invariants: list[InvariantType] = Field(default_factory=list)

    @model_validator(mode="after")
    def _invariants_iff_rejected(self) -> ExpectedEvent:
        if self.accepted == bool(self.invariants):
            raise ValueError("`invariants` deve ser não vazio se e só se o evento é rejeitado")
        return self


class CausalProbe(BaseModel):
    source: str
    target: str
    edge_type: CausalEdgeType


class RelationalProbe(BaseModel):
    """
    `relational_state_at(source, target, at)` deve devolver `state`
    (eixo -> relation_type). Estado vazio pina que nada é inferido da
    direção oposta (aresta relacional é dirigida).

    Dois tempos distintos: `at` é o instante da HISTÓRIA consultado (o
    `time_index` da aresta); `as_of` é até onde a GERAÇÃO avançou, ou seja,
    o grafo é o que existe depois de aplicar o evento `as_of` (`e0` para só
    o bootstrap). Sem `as_of`, vale o grafo final. É o que separa "sempre
    esteve no grafo" de "foi revelado depois" na revelação retroativa, e o
    que o contexto precisa, pois o contexto do evento k vem do grafo antes dele.
    """

    source: str
    target: str
    at: int
    state: dict[RelationAxis, str]
    as_of: str | None = None


class KnowledgeProbe(BaseModel):
    """
    A aresta de conhecimento `agent -> fact` MAIS CEDO tem `time_index == t`:
    o agente sabe em `t` e não sabia em `t-1`. "Mais cedo" porque a
    propagação não deduplica e leitor e invariante valem pela primeira.
    O tempo é parte da projeção: a acessibilidade compara `t <= event_time`.

    Não serve para "ainda sabe em t" (o conhecimento é monotônico, então
    isso só repete a aresta mais cedo); o esquecimento não modelado fica em
    `blind_spots`.
    """

    agent: str
    fact: str
    t: int


class AbsentKnowledge(BaseModel):
    """Nenhuma aresta de conhecimento `agent -> fact`, em tempo algum."""

    agent: str
    fact: str


class ExpectedViolation(BaseModel):
    event: str
    invariant: InvariantType


class AnalyzerExpected(BaseModel):
    causal_edges: list[CausalProbe] = Field(default_factory=list)
    relational_state: list[RelationalProbe] = Field(default_factory=list)
    knowledge: list[KnowledgeProbe] = Field(default_factory=list)
    absent_knowledge: list[AbsentKnowledge] = Field(default_factory=list)
    violations: list[ExpectedViolation] = Field(default_factory=list)


class ValidatorExpected(BaseModel):
    """
    Veredito do validador por evento e, quando algum evento é
    rejeitado, o grafo final DO VALIDADOR: o de `analyzer_expected` menos
    tudo o que os eventos rejeitados criariam, já que delta rejeitado não é
    commitado. `final_state` é obrigatório se e só se há evento rejeitado
    (senão é igual a `analyzer_expected`).
    """

    bootstrap_accepted: bool = True
    events: dict[str, ExpectedEvent]
    final_state: AnalyzerExpected | None = None


class BlindSpot(BaseModel):
    kind: str
    note: str


class NarrativeFixture(BaseModel):
    schema_version: Literal[1]
    id: str
    genre: Literal["fantasia", "drama", "ficcao_cientifica"]
    title: str
    premise: str
    entities: dict[str, EntityType]
    bootstrap: FixtureBootstrap
    events: list[FixtureEvent]
    validator_expected: ValidatorExpected
    analyzer_expected: AnalyzerExpected
    blind_spots: list[BlindSpot] = Field(default_factory=list)

    @model_validator(mode="after")
    def _labels_consistent(self) -> NarrativeFixture:
        entity_labels = set(self.entities)
        event_labels = [event.label for event in self.events]
        fact_labels = [fact.id for fact in self.bootstrap.facts]
        for event in self.events:
            for spec in event.delta.get("facts_introduced", []):
                if not isinstance(spec, dict) or not isinstance(spec.get("id"), str):
                    raise ValueError(f"facts_introduced malformado em {event.label}")
                fact_labels.append(spec["id"])

        everything = [
            *self.entities,
            BOOTSTRAP_EVENT_LABEL,
            *event_labels,
            *fact_labels,
            EVENT_LABEL,
        ]
        duplicated = {label for label in everything if everything.count(label) > 1}
        if duplicated:
            raise ValueError(f"rótulos repetidos (entre tipos também): {sorted(duplicated)}")
        for label in everything:
            try:
                UUID(label)
            except ValueError:
                continue
            raise ValueError(f"rótulo com forma de UUID: '{label}'")

        def need(label: str, allowed: set[str], where: str) -> None:
            if label not in allowed:
                raise ValueError(f"{where}: rótulo desconhecido '{label}'")

        known_events = {BOOTSTRAP_EVENT_LABEL, *event_labels}
        known_facts = set(fact_labels)

        for fact in self.bootstrap.facts:
            for label in (*fact.about, *fact.known_by):
                need(label, entity_labels, f"bootstrap.facts[{fact.id}]")
        for relation in self.bootstrap.relations:
            need(relation.source, entity_labels, "bootstrap.relations")
            need(relation.target, entity_labels, "bootstrap.relations")

        if set(self.validator_expected.events) != set(event_labels):
            raise ValueError("validator_expected.events deve cobrir exatamente events[]")

        def check_probes(expected: AnalyzerExpected, where: str) -> None:
            for probe in expected.causal_edges:
                need(probe.source, known_events, f"{where}.causal_edges")
                need(probe.target, known_events, f"{where}.causal_edges")
            for probe in expected.relational_state:
                need(probe.source, entity_labels, f"{where}.relational_state")
                need(probe.target, entity_labels, f"{where}.relational_state")
                if probe.as_of is not None:
                    need(probe.as_of, known_events, f"{where}.relational_state.as_of")
            for probe in (*expected.knowledge, *expected.absent_knowledge):
                need(probe.agent, entity_labels, f"{where}.knowledge")
                need(probe.fact, known_facts, f"{where}.knowledge")
            for violation in expected.violations:
                need(violation.event, set(event_labels), f"{where}.violations")

        check_probes(self.analyzer_expected, "analyzer_expected")

        verdicts = self.validator_expected.events
        rejected = {label for label, verdict in verdicts.items() if not verdict.accepted}
        final_state = self.validator_expected.final_state
        if bool(rejected) != (final_state is not None):
            raise ValueError(
                "validator_expected.final_state é obrigatório se e só se algum evento é rejeitado"
            )

        if final_state is not None:
            check_probes(final_state, "validator_expected.final_state")
            if final_state.violations:
                raise ValueError("final_state sem violações: evento rejeitado não é commitado")
            for probe in final_state.causal_edges:
                for label in (probe.source, probe.target):
                    if label in rejected:
                        raise ValueError(f"final_state cita o evento rejeitado '{label}'")
            for probe in final_state.relational_state:
                if probe.as_of in rejected:
                    raise ValueError(f"final_state mede depois do evento rejeitado '{probe.as_of}'")
            introduced_by = {
                spec["id"]: event.label
                for event in self.events
                for spec in event.delta.get("facts_introduced", [])
            }
            for probe in final_state.knowledge:
                if introduced_by.get(probe.fact) in rejected:
                    raise ValueError(
                        f"final_state tem conhecimento de '{probe.fact}', fato de evento rejeitado"
                    )

        # Veredito do validador x violações em `analyzer_expected`, evento a evento.
        # Vale enquanto o delta rejeitado só tem violação própria (caso das
        # fixtures atuais); se uma narrativa futura precisar, relaxar aqui.
        for label in rejected:
            expected_invariants = set(self.validator_expected.events[label].invariants)
            found = {
                violation.invariant
                for violation in self.analyzer_expected.violations
                if violation.event == label
            }
            if expected_invariants != found:
                raise ValueError(
                    f"evento rejeitado '{label}': validator_expected.invariants "
                    f"{sorted(expected_invariants)} difere das violações de analyzer_expected "
                    f"{sorted(found)}"
                )
        return self


# -- Identificadores ------------------------------------------------------


def entity_uuid(label: str) -> UUID:
    """Id SÓ DE FORMA (sem `refs`): não existe em grafo real. Entidade num
    grafo se endereça pelos `refs` do replay/bootstrap que o construiu."""
    return uuid5(NAMESPACE, f"entity:{label}")


def event_uuid(label: str) -> UUID:
    return uuid5(NAMESPACE, f"event:{label}")


def fact_uuid(label: str) -> UUID:
    return uuid5(NAMESPACE, f"fact:{label}")


# -- Carga ----------------------------------------------------------------


def load_fixture(path: Path) -> NarrativeFixture:
    return NarrativeFixture.model_validate_json(path.read_text(encoding="utf-8"))


def load_all() -> list[NarrativeFixture]:
    return [load_fixture(path) for path in sorted(FIXTURES_DIR.glob("*.json"))]


# -- Resolução de rótulos -> Delta ----------------------------------------


def resolve_delta(
    fixture: NarrativeFixture, index: int, refs: Mapping[str, UUID] | None = None
) -> Delta:
    """
    Resolve os rótulos do delta `index` e o valida contra `Delta` pelo
    MESMO caminho da saída do LLM (`model_validate_json`) — é o teste de que
    fixture e schema não divergem.

    Referências a eventos e fatos só podem apontar para o que já existe
    ANTES deste delta (bootstrap e eventos anteriores): um delta não cita o
    futuro. Fato introduzido neste mesmo delta só é citável em
    `facts_referenced` (reação imediata), e permanece rótulo local.

    `refs`: rótulo -> UUID real de entidade, evento
    ou fato já comitado. Com ele, tudo resolve para o nó real do grafo;
    um rótulo anterior ausente do mapa (evento rejeitado, ou fato que ele
    introduziria) é `FixtureError`. Sem ele, `uuid5` (só forma).
    """
    event = fixture.events[index]
    raw = copy.deepcopy(event.delta)
    where = f"{fixture.id}/{event.label}"

    entities = set(fixture.entities)
    earlier = fixture.events[:index]
    prior_events = {BOOTSTRAP_EVENT_LABEL, *(e.label for e in earlier)}
    prior_facts = {fact.id for fact in fixture.bootstrap.facts}
    for e in earlier:
        prior_facts.update(spec["id"] for spec in e.delta.get("facts_introduced", []))
    local_facts = {spec["id"] for spec in raw.get("facts_introduced", [])}

    def entity(label: str, field: str) -> str:
        if label not in entities:
            raise FixtureError(f"{where}: {field} cita entidade desconhecida '{label}'")
        return committed(label, field) if refs is not None else str(entity_uuid(label))

    def committed(label: str, field: str) -> str:
        assert refs is not None
        if label not in refs:
            raise FixtureError(f"{where}: {field} cita '{label}', que não foi comitado")
        return str(refs[label])

    def prior_event(label: str, field: str) -> str:
        if label not in prior_events:
            raise FixtureError(f"{where}: {field} cita evento inexistente ou futuro '{label}'")
        return committed(label, field) if refs is not None else str(event_uuid(label))

    def prior_fact(label: str, field: str) -> str:
        if label not in prior_facts:
            raise FixtureError(f"{where}: {field} cita fato inexistente ou futuro '{label}'")
        return committed(label, field) if refs is not None else str(fact_uuid(label))

    if "actor_id" in raw:
        raw["actor_id"] = entity(raw["actor_id"], "actor_id")
    for key in ("target_ids", "witnesses"):
        raw[key] = [entity(label, key) for label in raw.get(key, [])]
    if raw.get("location_id") is not None:
        raw["location_id"] = entity(raw["location_id"], "location_id")

    for link in raw.get("causal_links", []):
        link["from_event"] = prior_event(link["from_event"], "causal_links.from_event")

    for spec in raw.get("facts_introduced", []):
        spec["about_ids"] = [entity(label, "about_ids") for label in spec.get("about_ids", [])]

    raw["facts_disclosed"] = [
        prior_fact(label, "facts_disclosed") for label in raw.get("facts_disclosed", [])
    ]
    raw["facts_referenced"] = [
        label if label in local_facts else prior_fact(label, "facts_referenced")
        for label in raw.get("facts_referenced", [])
    ]

    for change in raw.get("relational_changes", []):
        change["source_id"] = entity(change["source_id"], "relational_changes.source_id")
        change["target_id"] = entity(change["target_id"], "relational_changes.target_id")
        reason = change.get("reason_event", EVENT_LABEL)
        if reason != EVENT_LABEL:
            change["reason_event"] = prior_event(reason, "relational_changes.reason_event")
        change["basis_facts"] = [
            label if label in local_facts else prior_fact(label, "relational_changes.basis_facts")
            for label in change.get("basis_facts", [])
        ]

    return Delta.model_validate_json(json.dumps(raw))


# -- Bootstrap ------------------------------------------------------------


def to_bootstrap(fixture: NarrativeFixture) -> Bootstrap:
    """`Bootstrap` de produção da fixture: rótulo da entidade vira nome, na
    ordem de `entities` (o primeiro CHARACTER é o ator da gênese)."""
    return Bootstrap(
        entities=[
            BootstrapEntity(name=label, entity_type=kind)
            for label, kind in fixture.entities.items()
        ],
        facts=fixture.bootstrap.facts,
        relations=fixture.bootstrap.relations,
    )


class BootstrapResult(NamedTuple):
    graph: NarraeGraph
    result: DryRunResult
    refs: dict[str, UUID]
    """rótulo -> UUID real: cada entidade (pelo rótulo), `e0`, fatos iniciais,
    `agent:<uuid>`; vazio se o bootstrap foi rejeitado."""
    registry: EntityRegistry | None
    """o registry do `run_bootstrap`; `None` se rejeitado."""


_ACCEPTED = DryRunResult(accepted=True, violations=[])


def apply_bootstrap(fixture: NarrativeFixture) -> BootstrapResult:
    """`run_bootstrap` sobre a fixture — o caminho de produção, sem segundo
    caminho de criação. Rejeitado vira resultado (grafo vazio, `refs` vazio),
    não exceção, para que a fixture possa ESPERAR a rejeição."""
    try:
        state = run_bootstrap(to_bootstrap(fixture))
    except BootstrapRejected as rejected:
        return BootstrapResult(NarraeGraph(), rejected.result, {}, None)
    entities = {label: state.registry.get_by_name(label).id for label in fixture.entities}
    return BootstrapResult(state.graph, _ACCEPTED, {**entities, **state.refs}, state.registry)


# -- Replay ---------------------------------------------------------------


class ReplayResult(NamedTuple):
    graph: NarraeGraph
    refs: dict[str, UUID]
    """rótulo -> UUID real: tudo do bootstrap (entidades inclusas), mais cada
    evento ACEITO e os fatos que ele introduziu. Rejeitado não entra (nada
    dele foi comitado). Ids de entidade valem só para ESTE replay."""
    results: dict[str, DryRunResult]
    """veredito de cada evento processado, por rótulo, em ordem de geração."""
    registry: EntityRegistry
    """o registry do bootstrap deste replay (nomes = rótulos)."""


def replay(fixture: NarrativeFixture, until: str | None = None) -> ReplayResult:
    """
    Bootstrap e depois cada evento, em ordem de geração, pelo caminho do
    loop: `resolve_delta` (com o mapa real) -> `delta_to_ops` ->
    `dry_run_validate` -> `commit` só se aceito. Para depois de processar o
    evento `until`, se dado. Bootstrap rejeitado é `FixtureError`: nenhum
    evento teria grafo coerente sobre o qual rodar.
    """
    boot = apply_bootstrap(fixture)
    if not boot.result.accepted:
        raise FixtureError(f"{fixture.id}: bootstrap rejeitado, replay impossível")

    assert boot.registry is not None
    graph, refs = boot.graph, dict(boot.refs)
    results: dict[str, DryRunResult] = {}
    for index, event in enumerate(fixture.events):
        delta = resolve_delta(fixture, index, refs)
        ops = delta_to_ops(delta)
        result = dry_run_validate(graph, ops)
        results[event.label] = result
        if result.accepted:
            created = commit(graph, ops)
            refs[event.label] = created[EVENT_LABEL]
            refs.update({spec.id: created[spec.id] for spec in delta.facts_introduced})
        if event.label == until:
            break
    else:
        if until is not None:
            raise FixtureError(f"{fixture.id}: evento '{until}' não existe")
    return ReplayResult(graph=graph, refs=refs, results=results, registry=boot.registry)