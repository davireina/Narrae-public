"""Testes das micro-narrativas canônicas: forma e consistência interna
das fixtures, o bootstrap contra os invariantes reais, o replay de
cada narrativa pelo caminho do loop, com o veredito de cada evento conferido
contra `validator_expected`, e as projeções do grafo do replay.

Aqui se prova que (i) toda fixture é um `Delta` válido depois de resolvidos
os rótulos, (ii) as expectativas só citam rótulos que existem, (iii) o estado
de partida é aceito pelo mesmo validador dos deltas, (iv) a propagação real
reproduz o veredito esperado de todo evento e (v) o grafo do VALIDADOR
(`final_state`, ou `analyzer_expected` quando nada é rejeitado) tem as
arestas causais, os estados relacionais e o conhecimento declarados.

O que NÃO está aqui, de propósito: `analyzer_expected` das narrativas com
rejeitados (n03, n06, n07) e suas `violations`. É o grafo com TUDO aplicado,
que o replay não produz por construção (delta rejeitado não é comitado); o
grafo fica na fixture como referência. As violações dos rejeitados já
estão cobertas pelo teste de vereditos.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from src.graph import CausalEdgeType, LayerType, RelationAxis
from src.invariants import InvariantType, _edges_in_layer
from src.registry import EntityType
from src.schemas import BOOTSTRAP_EVENT_LABEL, BOOTSTRAP_TIME_INDEX, EVENT_LABEL, Delta
from src.validator import (
    AddAgent,
    AddCausalEdge,
    AddEvent,
    AddFact,
    AddFactReference,
    AddKnowledgeEdge,
    AddRelationalEdge,
    Ref,
    commit,
    dry_run_validate,
)
from tests.narrative_fixtures import (
    FIXTURES_DIR,
    AnalyzerExpected,
    FixtureError,
    NarrativeFixture,
    apply_bootstrap,
    entity_uuid,
    event_uuid,
    fact_uuid,
    load_all,
    replay,
    resolve_delta,
)

PILOT = "n01_drama_disclosure"
N03 = "n03_ficcao_violacao_epistemica"
FIXTURES = load_all()


def _raw(name: str = PILOT) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _event(raw: dict[str, Any], label: str) -> dict[str, Any]:
    return next(event for event in raw["events"] if event["label"] == label)


def _fixture(raw: dict[str, Any]) -> NarrativeFixture:
    return NarrativeFixture.model_validate(raw)


# -- Toda fixture em disco ------------------------------------------------


def test_there_is_at_least_the_pilot():
    assert PILOT in {fixture.id for fixture in FIXTURES}


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda f: f.id)
def test_fixture_id_matches_file_name(fixture):
    assert (FIXTURES_DIR / f"{fixture.id}.json").exists()


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda f: f.id)
def test_every_event_delta_validates_against_schema(fixture):
    """O teste de que fixture e schema `Delta` não divergem."""
    for index in range(len(fixture.events)):
        assert isinstance(resolve_delta(fixture, index), Delta)


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda f: f.id)
def test_bootstrap_verdict_matches_expectation(fixture):
    built = apply_bootstrap(fixture)
    assert built.result.accepted == fixture.validator_expected.bootstrap_accepted


# -- Primeira fixture: o que ela afirma, conferido contra o grafo --------------


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda f: f.id)
def test_bootstrap_builds_the_expected_initial_state(fixture):
    built = apply_bootstrap(fixture)
    assert built.result.accepted, built.result

    # relações iniciais: as projeções de t=0 de `analyzer_expected`
    for probe in fixture.analyzer_expected.relational_state:
        if probe.at != BOOTSTRAP_TIME_INDEX or probe.as_of not in (None, BOOTSTRAP_EVENT_LABEL):
            continue
        state = built.graph.relational_state_at(
            built.refs[probe.source], built.refs[probe.target], probe.at
        )
        assert state == probe.state

    # conhecimento inicial: as arestas de t=0 de `analyzer_expected`
    for probe in fixture.analyzer_expected.knowledge:
        if probe.t != BOOTSTRAP_TIME_INDEX:
            continue
        agent = built.graph.find_agent_node(built.refs[probe.agent])
        edges = built.graph.graph.get_edge_data(agent, built.refs[probe.fact])
        assert {data["time_index"] for data in edges.values()} == {probe.t}

    # o evento de gênese existe, no tempo certo, com o primeiro CHARACTER
    # declarado como ator (convenção de produção)
    genesis = built.refs[BOOTSTRAP_EVENT_LABEL]
    first_character = next(
        label for label, kind in fixture.entities.items() if kind is EntityType.CHARACTER
    )
    assert built.graph.actor_of(genesis) == built.refs[first_character]
    assert built.graph.graph.nodes[genesis]["time_index"] == BOOTSTRAP_TIME_INDEX


def test_pilot_resolution_maps_labels_to_deterministic_uuids():
    fixture = _fixture(_raw())
    e2, e3 = resolve_delta(fixture, 1), resolve_delta(fixture, 2)

    assert e2.actor_id == entity_uuid("clara")
    assert e2.witnesses == [entity_uuid("ana")]
    assert e2.facts_disclosed == [fact_uuid("f_carta")]
    assert e2.causal_links[0].from_event == event_uuid("e1")

    assert e3.facts_referenced == [fact_uuid("f_carta")]
    assert e3.causal_links[0].from_event == event_uuid("e2")
    assert e3.relational_changes[0].reason_event == EVENT_LABEL
    assert e3.relational_changes[0].axis == RelationAxis.ALLIANCE
    assert [spec.id for spec in e3.facts_introduced] == ["f_ultimato"]


# -- Bootstrap passa pelos invariantes reais -------------------------------


def test_bootstrap_with_non_character_believer_is_rejected_by_the_gate():
    raw = _raw()
    raw["bootstrap"]["facts"][0]["known_by"] = ["carta"]
    raw["validator_expected"]["bootstrap_accepted"] = False
    built = apply_bootstrap(_fixture(raw))

    assert not built.result.accepted
    assert built.result.construction_error is None
    assert {v.invariant for v in built.result.violations} == {
        InvariantType.EPISTEMIC_AGENT_IS_CHARACTER
    }


def test_bootstrap_with_conflicting_initial_relations_is_rejected():
    raw = _raw()
    raw["bootstrap"]["relations"].append(
        {"source": "ana", "target": "bruno", "relation_type": "rival_of", "axis": "alliance"}
    )
    built = apply_bootstrap(_fixture(raw))

    assert not built.result.accepted
    assert {v.invariant for v in built.result.violations} == {
        InvariantType.RELATIONAL_AXIS_CONSISTENCY
    }


def test_rejected_bootstrap_commits_nothing():
    raw = _raw()
    raw["bootstrap"]["facts"][0]["known_by"] = ["carta"]
    built = apply_bootstrap(_fixture(raw))

    assert built.refs == {}
    assert built.graph.graph.number_of_nodes() == 0


# -- Resolução de rótulos: caminhos de erro e rótulo local ----------------


def test_local_fact_reference_stays_a_label_and_prior_fact_becomes_uuid():
    """Reação imediata: nenhuma fixture exercita este caminho, então ele é
    coberto aqui com uma variante em memória."""
    raw = _raw()
    _event(raw, "e3")["delta"]["facts_referenced"] = ["f_carta", "f_ultimato"]
    delta = resolve_delta(_fixture(raw), 2)

    assert delta.facts_referenced == [fact_uuid("f_carta"), "f_ultimato"]


def test_unknown_entity_label_in_delta_is_rejected():
    raw = _raw()
    _event(raw, "e2")["delta"]["witnesses"] = ["zeca"]
    with pytest.raises(FixtureError, match="zeca"):
        resolve_delta(_fixture(raw), 1)


def test_causal_link_to_a_later_event_is_rejected():
    raw = _raw()
    _event(raw, "e1")["delta"]["causal_links"] = [{"from_event": "e2", "edge_type": "causes"}]
    with pytest.raises(FixtureError, match="e2"):
        resolve_delta(_fixture(raw), 0)


def test_reference_to_a_fact_introduced_later_is_rejected():
    raw = _raw()
    _event(raw, "e1")["delta"]["facts_referenced"] = ["f_ultimato"]
    with pytest.raises(FixtureError, match="f_ultimato"):
        resolve_delta(_fixture(raw), 0)


def test_disclosing_a_fact_of_the_same_delta_is_rejected():
    """`facts_disclosed` é só fato existente: fato do próprio delta
    é `facts_introduced`."""
    raw = _raw()
    _event(raw, "e3")["delta"]["facts_disclosed"] = ["f_ultimato"]
    with pytest.raises(FixtureError, match="f_ultimato"):
        resolve_delta(_fixture(raw), 2)


# -- Consistência interna da fixture --------------------------------------


def test_label_repeated_across_kinds_is_rejected():
    raw = _raw()
    raw["entities"]["f_carta"] = "character"
    with pytest.raises(ValidationError, match="repetidos"):
        _fixture(raw)


def test_reserved_labels_are_rejected():
    for reserved in (EVENT_LABEL, BOOTSTRAP_EVENT_LABEL):
        raw = _raw()
        raw["entities"][reserved] = "character"
        with pytest.raises(ValidationError, match="repetidos"):
            _fixture(raw)


def test_uuid_shaped_label_is_rejected():
    raw = _raw()
    raw["entities"]["123e4567-e89b-12d3-a456-426614174000"] = "character"
    with pytest.raises(ValidationError, match="forma de UUID"):
        _fixture(raw)


def test_validator_expectation_must_cover_every_event():
    raw = _raw()
    del raw["validator_expected"]["events"]["e3"]
    with pytest.raises(ValidationError, match="cobrir"):
        _fixture(raw)


def test_expectation_citing_unknown_label_is_rejected():
    raw = _raw()
    raw["analyzer_expected"]["knowledge"].append({"agent": "ana", "fact": "f_fantasma", "t": 1})
    with pytest.raises(ValidationError, match="f_fantasma"):
        _fixture(raw)


@pytest.mark.parametrize(
    "expected",
    [
        {"accepted": True, "invariants": ["causal_acyclic"]},
        {"accepted": False, "invariants": []},
    ],
)
def test_expected_event_needs_invariants_iff_rejected(expected):
    raw = _raw()
    raw["validator_expected"]["events"]["e1"] = expected
    with pytest.raises(ValidationError, match="invariants"):
        _fixture(raw)


# -- Evento rejeitado e final_state (n03) ----------------------------------


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda f: f.id)
def test_replay_reproduces_every_expected_verdict(fixture):
    """
    Cada evento, pelo caminho do loop (`Delta` -> ops com propagação ->
    `dry_run_validate`), recebe o veredito que a fixture declara: aceito, ou
    rejeitado exatamente pelos `InvariantType` esperados. Nenhum evento cai
    em `ConstructionError`, que não é expectativa de fixture.

    É a prova: os aceitos epistêmicos (n01 por `facts_disclosed`, n05
    pelo flashback, n08 pela reação imediata) dependem das arestas que a
    propagação cria.
    """
    run = replay(fixture)
    assert set(run.results) == set(fixture.validator_expected.events)
    for label, expected in fixture.validator_expected.events.items():
        result = run.results[label]
        assert result.construction_error is None, (label, result.construction_error)
        assert result.accepted == expected.accepted, (label, result.violations)
        assert {v.invariant for v in result.violations} == set(expected.invariants), label


# -- Projeções do grafo do replay -------------------------------------

ANYTIME = 10**9
""""Em tempo algum": além de qualquer `time_index` dos fixtures."""


def _validator_projection(fixture: NarrativeFixture) -> AnalyzerExpected:
    """O grafo que o replay produz é o do VALIDADOR: `final_state` quando há
    rejeitado, senão `analyzer_expected` (os dois coincidem)."""
    return fixture.validator_expected.final_state or fixture.analyzer_expected


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda f: f.id)
def test_replay_causal_edges_are_exactly_the_expected(fixture):
    """
    As arestas causais do grafo do replay são EXATAMENTE as declaradas:
    nenhuma faltante e nenhuma espúria (um `causal_link` de evento rejeitado
    que vazasse seria espúrio). Conjunto fechado, ao contrário das sondas
    relacionais e epistêmicas.

    Lidas por `_edges_in_layer`, a mesma definição de "aresta causal" que os
    invariantes usam: o que se confere é o grafo que eles enxergam.
    """
    run = replay(fixture)
    found = {
        (source, target, data["edge_type"])
        for source, target, _key, data in _edges_in_layer(run.graph.graph, LayerType.CAUSAL)
    }
    expected = {
        (run.refs[probe.source], run.refs[probe.target], probe.edge_type)
        for probe in _validator_projection(fixture).causal_edges
    }
    assert found == expected


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda f: f.id)
def test_replay_relational_and_knowledge_probes_hold(fixture):
    """
    Sondas relacionais e epistêmicas conferidas contra o grafo do replay,
    pelos leitores do grafo (`relational_state_at`, `knowledge_at`), nunca
    por projeção escrita à mão.

    - relacional: com `as_of`, o grafo logo depois daquele evento
      (`replay(until=as_of)`); sem ele, o grafo final;
    - conhecimento: a aresta mais cedo `agent -> fact` tem `time_index == t`
      (sabe em `t`, não sabia em `t-1`);
    - ausência: nenhuma aresta, em tempo algum. Fato de evento rejeitado
      nunca entrou no grafo e é pulado: sua ausência é a do commit, provada
      pelo teste de vereditos.
    """
    expected = _validator_projection(fixture)
    run = replay(fixture)
    graph, refs = run.graph, run.refs
    checked = 0

    for probe in expected.relational_state:
        # replay separado tem ids de entidade PRÓPRIOS: consultar com os dele
        at = run if probe.as_of is None else replay(fixture, until=probe.as_of)
        state = at.graph.relational_state_at(
            at.refs[probe.source], at.refs[probe.target], probe.at
        )
        assert state == probe.state, probe
        checked += 1

    for probe in expected.knowledge:
        fact, agent = refs[probe.fact], refs[probe.agent]
        assert fact in graph.knowledge_at(agent, probe.t), probe
        if probe.t > 0:
            assert fact not in graph.knowledge_at(agent, probe.t - 1), probe
        checked += 1

    skipped = 0
    for probe in expected.absent_knowledge:
        if probe.fact not in refs:
            skipped += 1
            continue
        assert refs[probe.fact] not in graph.knowledge_at(refs[probe.agent], ANYTIME), probe
        checked += 1

    declared = (
        len(expected.relational_state) + len(expected.knowledge) + len(expected.absent_knowledge)
    )
    assert checked + skipped == declared
    assert checked > 0 or declared == 0


def test_n03_epistemic_violation_is_caught_by_the_real_invariants():
    """O núcleo da violação reproduzido com as ops reais: o e1 é aceito e o
    e2, que cita um fato que o ator nunca conheceu, é rejeitado SÓ por
    `epistemic_accessibility`, com ops montadas à mão, independente do
    `replay`. As sondas de conhecimento do grafo resultante estão em
    `test_replay_relational_and_knowledge_probes_hold`."""
    fixture = next(f for f in FIXTURES if f.id == N03)
    built = apply_bootstrap(fixture)
    assert built.result.accepted
    graph, f_vazamento = built.graph, built.refs["f_vazamento"]

    e1_ops = [
        AddEvent(
            actor_id=built.refs["ysa"],
            time_index=1,
            target_ids=[built.refs["reator"]],
            facts_referenced=[f_vazamento],
            ref="e1",
        )
    ]
    assert dry_run_validate(graph, e1_ops).accepted
    e1 = commit(graph, e1_ops)["e1"]

    e2_ops = [
        AddEvent(
            actor_id=built.refs["kor"],
            time_index=2,
            target_ids=[built.refs["lena"]],
            facts_referenced=[f_vazamento],
            ref="e2",
        ),
        AddCausalEdge(source=e1, target=Ref("e2"), edge_type=CausalEdgeType.ENABLES),
    ]
    result = dry_run_validate(graph, e2_ops)

    assert not result.accepted
    assert result.construction_error is None
    assert {v.invariant for v in result.violations} == set(
        fixture.validator_expected.events["e2"].invariants
    )


def test_final_state_is_required_iff_an_event_is_rejected():
    raw = _raw(N03)
    raw["validator_expected"]["final_state"] = None
    with pytest.raises(ValidationError, match="final_state"):
        _fixture(raw)

    raw = _raw()  # primeira fixture: nenhum evento rejeitado
    raw["validator_expected"]["final_state"] = {"causal_edges": []}
    with pytest.raises(ValidationError, match="final_state"):
        _fixture(raw)


def test_final_state_cannot_have_violations():
    raw = _raw(N03)
    raw["validator_expected"]["final_state"]["violations"] = [
        {"event": "e2", "invariant": "epistemic_accessibility"}
    ]
    with pytest.raises(ValidationError, match="sem violações"):
        _fixture(raw)


def test_final_state_cannot_cite_a_rejected_event():
    raw = _raw(N03)
    raw["validator_expected"]["final_state"]["causal_edges"] = [
        {"source": "e1", "target": "e2", "edge_type": "enables"}
    ]
    with pytest.raises(ValidationError, match="evento rejeitado"):
        _fixture(raw)


def test_final_state_cannot_hold_knowledge_of_a_rejected_event_fact():
    raw = _raw(N03)
    raw["validator_expected"]["final_state"]["knowledge"].append(
        {"agent": "kor", "fact": "f_evacuacao", "t": 2}
    )
    with pytest.raises(ValidationError, match="f_evacuacao"):
        _fixture(raw)


def test_rejected_event_invariants_must_match_analyzer_violations():
    raw = _raw(N03)
    raw["validator_expected"]["events"]["e2"]["invariants"] = ["causal_acyclic"]
    with pytest.raises(ValidationError, match="difere"):
        _fixture(raw)


# -- Revelação retroativa e as_of (n04) ------------------------------------

N04 = "n04_drama_revelacao_retroativa"


def _assert_relational_probes(fixture, graph, refs, as_of):
    """Confere, contra o grafo REAL, as sondas relacionais marcadas com
    `as_of`, com as entidades dos `refs` QUE CONSTRUÍRAM `graph`. Devolve
    quantas conferiu, para o teste não passar no vazio."""
    checked = 0
    for probe in fixture.analyzer_expected.relational_state:
        if probe.as_of != as_of:
            continue
        state = graph.relational_state_at(refs[probe.source], refs[probe.target], probe.at)
        assert state == probe.state, probe
        checked += 1
    return checked


def test_n04_retroactive_reveal_is_accepted_and_as_of_probes_hold():
    """A revelação retroativa é aceita pelos invariantes reais (aresta de
    `time_index` 1 com `reason_event` no e1, inserida por um evento de
    `time_index` 3), e o estado em t=1 muda DEPOIS da inserção, não antes:
    é isso que as sondas `as_of` pinam. As sondas do grafo final, pelo
    replay, estão em `test_replay_relational_and_knowledge_probes_hold`."""
    fixture = next(f for f in FIXTURES if f.id == N04)
    built = apply_bootstrap(fixture)
    assert built.result.accepted
    graph = built.graph
    rui, dora, lia, cofre = (built.refs[label] for label in ("rui", "dora", "lia", "cofre"))

    e1_ops = [AddEvent(actor_id=rui, time_index=1, target_ids=[dora], ref="e1")]
    assert dry_run_validate(graph, e1_ops).accepted
    e1 = commit(graph, e1_ops)["e1"]
    assert _assert_relational_probes(fixture, graph, built.refs, as_of="e1") == 2

    e2_ops = [
        AddEvent(actor_id=lia, time_index=3, target_ids=[cofre], ref="e2"),
        AddFact(
            content_entities=[rui, dora, cofre],
            introduced_by=Ref("e2"),
            content="recibo",
            ref="f_recibo",
        ),
        AddCausalEdge(source=e1, target=Ref("e2"), edge_type=CausalEdgeType.ENABLES),
        AddRelationalEdge(
            source=rui,
            target=dora,
            relation_type="allied_with",
            axis=RelationAxis.ALLIANCE,
            reason_event=e1,
            time_index=1,
        ),
        AddRelationalEdge(
            source=dora,
            target=rui,
            relation_type="allied_with",
            axis=RelationAxis.ALLIANCE,
            reason_event=e1,
            time_index=1,
        ),
    ]
    result = dry_run_validate(graph, e2_ops)
    assert result.accepted, result
    commit(graph, e2_ops)


def test_as_of_must_be_a_known_event_label():
    raw = _raw()
    raw["analyzer_expected"]["relational_state"][0]["as_of"] = "e9"
    with pytest.raises(ValidationError, match="e9"):
        _fixture(raw)


def test_final_state_probe_cannot_be_as_of_a_rejected_event():
    raw = _raw(N03)
    raw["validator_expected"]["final_state"]["relational_state"][0]["as_of"] = "e2"
    with pytest.raises(ValidationError, match="rejeitado"):
        _fixture(raw)


# -- Flashback (n05) ----------------------------------------------------------

N05 = "n05_fantasia_flashback"


def _n05_through_e3():
    """Replay de e1 + e2 + e3 (nesta ordem de GERAÇÃO) pelo caminho do loop.
    O conhecimento de f_resgate vem da propagação: Eira como ator, Gael como
    testemunha."""
    fixture = next(f for f in FIXTURES if f.id == N05)
    through_e2 = replay(fixture, until="e2")
    assert _assert_relational_probes(fixture, through_e2.graph, through_e2.refs, as_of="e2") == 1

    run = replay(fixture, until="e3")
    assert all(result.accepted for result in run.results.values()), run.results
    assert _assert_relational_probes(fixture, run.graph, run.refs, as_of="e3") == 1
    return fixture, run.graph, run.refs


def test_n05_flashback_is_accepted_and_as_of_probes_hold():
    """O flashback (t=1) é gerado depois de e1 (t=4) e e2 (t=8) e é aceito:
    a ordem de geração não precisa coincidir com a da história. O e4 (t=9)
    o cita como causa e referencia o fato dele."""
    fixture, graph, refs = _n05_through_e3()
    e2, e3, f_resgate = refs["e2"], refs["e3"], refs["f_resgate"]
    eira, gael = refs["eira"], refs["gael"]

    e4_ops = [
        AddEvent(
            actor_id=gael,
            time_index=9,
            target_ids=[eira],
            facts_referenced=[f_resgate],
            ref="e4",
        ),
        AddCausalEdge(source=e2, target=Ref("e4"), edge_type=CausalEdgeType.CAUSES),
        AddCausalEdge(source=e3, target=Ref("e4"), edge_type=CausalEdgeType.CAUSES),
        AddRelationalEdge(
            source=gael,
            target=eira,
            relation_type="serves",
            axis=RelationAxis.HIERARCHY,
            reason_event=Ref("e4"),
            time_index=9,
        ),
    ]
    result = dry_run_validate(graph, e4_ops)
    assert result.accepted, result
    commit(graph, e4_ops)


def test_n05_flashback_cited_before_its_knowledge_exists_is_an_epistemic_violation():
    """Gêmeo negativo: se o e4 caísse ANTES do resgate na história (t=0 < 1),
    referenciar f_resgate violaria acessibilidade, medida em tempo da história
    e não de geração. Sem setas causais, para isolar o invariante."""
    _, graph, refs = _n05_through_e3()
    e4_ops = [
        AddEvent(
            actor_id=refs["gael"],
            time_index=0,
            target_ids=[refs["eira"]],
            facts_referenced=[refs["f_resgate"]],
            ref="e4",
        ),
    ]
    result = dry_run_validate(graph, e4_ops)
    assert not result.accepted
    assert {v.invariant for v in result.violations} == {InvariantType.EPISTEMIC_ACCESSIBILITY}


def test_n05_e4_resolves_both_causes_and_time_index_is_not_monotonic():
    fixture = next(f for f in FIXTURES if f.id == N05)
    e4 = resolve_delta(fixture, 3)
    assert [link.from_event for link in e4.causal_links] == [event_uuid("e2"), event_uuid("e3")]
    times = [resolve_delta(fixture, i).time_index for i in range(4)]
    assert times == [4, 8, 1, 9]


# -- Violações causais (n06) -------------------------------------------------

N06 = "n06_ficcao_violacao_causal"


def test_n06_causal_temporal_order_violations_are_caught_by_the_real_invariants():
    """Empate de tempo (e3: 5 -> 5) e causa posterior ao efeito (e4: 5 -> 3)
    são rejeitados SÓ por `causal_temporal_order`; o e5, que corrige a
    narrativa, é aceito, e o rejeitado não deixa rastro no grafo."""
    fixture = next(f for f in FIXTURES if f.id == N06)
    built = apply_bootstrap(fixture)
    assert built.result.accepted
    graph = built.graph
    vera, ivo, nucleo = (built.refs[label] for label in ("vera", "ivo", "nucleo"))

    e1_ops = [AddEvent(actor_id=vera, time_index=2, ref="e1")]
    assert dry_run_validate(graph, e1_ops).accepted
    e1 = commit(graph, e1_ops)["e1"]

    e2_ops = [
        AddEvent(actor_id=ivo, time_index=5, target_ids=[nucleo], ref="e2"),
        AddCausalEdge(source=e1, target=Ref("e2"), edge_type=CausalEdgeType.CAUSES),
    ]
    assert dry_run_validate(graph, e2_ops).accepted
    e2 = commit(graph, e2_ops)["e2"]

    rejected = {"e3": (ivo, 5, [nucleo]), "e4": (vera, 3, [])}
    for label, (actor, time_index, targets) in rejected.items():
        ops = [
            AddEvent(actor_id=actor, time_index=time_index, target_ids=targets, ref=label),
            AddCausalEdge(source=e2, target=Ref(label), edge_type=CausalEdgeType.CAUSES),
        ]
        result = dry_run_validate(graph, ops)
        assert not result.accepted, label
        assert result.construction_error is None
        assert {v.invariant for v in result.violations} == set(
            fixture.validator_expected.events[label].invariants
        ), label

    e5_ops = [
        AddEvent(actor_id=ivo, time_index=6, target_ids=[nucleo], ref="e5"),
        AddCausalEdge(source=e2, target=Ref("e5"), edge_type=CausalEdgeType.CAUSES),
    ]
    assert dry_run_validate(graph, e5_ops).accepted
    commit(graph, e5_ops)


def test_n06_declares_the_cycle_blind_spot():
    fixture = next(f for f in FIXTURES if f.id == N06)
    assert [b.kind for b in fixture.blind_spots] == ["cycle_unreachable_via_delta"]


# -- Violações relacionais (n07) --------------------------------------------

N07 = "n07_drama_violacao_relacional"


def _rel_op(source, target, relation_type, axis, reason, time_index):
    return AddRelationalEdge(
        source=source,
        target=target,
        relation_type=relation_type,
        axis=axis,
        reason_event=reason,
        time_index=time_index,
    )


def test_n07_relational_violations_are_caught_by_the_real_invariants():
    """Conflito no mesmo eixo e instante (e2) e aresta datada antes da própria
    causa (e3) são rejeitados cada um SÓ pelo seu invariante; o e4 corrige a
    narrativa, e o estado final bate com `final_state`."""
    fixture = next(f for f in FIXTURES if f.id == N07)
    built = apply_bootstrap(fixture)
    assert built.result.accepted
    graph = built.graph
    marta, caio, nina, casa = (built.refs[label] for label in ("marta", "caio", "nina", "casa"))
    affection, hierarchy = RelationAxis.AFFECTION, RelationAxis.HIERARCHY

    e1_ops = [
        AddEvent(actor_id=caio, time_index=2, target_ids=[casa], ref="e1"),
        _rel_op(marta, caio, "distrusts", affection, Ref("e1"), 2),
    ]
    assert dry_run_validate(graph, e1_ops).accepted
    e1 = commit(graph, e1_ops)["e1"]

    rejected = {
        "e2": [
            AddEvent(actor_id=marta, time_index=4, target_ids=[caio], ref="e2"),
            AddCausalEdge(source=e1, target=Ref("e2"), edge_type=CausalEdgeType.CAUSES),
            _rel_op(marta, caio, "trusts", affection, Ref("e2"), 4),
            _rel_op(marta, caio, "distrusts", affection, Ref("e2"), 4),
        ],
        "e3": [
            AddEvent(actor_id=nina, time_index=6, target_ids=[marta], ref="e3"),
            AddCausalEdge(source=e1, target=Ref("e3"), edge_type=CausalEdgeType.ENABLES),
            _rel_op(marta, nina, "owes_to", hierarchy, Ref("e3"), 3),
        ],
    }
    for label, ops in rejected.items():
        result = dry_run_validate(graph, ops)
        assert not result.accepted, label
        assert result.construction_error is None
        assert {v.invariant for v in result.violations} == set(
            fixture.validator_expected.events[label].invariants
        ), label

    e4_ops = [
        AddEvent(actor_id=caio, time_index=7, target_ids=[marta], ref="e4"),
        AddCausalEdge(source=e1, target=Ref("e4"), edge_type=CausalEdgeType.CAUSES),
        _rel_op(marta, caio, "trusts", affection, Ref("e4"), 7),
    ]
    assert dry_run_validate(graph, e4_ops).accepted
    commit(graph, e4_ops)

    final = fixture.validator_expected.final_state
    assert final is not None
    for probe in final.relational_state:
        state = graph.relational_state_at(
            built.refs[probe.source], built.refs[probe.target], probe.at
        )
        assert state == probe.state, probe


def test_n07_edge_at_the_same_time_as_its_cause_is_legitimate():
    """Fronteira do relational_temporal_order: só `edge < causa` é violação;
    t_aresta == t_causa (como no e1) é aceito, e t_aresta > t_causa também."""
    fixture = next(f for f in FIXTURES if f.id == N07)
    built = apply_bootstrap(fixture)
    graph = built.graph
    marta, caio = built.refs["marta"], built.refs["caio"]
    for edge_time in (6, 9):
        ops = [
            AddEvent(actor_id=caio, time_index=6, ref="e"),
            _rel_op(marta, caio, "distrusts", RelationAxis.AFFECTION, Ref("e"), edge_time),
        ]
        assert dry_run_validate(graph, ops).accepted, edge_time


def test_n07_relation_anchored_to_a_non_event_never_reaches_the_invariant():
    """Documenta o blind_spot: apontar `reason_event` para algo que não é
    evento é recusado na construção, antes de qualquer invariante."""
    fixture = next(f for f in FIXTURES if f.id == N07)
    built = apply_bootstrap(fixture)
    graph = built.graph
    marta, caio = built.refs["marta"], built.refs["caio"]
    ops = [_rel_op(marta, caio, "distrusts", RelationAxis.AFFECTION, marta, 2)]
    result = dry_run_validate(graph, ops)
    assert not result.accepted
    assert result.construction_error is not None
    assert not result.violations
    assert {b.kind for b in fixture.blind_spots} >= {"change_without_cause_unreachable_via_delta"}


# -- Bordas legítimas e pontos cegos (n08) -----------------------------------

N08 = "n08_fantasia_bordas_legitimas"


def _n08_graph_through_e2():
    """Replay de e1 + e2 (fato introduzido e usado no mesmo evento). O
    conhecimento de f_nome vem da propagação: Oren como ator, Sela como
    testemunha."""
    fixture = next(f for f in FIXTURES if f.id == N08)
    run = replay(fixture, until="e2")
    assert all(result.accepted for result in run.results.values()), run.results
    return fixture, run.graph, run.refs


def test_n08_same_event_fact_and_same_time_witness_reaction_are_accepted():
    """Reação imediata nos dois sentidos: o ator usa o fato que ele mesmo introduz (e2) e a
    testemunha age no MESMO time_index em que soube dele (e3, t=2 = t=2): a
    acessibilidade é `known_at <= event_time`, então não há falso positivo."""
    fixture, graph, refs = _n08_graph_through_e2()
    sela, torre = refs["sela"], refs["torre"]
    e3_ops = [
        AddEvent(
            actor_id=sela,
            time_index=2,
            target_ids=[torre],
            facts_referenced=[refs["f_nome"]],
            ref="e3",
        )
    ]
    assert dry_run_validate(graph, e3_ops).accepted


def test_n08_without_the_knowledge_edge_the_same_reaction_is_rejected():
    """Gêmeo negativo da reação imediata: as mesmas ops de e2 SEM a propagação (montadas à
    mão de propósito, sem `delta_to_ops`). Sem a aresta que dá ao ator o fato
    que ele introduz, usá-lo no mesmo evento viola acessibilidade."""
    fixture = next(f for f in FIXTURES if f.id == N08)
    built = apply_bootstrap(fixture)
    graph = built.graph
    oren, torre = built.refs["oren"], built.refs["torre"]
    ops = [
        AddEvent(actor_id=oren, time_index=2, target_ids=[torre], ref="e2"),
        AddFact(content_entities=[torre], introduced_by=Ref("e2"), content="nome", ref="f_nome"),
        AddFactReference(event=Ref("e2"), fact=Ref("f_nome")),
    ]
    result = dry_run_validate(graph, ops)
    assert not result.accepted
    assert {v.invariant for v in result.violations} == {InvariantType.EPISTEMIC_ACCESSIBILITY}


def test_n08_simultaneous_events_cannot_be_linked_causally():
    """Por trás do blind_spot de mesmo time_index: e3 não pode declarar e2 como
    causa (2 < 2 é falso), então a narrativa não o faz."""
    _, graph, refs = _n08_graph_through_e2()
    sela, torre = refs["sela"], refs["torre"]
    ops = [
        AddEvent(actor_id=sela, time_index=2, target_ids=[torre], ref="e3"),
        AddCausalEdge(source=refs["e2"], target=Ref("e3"), edge_type=CausalEdgeType.CAUSES),
    ]
    result = dry_run_validate(graph, ops)
    assert not result.accepted
    assert {v.invariant for v in result.violations} == {InvariantType.CAUSAL_TEMPORAL_ORDER}


def test_n08_axes_coexist_and_state_is_per_axis():
    """Três eixos para o mesmo par no bootstrap, dois no e4 no mesmo instante:
    aceitos, e o estado é um mapa eixo -> tipo."""
    fixture = next(f for f in FIXTURES if f.id == N08)
    built = apply_bootstrap(fixture)
    oren, sela = built.refs["oren"], built.refs["sela"]
    graph = built.graph
    e4_ops = [
        AddEvent(actor_id=sela, time_index=3, target_ids=[oren], ref="e4"),
        _rel_op(sela, oren, "allied_with", RelationAxis.ALLIANCE, Ref("e4"), 3),
        _rel_op(sela, oren, "trusts", RelationAxis.AFFECTION, Ref("e4"), 3),
    ]
    assert dry_run_validate(graph, e4_ops).accepted
    commit(graph, e4_ops)

    for probe in fixture.analyzer_expected.relational_state:
        if probe.at > 3:
            continue
        state = graph.relational_state_at(
            built.refs[probe.source], built.refs[probe.target], probe.at
        )
        assert state == probe.state, probe


def test_n08_non_character_as_target_is_fine_but_cannot_be_a_believer():
    """O gate CHARACTER dos dois lados: torre/cajado são alvo e assunto de
    fatos sem problema (e1, e2); como crente (AgentNode com conhecimento),
    violam o gate CHARACTER."""
    fixture = next(f for f in FIXTURES if f.id == N08)
    built = apply_bootstrap(fixture)
    graph = built.graph
    torre = built.refs["torre"]
    ops = [
        AddEvent(actor_id=built.refs["oren"], time_index=1, ref="e"),
        AddFact(content_entities=[torre], introduced_by=Ref("e"), content="x", ref="f"),
        AddAgent(entity_id=torre, ref="agent:torre"),
        AddKnowledgeEdge(agent=Ref("agent:torre"), fact=Ref("f"), time_index=1),
    ]
    result = dry_run_validate(graph, ops)
    assert not result.accepted
    assert InvariantType.EPISTEMIC_AGENT_IS_CHARACTER in {v.invariant for v in result.violations}


def test_n08_declares_death_forgetting_and_same_time_blind_spots():
    fixture = next(f for f in FIXTURES if f.id == N08)
    assert {b.kind for b in fixture.blind_spots} == {
        "order_within_same_time_index",
        "death_not_modeled",
        "forgetting_not_modeled",
    }