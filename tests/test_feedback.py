"""
Mensagem de retry informado: níveis, nomes, corpo genérico e
`ConstructionError`; família epistêmica (acessibilidade, revelação,
acoplamento); ordem causal, ordem relacional temporal, eixo e gate
CHARACTER.

A entrada são as recusas REAIS das fixtures: o grafo anterior ao evento
recusado (`replay(until=<evento anterior>)`), o delta e o veredito. Os
invariantes da mensagem (sem UUID, sem vocabulário de mecanismo) são
conferidos sobre a SAÍDA.
"""

from __future__ import annotations

import re
from uuid import uuid4

import pytest

from src.conversion import delta_to_ops
from src.feedback import (
    MAX_LEVEL,
    FeedbackError,
    Names,
    dangling_references,
    escalation_level,
    reference_feedback,
    retry_feedback,
)
from src.graph import CausalEdgeType, LayerType, NodeKind, RelationAxis
from src.invariants import InvariantType, Violation
from src.registry import EntityType
from src.schemas import CausalLink, Delta, FactSpec, RelationalChange
from src.validator import (
    AddCausalEdge,
    AddEvent,
    ConstructionError,
    DryRunResult,
    dry_run_validate,
)
from tests.narrative_fixtures import load_all, replay, resolve_delta

_UUID = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)

# a mesma lista de `test_prompts_describe_the_world_not_the_checker`
_FORBIDDEN = ("validador", "valida", "rejeit", "invariante", "verific")


def _refusals():
    """(id do caso, fixture, índice do evento) de todo evento recusado."""
    cases = []
    for fixture in load_all():
        full = replay(fixture)
        for index, event in enumerate(fixture.events):
            if not full.results[event.label].accepted:
                cases.append(pytest.param(fixture, index, id=f"{fixture.id}-{event.label}"))
    return cases


def _refused(fixture, index):
    """Grafo anterior ao evento `index`, registry, gênese, delta recusado, veredito."""
    assert index >= 1, "recusa no 1º evento: o grafo anterior seria o do bootstrap"
    before = replay(fixture, until=fixture.events[index - 1].label)
    delta = resolve_delta(fixture, index, before.refs)
    label = fixture.events[index].label
    full = replay(fixture)
    return before.graph, before.registry, before.refs["e0"], delta, full.results[label]


# -- Níveis -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("attempt", "level"), [(1, 1), (2, 2), (3, 3), (4, MAX_LEVEL), (99, MAX_LEVEL)]
)
def test_escalation_level_grows_then_saturates(attempt, level):
    assert escalation_level(attempt) == level


@pytest.mark.parametrize("attempt", [0, -1])
def test_escalation_level_rejects_attempt_before_the_first(attempt):
    with pytest.raises(ValueError):
        escalation_level(attempt)


# -- Nomes ------------------------------------------------------------------


def _world():
    fixture = next(f for f in load_all() if f.id.startswith("n09"))
    result = replay(fixture, until="e3")
    return result.graph, result.registry, result.refs["e0"]


def test_names_resolve_entity_fact_and_event_without_ids():
    graph, registry, genesis = _world()
    names = Names(graph, registry)

    entity = next(iter(registry))
    fact = graph.facts()[0]
    event = next(e for e in graph.events() if graph.action_of(e))

    assert names.of(entity.id) == entity.name
    assert names.of(fact) == graph.fact_text(fact)
    assert names.of(event) == graph.action_of(event)


def test_names_return_none_for_unknown_id_never_the_id():
    graph, registry, genesis = _world()
    assert Names(graph, registry).of(uuid4()) is None


def test_names_kind_of_distinguishes_event_from_fact():
    graph, registry, genesis = _world()
    names = Names(graph, registry)
    assert names.kind_of(graph.events()[0]) == NodeKind.EVENT
    assert names.kind_of(graph.facts()[0]) == NodeKind.FACT
    assert names.kind_of(uuid4()) is None


def test_scrub_replaces_known_uuid_by_name_and_drops_unknown():
    graph, registry, genesis = _world()
    names = Names(graph, registry)
    entity = next(iter(registry))

    scrubbed = names.scrub(f"{entity.id} abre a porta de {uuid4()}  com cuidado")

    assert not _UUID.search(scrubbed)
    assert scrubbed == f"{entity.name} abre a porta de com cuidado"


# -- retry_feedback ---------------------------------------------------------


def test_retry_feedback_refuses_an_accepted_result():
    graph, registry, genesis = _world()
    fixture = next(f for f in load_all() if f.id.startswith("n09"))
    delta = resolve_delta(fixture, 0, replay(fixture, until="e3").refs)
    with pytest.raises(ValueError):
        retry_feedback(DryRunResult(True, []), delta, graph, registry, genesis, 1)


@pytest.mark.parametrize(("fixture", "index"), _refusals())
@pytest.mark.parametrize("attempt", [1, 2, 3, 5])
def test_message_has_no_uuid_and_no_mechanism_vocabulary(fixture, index, attempt):
    graph, registry, genesis, delta, result = _refused(fixture, index)

    text = retry_feedback(result, delta, graph, registry, genesis, attempt)

    assert not _UUID.search(text)
    lowered = text.lower()
    for word in _FORBIDDEN:
        assert word not in lowered, word


@pytest.mark.parametrize(("fixture", "index"), _refusals())
def test_message_names_the_refused_event_in_world_terms(fixture, index):
    graph, registry, genesis, delta, result = _refused(fixture, index)

    text = retry_feedback(result, delta, graph, registry, genesis, 1)

    assert delta.action in text
    assert f"t={delta.time_index}" in text
    assert registry.get_by_id(delta.actor_id).name in text


@pytest.mark.parametrize(("fixture", "index"), _refusals())
def test_one_line_of_body_per_violation(fixture, index):
    graph, registry, genesis, delta, result = _refused(fixture, index)

    text = retry_feedback(result, delta, graph, registry, genesis, 1)

    assert len(text.splitlines()) == 1 + len(result.violations)


def test_message_is_deterministic():
    fixture, index = _refusals()[0].values
    graph, registry, genesis, delta, result = _refused(fixture, index)
    assert retry_feedback(result, delta, graph, registry, genesis, 2) == retry_feedback(
        result, delta, graph, registry, genesis, 2
    )


# -- ConstructionError -------------------------------------------------
#
# Nenhuma fixture produz falha de construção: cada caso corrompe UM campo de
# um delta válido e passa pelas guardas reais (`dry_run_validate`), o que pina
# de ponta a ponta o formato da guarda que `src/feedback` lê.


def _construction_case(corrupt):
    """(grafo, registry, gênese, delta, resultado) de um delta com um campo corrompido
    por `corrupt(actor, other, graph) -> dict` (campos do `Delta`)."""
    graph, registry, genesis = _world()
    actor, other = [r.id for r in registry if r.entity_type == EntityType.CHARACTER][:2]
    fields = {"actor_id": actor, "action": "age", "time_index": 50}
    fields.update(corrupt(actor, other, graph))
    delta = Delta(**fields)
    result = dry_run_validate(graph, delta_to_ops(delta))
    assert result.construction_error is not None, "o caso não produziu falha de construção"
    return graph, registry, genesis, delta, result


def _unknown():
    return uuid4()


def _relational(**kw):
    def build(actor, other, graph):
        change = RelationalChange(
            source_id=kw.get("source", actor),
            target_id=kw.get("target", other),
            relation_type="trusts",
            axis=RelationAxis.BOND,
            time_index=50,
            **({"reason_event": kw["reason"]} if "reason" in kw else {}),
            basis_facts=kw.get("basis", []),
        )
        return {"relational_changes": [change]}

    return build


# id desconhecido em cada campo que o modelo escreve -> (campo na mensagem, seção)
_UNKNOWN_IN_FIELD = [
    pytest.param(
        lambda a, o, g: {"actor_id": _unknown()}, "actor_id", "Elenco", id="actor_id"
    ),
    pytest.param(
        lambda a, o, g: {"target_ids": [_unknown()]}, "target_ids", "Elenco", id="target_ids"
    ),
    pytest.param(
        lambda a, o, g: {"facts_referenced": [_unknown()]},
        "facts_referenced",
        "Fatos estabelecidos",
        id="facts_referenced",
    ),
    pytest.param(
        lambda a, o, g: {"facts_disclosed": [_unknown()]},
        "facts_disclosed",
        "Fatos estabelecidos",
        id="facts_disclosed",
    ),
    pytest.param(
        lambda a, o, g: {
            "facts_introduced": [FactSpec(id="f", content="algo", about_ids=[_unknown()])]
        },
        "about_ids de facts_introduced",
        "Elenco",
        id="about_ids",
    ),
    pytest.param(
        lambda a, o, g: {
            "causal_links": [CausalLink(from_event=_unknown(), edge_type=CausalEdgeType.CAUSES)]
        },
        "from_event de causal_links",
        "Eventos anteriores",
        id="from_event",
    ),
    pytest.param(
        lambda a, o, g: {
            "facts_introduced": [FactSpec(id="f", content="algo", about_ids=[a])],
            "witnesses": [_unknown()],
        },
        "witnesses",
        "Elenco",
        id="witnesses",
    ),
    pytest.param(
        _relational(source=_unknown()),
        "source_id de relational_changes",
        "Elenco",
        id="relational_source",
    ),
    pytest.param(
        _relational(target=_unknown()),
        "target_id de relational_changes",
        "Elenco",
        id="relational_target",
    ),
    pytest.param(
        _relational(reason=_unknown()),
        "reason_event de relational_changes",
        "Eventos anteriores",
        id="relational_reason_event",
    ),
    pytest.param(
        _relational(basis=[_unknown()]),
        "basis_facts de relational_changes",
        "Fatos estabelecidos",
        id="relational_basis_facts",
    ),
]


@pytest.mark.parametrize(("corrupt", "field", "section"), _UNKNOWN_IN_FIELD)
def test_unknown_id_names_the_field_and_never_the_id(corrupt, field, section):
    graph, registry, genesis, delta, result = _construction_case(corrupt)

    text = retry_feedback(result, delta, graph, registry, genesis, 1)

    assert f"- Em {field}, um dos ids citados não consta no estado." in text
    assert not _UUID.search(text)


@pytest.mark.parametrize(("corrupt", "field", "section"), _UNKNOWN_IN_FIELD)
def test_unknown_id_escalates_to_section_then_copy_instruction(corrupt, field, section):
    graph, registry, genesis, delta, result = _construction_case(corrupt)

    level1, level2, level3 = (
        retry_feedback(result, delta, graph, registry, genesis, n).splitlines()[1]
        for n in (1, 2, 3)
    )

    assert "seção" not in level1
    assert level2.startswith(level1)
    assert f"na seção «{section}» do estado" in level2
    assert "sem alterar nenhum caractere" not in level2
    assert level3.startswith(level2)
    assert "sem alterar nenhum caractere" in level3


def test_event_cited_as_fact_is_named_by_its_action():
    # o erro de TIPO visto (id de evento em facts_referenced)
    def corrupt(actor, other, graph):
        return {"facts_referenced": [graph.events()[-1]]}

    graph, registry, genesis, delta, result = _construction_case(corrupt)
    action = graph.action_of(graph.events()[-1])

    text = retry_feedback(result, delta, graph, registry, genesis, 1)

    assert f"- Em facts_referenced, «{action}» é um evento, não um fato." in text
    assert not _UUID.search(text)


def test_entity_cited_as_fact_is_named_by_its_name():
    def corrupt(actor, other, graph):
        return {"facts_disclosed": [other]}

    graph, registry, genesis, delta, result = _construction_case(corrupt)

    text = retry_feedback(result, delta, graph, registry, genesis, 1)

    assert f"- Em facts_disclosed, «{registry.get_by_id(delta.facts_disclosed[0]).name}»" in text
    assert "é uma entidade, não um fato." in text


def test_corrupted_actor_still_gets_a_header_without_the_actor():
    graph, registry, genesis, delta, result = _construction_case(
        lambda a, o, g: {"actor_id": _unknown()}
    )

    header = retry_feedback(result, delta, graph, registry, genesis, 1).splitlines()[0]

    assert header.startswith("Na tentativa anterior, o evento «age» em t=50")
    assert ", de " not in header


def test_construction_message_is_a_single_body_line():
    graph, registry, genesis, delta, result = _construction_case(
        lambda a, o, g: {"facts_referenced": [_unknown()]}
    )
    assert len(retry_feedback(result, delta, graph, registry, genesis, 2).splitlines()) == 2


@pytest.mark.parametrize("attempt", [1, 2, 3, 4])
@pytest.mark.parametrize(("corrupt", "field", "section"), _UNKNOWN_IN_FIELD)
def test_construction_message_has_no_mechanism_vocabulary(corrupt, field, section, attempt):
    graph, registry, genesis, delta, result = _construction_case(corrupt)

    lowered = retry_feedback(result, delta, graph, registry, genesis, attempt).lower()

    for word in _FORBIDDEN:
        assert word not in lowered, word


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(
            ConstructionError(
                op=AddEvent(actor_id=uuid4(), time_index=1),
                reason="unresolved ref: 'x'",
            ),
            id="ref_nao_resolvida",
        ),
        pytest.param(
            ConstructionError(
                op=AddCausalEdge(
                    source=uuid4(), target=uuid4(), edge_type=CausalEdgeType.CAUSES
                ),
                reason=f"target {uuid4()} not found in graph",
            ),
            id="role_que_nao_vem_do_delta",
        ),
    ],
)
def test_construction_failure_not_from_the_model_is_not_feedback(error):
    graph, registry, genesis = _world()
    fixture = next(f for f in load_all() if f.id.startswith("n09"))
    delta = resolve_delta(fixture, 0, replay(fixture, until="e3").refs)

    with pytest.raises(FeedbackError):
        retry_feedback(DryRunResult(False, [], error), delta, graph, registry, genesis, 1)


def test_uuid_pasted_in_the_action_is_replaced_by_the_name_or_dropped():
    # texto livre do modelo pode trazer um id colado: o cabeçalho cita a
    # ação, e a mensagem inteira continua sem UUID
    unknown = uuid4()
    graph, registry, genesis, delta, result = _construction_case(
        lambda a, o, g: {
            "action": f"{o} entrega o relatório a {unknown}",
            "facts_referenced": [_unknown()],
        }
    )
    other_name = next(r.name for r in registry if str(r.id) in delta.action)

    header = retry_feedback(result, delta, graph, registry, genesis, 1).splitlines()[0]

    assert not _UUID.search(header)
    assert f"«{other_name} entrega o relatório a»" in header


# -- Família epistêmica ----------------------------------------------
#
# Reais: n03 e2 (acessibilidade), n09 e4 e e6 (acoplamento, e6 retroativo).
# Sintéticos sobre o mundo da n09, para os ramos que as fixtures não têm:
# revelação, "ninguém sabe", "alguém sabe, mas só depois", base introduzida
# no próprio delta.

_EPISTEMIC = {
    InvariantType.EPISTEMIC_ACCESSIBILITY,
    InvariantType.EPISTEMIC_DISCLOSURE_SOURCE,
    InvariantType.RELATIONAL_EPISTEMIC_COUPLING,
}
_HUNCH = ("palpite", "desconfia")
_DIRECT = "O mais direto:"
_DISCOVERY = "fato novo"
_REMOVAL = re.compile(r"\b(remov|retir|tire|tirar|apag|omit|exclu)\w*", re.IGNORECASE)
_FIELDS = ("facts_referenced", "facts_disclosed", "basis_facts")


def _n09(until):
    fixture = next(f for f in load_all() if f.id.startswith("n09"))
    return replay(fixture, until=until)


def _epistemic_case(until, build, invariant):
    """(grafo, registry, gênese, delta, resultado) de um delta sintético sobre o mundo
    da n09 em `until`; `build(refs, world) -> dict` dá os campos do `Delta`."""
    world = _n09(until)
    delta = Delta(**build(world.refs, world))
    result = dry_run_validate(world.graph, delta_to_ops(delta))
    assert {v.invariant for v in result.violations} == {invariant}, result
    return world.graph, world.registry, world.refs["e0"], delta, result


def _disclosure_by_one_who_never_knew(refs, world):
    # Rafa conta que Teo desligou o alarme, mas em t=4 Rafa não sabe disso
    return {
        "actor_id": refs["rafa"],
        "action": "conta a Iara que Teo desligou o alarme",
        "target_ids": [refs["iara"]],
        "witnesses": [refs["iara"]],
        "time_index": 4,
        "facts_disclosed": [refs["f_alarme"]],
    }


def _acts_before_learning(refs, world):
    # em e5 (t=6) Rafa fica sabendo; um flashback em t=5 age antes disso
    return {
        "actor_id": refs["rafa"],
        "action": "lembra do alarme ao entrar no reator",
        "time_index": 5,
        "facts_referenced": [refs["f_alarme"]],
    }


def _acts_before_anyone_knows(refs, world):
    # o log só é sabido por Iara a partir de t=3; Nadia age sobre ele em t=2
    return {
        "actor_id": refs["nadia"],
        "action": "confronta Teo com o log do reator",
        "target_ids": [refs["teo"]],
        "time_index": 2,
        "facts_referenced": [refs["f_log"]],
    }


def _nobody_knows(refs, world):
    unknown = world.graph.add_fact_node(
        content_entities=[refs["reator"]], content="O reator tem uma segunda chave"
    )
    return {
        "actor_id": refs["nadia"],
        "action": "usa a segunda chave do reator",
        "time_index": 4,
        "facts_referenced": [unknown],
    }


def _coupling_on_a_fact_born_in_this_delta(refs, world):
    # Teo introduz o fato; Nadia não é testemunha e muda de posição com base nele
    return {
        "actor_id": refs["teo"],
        "action": "anota no diário que sabotou o reator",
        "time_index": 4,
        "facts_introduced": [
            FactSpec(id="f_diario", content="Teo sabotou o reator", about_ids=[refs["teo"]])
        ],
        "relational_changes": [
            RelationalChange(
                source_id=refs["nadia"],
                target_id=refs["teo"],
                relation_type="distrusts",
                axis=RelationAxis.AFFECTION,
                time_index=4,
                basis_facts=["f_diario"],
            )
        ],
    }


_ACCESS = InvariantType.EPISTEMIC_ACCESSIBILITY
_SYNTHETIC = {
    "revelacao": (
        "e3", _disclosure_by_one_who_never_knew, InvariantType.EPISTEMIC_DISCLOSURE_SOURCE
    ),
    "sabe_depois": ("e5", _acts_before_learning, _ACCESS),
    "outro_sabe_depois": ("e3", _acts_before_anyone_knows, _ACCESS),
    "ninguem_sabe": ("e3", _nobody_knows, _ACCESS),
    "base_nova": (
        "e3",
        _coupling_on_a_fact_born_in_this_delta,
        InvariantType.RELATIONAL_EPISTEMIC_COUPLING,
    ),
}


def _epistemic_cases():
    """Toda recusa epistêmica, real ou sintética, como função sem argumentos
    (o sintético `ninguem_sabe` muta o grafo: cada chamada monta o seu)."""
    cases = []
    for param in _refusals():
        fixture, index = param.values
        _g, _r, _e, _d, result = _refused(fixture, index)
        if {v.invariant for v in result.violations} <= _EPISTEMIC:
            cases.append(pytest.param(lambda f=fixture, i=index: _refused(f, i), id=param.id))
    for name, (until, build, invariant) in _SYNTHETIC.items():
        cases.append(
            pytest.param(lambda u=until, b=build, v=invariant: _epistemic_case(u, b, v), id=name)
        )
    return cases


def _case(case_id):
    return next(p for p in _epistemic_cases() if p.id == case_id).values[0]


def _body(case, attempt):
    graph, registry, genesis, delta, result = case()
    return retry_feedback(result, delta, graph, registry, genesis, attempt).splitlines()[1:]


def test_the_real_epistemic_refusals_are_covered():
    ids = {p.id for p in _epistemic_cases()}
    assert {
        "n03_ficcao_violacao_epistemica-e2",
        "n09_ficcao_acoplamento-e4",
        "n09_ficcao_acoplamento-e6",
    } <= ids


@pytest.mark.parametrize("case", _epistemic_cases())
def test_epistemic_line_per_violation_never_the_generic(case):
    graph, registry, genesis, delta, result = case()
    body = retry_feedback(result, delta, graph, registry, genesis, 1).splitlines()[1:]
    assert len(body) == len(result.violations)
    assert "contradiz o que o mundo já estabelece" not in "\n".join(body)


@pytest.mark.parametrize("case", _epistemic_cases())
@pytest.mark.parametrize("attempt", [1, 2, 3, 4])
def test_epistemic_message_has_no_uuid_mechanism_or_removal(case, attempt):
    text = "\n".join(_body(case, attempt))

    assert not _UUID.search(text)
    for word in _FORBIDDEN:
        assert word not in text.lower(), word
    # a saída nunca é "tire o fato do campo"
    assert not _REMOVAL.search(text), _REMOVAL.search(text)
    for field in _FIELDS:
        assert field not in text


@pytest.mark.parametrize("case", _epistemic_cases())
def test_epistemic_levels_accumulate(case):
    level1, level2, level3 = (_body(case, n) for n in (1, 2, 3))
    for line1, line2, line3 in zip(level1, level2, level3, strict=True):
        assert line2.startswith(line1) and line2 != line1
        assert line3.startswith(line2) and line3 != line2


@pytest.mark.parametrize("case", _epistemic_cases())
def test_level_one_is_only_the_problem(case):
    for line in _body(case, 1):
        assert "ainda não sabia disso" in line
        assert "Quem sabe" not in line and "Ninguém sabe" not in line
        assert not any(word in line for word in _HUNCH)
        assert _DIRECT not in line


@pytest.mark.parametrize("case", _epistemic_cases())
def test_hunch_is_never_first_and_the_direct_way_out_is_last(case):
    for line2, line3 in zip(_body(case, 2), _body(case, 3), strict=True):
        hunch = min(line2.find(w) for w in _HUNCH if w in line2)
        keep = line2.find("Para manter") if "Para manter" in line2 else line2.find("Se ")
        assert 0 <= keep < hunch, "o palpite veio antes da saída que mantém a ação"
        assert _DIRECT not in line2
        assert line3.count(_DIRECT) == 1
        assert line3.index(_DIRECT) > max(line3.rfind(w) for w in _HUNCH)


@pytest.mark.parametrize("case", _epistemic_cases())
def test_discovery_is_offered_only_when_nobody_knows(case):
    for line in _body(case, 3):
        nobody = "Ninguém sabe disso ainda." in line
        assert (_DISCOVERY in line) == (nobody and "mudança" not in line), line


def test_real_accessibility_points_to_the_one_who_knows():
    case = _case("n03_ficcao_violacao_epistemica-e2")
    (line,) = _body(case, 3)
    assert "Quem sabe disso: ysa (desde t=0)." in line
    assert line.endswith(
        "O mais direto: ysa já sabe disso nesse instante; a ação pode ser de ysa, ou o "
        "evento passa a ser ysa contando isso a kor, que age depois."
    )


def test_real_retroactive_coupling_moves_the_transition_not_the_event():
    case = _case("n09_ficcao_acoplamento-e6")
    (line,) = _body(case, 3)
    assert "em t=5, se apoia em «Teo desligou o alarme do reator»" in line
    assert "O instante que vale é o da mudança, t=5, não o do evento." in line
    assert "rafa (desde t=6)" in line
    assert line.endswith("O mais direto: datar a mudança de t=6 ou depois, quando rafa já sabe.")


def test_coupling_at_the_event_instant_has_no_retroactive_note():
    case = _case("n09_ficcao_acoplamento-e4")
    (line,) = _body(case, 3)
    assert "O instante que vale" not in line


def test_disclosure_suggests_who_can_tell():
    (line,) = _body(_case("revelacao"), 3)
    assert line.startswith(
        "- rafa conta «Teo desligou o alarme do reator», mas em t=4 ainda não sabia disso."
    )
    # quem sabe vem do mundo ANTERIOR: Iara, testemunha da revelação recusada, não aparece
    assert "Quem sabe disso: teo (desde t=1), nadia (desde t=1)." in line
    assert line.endswith(
        "O mais direto: teo já sabe disso nesse instante; quem conta pode ser teo."
    )


def test_actor_who_learns_later_moves_the_action():
    (line,) = _body(_case("sabe_depois"), 3)
    assert line.endswith("O mais direto: situar a ação em t=6 ou depois, quando rafa já sabe.")


def test_someone_knows_only_later_is_not_offered_as_discovery():
    (line,) = _body(_case("outro_sabe_depois"), 3)
    assert "Quem sabe disso: iara (desde t=3)." in line
    assert line.endswith(
        "O mais direto: nesse instante ninguém sabe disso ainda; iara sabe a partir de "
        "t=3, então a ação pode ser de iara, em t=3 ou depois."
    )


def test_nobody_knows_offers_discovery():
    (line,) = _body(_case("ninguem_sabe"), 3)
    assert "Ninguém sabe disso ainda." in line
    assert "a descoberta é um fato novo, de mesmo conteúdo" in line
    assert line.endswith(
        "O mais direto: a ação mostra nadia descobrindo isso, como fato novo que ela "
        "mesma introduz."
    )


def test_basis_born_in_this_delta_is_named_from_the_applied_graph():
    (line,) = _body(_case("base_nova"), 3)
    assert "se apoia em «Teo sabotou o reator», mas em t=4 nadia ainda não sabia disso." in line
    # o fato só existe depois do delta: quem sabe é o ator que o introduziu
    assert "Quem sabe disso: teo (desde t=4)." in line


def test_class_falls_back_to_generic_when_recomputation_disagrees(monkeypatch):
    import src.feedback as feedback

    monkeypatch.setitem(
        feedback._RENDERERS, InvariantType.EPISTEMIC_ACCESSIBILITY, lambda w, d, lv: []
    )
    case = _case("n03_ficcao_violacao_epistemica-e2")
    graph, registry, genesis, delta, result = case()

    body = retry_feedback(result, delta, graph, registry, genesis, 2).splitlines()[1:]

    assert body == ["- O que o evento declara contradiz o que o mundo já estabelece; "
                    "revise a ação, o instante e o que ela cita."] * len(result.violations)


# -- Alvo no fim da fila de quem pode contar (acoplamento) --------------------


def test_coupling_prefers_someone_other_than_the_target_to_tell():
    # n09 e4: Teo (o alvo, que desligou o alarme) e Nadia sabem desde t=1;
    # o empate pela ordem do elenco poria Teo primeiro
    (line,) = _body(_case("n09_ficcao_acoplamento-e4"), 3)
    assert "Quem sabe disso: teo (desde t=1), nadia (desde t=1)." in line
    assert line.endswith(
        "O mais direto: nadia já sabe disso nesse instante; o evento pode ser nadia "
        "contando isso a rafa, e a mudança vem depois."
    )


def _coupling_only_the_target_knows(refs, world):
    # só Iara sabe do log (desde t=3); Rafa desconfia DELA com base nele
    return {
        "actor_id": refs["rafa"],
        "action": "passa a evitar Iara por causa do log",
        "target_ids": [refs["iara"]],
        "time_index": 4,
        "relational_changes": [
            RelationalChange(
                source_id=refs["rafa"],
                target_id=refs["iara"],
                relation_type="distrusts",
                axis=RelationAxis.AFFECTION,
                time_index=4,
                basis_facts=[refs["f_log"]],
            )
        ],
    }


def test_target_is_still_suggested_when_it_is_the_only_one_who_knows():
    graph, registry, genesis, delta, result = _epistemic_case(
        "e3", _coupling_only_the_target_knows, InvariantType.RELATIONAL_EPISTEMIC_COUPLING
    )
    (line,) = retry_feedback(result, delta, graph, registry, genesis, 3).splitlines()[1:]
    assert "Ninguém sabe" not in line
    assert line.endswith(
        "O mais direto: iara já sabe disso nesse instante; o evento pode ser iara "
        "contando isso a rafa, e a mudança vem depois."
    )


# -- Causal, relacional temporal, eixo e gate CHARACTER -------------
#
# Reais: n06 e3 (causa no mesmo instante), n06 e4 (causa depois do efeito),
# n07 e2 (dois estados no eixo dentro do delta), n07 e3 (retroativa com a
# causa no próprio evento). Sintéticos: choque com estado já registrado,
# causa passada não própria, causa sem evento anterior citável, testemunha e
# ator não personagens.


def _world_of(prefix, until):
    fixture = next(f for f in load_all() if f.id.startswith(prefix))
    return replay(fixture, until=until)


def _synthetic(prefix, until, build, invariant):
    world = _world_of(prefix, until)
    delta = Delta(**build(world.refs))
    result = dry_run_validate(world.graph, delta_to_ops(delta))
    assert {v.invariant for v in result.violations} == {invariant}, result
    return world.graph, world.registry, world.refs["e0"], delta, result


def _clashes_with_a_recorded_state(refs):
    # em e1 (t=2) Marta passou a desconfiar de Caio; o delta afirma, datado do
    # mesmo t=2, que ela confiava: o gerador não vê esse corte passado
    return {
        "actor_id": refs["marta"],
        "action": "lembra que confiava em Caio quando ele vendeu a casa",
        "target_ids": [refs["caio"]],
        "time_index": 3,
        "relational_changes": [
            RelationalChange(
                source_id=refs["marta"],
                target_id=refs["caio"],
                relation_type="trusts",
                axis=RelationAxis.AFFECTION,
                time_index=2,
                reason_event=refs["e1"],
            )
        ],
    }


def _change_before_a_past_cause(refs):
    # causa é e1 (t=2), mas a mudança é datada de t=1
    return {
        "actor_id": refs["marta"],
        "action": "rompe com Caio",
        "target_ids": [refs["caio"]],
        "time_index": 3,
        "relational_changes": [
            RelationalChange(
                source_id=refs["marta"],
                target_id=refs["caio"],
                relation_type="estranged_from",
                axis=RelationAxis.ALLIANCE,
                time_index=1,
                reason_event=refs["e1"],
            )
        ],
    }


def _cause_after_with_nothing_before(refs):
    # o salto (e1) está em t=2; o evento em t=1 não tem evento citável antes
    return {
        "actor_id": refs["ivo"],
        "action": "verifica o reator por causa do salto",
        "time_index": 1,
        "causal_links": [CausalLink(from_event=refs["e1"], edge_type=CausalEdgeType.CAUSES)],
    }


def _object_as_witness(refs):
    return {
        "actor_id": refs["iara"],
        "action": "anota no painel que o log foi apagado",
        "time_index": 4,
        "witnesses": [refs["reator"]],
        "facts_introduced": [
            FactSpec(id="f_painel", content="O log foi apagado", about_ids=[refs["reator"]])
        ],
    }


def _object_as_actor(refs):
    return {
        "actor_id": refs["reator"],
        "action": "dispara o alarme sozinho",
        "time_index": 4,
        "facts_introduced": [
            FactSpec(id="f_disparo", content="O alarme disparou", about_ids=[refs["reator"]])
        ],
    }


def _cause_after_with_only_a_same_instant_event_before(refs):
    # e1 está em t=2, exatamente no instante do evento: pela ordem estrita, ele
    # também não pode ser causa, então não há "outra causa" a apontar
    return {
        "actor_id": refs["vera"],
        "action": "desliga o alarme por causa da manutenção",
        "time_index": 2,
        "causal_links": [CausalLink(from_event=refs["e2"], edge_type=CausalEdgeType.CAUSES)],
    }


_PIECE3_SYNTHETIC = {
    "eixo_estado_registrado": (
        "n07", "e1", _clashes_with_a_recorded_state, InvariantType.RELATIONAL_AXIS_CONSISTENCY
    ),
    "relacional_causa_passada": (
        "n07", "e1", _change_before_a_past_cause, InvariantType.RELATIONAL_TEMPORAL_ORDER
    ),
    "causal_sem_anterior": (
        "n06", "e2", _cause_after_with_nothing_before, InvariantType.CAUSAL_TEMPORAL_ORDER
    ),
    "causal_so_no_mesmo_instante": (
        "n06",
        "e2",
        _cause_after_with_only_a_same_instant_event_before,
        InvariantType.CAUSAL_TEMPORAL_ORDER,
    ),
    "testemunha_objeto": (
        "n09", "e3", _object_as_witness, InvariantType.EPISTEMIC_AGENT_IS_CHARACTER
    ),
    "ator_objeto": ("n09", "e3", _object_as_actor, InvariantType.EPISTEMIC_AGENT_IS_CHARACTER),
}

_PIECE3_REAL = (
    "n06_ficcao_violacao_causal-e3",
    "n06_ficcao_violacao_causal-e4",
    "n07_drama_violacao_relacional-e2",
    "n07_drama_violacao_relacional-e3",
)


def _piece3_cases():
    cases = []
    for param in _refusals():
        if param.id in _PIECE3_REAL:
            fixture, index = param.values
            cases.append(pytest.param(lambda f=fixture, i=index: _refused(f, i), id=param.id))
    for name, (prefix, until, build, invariant) in _PIECE3_SYNTHETIC.items():
        cases.append(
            pytest.param(
                lambda p=prefix, u=until, b=build, v=invariant: _synthetic(p, u, b, v), id=name
            )
        )
    return cases


def _p3(case_id):
    return next(p for p in _piece3_cases() if p.id == case_id).values[0]


def test_every_real_refusal_now_has_its_own_text():
    # depois, nenhuma recusa das fixtures cai no genérico
    for param in _refusals():
        fixture, index = param.values
        graph, registry, genesis, delta, result = _refused(fixture, index)
        text = retry_feedback(result, delta, graph, registry, genesis, 1)
        assert "contradiz o que o mundo já estabelece" not in text, param.id


@pytest.mark.parametrize("case", _piece3_cases())
@pytest.mark.parametrize("attempt", [1, 2, 3, 4])
def test_piece3_message_has_no_uuid_mechanism_or_removal(case, attempt):
    graph, registry, genesis, delta, result = case()
    body = retry_feedback(result, delta, graph, registry, genesis, attempt).splitlines()[1:]
    text = "\n".join(body)

    assert len(body) == len(result.violations)
    assert "contradiz o que o mundo já estabelece" not in text
    assert not _UUID.search(text)
    for word in _FORBIDDEN:
        assert word not in text.lower(), word
    assert not _REMOVAL.search(text), _REMOVAL.search(text)


@pytest.mark.parametrize("case", _piece3_cases())
def test_piece3_levels_accumulate_and_end_with_the_direct_way_out(case):
    graph, registry, genesis, delta, result = case()
    level1, level2, level3 = (
        retry_feedback(result, delta, graph, registry, genesis, n).splitlines()[1:]
        for n in (1, 2, 3)
    )
    for line1, line2, line3 in zip(level1, level2, level3, strict=True):
        assert _DIRECT not in line1 and _DIRECT not in line2
        assert line2.startswith(line1) and line2 != line1
        assert line3.startswith(line2) and line3.count(_DIRECT) == 1


def _direct_of(case):
    graph, registry, genesis, delta, result = case()
    (line,) = retry_feedback(result, delta, graph, registry, genesis, 3).splitlines()[1:]
    return line, line[line.index(_DIRECT) :]


def test_cause_in_the_same_instant_moves_the_event():
    line, direct = _direct_of(_p3("n06_ficcao_violacao_causal-e3"))
    assert "que acontece no mesmo instante, t=5" in line
    assert direct == "O mais direto: situar o evento em t=6 ou depois."


def test_cause_after_the_effect_points_to_earlier_events_without_naming_one():
    line, direct = _direct_of(_p3("n06_ficcao_violacao_causal-e4"))
    assert "que acontece em t=5, depois deste evento (t=3)" in line
    # a saída nunca escolhe UMA causa: o sentido não é verificável
    assert direct == (
        "O mais direto: a causa é, entre os «Eventos anteriores» a t=3, o que de "
        "fato leva a este."
    )


def test_cause_after_the_effect_with_nothing_citable_before_moves_the_event():
    _line, direct = _direct_of(_p3("causal_sem_anterior"))
    # só a gênese está antes de t=1, e ela nunca é citável
    assert direct == "O mais direto: situar o evento em t=3 ou depois."


def test_two_states_in_the_same_delta():
    line, direct = _direct_of(_p3("n07_drama_violacao_relacional-e2"))
    assert line.startswith(
        "- marta fica ao mesmo tempo «trusts» e «distrusts» em relação a caio em t=4, "
        "no eixo affection: nesse eixo vale um estado por vez."
    )
    assert "se é ambivalência, ela fica na ação" in line
    assert direct == "O mais direto: escolher o estado que vale em t=4."


def test_clash_with_a_recorded_state_tells_what_was_there():
    line, direct = _direct_of(_p3("eixo_estado_registrado"))
    assert line.startswith(
        "- Em t=2, marta já é «distrusts» em relação a caio, no eixo affection, e a "
        "mudança declara também «trusts» no mesmo instante"
    )
    assert direct == "O mais direto: datar a mudança de t=3 ou depois."


def test_retroactive_change_caused_by_this_event():
    line, direct = _direct_of(_p3("n07_drama_violacao_relacional-e3"))
    assert "está datada de t=3, mas a causa dela é este evento, em t=6" in line
    assert direct == (
        "O mais direto: se a relação vem de antes, a causa é, entre os «Eventos "
        "anteriores» até t=3, aquele em que ela começou; se começa agora, datar a "
        "mudança de t=6."
    )


def test_change_before_a_past_cause_names_that_cause():
    line, direct = _direct_of(_p3("relacional_causa_passada"))
    assert (
        "está datada de t=1, mas a causa dela é «vende a casa da família sem avisar "
        "Marta», em t=2"
    ) in line
    # antes de t=1 só há a gênese: a saída é só datar
    assert direct == "O mais direto: datar a mudança de t=2."


def test_object_as_witness():
    line, direct = _direct_of(_p3("testemunha_objeto"))
    assert line.startswith(
        "- «reator» não é um personagem e não pode ficar sabendo de nada, mas aparece "
        "entre quem presencia o evento."
    )
    assert direct == "O mais direto: «reator» fica fora de quem presencia o evento."


def test_object_as_actor_of_an_event_that_brings_something_new():
    line, direct = _direct_of(_p3("ator_objeto"))
    assert "o evento é de «reator» e traz algo novo, que quem age passa a saber." in line
    assert direct == (
        "O mais direto: a ação passa a ser de um personagem, e «reator» fica como assunto."
    )


@pytest.mark.parametrize(
    "invariant",
    [InvariantType.CAUSAL_ACYCLIC, InvariantType.RELATIONAL_CHANGE_WITH_CAUSE],
)
def test_classes_unreachable_by_a_delta_stay_generic(invariant):
    # nenhum `Delta` produz ciclo nem mudança sem causa: sem texto
    # próprio, ficam na rede de segurança
    fixture = next(f for f in load_all() if f.id.startswith("n09"))
    world = replay(fixture, until="e3")
    delta = resolve_delta(fixture, 3, world.refs)
    result = DryRunResult(
        False, [Violation(layer=LayerType.CAUSAL, invariant=invariant, reason="x")]
    )

    body = retry_feedback(
        result, delta, world.graph, world.registry, world.refs["e0"], 3
    ).splitlines()[1:]

    assert body == [
        "- O que o evento declara contradiz o que o mundo já estabelece; revise a "
        "ação, o instante e o que ela cita."
    ]


def test_an_event_in_the_same_instant_is_not_an_earlier_cause():
    _line, direct = _direct_of(_p3("causal_so_no_mesmo_instante"))
    assert direct == "O mais direto: situar o evento em t=6 ou depois."


# -- Referência solta --------------------------------------------------


def _loose(world, **kw):
    graph, registry, _ = world
    actor = next(iter(registry))
    base = {"actor_id": actor.id, "action": "observa o corredor", "time_index": 9}
    return Delta(**{**base, **kw})


def test_dangling_references_only_reads_the_two_unguarded_fields():
    world = _world()
    graph, registry, _ = world
    known = [r.id for r in registry]
    assert dangling_references(_loose(world, witnesses=known), registry) == ()
    assert dangling_references(_loose(world, location_id=known[-1]), registry) == ()
    assert dangling_references(_loose(world, witnesses=[known[0], uuid4()]), registry) == (
        "witnesses",)
    both = _loose(world, location_id=uuid4(), witnesses=[uuid4()])
    assert dangling_references(both, registry) == ("location_id", "witnesses")
    # ator ou alvo fora do elenco são da guarda do grafo, não desta checagem
    assert dangling_references(_loose(world, target_ids=[uuid4()]), registry) == ()


@pytest.mark.parametrize("attempt", [1, 2, 3, 4])
def test_reference_message_names_the_field_never_the_id(attempt):
    world = _world()
    graph, registry, _ = world
    event = next(e for e in graph.events() if graph.action_of(e))
    delta = _loose(world, location_id=uuid4(), witnesses=[event, uuid4()])
    text = reference_feedback(delta, graph, registry, attempt)

    assert text.startswith("Na tentativa anterior, o evento «observa o corredor»")
    assert not _UUID.search(text)
    assert not any(word in text.lower() for word in _FORBIDDEN)
    lines = text.splitlines()[1:]
    assert lines[0].startswith("- Em location_id, um dos ids citados não consta no estado.")
    assert lines[1].startswith(
        f"- Em witnesses, «{graph.action_of(event)}» é um evento, não uma entidade.")
    assert lines[2].startswith("- Em witnesses, um dos ids citados não consta no estado.")
    assert len(lines) == 3
    assert ("seção «Elenco»" in text) == (attempt >= 2)
    assert ("sem alterar nenhum caractere" in text) == (attempt >= 3)


def test_reference_message_does_not_repeat_identical_lines():
    world = _world()
    graph, registry, _ = world
    delta = _loose(world, witnesses=[uuid4(), uuid4()])
    assert len(reference_feedback(delta, graph, registry, 1).splitlines()) == 2


def test_reference_message_without_a_dangling_reference_is_an_error():
    world = _world()
    graph, registry, _ = world
    with pytest.raises(ValueError):
        reference_feedback(_loose(world), graph, registry, 1)
