"""Testes do modelo `EnrichedContext`: só forma, nenhum grafo.
"""

import re
import typing
from uuid import UUID, uuid4

import pytest
from pydantic import BaseModel, ValidationError

from src.context import (
    Asymmetry,
    ContextError,
    EnrichedContext,
    PriorEvent,
    RelationState,
    RelationTransition,
    _active_entities,
    _relations,
    _transitions,
    enrich_context,
)
from src.graph import CausalEdgeType, NarraeGraph, RelationAxis
from src.loop import commit_delta
from src.registry import EntityRegistry, EntityType
from src.schemas import Delta, FactSpec, RelationalChange
from tests.narrative_fixtures import load_all, replay, resolve_delta

AXIS = next(iter(RelationAxis))


def _types_in(annotation) -> set:
    """Todos os tipos que aparecem numa anotação, desembrulhando genéricos."""
    found = {annotation}
    for arg in typing.get_args(annotation):
        found |= _types_in(arg)
    return found


def _all_field_types(model: type[BaseModel], seen=None) -> set:
    seen = seen if seen is not None else set()
    if model in seen:
        return set()
    seen.add(model)
    found = set()
    for field in model.model_fields.values():
        for tp in _types_in(field.annotation):
            found.add(tp)
            if isinstance(tp, type) and issubclass(tp, BaseModel):
                found |= _all_field_types(tp, seen)
    return found


# -- Invariante: livre de identificadores por construção ------------------


def test_no_field_anywhere_is_uuid():
    """O invariante: nenhum campo, em nenhum submodelo, é `UUID`."""
    assert UUID not in _all_field_types(EnrichedContext)


def test_extra_fields_are_rejected():
    """`extra="forbid"`: não dá para contrabandear um `event_id` no contexto."""
    with pytest.raises(ValidationError):
        EnrichedContext(actor="Ana", action="abre a carta", event_id="x")


# -- Caminho feliz --------------------------------------------------------


def test_minimal_context_defaults():
    ctx = EnrichedContext(actor="Ana", action="abre a carta")
    assert ctx.targets == ()
    assert ctx.location is None
    assert ctx.causes == ()
    assert ctx.transitions == ()
    assert ctx.asymmetries == ()


def test_full_context_builds():
    ctx = EnrichedContext(
        actor="Ana",
        action="confronta Bruno",
        targets=("Bruno",),
        location="a biblioteca",
        witnesses=("Bruno", "Clara"),
        causes=(
            PriorEvent(actor="Bruno", action="esconde a carta", edge_type=CausalEdgeType.CAUSES),
        ),
        facts_introduced=("Ana sabe que Bruno escondeu a carta",),
        relations=(
            RelationState(source="Ana", target="Bruno", axis=AXIS, relation_type="distrusts"),
        ),
        transitions=(
            RelationTransition(
                source="Ana",
                target="Bruno",
                axis=AXIS,
                before="trusts",
                after="distrusts",
                retroactive=False,
            ),
        ),
        asymmetries=(
            Asymmetry(fact="Bruno escondeu a carta", aware=("Ana", "Bruno"), unaware=("Clara",)),
        ),
    )
    assert ctx.transitions[0].before == "trusts"


def test_context_is_immutable():
    ctx = EnrichedContext(actor="Ana", action="abre a carta")
    with pytest.raises(ValidationError):
        ctx.actor = "Bruno"


def test_lists_are_coerced_to_tuples():
    """Entrada em `list` vira `tuple`: imutável e comparável por valor."""
    ctx = EnrichedContext(actor="Ana", action="x", targets=["Bruno"])
    assert ctx.targets == ("Bruno",)


def test_equal_inputs_give_equal_contexts():
    """Base do determinismo: igualdade é por valor."""
    a = EnrichedContext(actor="Ana", action="x", witnesses=("Bruno",))
    b = EnrichedContext(actor="Ana", action="x", witnesses=["Bruno"])
    assert a == b


# -- RelationTransition ---------------------------------------------------


def test_transition_from_nothing_is_allowed():
    t = RelationTransition(
        source="Ana", target="Bruno", axis=AXIS, before=None, after="trusts", retroactive=False
    )
    assert t.before is None


def test_null_transition_is_rejected():
    with pytest.raises(ValidationError, match="transição nula"):
        RelationTransition(
            source="Ana",
            target="Bruno",
            axis=AXIS,
            before="trusts",
            after="trusts",
            retroactive=False,
        )


# -- Asymmetry ------------------------------------------------------------


@pytest.mark.parametrize("aware, unaware", [((), ("Clara",)), (("Ana",), ())])
def test_degenerate_asymmetry_is_rejected(aware, unaware):
    with pytest.raises(ValidationError):
        Asymmetry(fact="f", aware=aware, unaware=unaware)


def test_name_on_both_sides_is_rejected():
    with pytest.raises(ValidationError, match="dois lados"):
        Asymmetry(fact="f", aware=("Ana", "Bruno"), unaware=("Bruno",))


@pytest.mark.parametrize("field", ["actor", "action"])
def test_empty_required_strings_are_rejected(field):
    base = {"actor": "Ana", "action": "x", field: ""}
    with pytest.raises(ValidationError):
        EnrichedContext(**base)


# -- Extração: entidades ativas ------------------------------------
# O grafo é montado pelo mesmo caminho do loop (`commit_delta`), para que o
# contexto seja lido de um grafo comitado de verdade.


def _world(*characters: str, objects: tuple[str, ...] = ()):
    """Registry + grafo com as entidades já criadas; personagens com
    AgentNode."""
    registry, graph = EntityRegistry(), NarraeGraph()
    ids = {}
    for name in characters:
        ids[name] = registry.register(name, EntityType.CHARACTER).id
        graph.add_entity_node(ids[name], EntityType.CHARACTER)
        graph.add_agent_node(ids[name])
    for name in objects:
        ids[name] = registry.register(name, EntityType.NON_CHARACTER).id
        graph.add_entity_node(ids[name], EntityType.NON_CHARACTER)
    return registry, graph, ids


def _known_fact(graph, knower, about, text, t=0):
    """Fato pré-existente conhecido por `knower` desde `t`."""
    fact = graph.add_fact_node(content_entities=list(about), content=text)
    graph.add_knowledge_edge(graph.find_agent_node(knower), fact, t)
    return fact


def test_active_entities_cover_every_role_in_the_delta():
    _reg, graph, ids = _world("Ana", "Bruno", "Clara", "Davi", "Eva")
    delta = Delta(
        actor_id=ids["Ana"],
        action="acusa Bruno",
        target_ids=[ids["Bruno"]],
        witnesses=[ids["Clara"]],
        time_index=1,
        relational_changes=[
            RelationalChange(
                source_id=ids["Davi"],
                target_id=ids["Ana"],
                relation_type="distrusts",
                axis=AXIS,
                time_index=1,
            )
        ],
    )
    event = commit_delta(graph, delta)

    assert _active_entities(graph, event, delta) == {
        ids["Ana"],
        ids["Bruno"],
        ids["Clara"],
        ids["Davi"],
    }
    assert ids["Eva"] not in _active_entities(graph, event, delta)


def test_subjects_of_introduced_and_referenced_facts_are_active():
    """Referenciados entram: o sujeito ausente da
    motivação vira ativo."""
    _reg, graph, ids = _world("Ana", "Bruno", "Clara", objects=("anel",))
    motive = _known_fact(graph, ids["Ana"], [ids["Bruno"], ids["anel"]], "Bruno roubou o anel")
    delta = Delta(
        actor_id=ids["Ana"],
        action="esconde a chave",
        time_index=1,
        facts_referenced=[motive],
        facts_introduced=[FactSpec(id="f", content="a chave sumiu", about_ids=[ids["Clara"]])],
    )
    event = commit_delta(graph, delta)

    active = _active_entities(graph, event, delta)
    assert {ids["Bruno"], ids["anel"], ids["Clara"]} <= active


def test_location_is_not_an_active_entity():
    _reg, graph, ids = _world("Ana", objects=("biblioteca",))
    delta = Delta(actor_id=ids["Ana"], action="lê", time_index=1, location_id=ids["biblioteca"])
    event = commit_delta(graph, delta)
    assert _active_entities(graph, event, delta) == {ids["Ana"]}


# -- Extração: relações correntes -------------------------------------------


def _change(ids, source, target, relation, t):
    return RelationalChange(
        source_id=ids[source],
        target_id=ids[target],
        relation_type=relation,
        axis=AXIS,
        time_index=t,
    )


def test_relations_are_directed_and_skip_inactive_pairs():
    """Vínculo não correspondido aparece numa direção só; par com
    entidade fora dos ativos não entra."""
    reg, graph, ids = _world("Ana", "Bruno", "Eva")
    delta = Delta(
        actor_id=ids["Ana"],
        action="declara-se",
        time_index=1,
        relational_changes=[
            _change(ids, "Ana", "Bruno", "loves", 1),
            _change(ids, "Ana", "Eva", "trusts", 1),
        ],
    )
    commit_delta(graph, delta)

    relations = _relations(graph, reg, frozenset({ids["Ana"], ids["Bruno"]}), 1)
    assert relations == (
        RelationState(source="Ana", target="Bruno", axis=AXIS, relation_type="loves"),
    )


def test_relations_use_story_time_not_latest_edge():
    """Flashback: em `t=1` vale o estado de `t=1`, mesmo com aresta
    posterior no grafo."""
    reg, graph, ids = _world("Ana", "Bruno")
    for relation, t in (("trusts", 1), ("distrusts", 5)):
        commit_delta(
            graph,
            Delta(
                actor_id=ids["Ana"],
                action="age",
                time_index=t,
                relational_changes=[_change(ids, "Ana", "Bruno", relation, t)],
            ),
        )
    active = frozenset(ids.values())
    assert _relations(graph, reg, active, 1)[0].relation_type == "trusts"
    assert _relations(graph, reg, active, 5)[0].relation_type == "distrusts"


def test_relations_match_relational_state_at_and_are_sorted():
    """Fidelidade (invariante 3) e determinismo (invariante 1)."""
    reg, graph, ids = _world("Clara", "Ana", "Bruno")
    delta = Delta(
        actor_id=ids["Ana"],
        action="age",
        time_index=1,
        relational_changes=[
            _change(ids, "Clara", "Ana", "fears", 1),
            _change(ids, "Bruno", "Ana", "envies", 1),
            _change(ids, "Ana", "Clara", "protects", 1),
        ],
    )
    commit_delta(graph, delta)
    active = frozenset(ids.values())

    relations = _relations(graph, reg, active, 1)
    expected = {
        (reg.get_by_id(s).name, reg.get_by_id(o).name, axis, rel)
        for s in active
        for o in active
        if s != o
        for axis, rel in graph.relational_state_at(s, o, 1).items()
    }
    assert {(r.source, r.target, r.axis, r.relation_type) for r in relations} == expected
    assert [(r.source, r.target) for r in relations] == [
        ("Ana", "Clara"),
        ("Bruno", "Ana"),
        ("Clara", "Ana"),
    ]


# -- Extração: transições ---------------------------------------------------


def _commit_change(graph, ids, source, target, relation, t):
    delta = Delta(
        actor_id=ids[source],
        action="age",
        time_index=t,
        relational_changes=[_change(ids, source, target, relation, t)],
    )
    commit_delta(graph, delta)
    return delta


def test_transition_before_skips_gap_to_last_state():
    """`t - 1` não é "o instante anterior": pega o último estado vigente,
    por mais antigo."""
    reg, graph, ids = _world("Ana", "Bruno")
    _commit_change(graph, ids, "Ana", "Bruno", "trusts", 2)
    delta = _commit_change(graph, ids, "Ana", "Bruno", "distrusts", 9)

    (transition,) = _transitions(graph, reg, delta)
    assert (transition.before, transition.after) == ("trusts", "distrusts")
    assert transition.retroactive is False


def test_first_transition_has_no_before():
    reg, graph, ids = _world("Ana", "Bruno")
    delta = _commit_change(graph, ids, "Ana", "Bruno", "trusts", 1)
    assert _transitions(graph, reg, delta)[0].before is None


def test_null_transition_is_omitted():
    reg, graph, ids = _world("Ana", "Bruno")
    _commit_change(graph, ids, "Ana", "Bruno", "trusts", 1)
    delta = _commit_change(graph, ids, "Ana", "Bruno", "trusts", 3)
    assert _transitions(graph, reg, delta) == ()


def test_retroactive_uses_transition_time_not_event_time():
    """Revelação tardia: revelada em t=8, aconteceu em t=3. O `before` é o de antes de
    t=3, não o de antes de t=8."""
    reg, graph, ids = _world("Ana", "Bruno")
    _commit_change(graph, ids, "Ana", "Bruno", "trusts", 1)
    cause = commit_delta(graph, Delta(actor_id=ids["Bruno"], action="mente", time_index=3))
    _commit_change(graph, ids, "Ana", "Bruno", "admires", 5)
    change = _change(ids, "Ana", "Bruno", "resents", 3).model_copy(update={"reason_event": cause})
    delta = Delta(actor_id=ids["Ana"], action="descobre", time_index=8, relational_changes=[change])
    commit_delta(graph, delta)

    (transition,) = _transitions(graph, reg, delta)
    assert (transition.before, transition.after) == ("trusts", "resents")
    assert transition.retroactive is True


def test_chain_in_one_delta_is_chronological_and_deduplicated():
    reg, graph, ids = _world("Ana", "Bruno")
    cause = commit_delta(graph, Delta(actor_id=ids["Bruno"], action="ajuda", time_index=3))
    late = _change(ids, "Ana", "Bruno", "distrusts", 5)
    early = _change(ids, "Ana", "Bruno", "trusts", 3).model_copy(update={"reason_event": cause})
    delta = Delta(
        actor_id=ids["Ana"],
        action="age",
        time_index=5,
        relational_changes=[late, early, late],  # fora de ordem + duplicata
    )
    commit_delta(graph, delta)

    chain = [(t.before, t.after) for t in _transitions(graph, reg, delta)]
    assert chain == [(None, "trusts"), ("trusts", "distrusts")]


# -- Extração: assimetrias ---------------------------------------------------


def test_witnessed_fact_creates_asymmetry_in_the_same_event():
    """Reação imediata: quem testemunhou já sabe em `t`; quem é ativo e não viu, não."""
    reg, graph, ids = _world("Ana", "Bruno", "Clara")
    delta = Delta(
        actor_id=ids["Ana"],
        action="esconde a carta",
        time_index=1,
        target_ids=[ids["Bruno"]],
        witnesses=[ids["Clara"]],
        facts_introduced=[FactSpec(id="f", content="a carta está no baú")],
    )
    event = commit_delta(graph, delta)

    ctx = enrich_context(graph, event, delta, reg)
    assert ctx.asymmetries == (
        Asymmetry(fact="a carta está no baú", aware=("Ana", "Clara"), unaware=("Bruno",)),
    )


def test_shared_knowledge_and_non_characters_make_no_asymmetry():
    """Todos sabem -> sem assimetria; objeto nunca entra como `unaware`."""
    reg, graph, ids = _world("Ana", "Bruno", objects=("anel",))
    fact = _known_fact(graph, ids["Ana"], [ids["anel"]], "o anel é falso")
    graph.add_knowledge_edge(graph.find_agent_node(ids["Bruno"]), fact, 0)
    delta = Delta(
        actor_id=ids["Ana"],
        action="mostra o anel",
        time_index=1,
        target_ids=[ids["Bruno"], ids["anel"]],
        facts_referenced=[fact],
    )
    event = commit_delta(graph, delta)
    assert enrich_context(graph, event, delta, reg).asymmetries == ()


def test_old_fact_about_active_entity_is_a_candidate_and_unrelated_is_not():
    reg, graph, ids = _world("Ana", "Bruno", "Eva")
    _known_fact(graph, ids["Ana"], [ids["Bruno"]], "Bruno mentiu")
    _known_fact(graph, ids["Ana"], [ids["Eva"]], "Eva partiu")
    delta = Delta(
        actor_id=ids["Ana"], action="encara Bruno", time_index=1, target_ids=[ids["Bruno"]]
    )
    event = commit_delta(graph, delta)

    facts = [a.fact for a in enrich_context(graph, event, delta, reg).asymmetries]
    assert facts == ["Bruno mentiu"]


def test_story_time_hides_knowledge_acquired_later():
    """Flashback: em t=1, o que Bruno só sabe a partir de t=5 não conta."""
    reg, graph, ids = _world("Ana", "Bruno")
    fact = _known_fact(graph, ids["Ana"], [ids["Bruno"]], "o segredo")
    graph.add_knowledge_edge(graph.find_agent_node(ids["Bruno"]), fact, 5)
    delta = Delta(actor_id=ids["Ana"], action="lembra", time_index=1, target_ids=[ids["Bruno"]])
    event = commit_delta(graph, delta)
    (asym,) = enrich_context(graph, event, delta, reg).asymmetries
    assert (asym.aware, asym.unaware) == (("Ana",), ("Bruno",))


# -- enrich_context de ponta a ponta -----------------------------------------


def test_full_context_has_names_and_prior_event_description():
    reg, graph, ids = _world("Ana", "Bruno", objects=("biblioteca",))
    first = Delta(actor_id=ids["Bruno"], action="esconde a carta", time_index=1)
    first_id = commit_delta(graph, first)
    delta = Delta(
        actor_id=ids["Ana"],
        action="confronta Bruno",
        time_index=2,
        target_ids=[ids["Bruno"]],
        location_id=ids["biblioteca"],
        causal_links=[{"from_event": first_id}],
    )
    event = commit_delta(graph, delta)

    ctx = enrich_context(graph, event, delta, reg)
    assert (ctx.actor, ctx.targets, ctx.location) == ("Ana", ("Bruno",), "biblioteca")
    assert ctx.causes == (
        PriorEvent(actor="Bruno", action="esconde a carta", edge_type=CausalEdgeType.CAUSES),
    )


def test_insertion_order_does_not_change_the_context():
    """Invariante 1: o mesmo estado montado em ordens diferentes dá o
    mesmo contexto."""

    def build(order):
        reg, graph, ids = _world("Ana", "Bruno", "Clara")
        for text in order:
            _known_fact(graph, ids["Ana"], [ids["Bruno"]], text)
        others = ("Bruno", "Clara") if order[0] == "a" else ("Clara", "Bruno")
        changes = [_change(ids, "Ana", other, "trusts", 1) for other in others]
        delta = Delta(
            actor_id=ids["Ana"],
            action="age",
            time_index=1,
            target_ids=[ids["Bruno"], ids["Clara"]],
            relational_changes=changes,
        )
        return enrich_context(graph, commit_delta(graph, delta), delta, reg)

    assert build(["a", "b", "c"]) == build(["c", "b", "a"])


def test_unknown_entity_raises_context_error():
    reg, graph, ids = _world("Ana")
    stranger = uuid4()
    graph.add_entity_node(stranger, EntityType.CHARACTER)
    delta = Delta(actor_id=ids["Ana"], action="age", time_index=1, target_ids=[stranger])
    event = commit_delta(graph, delta)
    with pytest.raises(ContextError, match="sem nome"):
        enrich_context(graph, event, delta, reg)


def test_fact_without_text_raises_context_error():
    reg, graph, ids = _world("Ana")
    fact = graph.add_fact_node(content_entities=[])
    graph.add_knowledge_edge(graph.find_agent_node(ids["Ana"]), fact, 0)
    delta = Delta(actor_id=ids["Ana"], action="age", time_index=1, facts_referenced=[fact])
    event = commit_delta(graph, delta)
    with pytest.raises(ContextError, match="sem texto"):
        enrich_context(graph, event, delta, reg)


def test_mismatched_event_id_raises_context_error():
    reg, graph, ids = _world("Ana", "Bruno")
    other = commit_delta(graph, Delta(actor_id=ids["Bruno"], action="age", time_index=1))
    delta = Delta(actor_id=ids["Ana"], action="age", time_index=2)
    commit_delta(graph, delta)
    with pytest.raises(ContextError, match="não corresponde"):
        enrich_context(graph, other, delta, reg)
    with pytest.raises(ContextError, match="não corresponde"):
        enrich_context(graph, uuid4(), delta, reg)


# -- Fidelidade sobre as micro-narrativas ------------------------------


@pytest.mark.parametrize("fixture", load_all(), ids=lambda f: f.id)
def test_context_is_faithful_to_graph_on_every_accepted_event(fixture):
    """Invariantes 2 e 3 sobre todo evento aceito das narrativas: compõe
    sem `ContextError`, e `relations`/`asymmetries` batem com
    `relational_state_at`/`knowledge_at` recalculados à mão."""
    checked = 0
    for index, event in enumerate(fixture.events):
        run = replay(fixture, until=event.label)
        if not run.results[event.label].accepted:
            continue
        graph, delta = run.graph, resolve_delta(fixture, index, run.refs)
        # o registry REAL do bootstrap deste replay; sem dublê
        ctx = enrich_context(graph, run.refs[event.label], delta, run.registry)
        checked += 1

        t = delta.time_index
        active = _active_entities(graph, run.refs[event.label], delta)
        label = {run.refs[name]: name for name in fixture.entities}
        expected_relations = {
            (label[s], label[o], axis, rel)
            for s in active
            for o in active
            if s != o
            for axis, rel in graph.relational_state_at(s, o, t).items()
        }
        assert {
            (r.source, r.target, r.axis, r.relation_type) for r in ctx.relations
        } == expected_relations

        characters = [e for e in active if fixture.entities[label[e]] is EntityType.CHARACTER]
        for asym in ctx.asymmetries:
            for name in asym.aware + asym.unaware:
                assert fixture.entities[name] is EntityType.CHARACTER
            knows = {
                label[c]: {graph.fact_text(f) for f in graph.knowledge_at(c, t)} for c in characters
            }
            assert all(asym.fact in knows[n] for n in asym.aware)
            assert all(asym.fact not in knows[n] for n in asym.unaware)
            assert set(asym.aware) | set(asym.unaware) == set(knows)
    assert checked > 0


# -- Renderização ----------------------------------------------------

UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)
SCHEMA_WORDS = ("witnesses", "actor_id", "facts_", "time_index", "relational_changes", "_id")


def test_minimal_context_renders_only_the_action():
    """Seção vazia não é renderizada — nunca "nenhuma testemunha"."""
    text = EnrichedContext(actor="Ana", action="abre a carta").to_prose_prompt()
    assert text == "Ação de Ana: abre a carta."


def test_non_retroactive_transition_replaces_its_standing_relation():
    ctx = EnrichedContext(
        actor="Ana",
        action="rompe",
        relations=(
            RelationState(source="Ana", target="Bruno", axis=AXIS, relation_type="distrusts"),
            RelationState(source="Bruno", target="Ana", axis=AXIS, relation_type="trusts"),
        ),
        transitions=(
            RelationTransition(
                source="Ana",
                target="Bruno",
                axis=AXIS,
                before="trusts",
                after="distrusts",
                retroactive=False,
            ),
        ),
    )
    text = ctx.to_prose_prompt()
    assert "passa de trusts a distrusts" in text
    assert text.count("distrusts") == 1  # não repete em "Relações vigentes"
    assert "Bruno → Ana" in text  # a direção não alterada continua


def test_retroactive_transition_keeps_standing_relation_and_says_it():
    ctx = EnrichedContext(
        actor="Ana",
        action="descobre",
        relations=(
            RelationState(source="Ana", target="Bruno", axis=AXIS, relation_type="admires"),
        ),
        transitions=(
            RelationTransition(
                source="Ana",
                target="Bruno",
                axis=AXIS,
                before="trusts",
                after="resents",
                retroactive=True,
            ),
        ),
    )
    text = ctx.to_prose_prompt()
    assert "revela-se que, antes, já passara de trusts a resents" in text
    assert "admires" in text


def test_prior_event_and_asymmetry_render_in_portuguese():
    ctx = EnrichedContext(
        actor="Ana",
        action="confronta Bruno",
        causes=(
            PriorEvent(actor="Bruno", action="esconde a carta", edge_type=CausalEdgeType.ENABLES),
        ),
        asymmetries=(
            Asymmetry(fact="a carta está no baú", aware=("Ana", "Clara"), unaware=("Bruno",)),
        ),
    )
    text = ctx.to_prose_prompt()
    assert "Antecedente (o que tornou possível): Bruno — esconde a carta." in text
    assert "- a carta está no baú: sabem Ana e Clara; não sabem Bruno." in text


@pytest.mark.parametrize("fixture", load_all(), ids=lambda f: f.id)
def test_rendered_prompt_never_leaks_ids_or_schema_fields(fixture):
    """Verificado no texto final de todo evento
    aceito: nenhum UUID e nenhum nome de campo do `Delta`."""
    for index, event in enumerate(fixture.events):
        run = replay(fixture, until=event.label)
        if not run.results[event.label].accepted:
            continue
        delta = resolve_delta(fixture, index, run.refs)
        ctx = enrich_context(run.graph, run.refs[event.label], delta, run.registry)
        text = ctx.to_prose_prompt()
        assert not UUID_RE.search(text), text
        assert not any(word in text for word in SCHEMA_WORDS), text


@pytest.mark.parametrize("action", ["abre a carta", "abre a carta.", "abre a carta!  "])
def test_free_text_punctuation_is_not_doubled(action):
    """Ponto final em `action` não vira "carta.." no texto. Vale para
    ação, antecedente e fato da assimetria."""
    ctx = EnrichedContext(
        actor="Ana",
        action=action,
        causes=(PriorEvent(actor="Bruno", action=action, edge_type=CausalEdgeType.CAUSES),),
        asymmetries=(Asymmetry(fact="o baú está vazio.", aware=("Ana",), unaware=("Bruno",)),),
    )
    text = ctx.to_prose_prompt()
    assert "Ação de Ana: abre a carta." in text
    assert "Bruno — abre a carta." in text
    assert "- o baú está vazio: sabem Ana" in text
    assert ".." not in text and "!." not in text and ".:" not in text