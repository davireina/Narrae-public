"""Conversão `Delta` -> `ops`. Duas metades: a forma da lista
(ordem, separação de `facts_referenced`, resolução de rótulos, campos
ignorados), sem grafo; e a aplicação de um delta completo pelo mesmo
caminho do loop (`dry_run_validate` -> `commit`), que prova que a ordem
emitida não produz `ConstructionError` e que o grafo resultante tem o que o
delta declara.
"""

from uuid import uuid4

from src.conversion import delta_to_ops
from src.graph import CausalEdgeType, NarraeGraph, RelationAxis
from src.invariants import InvariantType
from src.propagation import agent_ref
from src.registry import EntityType
from src.schemas import EVENT_LABEL, CausalLink, Delta, FactSpec, RelationalChange
from src.validator import (
    AddAgent,
    AddCausalEdge,
    AddEntity,
    AddEvent,
    AddFact,
    AddFactDisclosure,
    AddFactReference,
    AddKnowledgeEdge,
    AddRelationalEdge,
    Ref,
    commit,
    dry_run_validate,
)


def _delta(**overrides) -> Delta:
    base = {"actor_id": uuid4(), "action": "age", "time_index": 2}
    base.update(overrides)
    return Delta(**base)


# -- Forma da lista, sem grafo ---------------------------------------------


def test_minimal_delta_is_a_single_event():
    delta = _delta()
    assert delta_to_ops(delta) == [
        AddEvent(
            actor_id=delta.actor_id,
            time_index=2,
            target_ids=[],
            facts_referenced=[],
            action="age",
            ref=EVENT_LABEL,
        )
    ]


def test_ops_come_in_the_order_the_graph_guards_require():
    witness, old_fact, prior_event = uuid4(), uuid4(), uuid4()
    delta = _delta(
        witnesses=[witness],
        causal_links=[CausalLink(from_event=prior_event)],
        facts_introduced=[FactSpec(id="f", content="c")],
        facts_disclosed=[old_fact],
        facts_referenced=["f"],
        relational_changes=[
            RelationalChange(
                source_id=witness,
                target_id=uuid4(),
                relation_type="allied_with",
                axis=RelationAxis.ALLIANCE,
                time_index=2,
            )
        ],
    )
    kinds = [type(op) for op in delta_to_ops(delta)]
    expected_order = [
        AddEvent,
        AddCausalEdge,
        AddFact,
        AddFactReference,
        AddFactDisclosure,
        AddAgent,
        AddRelationalEdge,
    ]
    first_seen = list(dict.fromkeys(kinds))
    first_seen.remove(AddKnowledgeEdge)
    assert first_seen == expected_order
    assert kinds.index(AddKnowledgeEdge) > kinds.index(AddAgent)
    assert kinds.index(AddKnowledgeEdge) < kinds.index(AddRelationalEdge)


def test_referenced_facts_split_by_whether_they_exist_before_the_event():
    """UUID cabe no `AddEvent`; rótulo local vira `AddFactReference` depois
    do `AddFact`."""
    old_fact = uuid4()
    delta = _delta(
        facts_introduced=[FactSpec(id="f", content="c")],
        facts_referenced=[old_fact, "f"],
    )
    ops = delta_to_ops(delta)
    event = ops[0]
    assert isinstance(event, AddEvent)
    assert event.facts_referenced == [old_fact]

    references = [op for op in ops if isinstance(op, AddFactReference)]
    assert references == [AddFactReference(event=Ref(EVENT_LABEL), fact=Ref("f"))]
    fact_position = next(i for i, op in enumerate(ops) if isinstance(op, AddFact))
    assert ops.index(references[0]) > fact_position


def test_reason_event_label_becomes_ref_and_uuid_passes_through():
    a, b, earlier = uuid4(), uuid4(), uuid4()

    def change(reason):
        return RelationalChange(
            source_id=a,
            target_id=b,
            relation_type="loves",
            axis=RelationAxis.AFFECTION,
            time_index=1,
            reason_event=reason,
        )

    delta = _delta(relational_changes=[change(EVENT_LABEL), change(earlier)])
    edges = [op for op in delta_to_ops(delta) if isinstance(op, AddRelationalEdge)]
    assert [e.reason_event for e in edges] == [Ref(EVENT_LABEL), earlier]


def test_location_is_not_converted():
    """`location_id` fica fora do grafo: mesmo delta com e sem local
    produz as mesmas ops."""
    delta = _delta()
    with_location = delta.model_copy(update={"location_id": uuid4()})
    assert delta_to_ops(with_location) == delta_to_ops(delta)


# -- Aplicação pelo caminho do loop ----------------------------------------


def _world():
    """Ana conhece `f_old` desde t=0; Bruno não. A carta é NON_CHARACTER."""
    ana, bruno, carta = uuid4(), uuid4(), uuid4()
    ops = [
        AddEntity(ana, EntityType.CHARACTER),
        AddEntity(bruno, EntityType.CHARACTER),
        AddEntity(carta, EntityType.NON_CHARACTER),
        AddEvent(actor_id=ana, time_index=0, action="bootstrap", ref="e0"),
        AddFact(content_entities=[carta], introduced_by=Ref("e0"), content="velho", ref="f_old"),
        AddAgent(ana, ref="ana"),
        AddKnowledgeEdge(agent=Ref("ana"), fact=Ref("f_old"), time_index=0),
    ]
    graph = NarraeGraph()
    assert dry_run_validate(graph, ops).accepted
    refs = commit(graph, ops)
    return graph, ana, bruno, carta, refs["e0"], refs["f_old"]


def test_full_delta_applies_without_construction_error_and_lands_in_the_graph():
    graph, ana, bruno, carta, e0, f_old = _world()
    delta = _delta(
        actor_id=ana,
        action="mostra a carta e conta o segredo",
        target_ids=[bruno],
        witnesses=[bruno],
        location_id=uuid4(),
        causal_links=[CausalLink(from_event=e0, edge_type=CausalEdgeType.ENABLES)],
        facts_introduced=[FactSpec(id="f_new", content="novo", about_ids=[carta])],
        facts_disclosed=[f_old],
        facts_referenced=[f_old, "f_new"],
        relational_changes=[
            RelationalChange(
                source_id=bruno,
                target_id=ana,
                relation_type="trusts",
                axis=RelationAxis.AFFECTION,
                time_index=2,
            )
        ],
    )
    ops = delta_to_ops(delta)

    result = dry_run_validate(graph, ops)
    assert result.construction_error is None
    assert result.accepted, result.violations

    refs = commit(graph, ops)
    event, f_new = refs[EVENT_LABEL], refs["f_new"]
    assert graph.action_of(event) == "mostra a carta e conta o segredo"
    assert graph.introducing_event(f_new) == event
    assert graph.facts_disclosed_by(event) == [f_old]
    assert set(graph.facts_referenced_by(event)) == {f_old, f_new}
    assert graph.knowledge_at(bruno, 2) >= {f_old, f_new}
    assert f_new in graph.knowledge_at(ana, 2)
    assert graph.relational_state_at(bruno, ana, 2) == {RelationAxis.AFFECTION: "trusts"}
    assert set(refs) >= {EVENT_LABEL, "f_new", agent_ref(ana), agent_ref(bruno)}


def test_actor_disclosing_what_she_never_knew_is_rejected_through_conversion():
    graph, ana, bruno, *_ = _world()
    stranger_fact = commit(
        graph,
        [
            AddEvent(actor_id=bruno, time_index=1, ref="e1"),
            AddFact(content_entities=[bruno], introduced_by=Ref("e1"), ref="f_bruno"),
        ],
    )["f_bruno"]
    delta = _delta(actor_id=ana, time_index=2, witnesses=[bruno], facts_disclosed=[stranger_fact])
    result = dry_run_validate(graph, delta_to_ops(delta))
    assert {v.invariant for v in result.violations} == {
        InvariantType.EPISTEMIC_DISCLOSURE_SOURCE
    }


def test_unknown_entity_is_a_construction_error_not_a_violation():
    """O conversor não cria entidades: quem não está no grafo é acusado pela
    guarda do `add_*`."""
    graph, *_ = _world()
    result = dry_run_validate(graph, delta_to_ops(_delta(actor_id=uuid4())))
    assert result.construction_error is not None
    assert result.violations == []


# -- basis_facts ------------------------------------------------------


def test_basis_facts_label_becomes_ref_and_uuid_passes_through():
    ana, bruno, old = uuid4(), uuid4(), uuid4()
    delta = _delta(
        actor_id=ana,
        facts_introduced=[FactSpec(id="f_new", content="novo")],
        relational_changes=[
            RelationalChange(
                source_id=ana,
                target_id=bruno,
                relation_type="distrusts",
                axis=RelationAxis.AFFECTION,
                time_index=2,
                basis_facts=[old, "f_new"],
            )
        ],
    )
    (edge,) = [op for op in delta_to_ops(delta) if isinstance(op, AddRelationalEdge)]
    assert edge.basis_facts == (old, Ref("f_new"))


def test_basis_facts_of_this_delta_land_on_the_relational_edge():
    """A ordem emitida resolve o rótulo: o `AddFact` vem antes do
    `AddRelationalEdge`, então a base introduzida no mesmo delta existe."""
    graph, ana, bruno, _carta, _e0, f_old = _world()
    delta = _delta(
        actor_id=bruno,
        witnesses=[ana],
        facts_introduced=[FactSpec(id="f_new", content="novo", about_ids=[ana])],
        relational_changes=[
            RelationalChange(
                source_id=ana,
                target_id=bruno,
                relation_type="distrusts",
                axis=RelationAxis.AFFECTION,
                time_index=2,
                basis_facts=["f_new", f_old],
            )
        ],
    )
    ops = delta_to_ops(delta)
    assert dry_run_validate(graph, ops).construction_error is None

    refs = commit(graph, ops)
    (data,) = graph.graph.get_edge_data(ana, bruno).values()
    assert data["basis_facts"] == (refs["f_new"], f_old)
