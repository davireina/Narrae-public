"""Propagação de conhecimento por testemunho. Função pura:
estes testes olham só a lista de ops devolvida, sem grafo.

O que protegem: destinatários e `time_index`, o ator fora de
`facts_disclosed` (para não mascarar o invariante "quem revela precisa
saber"), o ator em `witnesses` sem aresta repetida, delta sem fatos sem ops,
e determinismo.
"""

from uuid import uuid4

from src.propagation import agent_ref, propagate_knowledge
from src.schemas import Delta, FactSpec
from src.validator import AddAgent, AddKnowledgeEdge, Ref


def _delta(**overrides) -> Delta:
    base = {"actor_id": uuid4(), "action": "age", "time_index": 3}
    base.update(overrides)
    return Delta(**base)


def _edges(ops) -> list[AddKnowledgeEdge]:
    return [op for op in ops if isinstance(op, AddKnowledgeEdge)]


def _agents(ops) -> list[AddAgent]:
    return [op for op in ops if isinstance(op, AddAgent)]


def test_introduced_fact_reaches_actor_and_witnesses_at_event_time():
    actor, w1, w2 = uuid4(), uuid4(), uuid4()
    delta = _delta(
        actor_id=actor,
        witnesses=[w1, w2],
        facts_introduced=[FactSpec(id="f", content="c")],
    )
    edges = _edges(propagate_knowledge(delta))
    assert [e.agent for e in edges] == [Ref(agent_ref(x)) for x in (actor, w1, w2)]
    assert all(e.fact == Ref("f") and e.time_index == 3 for e in edges)


def test_disclosed_fact_never_reaches_the_actor():
    actor, witness, fact = uuid4(), uuid4(), uuid4()
    delta = _delta(actor_id=actor, witnesses=[witness], facts_disclosed=[fact])
    ops = propagate_knowledge(delta)
    edges = _edges(ops)
    assert [(e.agent, e.fact, e.time_index) for e in edges] == [
        (Ref(agent_ref(witness)), fact, 3)
    ]
    assert [a.entity_id for a in _agents(ops)] == [witness]


def test_actor_listed_among_witnesses_gets_one_edge_for_introduced_none_for_disclosed():
    actor, witness, fact = uuid4(), uuid4(), uuid4()
    delta = _delta(
        actor_id=actor,
        witnesses=[witness, actor],
        facts_introduced=[FactSpec(id="f", content="c")],
        facts_disclosed=[fact],
    )
    ops = propagate_knowledge(delta)
    introduced = [e for e in _edges(ops) if e.fact == Ref("f")]
    disclosed = [e for e in _edges(ops) if e.fact == fact]
    assert [e.agent for e in introduced] == [Ref(agent_ref(actor)), Ref(agent_ref(witness))]
    assert [e.agent for e in disclosed] == [Ref(agent_ref(witness))]
    assert [a.entity_id for a in _agents(ops)] == [actor, witness]


def test_delta_without_facts_produces_no_ops():
    delta = _delta(witnesses=[uuid4()])
    assert propagate_knowledge(delta) == []


def test_propagation_is_deterministic():
    actor, w1, w2, fact = uuid4(), uuid4(), uuid4(), uuid4()
    delta = _delta(
        actor_id=actor,
        witnesses=[w1, w2],
        facts_introduced=[FactSpec(id="f", content="c")],
        facts_disclosed=[fact],
    )
    assert propagate_knowledge(delta) == propagate_knowledge(delta)
