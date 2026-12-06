"""Invariante "quem revela precisa saber": EVENT_DISCLOSES_FACT,
`AddFactDisclosure` e `check_epistemic_disclosure_source`.

O que protegem: acessibilidade com `<=` (mesmo critério do invariante
irmão), as três formas de violação, a separação entre `Violation` e o erro
de construção, e — o ponto que justifica a regra de destinatários da
propagação — que rodar a propagação NÃO mascara o ator que revela o que
nunca soube.
"""

from uuid import UUID, uuid4

import pytest

from src.graph import NarraeGraph
from src.invariants import InvariantType
from src.propagation import propagate_knowledge
from src.registry import EntityType
from src.schemas import EVENT_LABEL, Delta
from src.validator import (
    AddAgent,
    AddEntity,
    AddEvent,
    AddFact,
    AddFactDisclosure,
    AddKnowledgeEdge,
    Ref,
    commit,
    dry_run_validate,
)

DISCLOSURE = InvariantType.EPISTEMIC_DISCLOSURE_SOURCE
REVEAL_TIME = 3


def _graph_with_fact(*, actor_knows_at: int | None, actor_is_agent: bool = True):
    """Grafo com ator, testemunha e um fato `f` já existente. O ator conhece
    `f` desde `actor_knows_at` (ou nunca, se `None`)."""
    actor, witness = uuid4(), uuid4()
    ops = [
        AddEntity(actor, EntityType.CHARACTER),
        AddEntity(witness, EntityType.CHARACTER),
        AddEvent(actor_id=actor, time_index=0, action="bootstrap", ref="e0"),
        AddFact(content_entities=[witness], introduced_by=Ref("e0"), ref="f"),
    ]
    if actor_is_agent:
        ops.append(AddAgent(actor, ref="agent"))
    if actor_knows_at is not None:
        ops.append(AddKnowledgeEdge(agent=Ref("agent"), fact=Ref("f"), time_index=actor_knows_at))
    graph = NarraeGraph()
    assert dry_run_validate(graph, ops).accepted
    refs = commit(graph, ops)
    return graph, actor, witness, refs["f"]


def _reveal_ops(actor: UUID, fact: UUID) -> list:
    return [
        AddEvent(actor_id=actor, time_index=REVEAL_TIME, ref=EVENT_LABEL),
        AddFactDisclosure(event=Ref(EVENT_LABEL), fact=fact),
    ]


def _invariants(result) -> set[InvariantType]:
    return {v.invariant for v in result.violations}


def test_actor_who_knew_the_fact_may_disclose_it():
    graph, actor, _, fact = _graph_with_fact(actor_knows_at=1)
    assert dry_run_validate(graph, _reveal_ops(actor, fact)).accepted


def test_actor_who_never_knew_the_fact_is_rejected():
    graph, actor, _, fact = _graph_with_fact(actor_knows_at=None)
    result = dry_run_validate(graph, _reveal_ops(actor, fact))
    assert not result.accepted
    assert _invariants(result) == {DISCLOSURE}


def test_actor_who_learned_it_at_the_same_time_may_disclose():
    """`<=`, como no invariante irmão: quem soube em t pode revelar em t."""
    graph, actor, _, fact = _graph_with_fact(actor_knows_at=REVEAL_TIME)
    assert dry_run_validate(graph, _reveal_ops(actor, fact)).accepted


def test_actor_who_learned_it_only_later_in_story_time_is_rejected():
    graph, actor, _, fact = _graph_with_fact(actor_knows_at=REVEAL_TIME + 1)
    result = dry_run_validate(graph, _reveal_ops(actor, fact))
    assert _invariants(result) == {DISCLOSURE}


def test_actor_without_agent_node_is_rejected():
    graph, actor, _, fact = _graph_with_fact(actor_knows_at=None, actor_is_agent=False)
    result = dry_run_validate(graph, _reveal_ops(actor, fact))
    assert _invariants(result) == {DISCLOSURE}


def test_disclosing_does_not_trip_the_accessibility_invariant():
    """Revelar não é referenciar: a violação é só a de revelação."""
    graph, actor, _, fact = _graph_with_fact(actor_knows_at=None)
    result = dry_run_validate(graph, _reveal_ops(actor, fact))
    assert InvariantType.EPISTEMIC_ACCESSIBILITY not in _invariants(result)


def test_disclosing_a_non_fact_is_a_construction_error_not_a_violation():
    graph, actor, witness, _ = _graph_with_fact(actor_knows_at=1)
    result = dry_run_validate(graph, _reveal_ops(actor, witness))
    assert not result.accepted
    assert result.violations == []
    assert result.construction_error is not None


@pytest.mark.parametrize("actor_knows_at, accepted", [(1, True), (None, False)])
def test_propagation_does_not_mask_a_disclosure_by_someone_who_never_knew(
    actor_knows_at, accepted
):
    """O ponto da regra de destinatários: a propagação dá a aresta às
    testemunhas, não ao ator. Se desse ao ator, o caso `None` seria aceito."""
    graph, actor, witness, fact = _graph_with_fact(actor_knows_at=actor_knows_at)
    delta = Delta(
        actor_id=actor,
        action="revela",
        time_index=REVEAL_TIME,
        witnesses=[witness],
        facts_disclosed=[fact],
    )
    ops = [*_reveal_ops(actor, fact), *propagate_knowledge(delta)]

    result = dry_run_validate(graph, ops)
    assert result.accepted is accepted
    if accepted:
        commit(graph, ops)
        assert fact in graph.knowledge_at(witness, REVEAL_TIME)
    else:
        assert _invariants(result) == {DISCLOSURE}
