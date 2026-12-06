"""Testes do validador dry-run: aplicação de operações sobre cópia do
grafo, resolução de `Ref`, ConstructionError vs. Violation, imutabilidade
do grafo original.

Não recobre os invariantes em si (isso é `test_invariants.py`) — só
o wiring do validador: dispatch, cópia, resolução de referência, e a
separação entre erro de integridade referencial e violação de domínio.
"""

from uuid import uuid4

import pytest

from src.graph import CausalEdgeType, NarraeGraph, RelationAxis
from src.invariants import InvariantType
from src.validator import (
    AddAgent,
    AddCausalEdge,
    AddEntity,
    AddEvent,
    AddFact,
    AddFactReference,
    AddKnowledgeEdge,
    AddRelationalEdge,
    Ref,
    commit,
    dry_run_validate,
)


@pytest.fixture
def graph_with_two_entities() -> tuple[NarraeGraph, object, object]:
    g = NarraeGraph()
    alice, bob = uuid4(), uuid4()
    g.add_entity_node(alice)
    g.add_entity_node(bob)
    return g, alice, bob


class TestHappyPath:
    def test_accepts_valid_delta_and_resolves_refs_across_ops(
        self, graph_with_two_entities
    ):
        g, alice, bob = graph_with_two_entities
        prior_event = g.add_event_node(actor_id=alice, time_index=0)

        ops = [
            AddEvent(actor_id=alice, time_index=1, target_ids=[bob], ref="ev"),
            AddFact(content_entities=[bob], introduced_by=Ref("ev"), ref="fact"),
            AddCausalEdge(
                source=prior_event, target=Ref("ev"), edge_type=CausalEdgeType.CAUSES
            ),
            AddRelationalEdge(
                source=alice,
                target=bob,
                relation_type="betrayed",
                axis=RelationAxis.ALLIANCE,
                reason_event=Ref("ev"),
                time_index=1,
            ),
            AddAgent(entity_id=bob, ref="agent_bob"),
            AddKnowledgeEdge(agent=Ref("agent_bob"), fact=Ref("fact"), time_index=1),
        ]

        result = dry_run_validate(g, ops)

        assert result.accepted
        assert result.violations == []
        assert result.construction_error is None

    def test_does_not_mutate_original_graph(self, graph_with_two_entities):
        g, alice, bob = graph_with_two_entities
        node_count_before = len(g.graph.nodes)

        ops = [AddEvent(actor_id=alice, time_index=1, target_ids=[bob])]
        dry_run_validate(g, ops)

        assert len(g.graph.nodes) == node_count_before

    def test_add_entity_op_is_idempotent_via_underlying_graph(
        self, graph_with_two_entities
    ):
        g, alice, _bob = graph_with_two_entities
        result = dry_run_validate(g, [AddEntity(entity_id=alice)])
        assert result.accepted


class TestConstructionError:
    def test_missing_entity_is_construction_error_not_violation(self):
        g = NarraeGraph()
        ghost = uuid4()

        result = dry_run_validate(g, [AddEvent(actor_id=ghost, time_index=0)])

        assert not result.accepted
        assert result.violations == []
        assert result.construction_error is not None
        assert result.construction_error.reason  # mensagem do ValueError original

    def test_unresolved_ref_is_construction_error(self, graph_with_two_entities):
        g, alice, _bob = graph_with_two_entities
        ops = [
            AddEvent(actor_id=alice, time_index=0),  # sem ref= — não fica resolvível
            AddCausalEdge(
                source=Ref("nao_existe"),
                target=Ref("nao_existe"),
                edge_type=CausalEdgeType.CAUSES,
            ),
        ]

        result = dry_run_validate(g, ops)

        assert not result.accepted
        assert result.construction_error is not None
        assert "unresolved ref" in result.construction_error.reason

    def test_wrong_application_order_is_construction_error(
        self, graph_with_two_entities
    ):
        """Ordem de dependência violada (evento antes da entidade que o
        referencia existir) deve ser rejeitada como erro de construção —
        o validador não reordena por conta própria."""
        g = NarraeGraph()
        floating_actor = uuid4()  # nunca recebe AddEntity antes do AddEvent

        result = dry_run_validate(
            g, [AddEvent(actor_id=floating_actor, time_index=0)]
        )

        assert not result.accepted
        assert result.construction_error is not None

    def test_construction_error_stops_before_running_invariants(
        self, graph_with_two_entities
    ):
        """Uma lista com erro de construção na primeira op não deve
        produzir violations — INVARIANTS não roda sobre estado parcial."""
        g, alice, _bob = graph_with_two_entities
        ops = [
            AddCausalEdge(
                source=uuid4(), target=uuid4(), edge_type=CausalEdgeType.CAUSES
            ),
        ]

        result = dry_run_validate(g, ops)

        assert result.violations == []
        assert result.construction_error is not None


class TestInvariantViolation:
    def test_causal_cycle_is_rejected_as_violation_not_construction_error(
        self, graph_with_two_entities
    ):
        g, alice, _bob = graph_with_two_entities
        e1 = g.add_event_node(actor_id=alice, time_index=0)
        e2 = g.add_event_node(actor_id=alice, time_index=1)

        ops = [
            AddCausalEdge(source=e1, target=e2, edge_type=CausalEdgeType.CAUSES),
            AddCausalEdge(source=e2, target=e1, edge_type=CausalEdgeType.CAUSES),
        ]

        result = dry_run_validate(g, ops)

        assert not result.accepted
        assert result.construction_error is None
        assert len(result.violations) >= 1

class TestFactReferenceSameDelta:
    """Reação imediata: o evento referencia um fato que ele
    mesmo introduz. A aresta de conhecimento é posta à mão porque a
    propagação por testemunho está fora do validador (`src/propagation`)."""

    def _ops(self, alice, *, actor_knows: bool):
        ops = [
            AddEvent(actor_id=alice, time_index=1, action="abre a carta", ref="ev"),
            AddFact(
                content_entities=[alice],
                introduced_by=Ref("ev"),
                content="a carta é de Bruno",
                ref="f",
            ),
            AddFactReference(event=Ref("ev"), fact=Ref("f")),
        ]
        if actor_knows:
            ops += [
                AddAgent(entity_id=alice, ref="ag"),
                AddKnowledgeEdge(agent=Ref("ag"), fact=Ref("f"), time_index=1),
            ]
        return ops

    def test_same_time_index_reaction_is_accepted(self, graph_with_two_entities):
        g, alice, _bob = graph_with_two_entities

        result = dry_run_validate(g, self._ops(alice, actor_knows=True))

        assert result.accepted

    def test_without_knowledge_edge_is_epistemic_violation(self, graph_with_two_entities):
        g, alice, _bob = graph_with_two_entities

        result = dry_run_validate(g, self._ops(alice, actor_knows=False))

        assert not result.accepted
        assert result.construction_error is None
        assert {v.invariant for v in result.violations} == {InvariantType.EPISTEMIC_ACCESSIBILITY}

    def test_commit_stores_action_content_and_reference(self, graph_with_two_entities):
        g, alice, _bob = graph_with_two_entities

        refs = commit(g, self._ops(alice, actor_knows=True))

        assert g.action_of(refs["ev"]) == "abre a carta"
        assert g.fact_text(refs["f"]) == "a carta é de Bruno"
        assert g.facts_referenced_by(refs["ev"]) == [refs["f"]]