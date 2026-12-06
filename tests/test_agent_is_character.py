"""
Gate CHARACTER: só uma entidade CHARACTER pode ocupar o papel de agente epistêmico
(`EPISTEMIC_AGENT_IS_CHARACTER`). Tipo desconhecido é silêncio, não acusação.
"""

from __future__ import annotations

from uuid import uuid4

from src.graph import NarraeGraph
from src.invariants import INVARIANTS, InvariantType
from src.registry import EntityType
from src.validator import AddAgent, AddEntity, dry_run_validate


def test_sword_cannot_become_agent():
    """NON_CHARACTER explicitamente marcado -> violação sólida."""
    g = NarraeGraph()
    sword = uuid4()
    g.add_entity_node(sword, entity_type=EntityType.NON_CHARACTER)

    ops = [AddAgent(entity_id=sword)]
    result = dry_run_validate(g, ops)

    assert not result.accepted
    assert result.construction_error is None
    assert len(result.violations) == 1
    assert result.violations[0].invariant == InvariantType.EPISTEMIC_AGENT_IS_CHARACTER


def test_character_can_become_agent():
    g = NarraeGraph()
    alice = uuid4()
    g.add_entity_node(alice, entity_type=EntityType.CHARACTER)

    ops = [AddAgent(entity_id=alice)]
    result = dry_run_validate(g, ops)

    assert result.accepted
    assert result.violations == []


def test_unknown_entity_type_is_silent_not_accused():
    """entity_type=None (default) -> silêncio por falta de dado, não
    acusação. Cobre o grafo montado sem EntityRegistry."""
    g = NarraeGraph()
    mystery = uuid4()
    g.add_entity_node(mystery)  # sem entity_type

    ops = [AddAgent(entity_id=mystery)]
    result = dry_run_validate(g, ops)

    assert result.accepted
    assert result.violations == []


def test_delta_creates_sword_and_agent_in_same_op_list():
    """O gate também precisa funcionar quando entidade + AgentNode nascem
    no mesmo delta (via Ref), não só sobre grafo pré-existente."""
    g = NarraeGraph()
    sword_id = uuid4()

    ops = [
        AddEntity(entity_id=sword_id, entity_type=EntityType.NON_CHARACTER),
        AddAgent(entity_id=sword_id),
    ]
    result = dry_run_validate(g, ops)

    assert not result.accepted
    assert any(
        v.invariant == InvariantType.EPISTEMIC_AGENT_IS_CHARACTER
        for v in result.violations
    )


def test_gate_is_registered_in_invariants_list():
    from src.invariants import check_epistemic_agent_is_character

    assert check_epistemic_agent_is_character in INVARIANTS
