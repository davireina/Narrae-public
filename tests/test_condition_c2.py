"""
Condição C2 — sem a camada epistêmica, como bloco.

Invariantes protegidos:
    1. os prompts de C3 não mudaram (golden, byte a byte): C2 é derivado,
       nunca o contrário;
    2. os prompts de C2 não têm termo da camada epistêmica;
    3. o schema de C2 é o de C3 menos exatamente os campos epistêmicos, com
       o mesmo título, e todo `DeltaC2`/`BootstrapC2` válido se projeta num
       `Delta`/`Bootstrap` válido já na validação;
    4. a conversão de uma projeção nunca gera op epistêmica — o grafo de C2
       não tem fato nem agente por construção;
    5. o estado e o contexto de prosa de C2 não nomeiam a camada.
"""

import json
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.context import ContextError, compose_world_state, enrich_context
from src.conversion import delta_to_ops
from src.graph import LayerType, NodeKind, RelationAxis
from src.invariants import invariants_for
from src.llm import tool_schema
from src.llm.prompts.bootstrap import BOOTSTRAP_PROMPT
from src.llm.prompts.c2 import (
    BOOTSTRAP_PROMPT_C2,
    DELTA_PROMPT_C2,
    PROSE_PROMPT_C2,
    EpistemicCut,
    derive,
)
from src.llm.prompts.delta import DELTA_PROMPT
from src.llm.prompts.prosa import PROSE_PROMPT
from src.loop import run_bootstrap
from src.registry import EntityType
from src.schemas import (
    BOOTSTRAP_EVENT_LABEL,
    EVENT_LABEL,
    Bootstrap,
    BootstrapC2,
    Delta,
    DeltaC2,
    RelationalChange,
    RelationalChangeC2,
)
from src.validator import (
    AddAgent,
    AddFact,
    AddFactDisclosure,
    AddFactReference,
    AddKnowledgeEdge,
    commit,
    dry_run_validate,
)

GOLDEN = Path(__file__).parent / "fixtures" / "prompts"
C2_LAYERS = frozenset({LayerType.CAUSAL, LayerType.RELATIONAL})
EPISTEMIC_OPS = (AddFact, AddFactReference, AddFactDisclosure, AddAgent, AddKnowledgeEdge)

EPISTEMIC_TERMS = re.compile(
    r"facts_|known_by|witnesses|basis_facts|\bsab(?:e|em|ido|er|ia)\b|conhec|testemunh"
    r"|Fatos estabelecidos|Quem sabe",
    re.IGNORECASE,
)
"""Termos da CAMADA. Ficam de fora, por decisão: "revela" da
transição relacional retroativa (tempo relacional, verificado em C2) e
"fatos" no sentido de "o que aconteceu" e "quem presencia a cena" nas regras
de fidelidade de cena da prosa, que valem igual nas três condições."""


# -- Prompts ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "prompt"),
    [("delta", DELTA_PROMPT), ("bootstrap", BOOTSTRAP_PROMPT), ("prose", PROSE_PROMPT)],
)
def test_c3_prompts_are_unchanged(name, prompt):
    assert prompt == (GOLDEN / f"{name}_c3.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize("prompt", [DELTA_PROMPT_C2, BOOTSTRAP_PROMPT_C2, PROSE_PROMPT_C2])
def test_c2_prompts_have_no_epistemic_term(prompt):
    assert EPISTEMIC_TERMS.findall(prompt) == []


@pytest.mark.parametrize("prompt", [DELTA_PROMPT, BOOTSTRAP_PROMPT, PROSE_PROMPT])
def test_the_epistemic_term_list_does_catch_c3(prompt):
    """Anti-vazio: a mesma lista acha a camada nos prompts de C3."""
    assert EPISTEMIC_TERMS.findall(prompt)


@pytest.mark.parametrize(
    ("c3", "c2"),
    [(DELTA_PROMPT, DELTA_PROMPT_C2), (BOOTSTRAP_PROMPT, BOOTSTRAP_PROMPT_C2),
     (PROSE_PROMPT, PROSE_PROMPT_C2)],
)
def test_c2_keeps_the_placeholders_of_c3(c3, c2):
    placeholders = re.compile(r"\{(\w+)\}")
    assert placeholders.findall(c2) == placeholders.findall(c3)


def _fields(model) -> set[str]:
    return set(model.model_fields)


def test_delta_c2_prompt_teaches_every_c2_field_and_no_other():
    for field in _fields(DeltaC2) | _fields(RelationalChangeC2):
        assert f"`{field}`" in DELTA_PROMPT_C2, field
    for field in (_fields(Delta) | _fields(RelationalChange)) - (
        _fields(DeltaC2) | _fields(RelationalChangeC2)
    ):
        assert f"`{field}`" not in DELTA_PROMPT_C2, field


def test_bootstrap_c2_prompt_teaches_every_c2_field_and_no_other():
    for field in _fields(BootstrapC2):
        assert f"`{field}`" in BOOTSTRAP_PROMPT_C2, field
    assert "`facts`" not in BOOTSTRAP_PROMPT_C2


def test_prose_c2_rules_are_numbered_one_to_four():
    numbers = re.findall(r"^(\d+)\. ", PROSE_PROMPT_C2, flags=re.MULTILINE)
    assert numbers == ["1", "2", "3", "4"]


def test_prose_c2_keeps_the_style_of_c3():
    """O estilo vale igual nas condições: o trecho entre o intro e
    as regras de fidelidade é idêntico."""

    def style(prompt: str) -> str:
        return prompt[prompt.index("Escreva uma unidade") : prompt.index("Fidelidade")]

    assert style(PROSE_PROMPT_C2) == style(PROSE_PROMPT)
    assert "discurso direto, com travessão" in PROSE_PROMPT_C2


@pytest.mark.parametrize("text", ["abc", "a a"])
def test_derive_refuses_a_cut_that_does_not_match_exactly_once(text):
    with pytest.raises(ValueError, match="corte de C2"):
        derive(text, (EpistemicCut("a", "b"),) if text == "a a" else (EpistemicCut("z", ""),))


# -- Schemas e projeção -------------------------------------------------------

EPISTEMIC_DELTA_FIELDS = {"witnesses", "facts_introduced", "facts_disclosed", "facts_referenced"}


def test_c2_schemas_are_c3_minus_exactly_the_epistemic_fields():
    assert _fields(Delta) - _fields(DeltaC2) == EPISTEMIC_DELTA_FIELDS
    assert _fields(DeltaC2) <= _fields(Delta)
    assert _fields(RelationalChange) - _fields(RelationalChangeC2) == {"basis_facts"}
    assert _fields(Bootstrap) - _fields(BootstrapC2) == {"facts"}
    assert _fields(BootstrapC2) <= _fields(Bootstrap)


@pytest.mark.parametrize(("c2", "title"), [(DeltaC2, "Delta"), (BootstrapC2, "Bootstrap")])
def test_c2_tool_schema_has_the_c3_title_and_no_epistemic_name(c2, title):
    schema = tool_schema(c2)
    assert schema["title"] == title
    assert not re.search(r"fact|witness|known|basis", json.dumps(schema))


def _world():
    boot = BootstrapC2.model_validate(
        {
            "entities": [
                {"name": "Marta", "entity_type": "character"},
                {"name": "Caio", "entity_type": "character"},
                {"name": "o cofre", "entity_type": "non_character"},
            ],
            "relations": [
                {"source": "Marta", "target": "Caio", "relation_type": "trusts",
                 "axis": "affection"}
            ],
        }
    )
    return run_bootstrap(boot.to_bootstrap())


def _delta(world, **over) -> DeltaC2:
    marta = world.registry.get_by_name("Marta").id
    caio = world.registry.get_by_name("Caio").id
    raw = {
        "actor_id": str(marta),
        "action": "Marta acusa Caio de ter aberto o cofre",
        "target_ids": [str(caio)],
        "time_index": 1,
        "relational_changes": [
            {"source_id": str(marta), "target_id": str(caio), "relation_type": "distrusts",
             "axis": "affection", "time_index": 1}
        ],
    } | over
    return DeltaC2.model_validate_json(json.dumps(raw))


def test_projection_has_empty_epistemic_lists_and_same_rest():
    world = _world()
    c2 = _delta(world)
    delta = c2.to_delta()
    assert all(getattr(delta, f) == [] for f in EPISTEMIC_DELTA_FIELDS)
    assert delta.relational_changes[0].basis_facts == []
    assert delta.actor_id == c2.actor_id and delta.action == c2.action
    assert delta.relational_changes[0].axis == RelationAxis.AFFECTION


def test_projection_error_surfaces_as_validation_error_of_c2():
    """`reason_event` que não é UUID nem `EVENT_LABEL` é erro do `Delta`; em C2
    aparece na validação do `DeltaC2` — o defeito de formato."""
    world = _world()
    with pytest.raises(ValidationError):
        _delta(
            world,
            relational_changes=[
                {"source_id": str(world.registry.get_by_name("Marta").id),
                 "target_id": str(world.registry.get_by_name("Caio").id),
                 "relation_type": "distrusts", "axis": "affection", "time_index": 1,
                 "reason_event": "f_qualquer"}
            ],
        )


def test_bootstrap_c2_projection_error_is_a_validation_error():
    with pytest.raises(ValidationError):
        BootstrapC2.model_validate(
            {"entities": [{"name": "Marta", "entity_type": "character"}],
             "relations": [{"source": "Marta", "target": "Ninguém",
                            "relation_type": "trusts", "axis": "affection"}]}
        )


def test_c2_bootstrap_and_delta_leave_the_graph_without_epistemic_nodes():
    world = _world()
    delta = _delta(world).to_delta()
    ops = delta_to_ops(delta)
    assert not [op for op in ops if isinstance(op, EPISTEMIC_OPS)]

    result = dry_run_validate(world.graph, ops, invariants_for(C2_LAYERS))
    assert result.accepted, result.violations
    commit(world.graph, ops)
    kinds = {data["kind"] for _, data in world.graph.graph.nodes(data=True)}
    assert NodeKind.FACT not in kinds and NodeKind.AGENT not in kinds


# -- Estado e contexto de prosa -----------------------------------------------


def test_c2_state_omits_the_facts_section():
    world = _world()
    state = compose_world_state(world.graph, world.registry, world.refs[BOOTSTRAP_EVENT_LABEL])
    text = state.to_delta_prompt(facts=False)
    assert EPISTEMIC_TERMS.findall(text) == []
    assert "Fatos" not in text
    assert "Fatos estabelecidos" in state.to_delta_prompt()  # C3 inalterado
    assert text == state.to_delta_prompt().replace(
        "Fatos estabelecidos e quem os conhece:\n- (nenhum)\n", ""
    )


def test_state_with_facts_cannot_be_rendered_as_c2():
    boot = Bootstrap.model_validate(
        {"entities": [{"name": "Marta", "entity_type": "character"}],
         "facts": [{"id": "f", "content": "o cofre está vazio", "known_by": ["Marta"]}]}
    )
    world = run_bootstrap(boot)
    state = compose_world_state(world.graph, world.registry, world.refs[BOOTSTRAP_EVENT_LABEL])
    with pytest.raises(ContextError):
        state.to_delta_prompt(facts=False)


def test_c2_prose_context_names_no_epistemic_section():
    world = _world()
    delta = _delta(world).to_delta()
    event = commit(world.graph, delta_to_ops(delta))[EVENT_LABEL]
    text = enrich_context(world.graph, event, delta, world.registry).to_prose_prompt()
    assert "Marta" in text and "Mudanças de relação" in text
    for header in ("Quem sabe", "conhecido", "revelado", "já sabia", "Presenciam"):
        assert header not in text


def test_c2_world_has_registry_types_as_declared():
    world = _world()
    assert world.registry.get_by_name("o cofre").entity_type == EntityType.NON_CHARACTER
