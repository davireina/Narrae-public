"""
Seleção de invariantes por configuração de camadas:
`INVARIANT_READS` + `invariants_for` em `src/invariants` e o parâmetro
`invariants` de `dry_run_validate`.

Invariante protegido: o conjunto de C2 (causal + relacional) é exatamente o
de C3 menos tudo o que LÊ a camada epistêmica — inclusive o acoplamento, que
acusa como RELATIONAL e por isso cairia em C2 se a seleção olhasse a
`layer` da `Violation`.
"""

import pytest

from src.conversion import delta_to_ops
from src.graph import LayerType
from src.invariants import (
    INVARIANT_READS,
    INVARIANTS,
    InvariantType,
    check_causal_acyclic,
    check_causal_temporal_order,
    check_relational_axis_consistency,
    check_relational_epistemic_coupling,
    check_relational_has_cause,
    check_relational_temporal_consistency,
    invariants_for,
)
from src.schemas import EVENT_LABEL
from src.validator import commit, dry_run_validate
from tests.narrative_fixtures import apply_bootstrap, load_all, resolve_delta

ALL = frozenset(LayerType)
CAUSAL_RELATIONAL = frozenset({LayerType.CAUSAL, LayerType.RELATIONAL})

C2_TYPES = frozenset(
    {
        InvariantType.CAUSAL_ACYCLIC,
        InvariantType.CAUSAL_TEMPORAL_ORDER,
        InvariantType.RELATIONAL_CHANGE_WITH_CAUSE,
        InvariantType.RELATIONAL_TEMPORAL_ORDER,
        InvariantType.RELATIONAL_AXIS_CONSISTENCY,
    }
)
"""Classes que C2 ainda acusa — segunda fonte, escrita à mão, para conferir a
derivação por `INVARIANT_READS` pelo COMPORTAMENTO nas fixtures."""

FIXTURES = load_all()


def test_every_invariant_declares_the_layers_it_reads():
    assert set(INVARIANT_READS) == set(INVARIANTS)
    assert all(INVARIANT_READS[check] for check in INVARIANTS)


def test_all_layers_select_every_invariant_in_order():
    assert invariants_for(ALL) == tuple(INVARIANTS)


def test_causal_relational_selects_exactly_the_five_non_epistemic_checks():
    assert invariants_for(CAUSAL_RELATIONAL) == (
        check_causal_acyclic,
        check_causal_temporal_order,
        check_relational_has_cause,
        check_relational_temporal_consistency,
        check_relational_axis_consistency,
    )


def test_coupling_is_selected_by_what_it_reads_not_by_the_layer_it_reports():
    """Acusa como RELATIONAL, mas lê o bipartido: fora de C2."""
    assert LayerType.EPISTEMIC in INVARIANT_READS[check_relational_epistemic_coupling]
    assert check_relational_epistemic_coupling not in invariants_for(CAUSAL_RELATIONAL)


def test_fewer_layers_never_select_more_invariants():
    for layers in (frozenset(), frozenset({LayerType.CAUSAL}), CAUSAL_RELATIONAL):
        assert set(invariants_for(layers)) <= set(invariants_for(ALL))
    assert invariants_for(frozenset()) == ()
    assert invariants_for(frozenset({LayerType.CAUSAL})) == (
        check_causal_acyclic,
        check_causal_temporal_order,
    )


def test_dry_run_default_is_the_full_set():
    assert dry_run_validate.__defaults__ == (INVARIANTS,)


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda f: f.id)
def test_c2_verdict_is_c3_verdict_restricted_to_non_epistemic_classes(fixture):
    """
    Sobre o mesmo grafo anterior, cada evento das 9 fixtures recebe em C2
    exatamente as violações de C3 que não são epistêmicas: n03 e2 e as duas
    recusas por acoplamento da n09 passam; as causais (n06) e relacionais
    (n07) continuam recusadas. O grafo segue o caminho de C3 (só o aceito
    em C3 é comitado), para que os dois vereditos olhem o mesmo estado.
    """
    boot = apply_bootstrap(fixture)
    graph, refs = boot.graph, dict(boot.refs)
    c2 = invariants_for(CAUSAL_RELATIONAL)
    for index, event in enumerate(fixture.events):
        delta = resolve_delta(fixture, index, refs)
        ops = delta_to_ops(delta)
        full = dry_run_validate(graph, ops)
        restricted = dry_run_validate(graph, ops, c2)

        # por classe e contagem: o evento recusado ganha UUID novo a cada
        # dry-run, então o `reason` não se repete entre as duas chamadas
        expected = sorted(v.invariant for v in full.violations if v.invariant in C2_TYPES)
        assert sorted(v.invariant for v in restricted.violations) == expected, event.label
        assert restricted.accepted == (not expected), event.label

        if full.accepted:
            created = commit(graph, ops)
            refs[event.label] = created[EVENT_LABEL]
            refs.update({s.id: created[s.id] for s in delta.facts_introduced})


def test_fixtures_exercise_both_sides_of_the_selection():
    """Anti-vazio: há recusa epistêmica que C2 deixa passar e recusa causal/
    relacional que C2 mantém — senão o teste parametrizado provaria pouco."""
    expected = [
        set(e.invariants)
        for f in FIXTURES
        for e in f.validator_expected.events.values()
        if not e.accepted
    ]
    assert any(classes and not (classes & C2_TYPES) for classes in expected)
    assert any(classes & C2_TYPES for classes in expected)
