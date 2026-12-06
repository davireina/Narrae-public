"""
Testes do analisador descritivo: leitura do log e cegueira
de classe por condição.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_corpus as ac  # noqa: E402

from src.conversion import delta_to_ops  # noqa: E402
from src.invariants import (  # noqa: E402
    INVARIANTS,
    InvariantType,
    check_relational_epistemic_coupling,
)
from src.schemas import EVENT_LABEL  # noqa: E402
from src.validator import commit, dry_run_validate  # noqa: E402
from tests.narrative_fixtures import apply_bootstrap, load_all, resolve_delta  # noqa: E402

COUPLING = InvariantType.RELATIONAL_EPISTEMIC_COUPLING

GEMINI = ROOT / "corpus" / "google_gemini-3.8-flash"


def _outcome(seq, attempt, accepted, invariants=(), construction=None):
    return {"phase": "delta", "type": "delta_outcome", "event_seq": seq, "attempt": attempt,
            "accepted": accepted, "construction_error": construction,
            "violations": [{"invariant": i, "reason": "x"} for i in invariants]}


def _call(phase="delta", failure=None):
    return {"phase": phase, "type": "call", "event_seq": 1, "attempt": 1, "failure": failure}


def _write(path: Path, lines: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    return path


def test_read_log_counts_attempts_by_class_once(tmp_path):
    log = _write(tmp_path / "x.calls.jsonl", [
        _call(), _outcome(1, 1, True),
        _call(), _outcome(2, 1, False, ["epistemic_accessibility", "epistemic_accessibility",
                                        "relational_epistemic_coupling"]),
        _call(), _outcome(2, 2, False, ["causal_acyclic", "epistemic_disclosure_source"]),
        {"phase": "delta", "type": "format_error", "event_seq": 2, "attempt": 3},
        _call(), _outcome(2, 4, True),
        _call(), _outcome(3, 1, False, construction={"op": "AddEvent", "reason": "r"}),
        {"phase": "delta", "type": "fallback", "event_seq": 3, "attempt": 3, "cause": "c"},
        _call(phase="prose", failure="transport:APITimeoutError"),
        _call(phase="prose", failure="empty_prose"),
    ])
    la = ac.read_log(log)
    assert la.events == {1, 2, 3}
    assert la.first_try == {1}
    assert la.rejected_attempts == 3
    assert la.by_class == {"E": 2, "CR": 1}
    assert la.rejections["epistemic_accessibility"] == 1
    assert la.construction_errors == 1 and la.format_errors == 1 and la.fallbacks == 1
    assert la.transport_failures == 1 and la.other_failures == {"empty_prose": 1}


def test_unknown_invariant_name_is_an_error(tmp_path):
    log = _write(tmp_path / "x.calls.jsonl", [_outcome(1, 1, False, ["nao_existe"])])
    with pytest.raises(ValueError):
        ac.read_log(log)


def test_condition_from_id():
    assert [ac.condition_of(f"c07-{s}") for s in ("c1o", "c1i", "c2", "c3")] == list(ac.ORDER)


def test_integrity_is_zero_on_recorded_graphs_and_none_for_c1():
    assert ac.integrity_violations(GEMINI / "c01-c2.json", "C2") == 0
    assert ac.integrity_violations(GEMINI / "c01-c3.json", "C3") == 0
    assert ac.integrity_violations(GEMINI / "c01-c1i.json", "C1i") is None


def test_c2_epistemic_column_is_not_applicable_never_zero():
    rows = {"C2": ac.Row(narratives=1, events=10, first_try=10, integrity=0),
            "C3": ac.Row(narratives=1, events=10, first_try=10, integrity=0)}
    table = ac.render("t", rows, [])
    c2 = next(line for line in table.splitlines() if line.startswith("| C2 "))
    c3 = next(line for line in table.splitlines() if line.startswith("| C3 "))
    assert c2.split(" | ")[6] == "n/a"
    assert c3.split(" | ")[6] == "0"


def test_missing_log_is_refused(tmp_path):
    corpus, logs = tmp_path / "corpus", tmp_path / "logs"
    corpus.mkdir()
    logs.mkdir()
    (corpus / "c01-c3.json").write_text((GEMINI / "c01-c3.json").read_text(encoding="utf-8"),
                                        encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="c01-c3"):
        ac.audit(corpus, logs)


def test_aborted_logs_are_listed_apart(tmp_path):
    corpus, logs = tmp_path / "corpus", tmp_path / "logs"
    corpus.mkdir()
    logs.mkdir()
    _write(logs / "c01-c3.calls.abort1.jsonl", [_call()])
    rows, aborted = ac.audit(corpus, logs)
    assert rows == {} and aborted == ["c01-c3.calls.abort1.jsonl"]


# --- recusas atribuíveis só ao acoplamento --------------------------------

C = "relational_epistemic_coupling"
E = "epistemic_accessibility"


def _fallback(seq):
    return {"phase": "delta", "type": "fallback", "event_seq": seq, "attempt": 4, "cause": "c"}


def test_coupling_refusal_is_only_when_it_is_the_single_invariant(tmp_path):
    """Os três casos: só acoplamento (duas violações, uma tentativa), com
    outro invariante, e recusa sem acoplamento (não entra na lista)."""
    log = _write(tmp_path / "x.calls.jsonl", [
        _outcome(1, 1, False, [C, C]), _outcome(1, 2, True),
        _outcome(2, 1, False, [C, E]), _outcome(2, 2, True),
        _outcome(3, 1, False, [E]), _outcome(3, 2, True),
        _outcome(4, 1, False, construction={"op": "AddEvent", "reason": "r"}),
        _outcome(4, 2, True),
    ])
    la = ac.read_log(log)
    assert la.coupling == [
        ac.CouplingRefusal(1, 1, True, "next"),
        ac.CouplingRefusal(2, 1, False, "next"),
    ]
    assert la.rejected_attempts == 4 and la.construction_errors == 1


def test_coupling_outcome_follows_the_event_to_its_end(tmp_path):
    log = _write(tmp_path / "x.calls.jsonl", [
        # 1: recusada duas vezes, aceita na 3ª: a 1ª recusa é "depois", a 2ª "seguinte"
        _outcome(1, 1, False, [C]), _outcome(1, 2, False, [C]), _outcome(1, 3, True),
        # 2: formato no meio do caminho
        _outcome(2, 1, False, [C]),
        {"phase": "delta", "type": "format_error", "event_seq": 2, "attempt": 2},
        _outcome(2, 3, True),
        # 3: esgota e cai no fallback, cujo delta o validador aceita na tentativa 4
        _outcome(3, 1, False, [C]), _outcome(3, 2, False, [C]), _outcome(3, 3, False, [C]),
        _fallback(3), _outcome(3, 4, True),
        # 4: log interrompido depois da recusa
        _outcome(4, 1, False, [C]),
    ])
    got = {(r.seq, r.attempt): r.outcome for r in ac.read_log(log).coupling}
    assert got == {
        (1, 1): "later", (1, 2): "next",
        (2, 1): "later",
        (3, 1): "fallback", (3, 2): "fallback", (3, 3): "fallback",
        (4, 1): "none",
    }


def test_coupling_section_counts_attempts_and_is_not_applicable_without_the_check():
    c3 = ac.Row(narratives=2, events=20, rejected_attempts=5, construction_errors=1, integrity=0)
    c3.coupling = [
        ("c01-c3", ac.CouplingRefusal(6, 1, True, "next")),
        ("c01-c3", ac.CouplingRefusal(9, 1, True, "fallback")),
        ("c02-c3", ac.CouplingRefusal(3, 1, False, "next")),
    ]
    rows = {"C1i": ac.Row(narratives=2), "C2": ac.Row(narratives=2, integrity=0), "C3": c3}
    text = "\n".join(ac.render_coupling(["C1i", "C2", "C3"], rows))
    assert "- **C1i**: n/a" in text and "- **C2**: n/a" in text
    assert ("- **C3**: 4 tentativa(s) recusada(s) por invariante; **2 só por acoplamento**, "
            "1 com acoplamento e outro, 1 sem acoplamento") in text
    assert "desfecho das 2: aceito na tentativa seguinte 1, fallback 1" in text
    assert "| c02-c3 | 3 | 1 | acoplamento e outro | aceito na tentativa seguinte |" in text


def test_only_c3_runs_the_coupling_check():
    assert [c for c in ac.ORDER if ac.runs_coupling(c)] == ["C3"]


WITHOUT_COUPLING = [c for c in INVARIANTS if c is not check_relational_epistemic_coupling]
FIXTURES = load_all()


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda f: f.id)
def test_dropping_the_check_drops_exactly_its_violations(fixture):
    """
    A equivalência em que a contagem se apoia: sobre o mesmo grafo anterior,
    o veredito sem o acoplamento é o veredito completo menos as violações
    dele. Logo a tentativa recusada só por acoplamento passa sem o check, e
    a recusada também por outro invariante continua recusada.
    """
    boot = apply_bootstrap(fixture)
    graph, refs = boot.graph, dict(boot.refs)
    for index, event in enumerate(fixture.events):
        delta = resolve_delta(fixture, index, refs)
        ops = delta_to_ops(delta)
        full = dry_run_validate(graph, ops)
        ablated = dry_run_validate(graph, ops, WITHOUT_COUPLING)

        rest = sorted(v.invariant for v in full.violations if v.invariant != COUPLING)
        assert sorted(v.invariant for v in ablated.violations) == rest, event.label
        assert ablated.accepted == (not rest), event.label

        if full.accepted:
            created = commit(graph, ops)
            refs[event.label] = created[EVENT_LABEL]
            refs.update({s.id: created[s.id] for s in delta.facts_introduced})


def test_fixtures_have_a_refusal_that_only_the_coupling_makes():
    """Anti-vazio: sem isso o teste acima não exercitaria o caso que conta."""
    refused = [set(e.invariants) for f in FIXTURES
               for e in f.validator_expected.events.values() if not e.accepted]
    assert {COUPLING} in refused
    assert any(COUPLING not in classes for classes in refused)
