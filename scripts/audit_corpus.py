"""Analisador descritivo do corpus: o que o validador fez durante a geração, lido
dos logs de chamada, mais a conferência de integridade dos grafos gravados.

    python scripts/audit_corpus.py corpus/google_gemini-3.8-flash \\
        corpus/logs/google_gemini-3.8-flash --out corpus/auditoria/google_gemini-3.8-flash.md

Por condição: eventos, eventos aceitos de primeira, tentativas recusadas por
invariante (uma tentativa conta uma vez por invariante), erros de construção,
de formato e de referência, fallbacks e falhas de transporte. Logs `.abortN`
(rodadas refeitas) são contados à parte.

Invariantes protegidos:
- Só lê o que foi gravado (narrativa e log); não toca juiz nem anotação.
- Integridade: os invariantes da PRÓPRIA condição sobre o grafo gravado de C2/C3
  dão zero por construção; não zero faz o script sair com erro e nunca conta
  como incoerência. C1 não tem grafo: "n/a".
- Em C2 não há recusa epistêmica (a camada não roda): a coluna é "n/a", nunca 0.
- Fallback não é violação: entra como contagem própria.
- Acoplamento: contado pelas tentativas de C3 recusadas SÓ por ele, lidas do
  veredito gravado, sem reaplicar o delta. Como o validador junta as violações
  de todos os checks, a tentativa com conjunto {acoplamento} passaria sem o
  check (equivalência pinada em `test_audit_corpus.py`). Em C1 e C2: "n/a".

Não testa H1/H2 (saem da anotação).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.invariants import InvariantType, check_relational_epistemic_coupling  # noqa: E402
from src.loop import CONDITIONS  # noqa: E402
from src.runlog import read_narrative  # noqa: E402

CONDITION_OF_SUFFIX = {"c1o": "C1o", "c1i": "C1i", "c2": "C2", "c3": "C3"}
ORDER = ("C1o", "C1i", "C2", "C3")
EPISTEMIC = frozenset({
    InvariantType.EPISTEMIC_ACCESSIBILITY,
    InvariantType.EPISTEMIC_AGENT_IS_CHARACTER,
    InvariantType.EPISTEMIC_DISCLOSURE_SOURCE,
    InvariantType.RELATIONAL_EPISTEMIC_COUPLING,
})
"""Invariantes que só existem com a camada epistêmica (o acoplamento lê o
bipartido): as recusas que C2 não pode ter."""
COUPLING = InvariantType.RELATIONAL_EPISTEMIC_COUPLING
OUTCOMES = {
    "next": "aceito na tentativa seguinte",
    "later": "aceito depois de outra falha",
    "fallback": "fallback",
    "none": "sem desfecho no log",
}
ABORT = re.compile(r"\.calls\.abort\d+\.jsonl$")


@dataclass(frozen=True)
class CouplingRefusal:
    """Uma tentativa recusada em que o acoplamento acusou."""

    seq: int
    attempt: int
    only: bool
    """`True`: o acoplamento foi o único invariante violado, então a
    tentativa passaria sem o check; `False`: havia outro."""
    outcome: str
    """Chave de `OUTCOMES`: o que o evento virou depois desta recusa."""


@dataclass
class LogAudit:
    """O que um log de chamadas registra da fase delta (e das falhas)."""

    events: set[int] = field(default_factory=set)
    first_try: set[int] = field(default_factory=set)
    rejections: Counter = field(default_factory=Counter)
    """invariante → nº de tentativas recusadas em que apareceu."""
    by_class: Counter = field(default_factory=Counter)
    """"E" / "CR" → nº de tentativas recusadas com ao menos um invariante da
    classe (uma tentativa com os dois conta nas duas)."""
    rejected_attempts: int = 0
    construction_errors: int = 0
    format_errors: int = 0
    reference_errors: int = 0
    fallbacks: int = 0
    transport_failures: int = 0
    other_failures: Counter = field(default_factory=Counter)
    calls: int = 0
    coupling: list[CouplingRefusal] = field(default_factory=list)
    """Tentativas recusadas com violação de acoplamento, em ordem do log."""


def _outcome(attempt: int, accepted: int | None, fell_back: bool) -> str:
    """Fallback antes de aceito: o evento de espera também é aceito pelo
    validador (tentativa 4), e isso não é o modelo corrigindo."""
    if fell_back:
        return "fallback"
    if accepted is None:
        return "none"
    return "next" if accepted == attempt + 1 else "later"


def read_log(path: Path) -> LogAudit:
    audit = LogAudit()
    accepted_at: dict[int, int] = {}
    fell_back: set[int] = set()
    coupled: list[tuple[int, int, bool]] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = json.loads(raw)
        kind = line["type"]
        if kind == "call":
            audit.calls += 1
            failure = line.get("failure")
            if failure and failure.startswith("transport:"):
                audit.transport_failures += 1
            elif failure:
                audit.other_failures[failure] += 1
            continue
        if line.get("phase") != "delta":
            continue
        seq = line["event_seq"]
        audit.events.add(seq)
        if kind == "delta_outcome":
            if line["accepted"]:
                accepted_at[seq] = line["attempt"]
            elif line["construction_error"]:
                audit.rejected_attempts += 1
                audit.construction_errors += 1
            else:
                audit.rejected_attempts += 1
                names = {InvariantType(v["invariant"]) for v in line["violations"]}
                for name in names:
                    audit.rejections[name.value] += 1
                if names & EPISTEMIC:
                    audit.by_class["E"] += 1
                if names - EPISTEMIC:
                    audit.by_class["CR"] += 1
                if COUPLING in names:
                    coupled.append((seq, line["attempt"], names == {COUPLING}))
        elif kind == "format_error":
            audit.format_errors += 1
        elif kind == "reference_error":
            audit.reference_errors += 1
        elif kind == "fallback":
            audit.fallbacks += 1
            fell_back.add(seq)
    audit.coupling = [
        CouplingRefusal(seq, attempt, only,
                        _outcome(attempt, accepted_at.get(seq), seq in fell_back))
        for seq, attempt, only in coupled
    ]
    audit.first_try = {seq for seq, attempt in accepted_at.items() if attempt == 1}
    return audit


def integrity_violations(narrative: Path, condition: str) -> int | None:
    """Violações dos invariantes da condição no grafo gravado (C2/C3);
    `None` para C1, que não tem grafo."""
    if condition not in CONDITIONS:
        return None
    graph = read_narrative(narrative).graph
    return sum(len(check(graph)) for check in CONDITIONS[condition].invariants)


@dataclass
class Row:
    narratives: int = 0
    events: int = 0
    first_try: int = 0
    rejected_attempts: int = 0
    rejections: Counter = field(default_factory=Counter)
    by_class: Counter = field(default_factory=Counter)
    construction_errors: int = 0
    format_errors: int = 0
    reference_errors: int = 0
    fallbacks: int = 0
    transport_failures: int = 0
    other_failures: Counter = field(default_factory=Counter)
    narratives_with_rejection: int = 0
    integrity: int | None = None
    coupling: list[tuple[str, CouplingRefusal]] = field(default_factory=list)
    """(narrativa, recusa) de toda tentativa em que o acoplamento acusou."""


def condition_of(narrative_id: str) -> str:
    return CONDITION_OF_SUFFIX[narrative_id.rsplit("-", 1)[1]]


def audit(corpus_dir: Path, log_dir: Path) -> tuple[dict[str, Row], list[str]]:
    rows: dict[str, Row] = {}
    aborted = sorted(p.name for p in log_dir.glob("*.jsonl") if ABORT.search(p.name))
    for narrative in sorted(corpus_dir.glob("*.json")):
        nid = narrative.stem
        if nid == "manifest" or "-" not in nid:
            continue
        cond = condition_of(nid)
        log = log_dir / f"{nid}.calls.jsonl"
        if not log.exists():
            raise FileNotFoundError(f"sem log para {nid}: {log}")
        la = read_log(log)
        row = rows.setdefault(cond, Row())
        row.narratives += 1
        row.events += len(la.events)
        row.first_try += len(la.first_try)
        row.rejected_attempts += la.rejected_attempts
        row.rejections.update(la.rejections)
        row.by_class.update(la.by_class)
        row.construction_errors += la.construction_errors
        row.format_errors += la.format_errors
        row.reference_errors += la.reference_errors
        row.fallbacks += la.fallbacks
        row.transport_failures += la.transport_failures
        row.other_failures.update(la.other_failures)
        row.narratives_with_rejection += bool(la.rejections)
        row.coupling += [(nid, refusal) for refusal in la.coupling]
        found = integrity_violations(narrative, cond)
        if found is not None:
            row.integrity = (row.integrity or 0) + found
    return rows, aborted


def _cell(cond: str, value: int, *, epistemic: bool = False) -> str:
    if cond in ("C1o", "C1i"):
        return "n/a"
    if epistemic and cond == "C2":
        return "n/a"
    return str(value)


def runs_coupling(cond: str) -> bool:
    """O acoplamento está entre os invariantes da condição?"""
    return cond in CONDITIONS and check_relational_epistemic_coupling in CONDITIONS[cond].invariants


def render_coupling(conds: list[str], rows: dict[str, Row]) -> list[str]:
    lines = ["", "## Acoplamento: recusas atribuíveis só a ele", "",
             "Tentativa recusada só por acoplamento = passaria sem esse check; com "
             "acoplamento e outro invariante = recusada de qualquer modo. Erro de "
             "construção fica fora (os invariantes nem rodam).", ""]
    for c in conds:
        if not runs_coupling(c):
            lines.append(f"- **{c}**: n/a (o check não roda nesta condição)")
            continue
        r = rows[c]
        by_invariant = r.rejected_attempts - r.construction_errors
        only = [(nid, x) for nid, x in r.coupling if x.only]
        mixed = len(r.coupling) - len(only)
        lines.append(
            f"- **{c}**: {by_invariant} tentativa(s) recusada(s) por invariante; "
            f"**{len(only)} só por acoplamento**, {mixed} com acoplamento e outro, "
            f"{by_invariant - len(r.coupling)} sem acoplamento")
        outcomes = Counter(x.outcome for _, x in only)
        if outcomes:
            detail = ", ".join(f"{OUTCOMES[k]} {outcomes[k]}" for k in OUTCOMES if outcomes[k])
            lines.append(f"  - desfecho das {len(only)}: {detail}")
        if r.coupling:
            lines += ["", "| narrativa | evento | tentativa | invariantes | desfecho |",
                      "|---|---|---|---|---|"]
            lines += [f"| {nid} | {x.seq} | {x.attempt} | "
                      f"{'só acoplamento' if x.only else 'acoplamento e outro'} | "
                      f"{OUTCOMES[x.outcome]} |" for nid, x in r.coupling]
            lines.append("")
    return lines


def render(title: str, rows: dict[str, Row], aborted: list[str]) -> str:
    conds = [c for c in ORDER if c in rows]
    head = ["condição", "narrativas", "eventos", "aceitos de 1ª", "tentativas recusadas",
            "recusa C/R", "recusa E", "erro de construção", "erro de formato", "erro de referência",
            "fallback", "transporte", "integridade"]
    lines = [f"# {title}", "", "| " + " | ".join(head) + " |",
             "|" + "---|" * len(head)]
    for c in conds:
        r = rows[c]
        cr, ep = r.by_class["CR"], r.by_class["E"]
        lines.append("| " + " | ".join([
            c, str(r.narratives), _cell(c, r.events), _cell(c, r.first_try),
            _cell(c, r.rejected_attempts), _cell(c, cr), _cell(c, ep, epistemic=True),
            _cell(c, r.construction_errors), _cell(c, r.format_errors),
            _cell(c, r.reference_errors), _cell(c, r.fallbacks), str(r.transport_failures),
            "n/a" if r.integrity is None else str(r.integrity),
        ]) + " |")
    lines += ["", "Tentativas recusadas = recusa por invariante + erro de construção (o "
              "validador rodou e disse não). Erro de formato/referência é tentativa que nem "
              "chegou ao validador. Recusa C/R e E contam tentativas (uma com as duas classes "
              "conta nas duas).", "", "## Recusas por invariante (tentativas)", ""]
    for c in conds:
        if rows[c].rejections:
            detail = ", ".join(f"`{k}` {v}" for k, v in sorted(rows[c].rejections.items()))
            lines.append(f"- **{c}** ({rows[c].narratives_with_rejection} narrativa(s)): {detail}")
    lines += render_coupling(conds, rows)
    other = {c: rows[c].other_failures for c in conds if rows[c].other_failures}
    if other:
        lines += ["", "## Outras falhas de chamada", ""]
        lines += [f"- **{c}**: {dict(v)}" for c, v in other.items()]
    lines += ["", f"## Logs de rodadas interrompidas (refeitas): {len(aborted)}", ""]
    lines += [f"- `{name}`" for name in aborted]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("corpus", type=Path)
    parser.add_argument("logs", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    rows, aborted = audit(args.corpus, args.logs)
    text = render(f"Auditoria: {args.corpus.name}", rows, aborted)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)
    bad = {c: r.integrity for c, r in rows.items() if r.integrity}
    if bad:
        print(f"FALHA DE INTEGRIDADE (violação em grafo gravado): {bad}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
