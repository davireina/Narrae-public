"""Leitura das tentativas de um log JSONL v2, usada por `run_narrative.py`
(resumo). Ferramenta de apoio, sem testes dedicados: o analisador do corpus é
`audit_corpus.py`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Attempt:
    seq: int
    attempt: int
    outcome: str = "?"
    """accepted | rejected | format | reference | fallback | undelivered"""
    invariants: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    arguments: dict | None = None
    """argumentos da tool call (o delta), se parsearam."""
    calls: int = 0


def read_attempts(path: Path) -> list[Attempt]:
    """Tentativas da fase `delta`, em ordem de gravação."""
    attempts: dict[tuple[int, int], Attempt] = {}
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = json.loads(raw)
        if line.get("phase") != "delta":
            continue
        key = (line["event_seq"], line.get("attempt", 1))
        current = attempts.setdefault(key, Attempt(*key))
        kind = line["type"]
        if kind == "call":
            current.calls += 1
            tool_args = (line.get("response") or {}).get("tool_arguments") or []
            if tool_args:
                try:
                    current.arguments = json.loads(tool_args[0])
                except json.JSONDecodeError:
                    current.arguments = None
            elif current.outcome == "?":
                current.outcome = "undelivered"
        elif kind == "delta_outcome":
            if current.outcome != "fallback":
                current.outcome = "accepted" if line["accepted"] else "rejected"
            current.invariants = [v["invariant"] for v in line["violations"]]
            current.reasons = [v["reason"] for v in line["violations"]]
            if line["construction_error"]:
                current.invariants = ["construction"]
                current.reasons = [line["construction_error"]["reason"]]
        elif kind == "format_error":
            current.outcome = "format"
            current.reasons = [f"{line['error_type']}: {line['error'][:120]}"]
        elif kind == "reference_error":
            current.outcome = "reference"
            current.reasons = [", ".join(line["fields"])]
        elif kind == "fallback":
            current.outcome = "fallback"
            current.reasons = [f"última falha: {line['cause']}"]
    return list(attempts.values())


def summary(path: Path) -> str:
    """Uma linha por evento que não foi aceito de primeira."""
    by_seq: dict[int, list[Attempt]] = {}
    for a in read_attempts(path):
        by_seq.setdefault(a.seq, []).append(a)
    lines = []
    for seq, tries in sorted(by_seq.items()):
        if len(tries) == 1 and tries[0].outcome == "accepted":
            continue
        trail = " → ".join(
            t.outcome + (f"({','.join(t.invariants)})" if t.invariants else "") for t in tries
        )
        lines.append(f"  evento {seq}: {trail}")
    fallbacks = sum(1 for tries in by_seq.values() for t in tries if t.outcome == "fallback")
    head = f"tentativas: {len(by_seq)} eventos, {fallbacks} fallback(s)"
    return "\n".join([head, *lines]) if lines else head + ", todos aceitos de primeira"
