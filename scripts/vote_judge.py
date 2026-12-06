"""Voto de maioria entre rodadas independentes do juiz: uma marcação (parágrafo,
tipo) entra no veredito final se aparece em pelo menos metade mais uma das
rodadas (2 de 3).

    python scripts/vote_judge.py runs/judge-a runs/judge-b runs/judge-c --out runs/judge-voto

Grava `<out>/<id>.judge.json` no mesmo formato de `run_judge.py`, então
`compare_judge.py` lê a pasta do voto como qualquer outra. Narrativa que falta
em alguma rodada é recusada (o voto exige as mesmas rodadas para todas). A
justificativa de cada marcação é a da primeira rodada que a fez; `attempts`
soma as tentativas das rodadas.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.judge import JudgeRecord, read_judge, write_judge  # noqa: E402


def vote(records: list[JudgeRecord]) -> JudgeRecord:
    first = records[0]
    for rec in records[1:]:
        if (rec.narrative_id, rec.judge_model, rec.n_paragraphs) != (
            first.narrative_id, first.judge_model, first.n_paragraphs
        ):
            raise ValueError(f"{first.narrative_id}: rodadas incompatíveis")
    needed = len(records) // 2 + 1
    counts = Counter()
    first_flag = {}
    for rec in records:
        for key in {(f.paragraph, f.type) for f in rec.flags}:
            counts[key] += 1
        for f in rec.flags:
            first_flag.setdefault((f.paragraph, f.type), f)
    kept = sorted(k for k, n in counts.items() if n >= needed)
    return JudgeRecord(
        narrative_id=first.narrative_id,
        condition=first.condition,
        generator_model=first.generator_model,
        judge_model=first.judge_model,
        n_paragraphs=first.n_paragraphs,
        attempts=sum(r.attempts for r in records),
        flags=tuple(first_flag[k] for k in kept),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if len(args.runs) < 3 or len(args.runs) % 2 == 0:
        sys.exit("o voto precisa de um número ímpar de rodadas, pelo menos 3")
    names = [{p.name for p in d.glob("*.judge.json")} for d in args.runs]
    common = set.intersection(*names)
    missing = set.union(*names) - common
    if missing:
        sys.exit(f"narrativas que faltam em alguma rodada: {', '.join(sorted(missing))}")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in sorted(common):
        record = vote([read_judge(d / name) for d in args.runs])
        write_judge(args.out / name, record)
        tipos = " ".join(f"§{f.paragraph}{f.type}" for f in record.flags) or "sem problemas"
        print(f"{record.narrative_id}: {tipos}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
