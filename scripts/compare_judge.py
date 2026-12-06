"""Compara os vereditos do juiz com um gabarito (calibração).

    python scripts/compare_judge.py runs/judge-piloto corpus/calibracao_piloto.json
    python scripts/compare_judge.py --agreement runs/judge-piloto runs/judge-piloto-b

Uma marcação do juiz casa com a do gabarito quando têm o mesmo parágrafo e o
mesmo tipo. Limítrofes do gabarito não contam como acerto nem como erro.
Imprime, por narrativa, o que bateu, o que faltou e o que sobrou, com a
justificativa do juiz, e no fim a precisão e a sensibilidade agregadas.

`--agreement A B` compara duas rodadas do juiz entre si (estabilidade): por
narrativa, as marcações em comum e as que só uma rodada fez, e no fim a fração
de marcações em comum sobre a união (Jaccard).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.judge import read_judge  # noqa: E402


def main(judge_dir: Path, gabarito_path: Path) -> int:
    gabarito = json.loads(gabarito_path.read_text(encoding="utf-8"))["narrativas"]
    hits = missing = extra = 0
    absent = []
    for entry in gabarito:
        path = judge_dir / f"{entry['id']}.judge.json"
        if not path.exists():
            absent.append(entry["id"])
            continue
        record = read_judge(path)
        expected = {tuple(f) for f in entry["flags"]}
        border = {tuple(f) for f in entry["limitrofes"]}
        got = {(f.paragraph, f.type): f.justification for f in record.flags}
        ok = expected & got.keys()
        miss = expected - got.keys()
        more = got.keys() - expected - border
        hits, missing, extra = hits + len(ok), missing + len(miss), extra + len(more)
        mark = "ok" if not miss and not more else "!!"
        print(f"\n[{mark}] {entry['id']}  bateu {sorted(ok)}  faltou {sorted(miss)}")
        for key in sorted(more):
            print(f"     sobrou §{key[0]}{key[1]}: {got[key]}")
        for key in sorted(border & got.keys()):
            print(f"     limítrofe marcado §{key[0]}{key[1]}: {got[key]}")
    precision = hits / (hits + extra) if hits + extra else float("nan")
    recall = hits / (hits + missing) if hits + missing else float("nan")
    print(f"\nacertos {hits} · faltas {missing} · sobras {extra}")
    print(f"precisão {precision:.2f} · sensibilidade {recall:.2f}")
    if absent:
        print(f"sem veredito: {', '.join(absent)}")
    return 0


def agreement(dir_a: Path, dir_b: Path) -> int:
    both = only_a = only_b = 0
    for path_a in sorted(dir_a.glob("*.judge.json")):
        path_b = dir_b / path_a.name
        if not path_b.exists():
            print(f"só em {dir_a.name}: {path_a.name}")
            continue
        a = {(f.paragraph, f.type) for f in read_judge(path_a).flags}
        b = {(f.paragraph, f.type) for f in read_judge(path_b).flags}
        both, only_a, only_b = both + len(a & b), only_a + len(a - b), only_b + len(b - a)
        mark = "ok" if a == b else "!!"
        name = path_a.name.removesuffix(".judge.json")
        print(f"[{mark}] {name}  comum {sorted(a & b)}  só A {sorted(a - b)}  só B {sorted(b - a)}")
    union = both + only_a + only_b
    print(f"\nem comum {both} · só A {only_a} · só B {only_b}"
          f" · concordância {both / union if union else float('nan'):.2f}")
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "--agreement":
        sys.exit(agreement(Path(sys.argv[2]), Path(sys.argv[3])))
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
