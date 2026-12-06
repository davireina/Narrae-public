"""Planilhas de avaliador PREENCHIDAS COM DADOS SINTÉTICOS, para testar o
pipeline de análise de ponta a ponta antes das planilhas reais.

    python tests/simulate_sheets.py runs/teste/anotacao

Gera as planilhas do desenho de 3 a partir do corpus real (a chave sai igual à
`corpus/chave.json`, conferido) e preenche cada história com marcações
SORTEADAS: uma "verdade" aleatória por narrativa e ruído por avaliador,
independentes do juiz e da condição. Para exercitar as regras de leitura, o
avaliador C deixa o último bloco pela metade e A marca uma duplicata.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_sheets as bs  # noqa: E402

PARAGRAPH = re.compile(r"^§(\d+)$")


def fill(out: Path, key: dict, seed: int = 1) -> None:
    rng = random.Random(seed)
    truth: dict[str, set] = {}
    for rater, entry in key["avaliadores"].items():
        path = out / f"avaliador_{rater}.xlsx"
        wb = load_workbook(path)
        n_blocks = len(entry["blocos"])
        for ws in wb.worksheets:
            if not ws.title.startswith("Bloco "):
                continue
            block = int(ws.title.split()[1])
            code = None
            k = 0
            for row in ws.iter_rows():
                a, b = row[0].value, row[1].value
                if isinstance(a, str) and a.startswith("História "):
                    code = a.split()[1]
                    nid = entry["codigos"][code]
                    t = truth.setdefault(nid, {(p, x) for p in range(1, 11) for x in "ECR"
                                               if rng.random() < 0.05})
                    mine = {u for u in ((p, x) for p in range(1, 11) for x in "ECR")
                            if (u in t) != (rng.random() < 0.02)}
                    k += 1
                    skip = rater == "C" and block == n_blocks and k > 2
                    continue
                if code is None or skip:
                    continue
                if isinstance(a, str) and (m := PARAGRAPH.match(a)):
                    p = int(m.group(1))
                    types = sorted(x for q, x in mine if q == p)
                    for col, x in zip((3, 5), types[:2], strict=False):
                        row[col - 1].value = x
                        row[col].value = "sintético"
                    if rater == "A" and block == 1 and k == 1 and p == 1:
                        row[2].value, row[3].value = "E", "sintético"
                        row[4].value, row[5].value = "E", "duplicata sintética"
                elif isinstance(b, str) and b.startswith("Nenhum problema") and not mine:
                    row[2].value = "Sim"
                elif isinstance(b, str) and b.startswith("Peso dramático"):
                    row[2].value = rng.randint(1, 5)
        wb.save(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)
    key = bs.build(ROOT / "corpus" / "google_gemini-3.8-flash", ROOT / "corpus" / "sorteio.json",
                   args.out)
    real = json.loads((ROOT / "corpus" / "chave.json").read_text(encoding="utf-8"))
    if key != real:
        print("chave gerada difere de corpus/chave.json", file=sys.stderr)
        return 1
    fill(args.out, key, args.seed)
    print(f"planilhas sintéticas em {args.out} (chave igual à corpus/chave.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
