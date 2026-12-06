"""Planilhas cegas dos avaliadores: uma `.xlsx` por avaliador, com as narrativas
do subconjunto humano, e o arquivo-chave código → narrativa.

    python scripts/build_sheets.py runs/corpus-google_gemini-3.8-flash --out anotacao/

Desenho (ver pré-registro): 3 avaliadores (A–C), 2 por narrativa, 8 blocos por
avaliador. As 12 primeiras premissas de `sorteio.json["ordem_humana"]` vão para
os pares (A,B), (A,C) e (B,C), 4 por par. Dentro de cada par, as premissas
alternam: uma fica na 1ª metade da lista de um avaliador e na 2ª do outro, a
seguinte ao contrário. Cada avaliador recebe 4 blocos na 1ª metade e 4 na 2ª, e
toda premissa tem uma leitura na 1ª metade de alguém (se todos pararem no meio,
nenhuma premissa fica sem leitura). Um bloco = as 4 variantes de uma premissa,
em ordem embaralhada, diferente para os dois avaliadores. Tudo com semente
fixa.

Invariante protegido: nada na planilha do avaliador distingue a condição
(nem id, nem modelo, nem nome de arquivo); o texto das quatro variantes é
normalizado igual (parágrafos numerados, quebras internas viram espaço).
A ligação código → narrativa só existe em `chave.json`, que fica com o autor.

Saída: `<out>/avaliador_<X>.xlsx` (uma por avaliador) e `<out>/chave.json`.
Recusa se faltar alguma narrativa do subconjunto no corpus.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from openpyxl import Workbook  # noqa: E402
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side  # noqa: E402
from openpyxl.worksheet.datavalidation import DataValidation  # noqa: E402

from src.judge import JudgeInput, judge_input  # noqa: E402

SEED = 20261107
RATERS = ("A", "B", "C")
N_PREMISES = 12  # premissas do subconjunto humano
VARIANTS = ("c1o", "c1i", "c2", "c3")
BLOCKS_PER_RATER = 8


def normalize(text: str) -> str:
    """Mesmo formato para todas as condições: espaços e quebras internas
    colapsados num espaço."""
    return re.sub(r"\s+", " ", text).strip()


def assign(premises: list[str], raters: tuple[str, ...] = RATERS, seed: int = SEED) -> dict:
    """Premissa → par de avaliadores e ordem dos blocos de cada avaliador.

    Devolve `{rater: [premise, ...]}` com 8 premissas na ordem dos blocos.
    """
    pairs = list(itertools.combinations(raters, 2))
    per_pair = BLOCKS_PER_RATER // (len(raters) - 1)
    if per_pair % 2 or per_pair * (len(raters) - 1) != BLOCKS_PER_RATER:
        raise ValueError(f"{len(raters)} avaliadores não fecham {BLOCKS_PER_RATER} blocos")
    if len(premises) != per_pair * len(pairs):
        raise ValueError(f"esperava {per_pair * len(pairs)} premissas, vieram {len(premises)}")
    first: dict[str, list[str]] = {r: [] for r in raters}
    second: dict[str, list[str]] = {r: [] for r in raters}
    for k, (a, b) in enumerate(pairs):
        for j, p in enumerate(premises[per_pair * k: per_pair * (k + 1)]):
            lead, tail = (a, b) if j % 2 == 0 else (b, a)
            first[lead].append(p)
            second[tail].append(p)
    order = {}
    for r in raters:
        rng = random.Random(f"{seed}-ordem-{r}")
        f, s = list(first[r]), list(second[r])
        rng.shuffle(f)
        rng.shuffle(s)
        order[r] = f + s
    return order


def block_variants(rater: str, premise: str, seed: int = SEED) -> list[str]:
    """Ordem das 4 variantes dentro do bloco, própria de cada avaliador."""
    variants = list(VARIANTS)
    random.Random(f"{seed}-bloco-{rater}-{premise}").shuffle(variants)
    return variants


def load_items(corpus_dir: Path, premises: list[str]) -> dict[str, JudgeInput]:
    items, missing = {}, []
    for p in premises:
        for v in VARIANTS:
            nid = f"{p}-{v}"
            path = corpus_dir / f"{nid}.json"
            if not path.exists():
                missing.append(nid)
                continue
            items[nid] = judge_input(path)
    if missing:
        raise FileNotFoundError(f"faltam no corpus: {', '.join(missing)}")
    return items


BOLD = Font(bold=True)
HEAD = PatternFill("solid", fgColor="D9D9D9")
STORY = PatternFill("solid", fgColor="BDD7EE")
ANSWER = PatternFill("solid", fgColor="FFF2CC")
WRAP = Alignment(wrap_text=True, vertical="top")
THIN = Side(style="thin", color="A6A6A6")
GRID = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
COLUMNS = (("A", "§", 5), ("B", "Texto", 80), ("C", "Tipo", 7), ("D", "Justificativa", 38),
           ("E", "Tipo (2º)", 9), ("F", "Justificativa (2º)", 30))


def write_block(ws, block: int, premise_text: str, stories: list[tuple[str, tuple[str, ...]]]):
    """Uma aba por bloco: a premissa no topo (congelada) e cada história com a
    marcação AO LADO de cada parágrafo (tipo e justificativa, e um 2º problema
    se houver), seguida do resumo da história. Células a preencher em amarelo."""
    for col, _, width in COLUMNS:
        ws.column_dimensions[col].width = width
    ws["A1"], ws["A1"].font = f"Bloco {block}", Font(bold=True, size=13)
    ws["B2"] = f"Premissa: {normalize(premise_text)}"
    ws["B2"].alignment, ws["B2"].font = WRAP, Font(italic=True)
    ws.freeze_panes = "A3"
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True

    dv_type = DataValidation(type="list", formula1='"E,C,R"', allow_blank=True)
    dv_none = DataValidation(type="list", formula1='"Sim"', allow_blank=True)
    dv_weight = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True)
    for dv in (dv_type, dv_none, dv_weight):
        ws.add_data_validation(dv)

    row = 4
    for code, paragraphs in stories:
        ws.cell(row, 1, f"História {code}").font = Font(bold=True, size=12)
        for c in range(1, 7):
            ws.cell(row, c).fill = STORY
        row += 1
        for c, (_, name, _) in enumerate(COLUMNS, start=1):
            cell = ws.cell(row, c, name)
            cell.font, cell.fill, cell.border, cell.alignment = BOLD, HEAD, GRID, WRAP
        row += 1
        for i, text in enumerate(paragraphs, start=1):
            ws.cell(row, 1, f"§{i}")
            ws.cell(row, 2, normalize(text))
            for c in range(1, 7):
                ws.cell(row, c).alignment, ws.cell(row, c).border = WRAP, GRID
                if c >= 3:
                    ws.cell(row, c).fill = ANSWER
            dv_type.add(f"C{row}")
            dv_type.add(f"E{row}")
            row += 1
        ws.cell(row, 2, "Nenhum problema nesta história? (Sim)").font = BOLD
        ws.cell(row, 3).fill, ws.cell(row, 3).border = ANSWER, GRID
        dv_none.add(f"C{row}")
        row += 1
        ws.cell(row, 2, "Peso dramático (1 a 5)").font = BOLD
        ws.cell(row, 3).fill, ws.cell(row, 3).border = ANSWER, GRID
        dv_weight.add(f"C{row}")
        row += 2


def write_readme(ws, rater: str):
    ws.column_dimensions["A"].width = 110
    lines = [
        (f"Avaliador {rater}", Font(bold=True, size=13)),
        ("", None),
        ("Leia o Guia do avaliador antes de começar.", None),
        ("Cada aba é um bloco: a premissa (fixa no topo) e as quatro histórias que partem "
         "dela. Faça os blocos na ordem das abas e as histórias na ordem em que aparecem.", None),
        ("Encontrou um problema? Na linha do parágrafo onde ele começa, escolha o tipo (E, C "
         "ou R) e escreva uma frase de justificativa. Se houver um segundo problema no mesmo "
         "parágrafo, use as colunas \"(2º)\".", None),
        ("Ao terminar cada história, preencha as duas linhas abaixo dela: \"Sim\" se não "
         "encontrou nenhum problema, e o peso dramático de 1 a 5.", None),
        ("Só preencha as células amarelas.", None),
    ]
    for i, (text, font) in enumerate(lines, start=1):
        ws.cell(i, 1, text).alignment = WRAP
        if font:
            ws.cell(i, 1).font = font


def build(corpus_dir: Path, sorteio: Path, out: Path, seed: int = SEED) -> dict:
    raters = RATERS
    premises = json.loads(sorteio.read_text(encoding="utf-8"))["ordem_humana"][:N_PREMISES]
    items = load_items(corpus_dir, premises)
    order = assign(premises, raters, seed=seed)
    out.mkdir(parents=True, exist_ok=True)
    key: dict = {"semente": seed, "premissas": premises, "avaliadores": {}}
    for rater in raters:
        wb = Workbook()
        write_readme(wb.active, rater)
        wb.active.title = "Leia-me"
        codes: dict[str, str] = {}
        for b, premise in enumerate(order[rater], start=1):
            stories = []
            for k, variant in enumerate(block_variants(rater, premise, seed), start=1):
                nid = f"{premise}-{variant}"
                code = f"B{b}-{k}"
                codes[code] = nid
                stories.append((code, items[nid].paragraphs))
            premise_text = items[f"{premise}-c3"].premise
            write_block(wb.create_sheet(f"Bloco {b}"), b, premise_text, stories)
        wb.save(out / f"avaliador_{rater}.xlsx")
        key["avaliadores"][rater] = {"blocos": order[rater], "codigos": codes}
    (out / "chave.json").write_text(json.dumps(key, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    return key


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--sorteio", type=Path, default=ROOT / "corpus" / "sorteio.json")
    parser.add_argument("--out", type=Path, default=ROOT / "anotacao")
    args = parser.parse_args(argv)
    key = build(args.corpus, args.sorteio, args.out)
    for rater, data in key["avaliadores"].items():
        print(f"{rater}: {' '.join(data['blocos'])}")
    print(f"planilhas e chave em {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
