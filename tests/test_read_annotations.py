"""
Testes da leitura das anotações: planilha devolvida →
leituras, com as inconsistências reportadas e nunca corrigidas em silêncio.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_sheets as bs  # noqa: E402
import read_annotations as ra  # noqa: E402

from src.runlog import BaselineRecord, write_baseline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PREMISES = [f"c{i:02d}" for i in range(1, 13)]


@pytest.fixture
def sheets(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for p in PREMISES:
        for v in bs.VARIANTS:
            write_baseline(corpus / f"{p}-{v}.json", BaselineRecord(
                narrative_id=f"{p}-{v}", mode="incremental", model="m",
                premise=f"Premissa {p}.", genre="drama", detail="densa",
                paragraphs=tuple(f"Parágrafo {i}." for i in range(1, 11)),
            ))
    sorteio = tmp_path / "sorteio.json"
    sorteio.write_text(json.dumps({"ordem_humana": PREMISES}), encoding="utf-8")
    out = tmp_path / "anotacao"
    key = bs.build(corpus, sorteio, out)
    return out, key


def _rows(ws, code):
    """Linhas da história `code`: {§i: linha, 'none': linha, 'weight': linha}."""
    rows, inside = {}, False
    for row in ws.iter_rows(min_row=1):
        a, b = row[0].value, row[1].value
        if a == f"História {code}":
            inside = True
            continue
        if inside and isinstance(a, str) and a.startswith("História "):
            break
        if inside and isinstance(a, str) and ra._PARAGRAPH.match(a):
            rows[int(a[1:])] = row[0].row
        if inside and isinstance(b, str) and b.startswith(ra._NONE_LABEL):
            rows["none"] = row[0].row
        if inside and isinstance(b, str) and b.startswith(ra._WEIGHT_LABEL):
            rows["weight"] = row[0].row
    return rows


def fill(path, code, marks=(), none=None, weight=None, second=()):
    """Preenche uma história como o avaliador faria."""
    wb = load_workbook(path)
    ws = wb[f"Bloco {code[1:].split('-')[0]}"]
    rows = _rows(ws, code)
    for p, t, *just in marks:
        ws.cell(rows[p], 3, t)
        ws.cell(rows[p], 4, just[0] if just else "porque sim")
    for p, t, *just in second:
        ws.cell(rows[p], 5, t)
        ws.cell(rows[p], 6, just[0] if just else "porque sim")
    if none is not None:
        ws.cell(rows["none"], 3, none)
    if weight is not None:
        ws.cell(rows["weight"], 3, weight)
    wb.save(path)


def fill_all(path, codes, weight=3):
    for code in codes:
        fill(path, code, none="Sim", weight=weight)


def _read(out, key, rater):
    return ra.read_sheet(out / f"avaliador_{rater}.xlsx", rater,
                         key["avaliadores"][rater]["codigos"])


def test_marks_are_read_with_the_narrative_from_the_key(sheets):
    out, key = sheets
    codes = key["avaliadores"]["A"]["codigos"]
    fill(out / "avaliador_A.xlsx", "B1-1", marks=[(2, "E"), (7, "c")], weight=4)
    readings, issues = _read(out, key, "A")
    r = next(x for x in readings if x.narrative_id == codes["B1-1"])
    assert r.marks == {(2, "E"), (7, "C")}
    assert r.weight == 4 and r.complete and r.block == 1 and not r.no_problem
    assert len(readings) == 32 and not [i for i in issues if i.code == "B1-1"]


def test_same_type_twice_in_a_paragraph_counts_once_and_is_reported(sheets):
    out, key = sheets
    fill(out / "avaliador_A.xlsx", "B1-1", marks=[(3, "E")], second=[(3, "E"), ], weight=2)
    fill(out / "avaliador_A.xlsx", "B1-2", marks=[(3, "E")], second=[(3, "C")], weight=2)
    readings, issues = _read(out, key, "A")
    codes = key["avaliadores"]["A"]["codigos"]
    by = {r.narrative_id: r for r in readings}
    assert by[codes["B1-1"]].marks == {(3, "E")}
    assert by[codes["B1-2"]].marks == {(3, "E"), (3, "C")}
    assert [i.kind for i in issues if i.code == "B1-1"] == ["duplicata"]


@pytest.mark.parametrize("kwargs, kind", [
    ({"marks": [(1, "X")], "weight": 3}, "tipo_invalido"),
    ({"marks": [(1, "E")], "none": "Sim", "weight": 3}, "sim_com_marcacoes"),
    ({"weight": 3}, "sem_resposta"),
    ({"none": "Sim"}, "sem_peso"),
    ({"none": "Sim", "weight": 7}, "peso_invalido"),
    ({"none": "talvez", "weight": 3}, "sem_problema_invalido"),
    ({"marks": [(1, "E", "")], "weight": 3}, "tipo_sem_justificativa"),
])
def test_inconsistencies_are_reported_not_fixed(sheets, kwargs, kind):
    out, key = sheets
    fill(out / "avaliador_B.xlsx", "B2-3", **kwargs)
    _, issues = _read(out, key, "B")
    assert kind in [i.kind for i in issues if i.code == "B2-3"]


def test_justification_without_type_is_reported(sheets):
    out, key = sheets
    path = out / "avaliador_C.xlsx"
    wb = load_workbook(path)
    ws = wb["Bloco 1"]
    ws.cell(_rows(ws, "B1-1")[5], 4, "algo estranho")
    wb.save(path)
    _, issues = _read(out, key, "C")
    assert ("B1-1", "justificativa_sem_tipo") in [(i.code, i.kind) for i in issues]


def test_incomplete_block_is_dropped_for_that_rater_only(sheets):
    out, key = sheets
    codes = key["avaliadores"]["A"]["codigos"]
    fill_all(out / "avaliador_A.xlsx", [c for c in codes if c.startswith(("B1-", "B2-"))])
    fill(out / "avaliador_A.xlsx", "B3-1", none="Sim", weight=2)  # bloco 3 pela metade
    readings, _ = _read(out, key, "A")
    kept = ra.usable(readings)
    assert {r.block for r in kept} == {1, 2} and len(kept) == 8


def test_missing_sheet_is_reported_and_others_are_read(sheets):
    out, key = sheets
    (out / "avaliador_B.xlsx").unlink()
    key_path = out / "chave.json"
    readings, issues = ra.read_all(out, key_path)
    assert {r.rater for r in readings} == {"A", "C"}
    assert [(i.rater, i.kind) for i in issues if i.kind == "planilha_ausente"] == [
        ("B", "planilha_ausente")]


def test_story_code_outside_the_key_is_refused(sheets):
    out, key = sheets
    codes = dict(key["avaliadores"]["A"]["codigos"])
    codes.pop("B1-1")
    with pytest.raises(ValueError, match="fora da chave"):
        ra.read_sheet(out / "avaliador_A.xlsx", "A", codes)


def test_premise_and_variant_split_on_the_last_hyphen():
    assert (ra.premise_of("c07-c1o"), ra.variant_of("c07-c1o")) == ("c07", "c1o")


def test_votes_are_sets_of_paragraph_and_type():
    votes = ra.read_votes(ROOT / "corpus" / "juiz" / "gemini" / "voto")
    assert len(votes) == 160
    assert all(all(t in ra.TYPES and p >= 1 for p, t in m) for m in votes.values())


def test_invalid_no_problem_value_is_not_taken_as_yes(sheets):
    out, key = sheets
    fill(out / "avaliador_B.xlsx", "B2-3", none="talvez", weight=3)
    readings, _ = _read(out, key, "B")
    code = key["avaliadores"]["B"]["codigos"]["B2-3"]
    r = next(x for x in readings if x.narrative_id == code)
    assert not r.no_problem and r.answered  # a nota de peso basta


def test_block_with_a_missing_weight_is_dropped(sheets):
    out, key = sheets
    codes = [c for c in key["avaliadores"]["A"]["codigos"] if c.startswith("B1-")]
    fill_all(out / "avaliador_A.xlsx", codes[:-1])
    fill(out / "avaliador_A.xlsx", codes[-1], none="Sim")  # respondida, sem peso
    readings, _ = _read(out, key, "A")
    assert ra.usable(readings) == []


def test_story_with_only_a_weight_counts_as_no_problem(sheets):
    out, key = sheets
    codes = [c for c in key["avaliadores"]["A"]["codigos"] if c.startswith("B1-")]
    fill_all(out / "avaliador_A.xlsx", codes[:-1])
    fill(out / "avaliador_A.xlsx", codes[-1], weight=3)  # sem marcação nem "Sim"
    readings, issues = _read(out, key, "A")
    assert len(ra.usable(readings)) == 4
    assert ("sem_resposta" in [i.kind for i in issues if i.code == codes[-1]])
