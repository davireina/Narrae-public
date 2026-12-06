"""
Testes das planilhas cegas: distribuição dos blocos e cegamento.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pytest
from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_sheets as bs  # noqa: E402

from src.runlog import BaselineRecord, write_baseline  # noqa: E402

PREMISES = [f"c{i:02d}" for i in range(1, 13)]
MODEL = "google/gemini-3.8-flash"


def _corpus(tmp_path: Path, skip: str | None = None) -> tuple[Path, Path]:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for p in PREMISES:
        for v in bs.VARIANTS:
            nid = f"{p}-{v}"
            if nid == skip:
                continue
            rec = BaselineRecord(
                narrative_id=nid, mode="incremental", model=MODEL,
                premise=f"Premissa da história {p}.", genre="drama", detail="densa",
                paragraphs=tuple(f"Texto\ndo parágrafo {i}." for i in range(1, 11)),
            )
            write_baseline(corpus / f"{nid}.json", rec)
    sorteio = tmp_path / "sorteio.json"
    sorteio.write_text(json.dumps({"ordem_humana": PREMISES + ["c99"]}), encoding="utf-8")
    return corpus, sorteio


# -- distribuição ----------------------------------------------------------------


def test_each_premise_goes_to_two_different_raters():
    order = bs.assign(PREMISES)
    seen = Counter(p for blocks in order.values() for p in blocks)
    assert set(seen) == set(PREMISES) and set(seen.values()) == {2}
    for p in PREMISES:
        assert len([r for r, blocks in order.items() if p in blocks]) == 2


def test_every_rater_gets_eight_blocks():
    assert all(len(blocks) == bs.BLOCKS_PER_RATER for blocks in bs.assign(PREMISES).values())


def test_every_premise_is_in_the_first_half_of_exactly_one_rater():
    order = bs.assign(PREMISES)
    firsts = Counter(p for blocks in order.values() for p in blocks[:4])
    assert set(firsts) == set(PREMISES) and set(firsts.values()) == {1}


def test_assignment_is_deterministic():
    assert bs.assign(PREMISES) == bs.assign(PREMISES)
    assert bs.assign(PREMISES, seed=1) != bs.assign(PREMISES)


def test_wrong_number_of_premises_is_refused():
    with pytest.raises(ValueError):
        bs.assign(PREMISES[:11])


def test_block_order_differs_between_the_two_raters_somewhere():
    order = bs.assign(PREMISES)
    differs = []
    for p in PREMISES:
        a, b = [r for r, blocks in order.items() if p in blocks]
        differs.append(bs.block_variants(a, p) != bs.block_variants(b, p))
    assert any(differs)


# -- planilhas e chave --------------------------------------------------------------


def test_key_maps_every_narrative_exactly_twice(tmp_path):
    corpus, sorteio = _corpus(tmp_path)
    key = bs.build(corpus, sorteio, tmp_path / "out")
    owners: dict[str, list[str]] = {}
    for rater, data in key["avaliadores"].items():
        assert len(data["codigos"]) == 32
        for nid in data["codigos"].values():
            owners.setdefault(nid, []).append(rater)
    assert len(owners) == 48
    assert all(len(rs) == 2 and rs[0] != rs[1] for rs in owners.values())


def test_sheets_never_reveal_condition_model_or_id(tmp_path):
    corpus, sorteio = _corpus(tmp_path)
    bs.build(corpus, sorteio, tmp_path / "out")
    leaks = ("c1o", "c1i", "-c2", "-c3", "gemini", "oneshot", "incremental", "C1", "C2", "C3")
    for rater in bs.RATERS:
        wb = load_workbook(tmp_path / "out" / f"avaliador_{rater}.xlsx")
        assert wb.sheetnames == ["Leia-me"] + [f"Bloco {b}" for b in range(1, 9)]
        for ws in wb.worksheets:
            for row in ws.iter_rows(values_only=True):
                for value in row:
                    if isinstance(value, str):
                        assert not any(leak in value for leak in leaks), (rater, value)


def test_paragraphs_are_numbered_and_normalized(tmp_path):
    corpus, sorteio = _corpus(tmp_path)
    bs.build(corpus, sorteio, tmp_path / "out")
    ws = load_workbook(tmp_path / "out" / "avaliador_A.xlsx")["Bloco 1"]
    rows = [(ws.cell(r, 1).value, ws.cell(r, 2).value) for r in range(1, ws.max_row + 1)]
    numbered = [(a, b) for a, b in rows if isinstance(a, str) and re.fullmatch(r"§\d+", a)]
    assert len(numbered) == 40
    assert numbered[0] == ("§1", "Texto do parágrafo 1.")
    assert all("\n" not in b for _, b in numbered)


def test_missing_narrative_is_refused(tmp_path):
    corpus, sorteio = _corpus(tmp_path, skip="c07-c2")
    with pytest.raises(FileNotFoundError, match="c07-c2"):
        bs.build(corpus, sorteio, tmp_path / "out")


# -- desenho de 3 avaliadores ---------------------------------------------------

THREE = ("A", "B", "C")


def test_raters_use_the_preregistered_pairs_four_premises_each():
    order = bs.assign(PREMISES, THREE)
    assert all(len(blocks) == bs.BLOCKS_PER_RATER for blocks in order.values())
    pairs = Counter(tuple(r for r in THREE if p in order[r]) for p in PREMISES)
    assert pairs == {("A", "B"): 4, ("A", "C"): 4, ("B", "C"): 4}


def test_only_the_first_twelve_premises_of_the_draw_are_used(tmp_path):
    corpus, sorteio = _corpus(tmp_path)
    key = bs.build(corpus, sorteio, tmp_path / "out")
    assert key["premissas"] == PREMISES and set(key["avaliadores"]) == set(THREE)
    assert sorted(p.name for p in (tmp_path / "out").glob("*.xlsx")) == [
        f"avaliador_{r}.xlsx" for r in THREE
    ]


def test_key_in_use_matches_the_assignment():
    """A chave em uso é a do desenho de 3 avaliadores."""
    root = Path(__file__).resolve().parents[1] / "corpus"
    key = json.loads((root / "chave.json").read_text(encoding="utf-8"))
    assert {r: d["blocos"] for r, d in key["avaliadores"].items()} == bs.assign(
        key["premissas"], THREE
    )
