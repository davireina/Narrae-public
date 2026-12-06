"""
Testes do script de análise: embaralhamento, a guarda
contra olhar o juiz por condição e a execução de ponta a ponta.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import analyze as an  # noqa: E402

from tests import simulate_sheets as sim  # noqa: E402


def test_shuffle_map_is_a_bijection_within_each_premise():
    nids = [f"c{p:02d}-{v}" for p in range(1, 41) for v in an.VARIANTS]
    mp = an.shuffle_map(nids, seed=1)
    assert sorted(mp) == sorted(mp.values()) == sorted(nids)
    assert all(a.split("-")[0] == b.split("-")[0] for a, b in mp.items())
    assert sum(a != b for a, b in mp.items()) > 40
    assert mp == an.shuffle_map(nids, seed=1) != an.shuffle_map(nids, seed=2)


def test_refuses_to_run_without_human_sheets(tmp_path, capsys):
    assert an.main([str(tmp_path), "--out", str(tmp_path / "out")]) == 2
    assert "não se olha" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_end_to_end_with_shuffled_conditions(tmp_path):
    sheets = tmp_path / "anotacao"
    assert sim.main([str(sheets)]) == 0
    assert an.main([str(sheets), "--shuffle", "1", "--reps", "20",
                    "--out", str(tmp_path)]) == 0
    text = (tmp_path / "analise_embaralhada.md").read_text(encoding="utf-8")
    assert "CONDIÇÕES EMBARALHADAS" in text
    for section in ("## 2. Concordância", "## 4. H1 e H2", "## 5. Peso dramático",
                    "## 6. Predição de concentração", "## 8. Sensibilidade",
                    "## 9. Modelo secundário"):
        assert section in text
    assert "duplicata" in text and "com duas leituras: 44" in text
