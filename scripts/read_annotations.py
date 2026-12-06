"""Leitura das anotações para a análise: as planilhas devolvidas pelos avaliadores
e o voto do juiz, no mesmo formato.

    python scripts/read_annotations.py anotacao/devolvidas/ [--key corpus/chave.json]

Imprime, por avaliador, o que foi lido e a lista de problemas da planilha.

**Unidade da marcação:** (parágrafo, tipo). Uma narrativa vira o CONJUNTO das
suas marcações: dois problemas do mesmo tipo no mesmo parágrafo contam uma vez,
como no voto do juiz, que trabalha por (parágrafo, tipo) e nunca produz
duplicata. A duplicata é reportada, não escondida.

**Nada é corrigido em silêncio.** Toda inconsistência vira um `Issue`. A única
regra aplicada é a do pré-registro: bloco incompleto é descartado para aquele
avaliador (`usable`). História completa = respondida (alguma marcação, "Sim" ou
só a nota de peso) e com peso dramático. Marcação justificada vale sobre o
"Sim": a contagem usa só as marcações.

A ligação código → narrativa vem de `corpus/chave.json` (`build_sheets.py`).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.judge import read_judge  # noqa: E402

TYPES = ("E", "C", "R")
Mark = tuple[int, str]  # (parágrafo, tipo)

_STORY = re.compile(r"^História (B(\d+)-\d+)$")
_PARAGRAPH = re.compile(r"^§(\d+)$")
_NONE_LABEL = "Nenhum problema"
_WEIGHT_LABEL = "Peso dramático"


@dataclass(frozen=True)
class Reading:
    """Uma leitura humana de uma narrativa."""

    rater: str
    narrative_id: str
    block: int
    marks: frozenset[Mark]
    no_problem: bool
    weight: int | None

    @property
    def answered(self) -> bool:
        """
        Respondida: alguma marcação, "Sim", ou só a nota de peso (a nota mostra que a
        história foi lida, e a história conta como sem problema; o `Issue`
        "sem_resposta" continua).
        """
        return bool(self.marks) or self.no_problem or self.weight is not None

    @property
    def complete(self) -> bool:
        return self.answered and self.weight is not None

    @property
    def premise(self) -> str:
        return premise_of(self.narrative_id)

    @property
    def variant(self) -> str:
        return variant_of(self.narrative_id)


@dataclass(frozen=True)
class Issue:
    rater: str
    code: str
    kind: str
    detail: str


def premise_of(narrative_id: str) -> str:
    return narrative_id.rsplit("-", 1)[0]


def variant_of(narrative_id: str) -> str:
    return narrative_id.rsplit("-", 1)[1]


def _text(value) -> str:
    return "" if value is None else str(value).strip()


def _type(value, rater, code, paragraph, issues) -> str | None:
    t = _text(value).upper()
    if not t:
        return None
    if t not in TYPES:
        issues.append(Issue(rater, code, "tipo_invalido", f"§{paragraph}: {value!r}"))
        return None
    return t


def read_sheet(path: Path, rater: str, codes: dict[str, str]) -> tuple[list[Reading], list[Issue]]:
    """Lê a planilha de um avaliador. `codes` = código da história → narrativa
    (a entrada do avaliador em `chave.json`)."""
    wb = load_workbook(path, data_only=True)
    readings: list[Reading] = []
    issues: list[Issue] = []
    seen: set[str] = set()
    stories: list[dict] = []
    for ws in wb.worksheets:
        if not ws.title.startswith("Bloco "):
            continue
        current: dict | None = None
        for values in ws.iter_rows(values_only=True):
            cell = (tuple(values) + (None,) * 6)[:6]
            a, b = _text(cell[0]), _text(cell[1])
            if m := _STORY.match(a):
                code = m.group(1)
                if code not in codes:
                    raise ValueError(f"{path.name}: código {code} fora da chave de {rater}")
                seen.add(code)
                current = {"code": code, "block": int(m.group(2)), "marks": [],
                           "none": False, "weight": None}
                stories.append(current)
                continue
            if current is None:
                continue
            code = current["code"]
            if m := _PARAGRAPH.match(a):
                p = int(m.group(1))
                for t_col, j_col in ((2, 3), (4, 5)):
                    t = _type(cell[t_col], rater, code, p, issues)
                    if t is None:
                        if _text(cell[j_col]):
                            issues.append(Issue(rater, code, "justificativa_sem_tipo", f"§{p}"))
                        continue
                    if (p, t) in current["marks"]:
                        issues.append(Issue(rater, code, "duplicata", f"§{p} {t} (conta uma vez)"))
                        continue
                    current["marks"].append((p, t))
                    if not _text(cell[j_col]):
                        issues.append(Issue(rater, code, "tipo_sem_justificativa", f"§{p} {t}"))
            elif b.startswith(_NONE_LABEL):
                v = _text(cell[2])
                if v and v.lower() != "sim":
                    issues.append(Issue(rater, code, "sem_problema_invalido", repr(cell[2])))
                current["none"] = v.lower() == "sim"
            elif b.startswith(_WEIGHT_LABEL):
                v = cell[2]
                if _text(v):
                    try:
                        w = int(float(_text(v)))
                    except ValueError:
                        w = None
                    if w is None or not 1 <= w <= 5 or float(_text(v)) != w:
                        issues.append(Issue(rater, code, "peso_invalido", repr(v)))
                    else:
                        current["weight"] = w
    for st in stories:
        readings.append(Reading(rater, codes[st["code"]], st["block"], frozenset(st["marks"]),
                                st["none"], st["weight"]))
    missing = set(codes) - seen
    if missing:
        raise ValueError(f"{path.name}: histórias da chave ausentes: {sorted(missing)}")
    for r in readings:
        code = next(c for c, n in codes.items() if n == r.narrative_id)
        if r.marks and r.no_problem:
            issues.append(Issue(rater, code, "sim_com_marcacoes", f"{len(r.marks)} marcação(ões)"))
        if not r.marks and not r.no_problem:
            issues.append(Issue(rater, code, "sem_resposta", "nem marcação nem \"Sim\""))
        if r.weight is None:
            issues.append(Issue(rater, code, "sem_peso", ""))
    return readings, issues


def usable(readings: list[Reading]) -> list[Reading]:
    """
    Regra do pré-registro: bloco incompleto é descartado para aquele avaliador. Um
    bloco é completo se as suas histórias estão todas completas.
    """
    blocks: dict[tuple[str, int], list[Reading]] = {}
    for r in readings:
        blocks.setdefault((r.rater, r.block), []).append(r)
    return [r for group in blocks.values() if all(x.complete for x in group) for r in group]


def read_all(sheets_dir: Path, key_path: Path) -> tuple[list[Reading], list[Issue]]:
    """Lê `avaliador_<X>.xlsx` de cada avaliador da chave que tiver devolvido."""
    key = json.loads(key_path.read_text(encoding="utf-8"))
    readings: list[Reading] = []
    issues: list[Issue] = []
    for rater, entry in key["avaliadores"].items():
        path = sheets_dir / f"avaliador_{rater}.xlsx"
        if not path.exists():
            issues.append(Issue(rater, "-", "planilha_ausente", str(path)))
            continue
        r, i = read_sheet(path, rater, entry["codigos"])
        readings += r
        issues += i
    return readings, issues


def read_votes(vote_dir: Path) -> dict[str, frozenset[Mark]]:
    """Voto do juiz por narrativa, como conjunto de (parágrafo, tipo)."""
    return {
        p.name.removesuffix(".judge.json"): frozenset(
            (f.paragraph, f.type) for f in read_judge(p).flags
        )
        for p in sorted(vote_dir.glob("*.judge.json"))
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("sheets", type=Path)
    ap.add_argument("--key", type=Path, default=ROOT / "corpus" / "chave.json")
    args = ap.parse_args(argv)
    readings, issues = read_all(args.sheets, args.key)
    ok = usable(readings)
    for rater in sorted({r.rater for r in readings}):
        mine = [r for r in readings if r.rater == rater]
        kept = [r for r in ok if r.rater == rater]
        blocks = sorted({r.block for r in kept})
        print(f"{rater}: {len(mine)} histórias lidas, {len(kept)} em blocos completos "
              f"(blocos {blocks}), {sum(len(r.marks) for r in kept)} marcações")
    if issues:
        print(f"\nproblemas ({len(issues)}):")
        for i in issues:
            print(f"  {i.rater} {i.code} {i.kind} {i.detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
