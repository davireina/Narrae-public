"""Análise da anotação: concordância, critério do juiz, H1/H2 com Holm, peso
dramático, concentração por classe, exploratórias, gênero e a sensibilidade por
mil palavras (NÃO pré-registrada). Relatório em markdown.

    python scripts/analyze.py anotacao/devolvidas/ --out corpus/analise/
    python scripts/analyze.py runs/teste/anotacao/ --shuffle 1 --out runs/teste/

**`--shuffle SEED`:** antes de qualquer conta, os rótulos de condição são
permutados DENTRO de cada premissa (narrativas, leituras, votos e palavras
juntos). Serve para testar o pipeline com dados reais sem ver efeito por
condição. Sem `--shuffle`, o script recusa rodar se nenhuma planilha humana for
lida: o juiz por condição não se olha antes dos dados humanos.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import agreement as ag  # noqa: E402
import hypotheses as hy  # noqa: E402
import read_annotations as ra  # noqa: E402

from src.judge import judge_input  # noqa: E402

CORPUS = ROOT / "corpus"
MAIN = CORPUS / "google_gemini-3.8-flash"
VARIANTS = ("c1o", "c1i", "c2", "c3")


# -- entradas --------------------------------------------------------------------


def words_of(corpus_dir: Path) -> hy.Measure:
    out: hy.Measure = {}
    for path in sorted(corpus_dir.glob("c*-c*.json")):
        item = judge_input(path)
        n = item.narrative_id
        out[ra.premise_of(n), ra.variant_of(n)] = float(
            sum(len(p.split()) for p in item.paragraphs))
    return out


def genres() -> dict[str, str]:
    data = json.loads((CORPUS / "premissas.json").read_text(encoding="utf-8"))
    return {p["id"]: p["genero"] for p in data["premissas"]}


def shuffle_map(nids, seed: int) -> dict[str, str]:
    """narrativa → narrativa com o rótulo trocado, permutação por premissa."""
    rng = random.Random(seed)
    by: dict[str, list[str]] = {}
    for n in sorted(set(nids)):
        by.setdefault(ra.premise_of(n), []).append(ra.variant_of(n))
    out = {}
    for p, vs in sorted(by.items()):
        new = vs[:]
        rng.shuffle(new)
        out.update({f"{p}-{a}": f"{p}-{b}" for a, b in zip(vs, new, strict=True)})
    return out


def _relabel_measure(m: hy.Measure, mapping: dict[str, str]) -> hy.Measure:
    out = {}
    for (p, v), x in m.items():
        n = mapping.get(f"{p}-{v}", f"{p}-{v}")
        out[ra.premise_of(n), ra.variant_of(n)] = x
    return out


# -- formatação ------------------------------------------------------------------


def f(x, nd=2) -> str:
    if x is None:
        return "—"
    if isinstance(x, float) and math.isnan(x):
        return "n/d"
    return f"{x:.{nd}f}".replace(".", ",") if isinstance(x, float) else str(x)


def ci(c) -> str:
    return f"[{f(c[0])}; {f(c[1])}]"


def p_fmt(p) -> str:
    return "n/d" if p is None or math.isnan(p) else ("< 0,001" if p < 0.001 else f(p, 3))


def comp_table(comps: list[hy.Comparison], holm: bool = False) -> list[str]:
    head = "| Comparação | n | zeros | T+ | T− | p | método |"
    sep = "|---|---|---|---|---|---|---|"
    if holm:
        head += " p Holm | rejeita H0 |"
        sep += "---|---|"
    head += " rank-biserial | HL [IC 95%] |"
    sep += "---|---|"
    lines = [head, sep]
    for c in comps:
        side = "" if c.alternative == "greater" else " (bilateral)"
        row = (f"| {c.label}: {c.worse} − {c.better}{side} | {c.test.n} | {c.test.n_zero} | "
               f"{f(float(c.test.t_plus), 1)} | {f(float(c.test.t_minus), 1)} | "
               f"{p_fmt(c.test.p)} | {c.test.method} |")
        if holm:
            row += f" {p_fmt(c.p_holm)} | {'sim' if c.rejected else 'não'} |"
        row += f" {f(c.rbc)} | {f(c.hl)} {ci(c.hl_ci)} |"
        lines.append(row)
    return lines


def medians(m: hy.Measure, label: str) -> list[str]:
    row = [f"| {label} |"]
    for v in VARIANTS:
        xs = [x for (_, w), x in m.items() if w == v]
        row.append(f" {f(statistics.median(xs)) if xs else '—'} ({len(xs)}) |")
    return ["".join(row)]


def medians_header() -> list[str]:
    return ["| Fonte | " + " | ".join(VARIANTS) + " |", "|---|" + "---|" * len(VARIANTS)]


# -- relatório -------------------------------------------------------------------


def report(readings_all, issues, votes, votes_sec, words, genre_of, *, shuffle, reps):
    readings = ra.usable(readings_all)
    out: list[str] = ["# Análise da anotação", ""]
    if shuffle is not None:
        out += [f"> **TESTE COM CONDIÇÕES EMBARALHADAS (semente {shuffle}).** Os rótulos "
                "de condição foram permutados dentro de cada premissa. Nenhum número "
                "abaixo diz nada sobre as condições reais.", ""]

    # leitura
    out += ["## 1. Leitura das planilhas", "",
            "| Avaliador | histórias lidas | em blocos completos | marcações |",
            "|---|---|---|---|"]
    for r in sorted({x.rater for x in readings_all}):
        mine = [x for x in readings_all if x.rater == r]
        kept = [x for x in readings if x.rater == r]
        out.append(f"| {r} | {len(mine)} | {len(kept)} | {sum(len(x.marks) for x in kept)} |")
    out += ["", f"Problemas nas planilhas: {len(issues)}."]
    for i in issues:
        out.append(f"- {i.rater} {i.code}: {i.kind} {i.detail}")

    # concordância
    a = ag.agreement(readings, votes, reps=reps)
    out += ["", "## 2. Concordância", "",
            f"Narrativas com leitura: {a.n_narratives}; com duas leituras: {a.n_double}.", "",
            "| Medida | valor | IC 95% |", "|---|---|---|",
            f"| α de Krippendorff, humano × humano | {f(a.alpha_hh)} | {ci(a.alpha_hh_ci)} |",
            f"| κ de Cohen, humano × humano | {f(a.kappa_hh)} | {ci(a.kappa_hh_ci)} |",
            f"| κ de Cohen, juiz × humano | {f(a.kappa_jh)} | {ci(a.kappa_jh_ci)} |",
            "", "κ juiz × humano por condição (viés do juiz):", "",
            "| " + " | ".join(a.kappa_jh_by_variant) + " |",
            "|" + "---|" * len(a.kappa_jh_by_variant),
            "| " + " | ".join(f(v) for v in a.kappa_jh_by_variant.values()) + " |", "",
            f"- Juiz aceito (κ juiz × humano ≥ κ humano × humano): "
            f"**{'sim' if a.judge_accepted else 'não'}**",
            f"- Medida confiável (κ humano × humano ≥ 0,40): {'sim' if a.reliable else 'não'}",
            f"- Validação fraca (menos da metade com duas leituras): "
            f"{'sim' if a.weak_validation else 'não'}"]
    main_source = "juiz (40 premissas)" if a.judge_accepted else "humanos (subconjunto)"
    out += [f"- **Fonte dos testes principais: {main_source}**; a outra vai ao lado."]

    hm, jm = hy.human_measure(readings), hy.judge_measure(votes)
    out += ["", "## 3. Violações por narrativa (mediana, n entre parênteses)", ""]
    out += medians_header() + medians(hm, "humanos") + medians(jm, "juiz")

    # H1/H2
    out += ["", "## 4. H1 e H2 (Wilcoxon unilateral, Holm sobre os dois)", ""]
    for name, m in (("Humanos", hm), ("Juiz", jm)):
        out += [f"**{name}**", ""] + comp_table(hy.primary(m, reps), holm=True) + [""]

    # peso dramático
    w = hy.human_weight(readings)
    out += ["## 5. Peso dramático (humanos; bilateral, α = 0,05)", ""]
    out += medians_header() + medians(w, "peso") + [""]
    out += comp_table([hy.compare(w, "peso", "c1i", "c2", "two-sided", reps),
                       hy.compare(w, "peso", "c2", "c3", "two-sided", reps)])
    out += ["", "Sentido forte de H1/H2 só se a condição de menos violações não tiver "
            "peso significativamente menor (rank-biserial > 0 aqui = C1i/C2 com mais peso)."]

    # concentração
    out += ["", "## 6. Predição de concentração: C2 − C3 por classe (fora de Holm)", ""]
    for name, fn, src in (("Humanos (referência)", hy.human_measure, readings),
                          ("Juiz (secundário)", hy.judge_measure, votes)):
        comps = [hy.compare(fn(src, k), k, "c2", "c3", "greater", reps) for k in ra.TYPES]
        out += [f"**{name}**", ""] + comp_table(comps) + [""]

    # exploratórias
    out += ["## 7. Exploratórias (sem correção)", "", "**C1 oneshot × C3**", ""]
    out += comp_table([hy.compare(hm, "humanos", "c1o", "c3", "two-sided", reps),
                       hy.compare(jm, "juiz", "c1o", "c3", "two-sided", reps),
                       hy.compare(w, "peso", "c1o", "c3", "two-sided", reps)])
    out += ["", "**Por gênero (descritivo: mediana das diferenças e HL)**", "",
            "| Fonte | Comparação | gênero | n | mediana d | HL |", "|---|---|---|---|---|---|"]
    for name, m in (("humanos", hm), ("juiz", jm)):
        for lab, worse, better in hy.PRIMARY:
            pairs = hy.paired(m, worse, better)
            for g in sorted(set(genre_of.values())):
                d = [x for p, x in pairs if genre_of.get(p) == g]
                if d:
                    out.append(f"| {name} | {lab} | {g} | {len(d)} | "
                               f"{f(float(statistics.median(d)))} | {f(hy.hodges_lehmann(d))} |")

    # sensibilidade
    out += ["", "## 8. Sensibilidade por mil palavras (NÃO pré-registrada, descritiva)", ""]
    for name, m in (("Humanos", hm), ("Juiz", jm)):
        rate = hy.per_thousand_words(m, words)
        out += [f"**{name}**", ""] + comp_table(
            [hy.compare(rate, lab, wv, bv, "greater", reps) for lab, wv, bv in hy.PRIMARY]) + [""]

    # secundário
    out += ["## 9. Modelo secundário (juiz, 8 premissas, exploratório)", ""]
    sec_e = hy.judge_measure(votes_sec, "E")
    out += medians_header() + medians(sec_e, "flags E") + medians(
        hy.judge_measure(votes_sec), "total") + [""]
    out += comp_table([hy.compare(sec_e, "E", "c2", "c3", "greater", reps)])
    out += ["", "A classificação de cada recusa do validador vem do log (`audit_corpus.py`)."]
    return "\n".join(out) + "\n", a


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("sheets", type=Path)
    ap.add_argument("--key", type=Path, default=CORPUS / "chave.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shuffle", type=int, default=None)
    ap.add_argument("--reps", type=int, default=hy.BOOT_REPS)
    args = ap.parse_args(argv)

    readings, issues = ra.read_all(args.sheets, args.key)
    if args.shuffle is None and not readings:
        print("nenhuma planilha humana lida: o juiz por condição não se olha antes "
              "dos dados humanos (use --shuffle para testar)", file=sys.stderr)
        return 2
    votes = ra.read_votes(CORPUS / "juiz" / "gemini" / "voto")
    votes_sec = ra.read_votes(CORPUS / "juiz" / "deepseek" / "voto")
    words = words_of(MAIN)
    if args.shuffle is not None:
        mp = shuffle_map(votes, args.shuffle)
        mp_sec = shuffle_map(votes_sec, args.shuffle)
        readings = [replace(r, narrative_id=mp[r.narrative_id]) for r in readings]
        votes = {mp[n]: m for n, m in votes.items()}
        votes_sec = {mp_sec[n]: m for n, m in votes_sec.items()}
        words = _relabel_measure(words, mp)

    text, _ = report(readings, issues, votes, votes_sec, words, genres(),
                     shuffle=args.shuffle, reps=args.reps)
    args.out.mkdir(parents=True, exist_ok=True)
    name = "analise_embaralhada.md" if args.shuffle is not None else "analise.md"
    (args.out / name).write_text(text, encoding="utf-8")
    print(f"gravado: {args.out / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
