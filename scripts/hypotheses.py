"""Testes das hipóteses, conforme o pré-registro e as regras definidas antes dos
dados humanos.

**Medida por narrativa:** número de pares (parágrafo, tipo) marcados. Humanos:
média das leituras utilizáveis da narrativa (uma ou duas). Juiz: o voto. `cls`
restringe a um tipo (E, C ou R) para a predição de concentração.

**Comparação pareada por premissa:** d = medida(pior) − medida(melhor), na
direção da hipótese (H1: C1i − C2; H2: C2 − C3); d > 0 favorece a hipótese. Só
entram premissas com as duas condições medidas.

**Wilcoxon** (signed-rank): zeros descartados, postos médios nos empates de |d|.
p EXATO pela distribuição de troca de sinais quando há até `EXACT_MAX`
diferenças não nulas; acima disso, aproximação normal com correção de empates
(sem correção de continuidade, como o `scipy`).

**Efeito:** rank-biserial = (T+ − T−) / (T+ + T−), sobre as não nulas;
Hodges-Lehmann = mediana das médias de Walsh (todas as d, zeros inclusos), com
IC de 95% por bootstrap sobre as premissas. **Holm** só sobre H1 e H2.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
from read_annotations import Mark, Reading, premise_of, variant_of
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

EXACT_MAX = 20
BOOT_REPS = 2000
BOOT_SEED = 20261113
ALPHA_FAMILY = 0.05

Measure = dict[tuple[str, str], float]  # (premissa, variante) → valor

PRIMARY = (("H1", "c1i", "c2"), ("H2", "c2", "c3"))


# -- medidas ---------------------------------------------------------------------


def _count(marks: Iterable[Mark], cls: str | None) -> int:
    return sum(1 for _, t in marks if cls is None or t == cls)


def human_measure(readings: Sequence[Reading], cls: str | None = None) -> Measure:
    by: dict[str, list[int]] = {}
    for r in readings:
        by.setdefault(r.narrative_id, []).append(_count(r.marks, cls))
    return {(premise_of(n), variant_of(n)): statistics.fmean(c) for n, c in by.items()}


def human_weight(readings: Sequence[Reading]) -> Measure:
    by: dict[str, list[int]] = {}
    for r in readings:
        if r.weight is not None:
            by.setdefault(r.narrative_id, []).append(r.weight)
    return {(premise_of(n), variant_of(n)): statistics.fmean(w) for n, w in by.items()}


def judge_measure(votes: dict[str, frozenset[Mark]], cls: str | None = None) -> Measure:
    return {(premise_of(n), variant_of(n)): float(_count(m, cls)) for n, m in votes.items()}


def per_thousand_words(measure: Measure, words: Measure) -> Measure:
    """Sensibilidade NÃO pré-registrada: contagem por mil palavras."""
    return {k: 1000 * v / words[k] for k, v in measure.items()}


def paired(measure: Measure, worse: str, better: str) -> list[tuple[str, float]]:
    prems = sorted({p for p, _ in measure})
    return [(p, measure[p, worse] - measure[p, better])
            for p in prems if (p, worse) in measure and (p, better) in measure]


# -- Wilcoxon --------------------------------------------------------------------


def _midranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def _exact_null(ranks: Sequence[float]) -> dict[int, int]:
    """Distribuição de 2·T+ sob H0 (cada sinal ± com prob. 1/2): contagens
    sobre os 2^n vetores de sinais. Postos médios são múltiplos de 1/2,
    então 2·posto é inteiro."""
    dist = {0: 1}
    for r in ranks:
        step = round(2 * r)
        nxt: dict[int, int] = {}
        for s, c in dist.items():
            nxt[s] = nxt.get(s, 0) + c
            nxt[s + step] = nxt.get(s + step, 0) + c
        dist = nxt
    return dist


@dataclass(frozen=True)
class Wilcoxon:
    n: int          # premissas pareadas
    n_zero: int     # diferenças nulas (descartadas)
    t_plus: float
    t_minus: float
    p: float
    method: str     # "exato" | "normal"


def wilcoxon(d: Sequence[float], alternative: str = "greater") -> Wilcoxon:
    """`greater`: H1 é d > 0. `two-sided`: bilateral."""
    nz = [x for x in d if x != 0]
    ranks = _midranks([abs(x) for x in nz])
    t_plus = sum(r for r, x in zip(ranks, nz, strict=True) if x > 0)
    t_minus = sum(ranks) - t_plus
    n = len(nz)
    if n == 0:
        return Wilcoxon(len(d), len(d), 0.0, 0.0, 1.0, "exato")
    if n <= EXACT_MAX:
        dist = _exact_null(ranks)
        total = 2 ** n
        obs = round(2 * t_plus)
        p_ge = sum(c for s, c in dist.items() if s >= obs) / total
        p_le = sum(c for s, c in dist.items() if s <= obs) / total
        method = "exato"
    else:
        mean = n * (n + 1) / 4
        ties = {}
        for r in ranks:
            ties[r] = ties.get(r, 0) + 1
        var = n * (n + 1) * (2 * n + 1) / 24 - sum(t**3 - t for t in ties.values()) / 48
        z = (t_plus - mean) / math.sqrt(var)
        p_ge, p_le = float(norm.sf(z)), float(norm.cdf(z))
        method = "normal"
    p = p_ge if alternative == "greater" else min(1.0, 2 * min(p_ge, p_le))
    return Wilcoxon(len(d), len(d) - n, t_plus, t_minus, p, method)


# -- efeito ----------------------------------------------------------------------


def rank_biserial(w: Wilcoxon) -> float:
    total = w.t_plus + w.t_minus
    return math.nan if total == 0 else (w.t_plus - w.t_minus) / total


def hodges_lehmann(d: Sequence[float]) -> float:
    if not d:
        return math.nan
    walsh = [(d[i] + d[j]) / 2 for i in range(len(d)) for j in range(i, len(d))]
    return float(statistics.median(walsh))


def hl_ci(d: Sequence[float], reps: int = BOOT_REPS, seed: int = BOOT_SEED) -> tuple[float, float]:
    """IC de 95% por bootstrap: cada d é uma premissa, reamostrada com reposição."""
    if len(d) < 2:
        return (math.nan, math.nan)
    rng = random.Random(seed)
    values = [hodges_lehmann(rng.choices(list(d), k=len(d))) for _ in range(reps)]
    lo, hi = np.percentile(values, [2.5, 97.5])
    return (float(lo), float(hi))


# -- resultado -------------------------------------------------------------------


@dataclass(frozen=True)
class Comparison:
    label: str
    worse: str
    better: str
    alternative: str
    test: Wilcoxon
    rbc: float
    hl: float
    hl_ci: tuple[float, float]
    p_holm: float | None = None
    rejected: bool | None = None
    diffs: tuple[tuple[str, float], ...] = field(default=(), repr=False)


def compare(measure: Measure, label: str, worse: str, better: str,
            alternative: str = "greater", reps: int = BOOT_REPS,
            seed: int = BOOT_SEED) -> Comparison:
    pairs = paired(measure, worse, better)
    d = [x for _, x in pairs]
    w = wilcoxon(d, alternative)
    return Comparison(label, worse, better, alternative, w, rank_biserial(w),
                      hodges_lehmann(d), hl_ci(d, reps, seed), diffs=tuple(pairs))


def primary(measure: Measure, reps: int = BOOT_REPS, seed: int = BOOT_SEED) -> list[Comparison]:
    """H1 e H2, unilaterais, com Holm sobre os dois (α familiar 0,05)."""
    comps = [compare(measure, lab, w, b, "greater", reps, seed) for lab, w, b in PRIMARY]
    rejected, p_adj, _, _ = multipletests([c.test.p for c in comps], ALPHA_FAMILY, "holm")
    return [Comparison(**{**c.__dict__, "p_holm": float(pa), "rejected": bool(rj)})
            for c, pa, rj in zip(comps, p_adj, rejected, strict=True)]
