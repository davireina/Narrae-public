"""Concordância da anotação: α de Krippendorff e κ de Cohen entre os humanos, κ do
juiz contra os humanos, e o critério de aceitação do juiz do pré-registro.

**Unidade:** (narrativa, parágrafo, tipo), presença ou ausência da
marcação. O universo é fechado: todos os `n_par` × 3 pares de cada narrativa
entram, inclusive os que ninguém marcou (o κ desconta a concordância por acaso,
que esses zeros inflariam na porcentagem simples).

**Agregação (definida antes dos dados humanos):**
- humano × humano: narrativas com DUAS leituras; uma linha por unidade,
  (leitura do avaliador de menor letra, a outra). A ordem só importa ao κ de
  Cohen (proporções por lado); o α, que não depende dela, sai ao lado.
- juiz × humano: narrativas com ≥1 leitura e voto do juiz; uma linha por
  (unidade, leitura), (juiz, leitura). Narrativa de uma leitura entra aqui.

Critério: juiz aceito se κ juiz × humano ≥ κ humano × humano; κ humano × humano
< 0,40 → medida pouco confiável; menos da metade das narrativas com duas
leituras → validação do juiz fraca. Intervalos de 95% por bootstrap sobre as
PREMISSAS (as quatro variantes de uma premissa saem juntas).

A condição só entra no κ juiz × humano POR VARIANTE (viés do juiz).
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import krippendorff
import numpy as np
from read_annotations import TYPES, Mark, Reading, premise_of, variant_of

KAPPA_FLOOR = 0.40
BOOT_REPS = 2000
BOOT_SEED = 20261113


@dataclass(frozen=True)
class Row:
    premise: str
    variant: str
    x: int
    y: int


def unit_pairs(
    readings: Sequence[Reading], votes: dict[str, frozenset[Mark]], n_par: int = 10
) -> tuple[list[Row], list[Row]]:
    by_nid: dict[str, list[Reading]] = {}
    for r in readings:
        by_nid.setdefault(r.narrative_id, []).append(r)
    units = [(p, t) for p in range(1, n_par + 1) for t in TYPES]
    hh: list[Row] = []
    jh: list[Row] = []
    for nid in sorted(by_nid):
        rs = sorted(by_nid[nid], key=lambda r: r.rater)
        if len({r.rater for r in rs}) != len(rs) or len(rs) > 2:
            raise ValueError(f"{nid}: leituras repetidas ou mais de duas")
        prem, var = premise_of(nid), variant_of(nid)
        if len(rs) == 2:
            a, b = rs
            hh += [Row(prem, var, int(u in a.marks), int(u in b.marks)) for u in units]
        if nid in votes:
            for r in rs:
                jh += [Row(prem, var, int(u in votes[nid]), int(u in r.marks)) for u in units]
    return hh, jh


def cohen_kappa(rows: Sequence[Row]) -> float:
    """κ de Cohen para duas codificações binárias: (po − pe) / (1 − pe)."""
    n = len(rows)
    if n == 0:
        return math.nan
    po = sum(r.x == r.y for r in rows) / n
    px = sum(r.x for r in rows) / n
    py = sum(r.y for r in rows) / n
    pe = px * py + (1 - px) * (1 - py)
    return math.nan if pe == 1 else (po - pe) / (1 - pe)


def kripp_alpha(rows: Sequence[Row]) -> float:
    """α de Krippendorff nominal, duas codificações por unidade."""
    if not rows:
        return math.nan
    data = np.array([[r.x for r in rows], [r.y for r in rows]], dtype=float)
    if len(np.unique(data)) < 2:
        return math.nan
    return float(krippendorff.alpha(reliability_data=data, level_of_measurement="nominal"))


def bootstrap_ci(
    rows: Sequence[Row], stat: Callable[[Sequence[Row]], float],
    reps: int = BOOT_REPS, seed: int = BOOT_SEED,
) -> tuple[float, float]:
    """IC de 95% por percentis, reamostrando premissas com reposição."""
    by_prem: dict[str, list[Row]] = {}
    for r in rows:
        by_prem.setdefault(r.premise, []).append(r)
    prems = sorted(by_prem)
    if len(prems) < 2:
        return (math.nan, math.nan)
    rng = random.Random(seed)
    values = []
    for _ in range(reps):
        sample = [r for p in rng.choices(prems, k=len(prems)) for r in by_prem[p]]
        v = stat(sample)
        if not math.isnan(v):
            values.append(v)
    if not values:
        return (math.nan, math.nan)
    lo, hi = np.percentile(values, [2.5, 97.5])
    return (float(lo), float(hi))


@dataclass(frozen=True)
class Agreement:
    n_narratives: int
    n_double: int
    kappa_hh: float
    kappa_hh_ci: tuple[float, float]
    alpha_hh: float
    alpha_hh_ci: tuple[float, float]
    kappa_jh: float
    kappa_jh_ci: tuple[float, float]
    kappa_jh_by_variant: dict[str, float]

    @property
    def judge_accepted(self) -> bool:
        return not math.isnan(self.kappa_jh) and self.kappa_jh >= self.kappa_hh

    @property
    def reliable(self) -> bool:
        return self.kappa_hh >= KAPPA_FLOOR

    @property
    def weak_validation(self) -> bool:
        return self.n_double < self.n_narratives / 2


def agreement(
    readings: Sequence[Reading], votes: dict[str, frozenset[Mark]], n_par: int = 10,
    reps: int = BOOT_REPS, seed: int = BOOT_SEED,
) -> Agreement:
    hh, jh = unit_pairs(readings, votes, n_par)
    by_var: dict[str, list[Row]] = {}
    for r in jh:
        by_var.setdefault(r.variant, []).append(r)
    return Agreement(
        n_narratives=len({r.narrative_id for r in readings}),
        n_double=len(hh) // (n_par * len(TYPES)),
        kappa_hh=cohen_kappa(hh),
        kappa_hh_ci=bootstrap_ci(hh, cohen_kappa, reps, seed),
        alpha_hh=kripp_alpha(hh),
        alpha_hh_ci=bootstrap_ci(hh, kripp_alpha, reps, seed),
        kappa_jh=cohen_kappa(jh),
        kappa_jh_ci=bootstrap_ci(jh, cohen_kappa, reps, seed),
        kappa_jh_by_variant={v: cohen_kappa(rs) for v, rs in sorted(by_var.items())},
    )
