"""
Testes da concordância: unidades, κ, α, bootstrap e critério.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest
from statsmodels.stats.inter_rater import cohens_kappa

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import agreement as ag  # noqa: E402
from read_annotations import Reading  # noqa: E402


def R(rater, nid, *marks, block=1):
    return Reading(rater, nid, block, frozenset(marks), not marks, 3)


def rows(pairs, premise="c01", variant="c2"):
    return [ag.Row(premise, variant, x, y) for x, y in pairs]


# -- unidades --------------------------------------------------------------------


def test_closed_universe_of_paragraph_by_type():
    hh, jh = ag.unit_pairs([R("A", "c01-c2", (2, "E")), R("B", "c01-c2")], {})
    assert len(hh) == 30 and jh == []
    assert sum(r.x for r in hh) == 1 and sum(r.y for r in hh) == 0


def test_human_pair_is_ordered_by_rater_letter():
    hh, _ = ag.unit_pairs([R("C", "c01-c2"), R("A", "c01-c2", (5, "R"))], {})
    assert sum(r.x for r in hh) == 1  # x = A, mesmo listado depois


def test_single_reading_enters_judge_but_not_human_agreement():
    votes = {"c01-c3": frozenset({(1, "E")})}
    hh, jh = ag.unit_pairs([R("A", "c01-c3", (1, "E"))], votes)
    assert hh == [] and len(jh) == 30 and all(r.x == r.y for r in jh)


def test_judge_is_paired_with_each_of_two_readings():
    votes = {"c01-c3": frozenset({(1, "E")})}
    _, jh = ag.unit_pairs([R("A", "c01-c3", (1, "E")), R("B", "c01-c3")], votes)
    assert len(jh) == 60 and sum(r.x for r in jh) == 2 and sum(r.y for r in jh) == 1


def test_narrative_without_vote_stays_out_of_judge_agreement():
    _, jh = ag.unit_pairs([R("A", "c01-c3")], {"c02-c3": frozenset()})
    assert jh == []


def test_more_than_two_readings_or_repeated_rater_is_refused():
    with pytest.raises(ValueError):
        ag.unit_pairs([R("A", "c01-c2"), R("B", "c01-c2"), R("C", "c01-c2")], {})
    with pytest.raises(ValueError):
        ag.unit_pairs([R("A", "c01-c2"), R("A", "c01-c2")], {})


def test_rows_carry_premise_and_variant():
    hh, _ = ag.unit_pairs([R("A", "c07-c1o"), R("B", "c07-c1o")], {})
    assert {(r.premise, r.variant) for r in hh} == {("c07", "c1o")}


# -- κ e α -----------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_kappa_matches_statsmodels(seed):
    rng = random.Random(seed)
    data = [(int(rng.random() < 0.2), int(rng.random() < 0.3)) for _ in range(200)]
    table = np.zeros((2, 2))
    for x, y in data:
        table[x, y] += 1
    assert ag.cohen_kappa(rows(data)) == pytest.approx(cohens_kappa(table).kappa)


def test_kappa_edge_cases():
    assert ag.cohen_kappa(rows([(1, 1), (0, 0), (0, 0)])) == pytest.approx(1)
    assert math.isnan(ag.cohen_kappa(rows([(0, 0)] * 5)))
    assert math.isnan(ag.cohen_kappa([]))


@pytest.mark.parametrize("seed", range(5))
def test_alpha_matches_the_coincidence_matrix_formula(seed):
    # Duas codificações, nominal binário: α = 1 − (n − 1)·d / (n0·n1),
    # n = 2N valores, d = unidades discordantes, n0/n1 = contagens de cada valor.
    rng = random.Random(seed)
    data = [(int(rng.random() < 0.2), int(rng.random() < 0.3)) for _ in range(150)]
    n = 2 * len(data)
    d = sum(x != y for x, y in data)
    n1 = sum(x + y for x, y in data)
    expected = 1 - (n - 1) * d / ((n - n1) * n1)
    assert ag.kripp_alpha(rows(data)) == pytest.approx(expected)


def test_alpha_does_not_depend_on_the_order_of_the_readings():
    data = [(1, 0)] * 3 + [(0, 0)] * 20 + [(1, 1)] * 4 + [(0, 1)] * 7
    assert ag.kripp_alpha(rows(data)) == pytest.approx(
        ag.kripp_alpha(rows([(y, x) for x, y in data])))


# -- bootstrap -------------------------------------------------------------------


def _two_premises():
    good = rows([(1, 1)] * 5 + [(0, 0)] * 25, premise="c01")
    bad = rows([(1, 0)] * 5 + [(0, 1)] * 5 + [(0, 0)] * 20, premise="c02")
    return good + bad


def test_bootstrap_is_deterministic_and_brackets_the_estimate():
    data = _two_premises()
    ci = ag.bootstrap_ci(data, ag.cohen_kappa, reps=300)
    assert ci == ag.bootstrap_ci(data, ag.cohen_kappa, reps=300)
    assert ci[0] <= ag.cohen_kappa(data) <= ci[1]


def test_bootstrap_resamples_whole_premises():
    # Com duas premissas, só há 3 amostras distintas: {c01,c01}, {c02,c02}, {c01,c02}.
    data = _two_premises()
    possible = {round(ag.cohen_kappa(s), 9) for s in (
        [r for r in data if r.premise == "c01"] * 2,
        [r for r in data if r.premise == "c02"] * 2,
        data)}
    lo, hi = ag.bootstrap_ci(data, ag.cohen_kappa, reps=300)
    assert min(possible) == pytest.approx(lo) and max(possible) == pytest.approx(hi)


def test_bootstrap_with_one_premise_has_no_interval():
    assert all(math.isnan(v) for v in ag.bootstrap_ci(rows([(1, 1), (0, 0)]), ag.cohen_kappa))


# -- critério --------------------------------------------------------------------


def _noisy(rng, units, truth, level):
    return frozenset(u for u in units if (u in truth) != (rng.random() < level))


def _design(judge_noise: float, human_noise: float, seed=0):
    """12 premissas × 4 variantes, duas leituras por narrativa, verdade plantada."""
    rng = random.Random(seed)
    readings, votes = [], {}
    for i in range(1, 13):
        for v in ("c1o", "c1i", "c2", "c3"):
            nid = f"c{i:02d}-{v}"
            truth = {(p, t) for p in range(1, 11) for t in "ECR" if rng.random() < 0.08}
            units = [(p, t) for p in range(1, 11) for t in "ECR"]

            readings += [R("A", nid, *_noisy(rng, units, truth, human_noise)),
                         R("B", nid, *_noisy(rng, units, truth, human_noise))]
            votes[nid] = _noisy(rng, units, truth, judge_noise)
    return readings, votes


def test_judge_as_good_as_humans_is_accepted():
    a = ag.agreement(*_design(judge_noise=0.0, human_noise=0.03), reps=200)
    assert a.judge_accepted and a.reliable and not a.weak_validation
    assert a.n_narratives == 48 and a.n_double == 48
    assert set(a.kappa_jh_by_variant) == {"c1o", "c1i", "c2", "c3"}


def test_noisy_judge_is_rejected():
    a = ag.agreement(*_design(judge_noise=0.10, human_noise=0.02), reps=200)
    assert not a.judge_accepted


def test_low_human_agreement_is_flagged_unreliable():
    a = ag.agreement(*_design(judge_noise=0.0, human_noise=0.10), reps=200)
    assert not a.reliable


def test_weak_validation_when_fewer_than_half_have_two_readings():
    readings, votes = _design(0.0, 0.03)
    single = [r for r in readings if r.rater == "A" or r.narrative_id < "c06"]
    a = ag.agreement(single, votes, reps=50)
    assert a.n_double == 20 and a.n_narratives == 48 and a.weak_validation


def _agr(k_hh, k_jh, n_double=48):
    return ag.Agreement(48, n_double, k_hh, (0, 1), 0.5, (0, 1), k_jh, (0, 1), {})


def test_criterion_boundaries():
    assert _agr(0.55, 0.55).judge_accepted           # empate: "pelo menos tanto quanto"
    assert not _agr(0.55, 0.549).judge_accepted
    assert not _agr(0.55, math.nan).judge_accepted
    assert _agr(0.40, 0.3).reliable and not _agr(0.399, 0.3).reliable
    assert not _agr(0.5, 0.5, n_double=24).weak_validation   # metade exata não é fraca
    assert _agr(0.5, 0.5, n_double=23).weak_validation
