"""
Testes dos testes de hipótese.
"""

from __future__ import annotations

import itertools
import math
import random
import sys
from pathlib import Path

import pytest
from scipy.stats import wilcoxon as sp_wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import hypotheses as hy  # noqa: E402
from read_annotations import Reading  # noqa: E402


def _brute_p(d):
    """p unilateral (T+ ≥ obs) enumerando todos os vetores de sinais."""
    nz = [x for x in d if x != 0]
    ranks = hy._midranks([abs(x) for x in nz])
    obs = sum(r for r, x in zip(ranks, nz, strict=True) if x > 0)
    hits = sum(
        sum(r for r, s in zip(ranks, signs, strict=True) if s) >= obs - 1e-9
        for signs in itertools.product([0, 1], repeat=len(nz)))
    return hits / 2 ** len(nz)


# -- Wilcoxon --------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(6))
def test_exact_matches_scipy_without_ties(seed):
    rng = random.Random(seed)
    d = [m * rng.choice([-1, 1]) for m in rng.sample(range(1, 31), 12)]  # |d| distintos
    ours = hy.wilcoxon(d)
    ref = sp_wilcoxon(d, alternative="greater", method="exact")
    assert ours.method == "exato" and ours.p == pytest.approx(ref.pvalue)


@pytest.mark.parametrize("seed", range(6))
def test_exact_with_ties_and_zeros_matches_brute_force(seed):
    rng = random.Random(seed)
    d = [rng.choice([-1.5, -1, -0.5, 0, 0.5, 1, 1, 1.5, 2]) for _ in range(12)]
    w = hy.wilcoxon(d)
    assert w.method == "exato" and w.p == pytest.approx(_brute_p(d))
    assert w.n == 12 and w.n_zero == d.count(0)


@pytest.mark.parametrize("seed", range(4))
def test_normal_matches_scipy_approx_with_ties(seed):
    rng = random.Random(seed)
    d = [rng.choice([-2, -1, 0, 1, 1, 2, 3]) for _ in range(40)]
    ours = hy.wilcoxon(d)
    ref = sp_wilcoxon(d, alternative="greater", method="approx", zero_method="wilcox",
                      correction=False)
    assert ours.method == "normal" and ours.p == pytest.approx(ref.pvalue)


def test_method_switches_at_twenty_nonzero():
    assert hy.wilcoxon([1] * 20 + [0] * 5).method == "exato"
    assert hy.wilcoxon([1] * 21).method == "normal"


def test_two_sided_is_symmetric():
    d = [1, 2, -1, 3, 0.5, 2, -0.5, 1]
    assert hy.wilcoxon(d, "two-sided").p == pytest.approx(
        hy.wilcoxon([-x for x in d], "two-sided").p)
    assert hy.wilcoxon(d, "two-sided").p == pytest.approx(min(1, 2 * hy.wilcoxon(d).p))


def test_all_zero_differences_give_p_one():
    w = hy.wilcoxon([0, 0, 0])
    assert w.p == 1.0 and w.n_zero == 3 and math.isnan(hy.rank_biserial(w))


# -- efeito ----------------------------------------------------------------------


def test_rank_biserial_extremes_and_formula():
    assert hy.rank_biserial(hy.wilcoxon([1, 2, 3])) == 1
    assert hy.rank_biserial(hy.wilcoxon([-1, -2, -3])) == -1
    w = hy.wilcoxon([1, -2, 3, 4, 0])
    assert hy.rank_biserial(w) == pytest.approx((w.t_plus - w.t_minus) / 10)


def test_hodges_lehmann_is_median_of_walsh_averages():
    assert hy.hodges_lehmann([1, 2, 3]) == 2           # 1, 1.5, 2, 2, 2.5, 3
    assert hy.hodges_lehmann([0, 0, 4]) == 1           # 0, 0, 2, 0, 2, 4 → zeros contam


def test_hl_interval_is_deterministic_and_brackets():
    d = [1, 0, 2, -1, 1.5, 0.5, 3, 0, 1, 2, -0.5, 1]
    ci = hy.hl_ci(d, reps=500)
    assert ci == hy.hl_ci(d, reps=500) and ci[0] <= hy.hodges_lehmann(d) <= ci[1]


# -- medidas e pareamento --------------------------------------------------------


def R(rater, nid, *marks, weight=3):
    return Reading(rater, nid, 1, frozenset(marks), not marks, weight)


def test_human_measure_is_the_mean_of_readings_and_filters_class():
    rs = [R("A", "c01-c2", (1, "E"), (2, "C")), R("B", "c01-c2", (1, "E")),
          R("A", "c01-c3")]
    assert hy.human_measure(rs) == {("c01", "c2"): 1.5, ("c01", "c3"): 0.0}
    assert hy.human_measure(rs, "E") == {("c01", "c2"): 1.0, ("c01", "c3"): 0.0}


def test_human_weight_is_the_mean():
    rs = [R("A", "c01-c2", weight=2), R("B", "c01-c2", weight=5)]
    assert hy.human_weight(rs) == {("c01", "c2"): 3.5}


def test_judge_measure_counts_vote_marks():
    votes = {"c01-c3": frozenset({(1, "E"), (4, "R")})}
    assert hy.judge_measure(votes) == {("c01", "c3"): 2.0}
    assert hy.judge_measure(votes, "R") == {("c01", "c3"): 1.0}


def test_paired_difference_points_in_the_direction_of_the_hypothesis():
    m = {("c01", "c1i"): 3, ("c01", "c2"): 1, ("c02", "c2"): 2}  # c02 sem c1i
    assert hy.paired(m, "c1i", "c2") == [("c01", 2)]


def test_per_thousand_words():
    assert hy.per_thousand_words({("c01", "c2"): 2}, {("c01", "c2"): 500}) == {
        ("c01", "c2"): 4}




# -- H1/H2 com efeito plantado ---------------------------------------------------


def _planted(effect1, effect2, n=40, seed=0):
    rng = random.Random(seed)
    m = {}
    for p in range(1, n + 1):
        base = rng.choice([1, 2, 3, 4])
        m[f"c{p:02d}", "c1i"] = base + effect1 + rng.choice([-1, 0, 1])
        m[f"c{p:02d}", "c2"] = base + rng.choice([-1, 0, 1])
        m[f"c{p:02d}", "c3"] = base - effect2 + rng.choice([-1, 0, 1])
    return m


def test_planted_effects_are_detected_with_holm():
    h1, h2 = hy.primary(_planted(1.5, 1.5), reps=200)
    assert (h1.label, h2.label) == ("H1", "H2")
    assert h1.rejected and h2.rejected and h1.rbc > 0.5 and h2.hl > 0.5


def test_effect_only_in_h2_is_found_only_in_h2():
    h1, h2 = hy.primary(_planted(0, 2), reps=200)
    assert h2.rejected and not h1.rejected


def test_reversed_effect_is_not_significant_in_a_one_sided_test():
    h1, _ = hy.primary(_planted(-2, 0), reps=200)
    assert h1.test.p > 0.9 and h1.rbc < 0 and not h1.rejected


def test_holm_adjustment():
    m = _planted(1.5, 0.4, seed=3)
    h1, h2 = hy.primary(m, reps=50)
    ps = sorted([h1.test.p, h2.test.p])
    adj = sorted([h1.p_holm, h2.p_holm])
    assert adj[0] == pytest.approx(min(1, 2 * ps[0]))
    assert adj[1] == pytest.approx(max(adj[0], ps[1]))




def test_hl_bootstrap_resamples_n_premises(monkeypatch):
    sizes = []
    real = hy.hodges_lehmann
    monkeypatch.setattr(hy, "hodges_lehmann", lambda d: sizes.append(len(d)) or real(d))
    hy.hl_ci([1, 2, 3, 4, 5], reps=20)
    assert sizes == [5] * 20
