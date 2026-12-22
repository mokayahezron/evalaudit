"""Tests for evalaudit.power.

Written before the implementation. Make these pass.

Three kinds of check run here.

External. The independent two-proportion arithmetic is checked against
statsmodels and against the two sample size figures every textbook prints
for it, 97 per group for 0.40 against 0.60 and 388 per group for 0.50
against 0.60. The paired arithmetic is checked against Connor's published
formula written in its odds ratio parameterisation, which is a different
algebraic route to the same number, and against the one-sample binomial
formula it collapses to when every pair is discordant.

Simulation. Data is generated at the reported detectable difference and run
through the tests evalaudit actually ships, compare_paired and
compare_independent. The rejection rate has to come out near the power that
was asked for. This is the check that catches a formula that is internally
tidy and wrong.

Inverse consistency. The two entry points solve one relation in opposite
directions. Fed a difference in reach that detectable_effect reports for n
items, min_sample_size has to give back what its docstring says. That is n
or n + 1 on a paired design, since sizes round up to whole items. On an
independent design, sized in the same direction, it is n / 2 rounded up or
one item more a group. One item short of the answer has to fall short.
"""

import dataclasses
import decimal
import functools
import math
import re

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.proportion import (
    power_proportions_2indep,
    samplesize_proportions_2indep_onetail,
)

from evalaudit import PowerResult, detectable_effect, min_sample_size
from evalaudit._types import _rate
from evalaudit.power import (
    _DEFAULT_DISCORDANCE,
    _REFERENCE_DIFFERENCE,
    _power_independent,
    _power_paired,
)


def _z(alpha, power):
    return stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)


# --------------------------------------------------------------------------
# Independent binary, against statsmodels and published tables
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "baseline, mde, expected_per_group",
    [
        # The two figures every sample size table prints for the
        # two-proportion test at 5% and 80%.
        (0.40, 0.20, 97),
        (0.50, 0.10, 388),
    ],
    ids=["40-vs-60", "50-vs-60"],
)
def test_independent_matches_published_tables(baseline, mde, expected_per_group):
    r = min_sample_size(mde, baseline=baseline, paired=False)
    assert r.n_per_group == expected_per_group
    assert r.n == 2 * expected_per_group


@pytest.mark.parametrize(
    "baseline, mde",
    [(0.5, 0.1), (0.4, 0.2), (0.7, 0.1), (0.9, 0.05), (0.3, 0.05), (0.5, 0.02)],
)
@pytest.mark.parametrize("power", [0.8, 0.9])
def test_independent_sample_size_matches_statsmodels(baseline, mde, power):
    """statsmodels solves the same pooled normal approximation."""
    r = min_sample_size(mde, baseline=baseline, power=power, paired=False)
    expected = samplesize_proportions_2indep_onetail(
        mde, baseline, power, alternative="two-sided"
    )
    assert r.n_per_group == int(np.ceil(expected))


@pytest.mark.parametrize(
    "baseline, mde, n_per_group",
    [(0.5, 0.1, 388), (0.4, 0.2, 97), (0.7, 0.1, 294), (0.9, 0.05, 435)],
)
def test_independent_power_matches_statsmodels(baseline, mde, n_per_group):
    """The power function agrees with statsmodels to the far tail.

    statsmodels adds the probability of rejecting on the wrong side, which
    the closed-form sample size formula leaves out. That term is under 1e-5
    at any setting a real eval runs, and leaving it out is what lets the
    two entry points invert each other, up to floating-point rounding and
    the rounding up to whole items.
    """
    ours = _power_independent(n_per_group, baseline, mde, 0.05)
    theirs = power_proportions_2indep(
        mde, baseline, n_per_group, return_results=False
    )
    assert ours == pytest.approx(theirs, abs=1e-5)
    assert ours <= theirs


@pytest.mark.parametrize("baseline", [0.3, 0.5, 0.7, 0.9])
@pytest.mark.parametrize("n", [200, 776, 2000])
def test_independent_detectable_effect_hits_requested_power(baseline, n):
    """The returned difference is the one that gives exactly the power asked.

    It runs the way ``direction`` names, so a drop is passed to statsmodels
    as a negative difference.
    """
    r = detectable_effect(n, baseline=baseline, paired=False)
    if not r.attainable:
        pytest.skip("no difference reaches this power at this size")
    signed = -r.difference if r.direction == "drop" else r.difference
    achieved = power_proportions_2indep(
        signed, baseline, n / 2, return_results=False
    )
    assert achieved == pytest.approx(0.8, abs=1e-5)


def test_independent_reports_both_group_size_and_total():
    r = min_sample_size(0.1, paired=False)
    assert r.n == 2 * r.n_per_group
    assert r.n_discordant is None
    assert r.discordance_rate is None
    assert r.paired is False


def _solve_independent_mde(n_per_group, baseline, power=0.8, alpha=0.05):
    """Bisection on the power function, written out here on purpose.

    The implementation is free to use whatever solver it likes. This is a
    second route to the same root, so a broken solver shows up as a
    disagreement rather than as two matching wrong answers.
    """
    lo, hi = 1e-12, (1.0 - baseline) * (1 - 1e-9)
    for _ in range(200):
        mid = (lo + hi) / 2
        if _power_independent(n_per_group, baseline, mid, alpha) < power:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def test_independent_detectable_effect_splits_n_evenly():
    """n is the total across both groups, so 776 items means 388 each."""
    total = detectable_effect(776, baseline=0.5, paired=False)
    assert total.difference == pytest.approx(
        _solve_independent_mde(388, 0.5), rel=1e-9
    )


# --------------------------------------------------------------------------
# Paired binary, against Connor's published formula
# --------------------------------------------------------------------------

def _connor_odds_ratio_form(discordance_rate, odds_ratio, alpha=0.05, power=0.8):
    """Connor (1987) written in terms of the discordant odds ratio.

    n = [z(1+psi) + z_beta sqrt((1+psi)^2 - (psi-1)^2 pi)]^2 / [(psi-1)^2 pi]

    The implementation works in the difference parameterisation. The two are
    the same formula after algebra, so agreement here checks the algebra.
    """
    za, zb = _z(alpha, power)
    psi = odds_ratio
    num = za * (psi + 1) + zb * np.sqrt(
        (psi + 1) ** 2 - (psi - 1) ** 2 * discordance_rate
    )
    return num**2 / ((psi - 1) ** 2 * discordance_rate)


@pytest.mark.parametrize("rate", [0.05, 0.1, 0.3, 0.5])
@pytest.mark.parametrize("mde", [0.01, 0.02, 0.05])
@pytest.mark.parametrize("power", [0.8, 0.9])
def test_paired_sample_size_matches_connor(rate, mde, power):
    if mde > rate:
        pytest.skip("a difference cannot exceed the discordance rate")
    if mde == rate:
        pytest.skip(
            "the odds ratio parameterisation cannot reach this point. The "
            "c cell is empty there, so psi is b over zero and the check has "
            "nothing to compute. The implementation handles it, and "
            "test_a_difference_equal_to_the_discordance_rate_is_allowed "
            "covers it"
        )
    r = min_sample_size(mde, power=power, discordance_rate=rate)
    b = (rate + mde) / 2
    c = (rate - mde) / 2
    expected = _connor_odds_ratio_form(rate, b / c, power=power)
    assert r.n == int(np.ceil(expected))


def test_paired_collapses_to_one_sample_binomial_when_all_pairs_discordant():
    """With every pair discordant McNemar is a sign test on n items.

    The sample size then has to be the one-sample binomial figure for
    testing a half, n = [z + z_beta sqrt(1 - d^2)]^2 / d^2.
    """
    za, zb = _z(0.05, 0.8)
    for mde in (0.05, 0.1, 0.2):
        expected = (za + zb * np.sqrt(1 - mde**2)) ** 2 / mde**2
        r = min_sample_size(mde, discordance_rate=1.0)
        assert r.n == int(np.ceil(expected))


@pytest.mark.parametrize("n", [220, 500, 1000, 5000])
@pytest.mark.parametrize("rate", [0.05, 0.1, 0.3, 0.6])
def test_paired_detectable_effect_hits_requested_power(n, rate):
    r = detectable_effect(n, discordance_rate=rate)
    achieved = _power_paired(n, rate, r.difference, 0.05)
    assert achieved == pytest.approx(0.8, abs=1e-9)


def test_paired_power_function_is_the_normal_approximation():
    """Pinned so the power function cannot drift away from the formula."""
    za, _ = _z(0.05, 0.8)
    n, rate, d = 500, 0.3, 0.06
    expected = stats.norm.cdf(
        (np.sqrt(n) * d - za * np.sqrt(rate)) / np.sqrt(rate - d * d)
    )
    assert _power_paired(n, rate, d, 0.05) == pytest.approx(expected, rel=1e-12)


def test_paired_ignores_baseline():
    """Two systems at any pass rate need the same number of pairs.

    This is the point of the module. Paired binary power runs on the
    discordance rate, and the baseline does not enter it.
    """
    sizes = {
        min_sample_size(0.05, baseline=b, discordance_rate=0.2).n
        for b in (0.1, 0.3, 0.5, 0.75, 0.95)
    }
    assert len(sizes) == 1

    effects = {
        round(detectable_effect(400, baseline=b, discordance_rate=0.2).difference, 12)
        for b in (0.1, 0.3, 0.5, 0.75, 0.95)
    }
    assert len(effects) == 1


# --------------------------------------------------------------------------
# Simulation against the tests evalaudit actually ships
# --------------------------------------------------------------------------

# 200,000 draws puts the standard error on a rejection rate near 0.8 at
# 0.00092, which is what lets the conservatism band below name a number
# instead of gesturing at one. At the 4,000 draws this file first used the
# standard error is 0.0065, seven times wider than the effect being
# measured, and no honest band fits inside that.
_SIM_REPS = 200_000
_SIM_SEED = 11


def _mcnemar_p_values(n_a_only, n_b_only):
    """compare_paired's decision rule, vectorised over many tables.

    Exact binomial below 25 discordant pairs, continuity-corrected
    chi-square at 25 and above, p=1 on an empty table. Held to the shipped
    function by test_vectorised_mcnemar_reproduces_compare_paired, which is
    what licenses using it in place of 200,000 calls.
    """
    discordant = n_a_only + n_b_only
    p = np.ones(len(discordant))
    big = discordant >= 25
    stat = (np.abs(n_a_only - n_b_only) - 1.0) ** 2 / np.maximum(discordant, 1)
    p[big] = stats.chi2.sf(stat[big], 1)
    small = (discordant > 0) & ~big
    p[small] = np.minimum(
        2 * stats.binom.cdf(
            np.minimum(n_a_only, n_b_only)[small], discordant[small], 0.5
        ),
        1.0,
    )
    return p


def _score_p_values(a_passes, b_passes, n_per_group):
    """compare_independent's score test, vectorised over many samples."""
    pooled = (a_passes + b_passes) / (2 * n_per_group)
    se = np.sqrt(pooled * (1 - pooled) * (2 / n_per_group))
    p = np.ones(len(a_passes))
    usable = se > 0
    diff = (a_passes - b_passes)[usable] / n_per_group
    p[usable] = 2 * stats.norm.sf(np.abs(diff / se[usable]))
    return p


def _draw_paired_tables(n, rate, difference, reps, seed):
    """Discordant cell counts for reps evals of n pairs each.

    Each item lands in one of four cells. Two are discordant and carry the
    difference, and the concordant mass is split evenly because the split
    cannot reach McNemar's statistic.
    """
    rng = np.random.default_rng(seed)
    b = (rate + difference) / 2
    c = (rate - difference) / 2
    rest = (1 - rate) / 2
    counts = rng.multinomial(n, [b, c, rest, rest], size=reps)
    return counts[:, 0], counts[:, 1]


def _paired_rejection_rate(n, rate, difference, reps=_SIM_REPS, seed=_SIM_SEED):
    n_a_only, n_b_only = _draw_paired_tables(n, rate, difference, reps, seed)
    return float(np.mean(_mcnemar_p_values(n_a_only, n_b_only) < 0.05))


def _independent_rejection_rate(
    n_per_group, baseline, difference, reps=_SIM_REPS, seed=_SIM_SEED
):
    rng = np.random.default_rng(seed)
    a_passes = rng.binomial(n_per_group, baseline + difference, reps)
    b_passes = rng.binomial(n_per_group, baseline, reps)
    return float(np.mean(_score_p_values(a_passes, b_passes, n_per_group) < 0.05))


def test_vectorised_mcnemar_reproduces_compare_paired():
    """The fast rule and the shipped function have to be the same test."""
    from evalaudit import compare_paired

    n, rate, difference = 800, 0.3, 0.054
    rng = np.random.default_rng(3)
    b = (rate + difference) / 2
    c = (rate - difference) / 2
    rest = (1 - rate) / 2
    counts = rng.multinomial(n, [b, c, rest, rest], size=1500)

    mine = _mcnemar_p_values(counts[:, 0], counts[:, 1])
    for row, fast in zip(counts, mine):
        n_b, n_c, n_both, n_neither = row
        a_scores = np.concatenate(
            [np.ones(n_b), np.zeros(n_c), np.ones(n_both), np.zeros(n_neither)]
        )
        b_scores = np.concatenate(
            [np.zeros(n_b), np.ones(n_c), np.ones(n_both), np.zeros(n_neither)]
        )
        shipped = compare_paired(a_scores, b_scores, method="mcnemar").p_value
        assert fast == pytest.approx(shipped, abs=1e-12)


def test_vectorised_score_test_reproduces_compare_independent():
    from evalaudit import compare_independent

    n_per_group = 400
    rng = np.random.default_rng(4)
    a_passes = rng.binomial(n_per_group, 0.6, 1500)
    b_passes = rng.binomial(n_per_group, 0.5, 1500)

    mine = _score_p_values(a_passes, b_passes, n_per_group)
    for n_a, n_b, fast in zip(a_passes, b_passes, mine):
        a_scores = np.concatenate([np.ones(n_a), np.zeros(n_per_group - n_a)])
        b_scores = np.concatenate([np.ones(n_b), np.zeros(n_per_group - n_b)])
        shipped = compare_independent(a_scores, b_scores, method="score").p_value
        assert fast == pytest.approx(shipped, abs=1e-12)


@pytest.mark.parametrize("n, rate", [(800, 0.3), (1500, 0.2)])
def test_paired_simulated_power_is_near_nominal(n, rate):
    r = detectable_effect(n, discordance_rate=rate)
    achieved = _paired_rejection_rate(n, rate, r.difference)
    assert achieved == pytest.approx(0.8, abs=0.04)


@pytest.mark.parametrize("n, rate", [(800, 0.3), (1500, 0.2)])
def test_paired_nominal_power_runs_ahead_of_the_shipped_test(n, rate):
    """The normal approximation promises more than McNemar delivers, by this much.

    evalaudit runs the continuity-corrected chi-square above 25 discordant
    pairs and the exact binomial below it, and both are conservative. So
    real power at the reported difference lands under the power that was
    asked for, and the reported difference is a floor on what the eval
    could have found rather than a promise.

    The gap is named rather than left open. Asserting only that power falls
    short passes on an implementation that is wildly underpowered, which
    turns a known and documented shortfall into cover for a real bug.

    The band is 0.010 to 0.025 against a nominal 0.800. Measured over
    200,000 draws the gap is 0.0160 at n=800 with a 0.3 rate and 0.0163 at
    n=1500 with a 0.2 rate, with a standard error of 0.00092. So the lower
    edge sits about 6.5 standard errors below the measured gap and the
    upper edge about 9.5 above it. The band excludes zero, so an
    implementation whose nominal power actually matches the shipped test
    fails here, and it excludes a gap past 2.5 points, so an implementation
    that quietly underpowers fails too.
    """
    r = detectable_effect(n, discordance_rate=rate)
    achieved = _paired_rejection_rate(n, rate, r.difference)
    gap = 0.8 - achieved
    assert 0.010 <= gap <= 0.025


@pytest.mark.parametrize("n_per_group, baseline", [(400, 0.5), (1000, 0.7)])
def test_independent_simulated_power_is_near_nominal(n_per_group, baseline):
    """No continuity correction in the score test, so no systematic gap.

    Measured over 200,000 draws power comes out at 0.8015 and 0.7989 with a
    standard error of 0.0009, so the 0.01 tolerance is eleven standard
    errors wide and still an order of magnitude tighter than the paired
    case, where the correction costs real power.
    """
    r = detectable_effect(2 * n_per_group, baseline=baseline, paired=False)
    achieved = _independent_rejection_rate(n_per_group, baseline, r.difference)
    assert achieved == pytest.approx(0.8, abs=0.01)


# --------------------------------------------------------------------------
# The discordance rate, and saying when it was assumed
# --------------------------------------------------------------------------

def test_default_discordance_rate_is_three_tenths():
    assert _DEFAULT_DISCORDANCE == 0.3


def test_missing_rate_falls_back_to_the_default_and_flags_it():
    r = detectable_effect(500)
    assert r.discordance_rate == _DEFAULT_DISCORDANCE
    assert r.discordance_assumed is True
    assert r.difference == pytest.approx(
        detectable_effect(500, discordance_rate=0.3).difference
    )


def test_supplied_rate_is_not_flagged_as_assumed():
    r = detectable_effect(500, discordance_rate=0.12)
    assert r.discordance_rate == 0.12
    assert r.discordance_assumed is False
    assert "assum" not in r.summary().lower()


@pytest.mark.parametrize(
    "result",
    [
        detectable_effect(500),
        min_sample_size(0.05),
    ],
    ids=["detectable_effect", "min_sample_size"],
)
def test_assumed_rate_is_stated_in_the_summary(result):
    """Never assume the rate silently. The output has to own the assumption."""
    text = result.summary().lower()
    assert "assum" in text
    assert "30%" in text or "0.3" in text
    assert "not measured" in text or "was not supplied" in text


def test_default_rate_is_the_conservative_direction():
    """A lower discordance rate is easier to work with, so 0.3 is pessimistic.

    Systems that agree on most items make McNemar sharp, because the few
    pairs that differ carry the whole signal. The usual eval rate sits well
    under 0.3, so defaulting there overstates the sample needed and
    understates the reach, which is the safe way to be wrong in an audit.
    """
    assumed = detectable_effect(500)
    measured = detectable_effect(500, discordance_rate=0.05)
    assert assumed.difference > measured.difference

    # 0.02 rather than 0.05, because a five-point difference cannot occur at
    # all when only 5% of pairs are discordant.
    assumed_n = min_sample_size(0.02)
    measured_n = min_sample_size(0.02, discordance_rate=0.05)
    assert assumed_n.n > measured_n.n


def test_detectable_difference_grows_with_the_discordance_rate():
    """The counterintuitive direction, pinned.

    More disagreement between the two systems means more noise in the
    per-item comparison, not more signal.
    """
    rates = [0.02, 0.05, 0.1, 0.3, 0.6]
    got = [detectable_effect(2000, discordance_rate=r).difference for r in rates]
    assert got == sorted(got)


def test_sample_size_grows_with_the_discordance_rate():
    rates = [0.05, 0.1, 0.3, 0.6]
    got = [min_sample_size(0.02, discordance_rate=r).n for r in rates]
    assert got == sorted(got)


def test_discordant_pairs_are_the_effective_sample():
    """500 items at a 2.4% discordance rate is a 12-item study."""
    r = detectable_effect(500, discordance_rate=12 / 500)
    assert r.n == 500
    assert r.n_discordant == 12
    text = r.summary()
    assert "12" in text
    assert "discordant" in text.lower()


def test_sample_size_reports_the_discordant_pairs_it_implies():
    r = min_sample_size(0.05, discordance_rate=0.3)
    assert r.n_discordant == int(round(r.n * 0.3))
    assert "discordant" in r.summary().lower()


def test_discordant_pairs_round_rather_than_truncate():
    """300 items at 3.3% is 9.9 pairs, and that is 10, not 9.

    Truncating would understate the effective sample every time the product
    is not whole, which is most of the time, and it would understate it in
    the direction that flatters the eval.
    """
    assert detectable_effect(300, discordance_rate=0.033).n_discordant == 10
    assert min_sample_size(0.01, discordance_rate=0.033).n_discordant == int(
        round(min_sample_size(0.01, discordance_rate=0.033).n * 0.033)
    )


def test_discordance_rate_is_rejected_for_independent_designs():
    with pytest.raises(ValueError, match="discordance"):
        detectable_effect(500, paired=False, discordance_rate=0.3)
    with pytest.raises(ValueError, match="discordance"):
        min_sample_size(0.05, paired=False, discordance_rate=0.3)


def test_independent_results_carry_no_discordance_fields():
    r = detectable_effect(500, paired=False)
    assert r.discordance_rate is None
    assert r.discordance_assumed is False
    assert r.n_discordant is None


# --------------------------------------------------------------------------
# The two entry points are one relation solved in opposite directions
# --------------------------------------------------------------------------

@pytest.mark.parametrize("rate", [0.05, 0.1, 0.3, 0.5])
@pytest.mark.parametrize("mde", [0.01, 0.02, 0.05])
def test_paired_roundtrip(rate, mde):
    if mde > rate:
        pytest.skip("a difference cannot exceed the discordance rate")
    n = min_sample_size(mde, discordance_rate=rate).n
    assert detectable_effect(n, discordance_rate=rate).difference <= mde
    assert detectable_effect(n - 1, discordance_rate=rate).difference > mde


@pytest.mark.parametrize("baseline", [0.3, 0.5, 0.7])
@pytest.mark.parametrize("mde", [0.02, 0.05, 0.1])
def test_independent_roundtrip(baseline, mde):
    """min_sample_size sizes a rise here, so the roundtrip reads the rise.

    detectable_effect reports the smaller of the two ways, which on a
    baseline under a half is the drop. Its ``rise`` is the figure that
    inverts a rise.
    """
    sized = min_sample_size(mde, baseline=baseline, paired=False)
    assert sized.direction in ("rise", "either")
    per_group = sized.n_per_group
    got = detectable_effect(2 * per_group, baseline=baseline, paired=False)
    assert got.rise <= mde
    assert got.difference <= got.rise
    short = detectable_effect(2 * (per_group - 1), baseline=baseline, paired=False)
    assert short.rise > mde


# Rounding tolerance for the inverse sweeps below. Composing the two entry
# points has to land on the same n, and the only slack allowed is one item
# upward.
#
# min_sample_size takes a ceiling. detectable_effect(n) returns the
# difference whose power at n is exactly the target, so solving that
# difference back for a sample size lands on n itself, give or take
# floating-point noise of order 1e-10. Noise a hair below n still ceils to
# n. Noise a hair above ceils to n+1. Nothing else is reachable, since
# landing on n-1 would take an error of a whole item, roughly ten orders of
# magnitude past what the arithmetic produces.
#
# The band is asymmetric on purpose. abs(back - n) <= 1 would also pass an
# implementation that systematically returns a sample size one item short
# of what the requested power needs, which is the one direction that
# matters. The sweeps assert the direction as well as the size, and
# separately assert that the returned n really does reach the requested
# power.
_INVERSE_SLACK = 1

# Slack on that power check. Composing the two functions runs the requested
# power through a normal quantile and back through a normal cdf, which
# lands on the target to within an ulp or two, so demanding an exact float
# comparison fails on arithmetic rather than on anything real. One item of
# sample size moves power by around 1e-3 at these sizes, six orders of
# magnitude above this tolerance, so a size that genuinely falls short by an
# item still fails the check.
_POWER_SLACK = 1e-9


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.1])
@pytest.mark.parametrize("power", [0.7, 0.8, 0.9, 0.95])
def test_paired_functions_invert_each_other_up_to_rounding(alpha, power):
    for rate in (0.05, 0.1, 0.2, 0.3, 0.5, 0.8):
        for n in (120, 350, 900, 2500, 7000):
            forward = detectable_effect(
                n, power=power, alpha=alpha, discordance_rate=rate
            )
            if not forward.attainable:
                continue
            back = min_sample_size(
                forward.difference, power=power, alpha=alpha,
                discordance_rate=rate,
            )
            assert n <= back.n <= n + _INVERSE_SLACK, (
                f"rate={rate} n={n} difference={forward.difference!r} "
                f"came back as {back.n}"
            )
            assert (
                _power_paired(back.n, rate, forward.difference, alpha)
                >= power - _POWER_SLACK
            )


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.1])
@pytest.mark.parametrize("power", [0.7, 0.8, 0.9, 0.95])
def test_independent_functions_invert_each_other_up_to_rounding(alpha, power):
    """Compared per group, which sidesteps the parity of the total.

    min_sample_size splits evenly, so the totals it can return are all even
    and an odd total could never come back unchanged. The per-group figure
    is the quantity the arithmetic actually solves for.

    The two compose in one direction. Under a half the smaller difference
    is a drop, and min_sample_size sizes a rise wherever one fits, so the
    drop is sized as a rise from 1 - baseline, which the pooled test treats
    the same.
    """
    for baseline in (0.2, 0.3, 0.5, 0.7, 0.9):
        for per_group in (60, 200, 800, 3000):
            forward = detectable_effect(
                2 * per_group, baseline=baseline, power=power, alpha=alpha,
                paired=False,
            )
            if not forward.attainable:
                continue
            drop = forward.direction == "drop"
            back = min_sample_size(
                forward.difference,
                baseline=1 - baseline if drop else baseline,
                power=power, alpha=alpha, paired=False,
            )
            assert per_group <= back.n_per_group <= per_group + _INVERSE_SLACK, (
                f"baseline={baseline} per_group={per_group} "
                f"difference={forward.difference!r} came back as "
                f"{back.n_per_group}"
            )
            signed = -forward.difference if drop else forward.difference
            assert (
                _power_independent(back.n_per_group, baseline, signed, alpha)
                >= power - _POWER_SLACK
            )


def test_inverse_sweep_mostly_lands_exactly_on_n():
    """The slack is floating point, not a systematic offset.

    If the composition were biased the tolerance above would be hiding it,
    so this pins that the exact hit is the common case rather than the rare
    one.
    """
    exact = 0
    total = 0
    for rate in (0.05, 0.1, 0.2, 0.3, 0.5, 0.8):
        for n in (120, 350, 900, 2500, 7000):
            forward = detectable_effect(n, discordance_rate=rate)
            if not forward.attainable:
                continue
            total += 1
            exact += min_sample_size(
                forward.difference, discordance_rate=rate
            ).n == n
    assert total > 20
    assert exact / total > 0.5


@pytest.mark.parametrize("power", [0.7, 0.8, 0.9, 0.95])
def test_roundtrip_holds_at_other_power_levels(power):
    n = min_sample_size(0.05, power=power, discordance_rate=0.2).n
    back = detectable_effect(n, power=power, discordance_rate=0.2)
    assert back.difference <= 0.05
    assert back.power == power


# --------------------------------------------------------------------------
# Monotonicity
# --------------------------------------------------------------------------

def test_more_items_detect_smaller_differences():
    got = [detectable_effect(n, discordance_rate=0.3).difference
           for n in (100, 200, 500, 1000, 5000)]
    assert got == sorted(got, reverse=True)


def test_smaller_differences_need_more_items():
    got = [min_sample_size(d, discordance_rate=0.3).n
           for d in (0.1, 0.05, 0.02, 0.01)]
    assert got == sorted(got)


def test_sample_size_scales_with_the_inverse_square_of_the_difference():
    """Halving the difference roughly quadruples the sample."""
    small = min_sample_size(0.01, discordance_rate=0.3).n
    large = min_sample_size(0.02, discordance_rate=0.3).n
    assert small / large == pytest.approx(4.0, rel=0.02)


def test_more_power_costs_more_items():
    got = [min_sample_size(0.05, power=p, discordance_rate=0.3).n
           for p in (0.7, 0.8, 0.9, 0.95)]
    assert got == sorted(got)
    assert len(set(got)) == 4


def test_a_stricter_alpha_costs_more_items():
    got = [min_sample_size(0.05, alpha=a, discordance_rate=0.3).n
           for a in (0.1, 0.05, 0.01)]
    assert got == sorted(got)


def test_more_power_needs_a_larger_difference():
    got = [detectable_effect(500, power=p, discordance_rate=0.3).difference
           for p in (0.7, 0.8, 0.9, 0.95)]
    assert got == sorted(got)


# --------------------------------------------------------------------------
# Differences that were never reachable
# --------------------------------------------------------------------------

def test_paired_difference_above_the_discordance_rate_is_unattainable():
    """A difference can never exceed the discordance rate.

    220 pairs at a 2.4% discordance rate would need a difference of about
    2.9 points to reach 80% power, and 2.4 points is the arithmetic ceiling.
    So no difference of any size reaches 80% power at this size.
    """
    r = detectable_effect(220, discordance_rate=0.024)
    assert r.difference > 0.024
    assert r.attainable is False
    text = r.summary().lower()
    assert "no difference" in text or "nothing" in text


def test_attainable_when_the_difference_fits_under_the_rate():
    r = detectable_effect(5000, discordance_rate=0.024)
    assert r.difference < 0.024
    assert r.attainable is True


def test_independent_unattainable_against_a_ceiling():
    """A 95% baseline leaves 5 points of rise and 95 of drop, and 4 items
    cannot use either. 40 items reach 80% power with a drop."""
    r = detectable_effect(4, baseline=0.95, paired=False)
    assert r.attainable is False
    text = r.summary().lower()
    assert "no difference" in text or "nothing" in text


def test_unattainable_results_still_summarise():
    for r in (
        detectable_effect(220, discordance_rate=0.024),
        detectable_effect(4, baseline=0.95, paired=False),
    ):
        assert isinstance(r.summary(), str)
        assert len(r.summary()) > 40


# The two sentences the audit prints beside a margin the eval did find. The
# old ones said a smaller difference "was out of reach before the first item
# was graded", and that an eval short of the requested power "could not have
# found anything". Both turn "below the requested power" into "impossible".
# A difference below the reach can still reach significance, less often.
STILL_REACHABLE = (
    "A smaller difference could still reach significance here, with a chance "
    "below 80%."
)
NULL_SAYS_LITTLE = "A null result from this eval says little about the systems."


def test_a_difference_below_the_reach_is_not_called_unreachable():
    r = detectable_effect(400, discordance_rate=0.16)
    assert r.attainable
    text = r.summary()
    assert "out of reach" not in text
    assert STILL_REACHABLE in text


def test_an_eval_short_of_the_power_is_not_said_to_find_nothing():
    for r in (
        detectable_effect(220, discordance_rate=0.024),
        detectable_effect(4, baseline=0.95, paired=False),
    ):
        assert r.attainable is False
        text = r.summary()
        assert "could not have found anything" not in text
        assert "no difference at all was detectable" not in text
        assert NULL_SAYS_LITTLE in text


def test_the_docstring_does_not_call_a_smaller_difference_unfindable():
    doc = " ".join(detectable_effect.__doc__.split())
    assert "could not have found anything smaller" not in doc
    assert "No smaller difference reaches the requested power" in doc


def test_min_sample_size_refuses_a_difference_above_the_discordance_rate():
    with pytest.raises(ValueError, match="discordance"):
        min_sample_size(0.4, discordance_rate=0.3)


def test_a_difference_equal_to_the_discordance_rate_is_allowed():
    """Every discordant pair falling the same way is a real table.

    The b cell holds the whole rate and the c cell is empty, which is the
    most lopsided outcome the design can produce rather than an impossible
    one. The variance under the alternative is rate minus rate squared,
    which is positive, so the arithmetic goes straight through it.
    """
    r = min_sample_size(0.3, discordance_rate=0.3)
    assert r.n > 0
    assert r.difference == 0.3
    assert _power_paired(r.n, 0.3, 0.3, 0.05) >= 0.8 - _POWER_SLACK


def test_the_boundary_convention_is_the_same_in_all_three_places():
    """detectable_effect, min_sample_size and the reference price agree.

    A difference exactly equal to the discordance rate is reachable, so
    min_sample_size prices it, the reference sentence quotes it, and
    detectable_effect calls a difference that size attainable. Splitting the
    convention across the three would let the summary quote a size that
    min_sample_size refuses, which is the same defect the reference price
    already had.
    """
    rate = _REFERENCE_DIFFERENCE

    priced = min_sample_size(rate, discordance_rate=rate)
    assert priced.n > 0

    quoted = detectable_effect(2000, discordance_rate=rate)
    assert quoted.n_for_reference == priced.n
    assert f"{priced.n:,}" in quoted.summary()

    # And a difference above the rate stays refused in all three.
    assert min_sample_size(rate, discordance_rate=rate * 2).n > 0
    with pytest.raises(ValueError, match="discordance"):
        min_sample_size(rate, discordance_rate=rate / 2)
    assert detectable_effect(2000, discordance_rate=rate / 2).n_for_reference is None


def test_min_sample_size_refuses_a_difference_past_a_full_pass_rate():
    """0.2 on 0.9 fits as a drop to 0.7 and is sized as one. 0.95 on 0.9
    passes 1 as a rise and 0 as a drop."""
    with pytest.raises(ValueError, match="baseline"):
        min_sample_size(0.95, baseline=0.9, paired=False)


# --------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.5])
def test_alpha_must_be_a_proportion(bad):
    with pytest.raises(ValueError, match="alpha"):
        detectable_effect(500, alpha=bad)
    with pytest.raises(ValueError, match="alpha"):
        min_sample_size(0.05, alpha=bad)


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.5])
def test_power_must_be_a_proportion(bad):
    with pytest.raises(ValueError, match="power"):
        detectable_effect(500, power=bad)
    with pytest.raises(ValueError, match="power"):
        min_sample_size(0.05, power=bad)


def test_power_below_alpha_is_refused():
    """A two-sided test rejects at the alpha rate when nothing is there.

    Asking for power under alpha asks for less than chance, which no sample
    size answers.
    """
    with pytest.raises(ValueError, match="power"):
        min_sample_size(0.05, power=0.04, alpha=0.05)
    with pytest.raises(ValueError, match="power"):
        detectable_effect(500, power=0.05, alpha=0.05)


@pytest.mark.parametrize("bad", [0, -1, 1])
def test_n_must_leave_something_to_estimate(bad):
    with pytest.raises(ValueError, match="n"):
        detectable_effect(bad)


@pytest.mark.parametrize("bad", [0.0, -0.05, 1.0, 1.2])
def test_mde_must_be_a_positive_difference(bad):
    with pytest.raises(ValueError, match="mde"):
        min_sample_size(bad, paired=False)


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_baseline_must_be_a_pass_rate(bad):
    with pytest.raises(ValueError, match="baseline"):
        min_sample_size(0.05, baseline=bad, paired=False)
    with pytest.raises(ValueError, match="baseline"):
        detectable_effect(500, baseline=bad, paired=False)


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5])
def test_discordance_rate_must_be_a_proportion(bad):
    with pytest.raises(ValueError, match="discordance"):
        detectable_effect(500, discordance_rate=bad)
    with pytest.raises(ValueError, match="discordance"):
        min_sample_size(0.01, discordance_rate=bad)


def test_a_rate_of_one_is_allowed():
    """Every pair discordant is a real design, and it is the sign test."""
    assert detectable_effect(500, discordance_rate=1.0).difference > 0


# --------------------------------------------------------------------------
# The result object and what it says
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "result",
    [
        detectable_effect(220),
        detectable_effect(220, paired=False),
        min_sample_size(0.05),
        min_sample_size(0.05, paired=False),
    ],
    ids=["eff-paired", "eff-indep", "n-paired", "n-indep"],
)
def test_result_is_a_frozen_dataclass_with_a_summary(result):
    assert isinstance(result, PowerResult)
    with pytest.raises(Exception):
        result.difference = 0.5
    assert isinstance(result.summary(), str)
    assert str(result) == result.summary()


@pytest.mark.parametrize(
    "result",
    [
        detectable_effect(220),
        detectable_effect(220, discordance_rate=0.024),
        detectable_effect(220, paired=False),
        min_sample_size(0.05),
        min_sample_size(0.05, paired=False),
    ],
)
def test_summaries_follow_the_house_style(result):
    text = result.summary()
    assert "—" not in text
    assert text.endswith(".")
    assert text[0].isupper()


def test_solved_for_says_which_direction_was_run():
    assert detectable_effect(220).solved_for == "difference"
    assert min_sample_size(0.05).solved_for == "n"


def test_detectable_effect_summary_names_what_the_eval_ran():
    """The shape the audit needs. The answer against the size that ran."""
    r = detectable_effect(220, discordance_rate=0.3)
    text = r.summary()
    assert "220" in text
    assert "10.3" in text  # the detectable difference in points


def test_detectable_effect_summary_prices_a_five_point_difference():
    """To detect 5 points you need N, and this eval ran n."""
    r = detectable_effect(220, discordance_rate=0.3)
    assert r.reference_difference == _REFERENCE_DIFFERENCE == 0.05
    assert r.n_for_reference == min_sample_size(0.05, discordance_rate=0.3).n
    text = r.summary()
    assert f"{r.n_for_reference:,}" in text
    assert "220" in text


def test_reference_price_is_dropped_when_it_cannot_be_computed():
    """A 5-point difference needs at least 5% discordance to be possible."""
    r = detectable_effect(500, discordance_rate=0.024)
    assert r.n_for_reference is None
    assert "5-point" not in r.summary()


def test_reference_price_is_quoted_at_the_boundary():
    """At exactly 5% discordance a 5-point difference is still reachable.

    The line the summary draws has to be the line min_sample_size draws, and
    that line is above the rate rather than at it. See
    test_the_boundary_convention_is_the_same_in_all_three_places.
    """
    r = detectable_effect(2000, discordance_rate=_REFERENCE_DIFFERENCE)
    assert r.n_for_reference is not None
    assert "5-point" in r.summary()


def test_min_sample_size_summary_states_the_requirement():
    r = min_sample_size(0.05, discordance_rate=0.3)
    text = r.summary()
    assert f"{r.n:,}" in text
    assert "80% power" in text
    assert "5-point" in text


def test_paired_summary_says_the_baseline_does_not_enter():
    text = min_sample_size(0.05, baseline=0.8, discordance_rate=0.3).summary().lower()
    assert "baseline" in text


def test_paired_summary_warns_the_number_is_a_floor():
    """Nominal power runs ahead of the shipped test, so say so.

    The word is asserted rather than any of a set of near synonyms.
    test_paired_nominal_power_runs_ahead_of_the_shipped_test measures a real
    shortfall of about 1.6 points of power, and a reader who is not told the
    number is a floor will read it as a promise.
    """
    text = detectable_effect(500, discordance_rate=0.3).summary().lower()
    assert "floor" in text
    assert "approximation" in text


def test_independent_summary_points_at_pairing():
    """Running both systems on the same items is nearly always available."""
    text = min_sample_size(0.05, paired=False).summary().lower()
    assert "pair" in text


def test_summary_reports_the_power_and_alpha_it_used():
    text = min_sample_size(0.05, power=0.9, alpha=0.01).summary()
    assert "90% power" in text
    assert "1%" in text


def test_result_carries_back_every_input():
    r = detectable_effect(333, baseline=0.72, power=0.85, alpha=0.02,
                          discordance_rate=0.4)
    assert (r.n, r.baseline, r.power, r.alpha) == (333, 0.72, 0.85, 0.02)
    assert r.paired is True
    assert r.discordance_rate == 0.4


# --------------------------------------------------------------------------
# Counts of one
#
# A figure that prints as 1 takes the singular. Each test builds the
# smallest input that reaches its sentence, asserts what puts it on that
# branch, and compares the whole summary.
# --------------------------------------------------------------------------

# Every paired summary ends by naming the test the power is for (EA-016).
_PAIRED_TEST_SENTENCE = (
    " The power is for McNemar's test. compare_paired and audit read their "
    "verdict from Tango's score interval, a related procedure. Near the "
    "boundary the two can disagree, so power for one is not a promise for "
    "the other."
)


def test_one_paired_comparison_is_counted_in_the_singular():
    """It said "1 paired comparisons" and "1 discordant pairs". A 90-point
    difference at a 50% significance level and 51% power, with every pair
    discordant, comes out at one pair on the formula. The shipped test
    needs three, since 2 ** (1 - 2) is 0.5 and does not reject at 0.5. So
    the wording is read from a result set to one pair."""
    r = min_sample_size(0.9, alpha=0.5, power=0.51, discordance_rate=1.0)
    assert math.ceil(_connor_size(0.9, 1.0, alpha=0.5, power=0.51)) == 1
    assert (r.n, r.n_discordant) == (3, 3)
    r = dataclasses.replace(r, n=1, n_discordant=1)
    assert r.summary() == (
        "To detect a 90-point difference at 51% power and a 50% significance "
        "level you need roughly 1 paired comparison. At a 100% discordance "
        "rate that is about 1 discordant pair, and McNemar reads only that "
        "one. The rest of the items agree across both systems and carry no "
        "information about which one is better. With this few pairs the "
        "normal approximation behind this size can be well off. At this size "
        "the power of the test evalaudit runs can be far from 51%, above or "
        "below. The baseline "
        "pass rate does not enter a paired binary calculation. Two systems "
        "can both pass 50% of items and disagree on none of them or on all of "
        "them, and it is the disagreement that sets the number above."
    ) + _PAIRED_TEST_SENTENCE


def test_one_discordant_pair_is_counted_in_the_singular():
    """Two pairs at a 50% discordance rate, the smallest eval there is. It
    said "about 1 discordant pairs, and McNemar reads only those"."""
    r = detectable_effect(2, discordance_rate=0.5)
    assert (r.n, r.n_discordant, r.attainable) == (2, 1, False)
    # Changed in 0.7.0 after the second review. The sentence about the rate
    # holds at the rate given, since that rate may be a measurement.
    # Changed again after the fifth review. Nothing reaches the power at 2
    # pairs whatever the rate, so the sentence names the pairs as the cause.
    assert r.summary() == (
        "This eval ran 2 paired comparisons. No difference reaches 80% power "
        "at this size. That holds at every discordance rate, since 2 pairs "
        "are too few for any difference to reach it. "
        "A null result from this eval says little about the systems. At "
        "a 50% discordance rate that is about 1 discordant pair, and McNemar "
        "reads only that one. The rest of the items agree across both systems "
        "and carry no information about which one is better."
    ) + _PAIRED_TEST_SENTENCE


def test_a_reach_that_prints_as_one_point_is_singular():
    """746 pairs at a 1.05% discordance rate reach a difference that rounds
    to 1.0 point. It said "is 1 points". The reach is a measure rather than
    a count, and it takes the singular all the same."""
    r = detectable_effect(746, discordance_rate=0.0105)
    assert r.attainable
    assert round(r.difference * 100, 1) == 1.0
    assert r.summary() == (
        "This eval ran 746 paired comparisons. At 80% power and a 5% "
        "significance level the smallest difference it could have found is 1 "
        "point. A smaller difference could still reach significance here, "
        "with a chance below 80% on the normal approximation. At a 1.1% "
        "discordance rate that is about 8 "
        "discordant pairs, and McNemar reads only those. The rest of the "
        "items agree across both systems and carry no information about which "
        "one is better. This is the standard normal approximation for "
        "McNemar. With this few discordant pairs the test evalaudit runs "
        "moves in coarse steps, so its power at that difference can be far "
        "from 80%, above or below. Read the number as a rough guide."
    ) + _PAIRED_TEST_SENTENCE
    # Changed after the final review. A 1.05% rate is below the 2% to 90%
    # the study measured, so the summary no longer calls this a floor. The
    # 8 discordant pairs get the caution for few pairs.
    # Changed in 0.7.0. Outside those rates the bound on a smaller difference
    # is given as the approximation's too. The test evalaudit runs has 79.4%
    # just under this difference, so the bound held for it here. On 39 pairs
    # at a 30% rate and 90% power it does not.


def test_an_unreachable_difference_of_one_point_is_singular():
    """69 pairs at a 0.1% discordance rate would need a difference that
    rounds to 1.0 point, which is past the rate. It said "a difference of
    1 points"."""
    r = detectable_effect(69, discordance_rate=0.001)
    assert r.has_difference and not r.attainable
    assert round(r.difference * 100, 1) == 1.0
    # Changed in 0.7.0 after the second review. The sentence about the rate
    # holds at the rate given, since that rate may be a measurement.
    assert r.summary() == (
        "This eval ran 69 paired comparisons. Reaching 80% power here would "
        "take a difference of 1 point. A difference can never exceed the "
        "discordance rate, so at a rate of 0.1% no difference of any size "
        "reaches 80% power. A null result from this eval says little "
        "about the systems. At a 0.1% discordance rate that is under one "
        "discordant pair on average, and McNemar reads only discordant pairs. "
        "Items where the two systems agree carry no information about which "
        "one is better."
    ) + _PAIRED_TEST_SENTENCE


# --------------------------------------------------------------------------
# Fewer than one discordant pair
#
# The count printed is the rate times the pairs, rounded. Two pairs at 25%
# expect 0.5 discordant pairs, and Python rounds 0.5 to the even 0, so the
# summary said "about 0 discordant pairs, and McNemar reads only those". Two
# pairs at 30% expect 0.6 discordant pairs, which rounds to 1.
# --------------------------------------------------------------------------

def test_an_expected_count_that_rounds_to_zero_is_under_one_pair():
    r = detectable_effect(2, discordance_rate=0.25)
    assert (r.n, r.n_discordant, r.attainable) == (2, 0, False)
    # Changed in 0.7.0 after the second review. The sentence about the rate
    # holds at the rate given, since that rate may be a measurement.
    # Changed again after the fifth review. Nothing reaches the power at 2
    # pairs whatever the rate, so the sentence names the pairs as the cause.
    assert r.summary() == (
        "This eval ran 2 paired comparisons. No difference reaches 80% power "
        "at this size. That holds at every discordance rate, since 2 pairs "
        "are too few for any difference to reach it. "
        "A null result from this eval says little about the systems. At "
        "a 25% discordance rate that is under one discordant pair on average, "
        "and McNemar reads only discordant pairs. Items where the two systems "
        "agree carry no information about which one is better."
    ) + _PAIRED_TEST_SENTENCE


def test_an_expected_count_that_rounds_to_one_is_one_pair():
    r = detectable_effect(2, discordance_rate=0.3)
    assert (r.n, r.n_discordant, r.attainable) == (2, 1, False)
    # Changed in 0.7.0 after the second review. The sentence about the rate
    # holds at the rate given, since that rate may be a measurement.
    # Changed again after the fifth review. Nothing reaches the power at 2
    # pairs whatever the rate, so the sentence names the pairs as the cause.
    assert r.summary() == (
        "This eval ran 2 paired comparisons. No difference reaches 80% power "
        "at this size. That holds at every discordance rate, since 2 pairs "
        "are too few for any difference to reach it. "
        "A null result from this eval says little about the systems. At "
        "a 30% discordance rate that is about 1 discordant pair, and McNemar "
        "reads only that one. The rest of the items agree across both systems "
        "and carry no information about which one is better."
    ) + _PAIRED_TEST_SENTENCE


# --------------------------------------------------------------------------
# Rates at the ends of the scale
#
# Rates printed with one decimal place, so 0.04% showed as "0%" and 99.96%
# as "100%". A positive rate that rounds to 0 now shows two significant
# figures. A rate below 1 that rounds to 100 shows two significant figures
# of its gap from 100%. Every other rate prints as before.
#
# The first two tests take only rates that printed wrongly. The two control
# tests take the rates beside each boundary that printed correctly, and pin
# that output unchanged. Each control carries its one-decimal rounding, which
# places it on its side of the boundary and is what it printed before. The
# smallest positive float is the low end's lower edge, and it is a valid
# rate.
# --------------------------------------------------------------------------

RATES_THAT_PRINTED_AS_ZERO = [
    (0.0001, "0.01%"),
    (math.nextafter(0.0005, 0), "0.05%"),
    # Past 20 decimal places a rate prints in scientific notation. Through
    # 0.6.0 this one printed as 0. and 321 zeros before the 49.
    (5e-324, "4.9e-322%"),
]

RATES_THAT_PRINTED_AS_A_HUNDRED = [
    (0.9995, "99.95%"),
    (math.nextafter(0.9995, 1), "99.95%"),
    (0.9996, "99.96%"),
    (0.99999, "99.999%"),
    (math.nextafter(1, 0), "99.999999999999989%"),
]

LOW_END_RATES_UNCHANGED = [
    (0.0, 0.0, "0%"),
    (0.0005, 0.1, "0.1%"),
    (math.nextafter(0.0005, 1), 0.1, "0.1%"),
    (0.0049, 0.5, "0.5%"),
    (0.005, 0.5, "0.5%"),
]

TOP_END_RATES_UNCHANGED = [
    (math.nextafter(0.9995, 0), 99.9, "99.9%"),
    (1.0, 100.0, "100%"),
]


@pytest.mark.parametrize(
    "rate, expected", RATES_THAT_PRINTED_AS_ZERO,
    ids=[repr(rate) for rate, _ in RATES_THAT_PRINTED_AS_ZERO],
)
def test_a_positive_rate_never_prints_as_zero(rate, expected):
    assert rate > 0
    assert round(rate * 100, 1) == 0.0
    assert _rate(rate) == expected


@pytest.mark.parametrize(
    "rate, expected", RATES_THAT_PRINTED_AS_A_HUNDRED,
    ids=[repr(rate) for rate, _ in RATES_THAT_PRINTED_AS_A_HUNDRED],
)
def test_a_rate_below_one_never_prints_as_a_hundred(rate, expected):
    assert rate < 1
    assert round(rate * 100, 1) == 100.0
    assert _rate(rate) == expected


@pytest.mark.parametrize(
    "rate, one_decimal, expected", LOW_END_RATES_UNCHANGED,
    ids=[repr(rate) for rate, _, _ in LOW_END_RATES_UNCHANGED],
)
def test_low_end_rates_keep_their_unchanged_output(
    rate, one_decimal, expected
):
    assert round(rate * 100, 1) == one_decimal
    assert f"{one_decimal:g}%" == expected
    assert _rate(rate) == expected


@pytest.mark.parametrize(
    "rate, one_decimal, expected", TOP_END_RATES_UNCHANGED,
    ids=[repr(rate) for rate, _, _ in TOP_END_RATES_UNCHANGED],
)
def test_top_end_rates_keep_their_unchanged_output(
    rate, one_decimal, expected
):
    assert round(rate * 100, 1) == one_decimal
    assert f"{one_decimal:g}%" == expected
    assert _rate(rate) == expected


# --------------------------------------------------------------------------
# Rates do not depend on the caller's decimal context
#
# _rate rounds in decimal arithmetic. A caller can change the precision, the
# rounding or the traps of the current decimal context, and none of that may
# change a printed rate, raise from it, or leave a flag behind. Every test
# here works inside decimal.localcontext, so the context it changes is
# restored when it ends.
# --------------------------------------------------------------------------

APPROVED_RATES = (
    RATES_THAT_PRINTED_AS_ZERO
    + RATES_THAT_PRINTED_AS_A_HUNDRED
    + [(rate, expected) for rate, _, expected in LOW_END_RATES_UNCHANGED]
    + [(rate, expected) for rate, _, expected in TOP_END_RATES_UNCHANGED]
)
APPROVED_IDS = [repr(rate) for rate, _ in APPROVED_RATES]


def test_the_float_below_one_survives_a_ten_digit_context():
    with decimal.localcontext() as ctx:
        ctx.prec = 10
        assert _rate(math.nextafter(1, 0)) == "99.999999999999989%"


@pytest.mark.parametrize("prec", [10, 2])
@pytest.mark.parametrize("rate, expected", APPROVED_RATES, ids=APPROVED_IDS)
def test_rates_ignore_the_callers_precision(rate, expected, prec):
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        assert _rate(rate) == expected


@pytest.mark.parametrize(
    "rounding", [decimal.ROUND_CEILING, decimal.ROUND_FLOOR]
)
@pytest.mark.parametrize("rate, expected", APPROVED_RATES, ids=APPROVED_IDS)
def test_rates_ignore_the_callers_rounding(rate, expected, rounding):
    with decimal.localcontext() as ctx:
        ctx.rounding = rounding
        assert _rate(rate) == expected


@pytest.mark.parametrize("rate, expected", APPROVED_RATES, ids=APPROVED_IDS)
def test_rates_raise_nothing_when_the_caller_traps_inexact(rate, expected):
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.Inexact] = True
        assert _rate(rate) == expected


@pytest.mark.parametrize("rate, expected", APPROVED_RATES, ids=APPROVED_IDS)
def test_rates_leave_the_callers_context_as_they_found_it(rate, expected):
    """The settings here do not change any approved output, so a failure is
    about the context and not about the rate."""
    trapped = (decimal.InvalidOperation, decimal.DivisionByZero,
               decimal.Overflow)
    with decimal.localcontext() as ctx:
        ctx.prec = 50
        ctx.rounding = decimal.ROUND_CEILING
        for signal in ctx.traps:
            ctx.traps[signal] = signal in trapped
        traps_set = dict(ctx.traps)
        ctx.clear_flags()
        result = _rate(rate)
        assert result == expected
        assert ctx.prec == 50
        assert ctx.rounding == decimal.ROUND_CEILING
        assert dict(ctx.traps) == traps_set
        assert [s.__name__ for s, raised in ctx.flags.items() if raised] == []


# --------------------------------------------------------------------------
# Release 0.7.0 checks (A2)
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# EA-017. Whole items, and the published formulas written out again
#
# The references below are written from the published formulas and share no
# code with evalaudit.power. Connor (1987) in the difference form for paired
# data, and the pooled normal approximation for two independent proportions.
# The inverse direction is solved by bisection here, so a closed form that
# drifts from the formula shows up as a disagreement.
# --------------------------------------------------------------------------

def _connor_n(rate, delta, alpha, power):
    za, zb = _z(alpha, power)
    return (za * math.sqrt(rate) + zb * math.sqrt(rate - delta**2)) ** 2 / delta**2


def _pooled_n_per_group(baseline, delta, alpha, power):
    za, zb = _z(alpha, power)
    second = baseline + delta
    pooled = (baseline + second) / 2
    spread_null = 2 * pooled * (1 - pooled)
    spread_alt = baseline * (1 - baseline) + second * (1 - second)
    return (
        za * math.sqrt(spread_null) + zb * math.sqrt(spread_alt)
    ) ** 2 / delta**2


def _bisect_decreasing(f, target, lo, hi):
    """Root of f(x) = target for f decreasing on (lo, hi)."""
    for _ in range(300):
        mid = (lo + hi) / 2
        if f(mid) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


_PAIRED_SIZE_CASES = [
    # mde, discordance_rate (None is the default), alpha, power
    (0.01, 0.05, 0.05, 0.8),     # small effect, low discordance
    (0.05, 0.3, 0.05, 0.8),      # moderate, explicit 0.3
    (0.05, None, 0.05, 0.8),     # moderate, default rate
    (0.2, 0.3, 0.05, 0.8),       # large
    (0.03, 0.1, 0.01, 0.9),      # custom alpha and power
    (0.1, 0.4, 0.1, 0.95),
    (0.02, None, 0.2, 0.6),
]


@pytest.mark.parametrize("mde, rate, alpha, power", _PAIRED_SIZE_CASES)
def test_paired_sample_size_matches_connor_written_out(mde, rate, alpha, power):
    r = min_sample_size(mde, alpha=alpha, power=power, discordance_rate=rate)
    exact = _connor_n(0.3 if rate is None else rate, mde, alpha, power)
    assert isinstance(r.n, int)
    assert r.n == math.ceil(exact)
    # Rounded up to whole pairs, never down.
    assert exact <= r.n < exact + 1


_INDEPENDENT_SIZE_CASES = [
    # baseline, mde, alpha, power
    (0.5, 0.01, 0.05, 0.8),      # small effect
    (0.7, 0.05, 0.05, 0.8),      # moderate
    (0.2, 0.4, 0.05, 0.8),       # large
    (0.9, 0.08, 0.05, 0.8),      # near the ceiling
    (0.4, 0.1, 0.01, 0.9),       # custom alpha and power
    (0.05, 0.03, 0.1, 0.95),
]


@pytest.mark.parametrize("baseline, mde, alpha, power", _INDEPENDENT_SIZE_CASES)
def test_independent_sample_size_matches_the_pooled_formula_written_out(
    baseline, mde, alpha, power
):
    r = min_sample_size(
        mde, baseline=baseline, alpha=alpha, power=power, paired=False
    )
    exact = _pooled_n_per_group(baseline, mde, alpha, power)
    assert float(r.n_per_group).is_integer()
    assert r.n_per_group == math.ceil(exact)
    assert exact <= r.n_per_group < exact + 1
    assert isinstance(r.n, int) and r.n == 2 * r.n_per_group


@pytest.mark.parametrize("n", [30, 220, 500, 20_000])
@pytest.mark.parametrize("rate", [0.05, 0.3, None])
@pytest.mark.parametrize("alpha, power", [(0.05, 0.8), (0.01, 0.9), (0.1, 0.6)])
def test_paired_detectable_effect_inverts_connor_written_out(n, rate, alpha, power):
    r = detectable_effect(n, alpha=alpha, power=power, discordance_rate=rate)
    pi = 0.3 if rate is None else rate
    ref = _bisect_decreasing(
        lambda d: _connor_n(pi, d, alpha, power), n, 1e-12, math.sqrt(pi)
    )
    assert r.difference == pytest.approx(ref, rel=1e-9)
    assert r.attainable is (ref <= pi)


@pytest.mark.parametrize("n", [40, 101, 501, 20_000])
@pytest.mark.parametrize("baseline", [0.1, 0.5, 0.8])
@pytest.mark.parametrize("alpha, power", [(0.05, 0.8), (0.01, 0.9)])
def test_independent_detectable_effect_inverts_the_pooled_formula(
    n, baseline, alpha, power
):
    """Power is computed at n / 2 per group, which is 50.5 for 101 items.

    Both ways are solved, a rise up to 1 - baseline and a drop down to the
    baseline, and the difference reported is the smaller of the two.
    """
    r = detectable_effect(
        n, baseline=baseline, alpha=alpha, power=power, paired=False
    )
    assert r.n_per_group == n / 2
    roots = {}
    for way, sign, ceiling in (("rise", 1, 1 - baseline),
                               ("drop", -1, baseline)):
        if _pooled_n_per_group(baseline, sign * ceiling, alpha, power) > n / 2:
            assert math.isnan(getattr(r, way))
            continue
        roots[way] = _bisect_decreasing(
            lambda d: _pooled_n_per_group(baseline, sign * d, alpha, power),
            n / 2,
            1e-12,
            ceiling,
        )
        assert getattr(r, way) == pytest.approx(roots[way], rel=1e-9)
    if not roots:
        assert not r.attainable
        return
    assert r.difference == pytest.approx(min(roots.values()), rel=1e-9)


def test_the_docstring_example_value():
    """power.py printed 0.10289... for a value of 0.10290198..."""
    got = detectable_effect(220, discordance_rate=0.3).difference
    assert got == pytest.approx(0.10290198155585326, rel=1e-12)
    assert f"{got:.5f}" == "0.10290"


_FRACTIONAL_COUNT = r"\d\.\d+ (items|in each group|in one group|in the other)"


def test_an_odd_total_is_split_into_whole_items():
    """101 items said "50.5 in each group". It now says how they split."""
    r = detectable_effect(101, paired=False)
    text = r.summary()
    assert "50.5" not in text
    assert "This eval ran 101 items, 50 in one group and 51 in the other." in text
    # The arithmetic still runs at n / 2, and the docstring says so.
    assert r.n_per_group == 50.5
    assert "n / 2" in detectable_effect.__doc__


@pytest.mark.parametrize("n", list(range(3, 80, 2)) + [1001, 99_999])
def test_no_odd_total_prints_a_fractional_item_count(n):
    import re

    text = detectable_effect(n, baseline=0.3, paired=False).summary()
    assert not re.search(_FRACTIONAL_COUNT, text), text


def test_an_even_total_still_reads_in_each_group():
    text = detectable_effect(776, paired=False).summary()
    assert "This eval ran 776 items, 388 in each group." in text


@pytest.mark.parametrize(
    "result",
    [
        detectable_effect(2_000_000, paired=False),
        min_sample_size(0.001, paired=False),
    ],
    ids=["reach", "size"],
)
def test_group_sizes_of_a_million_print_in_full(result):
    """{:,g} printed 1,000,000 items a group as 1e+06."""
    text = result.summary()
    assert "e+" not in text
    per_group = int(result.n // 2)
    assert f"{per_group:,} in each group" in text


# --------------------------------------------------------------------------
# EA-016. Which test the power is for
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "result",
    [
        detectable_effect(500, discordance_rate=0.3),
        detectable_effect(500),
        detectable_effect(2, discordance_rate=0.3),
        min_sample_size(0.05, discordance_rate=0.3),
    ],
    ids=["reach", "reach-assumed", "unattainable", "size"],
)
def test_paired_summary_names_mcnemar_and_the_tango_interval(result):
    text = result.summary()
    assert "The power is for McNemar's test." in text
    assert "Tango's score interval" in text
    assert "can disagree" in text


@pytest.mark.parametrize(
    "result",
    [
        detectable_effect(500, paired=False),
        detectable_effect(4, baseline=0.95, paired=False),
        min_sample_size(0.05, paired=False),
        min_sample_size(0.05, alpha=0.01, paired=False),
    ],
    ids=["reach", "unattainable", "size", "size-alpha"],
)
def test_independent_summary_names_the_pooled_z_test(result):
    text = result.summary()
    assert "The power is for the pooled two-proportion z test" in text
    assert "score interval" in text
    level = f"{round((1 - result.alpha) * 100):g}% confidence"
    assert level in text


def _exact_rejection_rates(n, rate, difference, alpha=0.05):
    """Chance the interval clears zero and chance McNemar rejects, exactly.

    Sums over every table. The discordant count is binomial in n, and the
    split of the discordant pairs is binomial given that count. Tango's
    interval clears zero exactly when (b - c) / sqrt(b + c) passes the
    critical value, which test_compare_references checks table by table.
    The reported McNemar is the exact binomial below 25 pairs and the
    corrected chi-square from 25.
    """
    z = stats.norm.ppf(1 - alpha / 2)
    share_a = (rate + difference) / (2 * rate)
    interval = mcnemar = 0.0
    for m in range(1, n + 1):
        weight = stats.binom.pmf(m, n, rate)
        b = np.arange(m + 1)
        c = m - b
        split = stats.binom.pmf(b, m, share_a)
        clears = np.abs(b - c) / np.sqrt(m) > z
        if m < 25:
            p = np.minimum(2 * stats.binom.cdf(np.minimum(b, c), m, 0.5), 1)
        else:
            p = stats.chi2.sf((np.abs(b - c) - 1.0) ** 2 / m, 1)
        interval += weight * split[clears].sum()
        mcnemar += weight * split[p < alpha].sum()
    return interval, mcnemar


def test_power_for_mcnemar_is_not_the_rate_the_interval_clears_zero():
    """At the detectable difference for 220 pairs and a 30% rate.

    Connor promises 80%. Exactly, the 95% interval clears zero 80.75% of
    the time and the reported McNemar rejects 76.96% of the time. The
    summary says the figure is for McNemar and promises nothing about the
    interval, and this is why.
    """
    r = detectable_effect(220, discordance_rate=0.3)
    interval, mcnemar = _exact_rejection_rates(220, 0.3, r.difference)
    assert interval == pytest.approx(0.8075, abs=5e-4)
    assert mcnemar == pytest.approx(0.7696, abs=5e-4)
    assert interval - mcnemar > 0.03


@pytest.mark.parametrize("fn", [detectable_effect, min_sample_size])
def test_docstrings_name_the_test_and_the_interval(fn):
    doc = " ".join(fn.__doc__.split())
    assert "McNemar" in doc and "Connor" in doc
    assert "pooled two-proportion z test" in doc
    assert "Tango's score interval" in doc
    assert "can disagree" in doc


# --------------------------------------------------------------------------
# AUDIT 14d. Only the first argument is positional
# --------------------------------------------------------------------------

def test_detectable_effect_refuses_a_positional_baseline():
    """detectable_effect(500, 0.3) silently meant baseline 0.3."""
    with pytest.raises(TypeError):
        detectable_effect(500, 0.3)


def test_min_sample_size_refuses_a_positional_baseline():
    with pytest.raises(TypeError):
        min_sample_size(0.05, 0.5)


@pytest.mark.parametrize("fn", [detectable_effect, min_sample_size])
def test_everything_after_the_first_argument_is_keyword_only(fn):
    import inspect

    params = list(inspect.signature(fn).parameters.values())
    assert params[0].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert [p.kind for p in params[1:]] == [inspect.Parameter.KEYWORD_ONLY] * 5


# --------------------------------------------------------------------------
# EA-008 and EA-026. Non-finite and non-numeric arguments
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad", [float("nan"), float("inf"), float("-inf"), np.nan, np.inf]
)
def test_n_must_be_finite(bad):
    """nan raised "cannot convert float NaN to integer" and inf raised an
    OverflowError, which is not a ValueError."""
    with pytest.raises(ValueError, match="n must be a finite"):
        detectable_effect(bad)


@pytest.mark.parametrize("bad", ["500", None, True, [500], 2.5, 500.5])
def test_n_must_be_a_whole_number(bad):
    with pytest.raises(ValueError, match="n must be"):
        detectable_effect(bad)


@pytest.mark.parametrize("good", [500, 500.0, np.int64(500), np.float64(500.0)])
def test_whole_numbers_of_any_numeric_type_are_accepted(good):
    r = detectable_effect(good, discordance_rate=0.3)
    assert r.n == 500 and isinstance(r.n, int)


_NOT_FINITE = [float("nan"), float("inf"), float("-inf")]
_NOT_A_NUMBER = ["0.5", True, [0.5]]


def _call(name, value):
    """Call both entry points with one argument replaced."""
    paired = name != "baseline"
    yield lambda: detectable_effect(500, paired=paired, **{name: value})
    yield lambda: min_sample_size(0.05, paired=paired, **{name: value})


@pytest.mark.parametrize(
    "name", ["baseline", "alpha", "power", "discordance_rate"]
)
@pytest.mark.parametrize("bad", _NOT_FINITE)
def test_rates_must_be_finite(name, bad):
    for call in _call(name, bad):
        with pytest.raises(ValueError, match=f"{name} must be a finite number"):
            call()


@pytest.mark.parametrize(
    "name", ["baseline", "alpha", "power", "discordance_rate"]
)
@pytest.mark.parametrize("bad", _NOT_A_NUMBER, ids=repr)
def test_rates_must_be_numbers(name, bad):
    for call in _call(name, bad):
        with pytest.raises(ValueError, match=f"{name} must be a number"):
            call()


@pytest.mark.parametrize("bad", _NOT_FINITE)
def test_mde_must_be_finite(bad):
    for paired in (True, False):
        with pytest.raises(ValueError, match="mde must be a finite number"):
            min_sample_size(bad, paired=paired)


@pytest.mark.parametrize("bad", _NOT_A_NUMBER + [None], ids=repr)
def test_mde_must_be_a_number(bad):
    with pytest.raises(ValueError, match="mde must be a number"):
        min_sample_size(bad)


@pytest.mark.parametrize("name", ["alpha", "power", "baseline"])
def test_none_is_refused_where_there_is_no_default_meaning(name):
    for call in _call(name, None):
        with pytest.raises(ValueError, match=f"{name} must be a number"):
            call()


def test_none_still_means_the_default_discordance_rate():
    assert detectable_effect(500, discordance_rate=None).discordance_assumed


# --------------------------------------------------------------------------
# Wave 3 item 1. The article before a figure follows how it is read aloud.
#
# "a 8-point difference" read wrongly. A figure takes "an" when its spoken
# form opens with a vowel sound. Among numbers that is eight, eleven,
# eighteen and eighty (and so eight hundred, eleven thousand and so on).
# "One" starts with a vowel letter and a "w" sound, so it takes "a". The
# reference below spells out the first spoken word of the integer part by
# itself, with no help from the package.
# --------------------------------------------------------------------------

import re  # noqa: E402

_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _first_spoken_word(whole: int) -> str:
    """The first English word of a whole number read aloud."""
    if whole >= 1000:
        return _first_spoken_word(whole // 1000)
    if whole >= 100:
        return _ONES[whole // 100]
    if whole >= 20:
        return _TENS[whole // 10]
    return _ONES[whole]


def _expected_article(figure: str) -> str:
    if figure.startswith("-"):
        return "a"  # "minus"
    whole = int(figure.replace(",", "").split(".")[0])
    word = _first_spoken_word(whole)
    # Of the number words only eight, eleven, eighteen and eighty open with
    # a vowel sound. "one" opens with a "w" sound.
    return "an" if word.startswith("e") else "a"


def test_the_reference_reads_the_numbers_it_is_meant_to():
    """Guard on the test's own rule, so a slip there cannot hide one in the
    package."""
    takes_an = {k for k in range(0, 1000) if _expected_article(str(k)) == "an"}
    assert takes_an == (
        {8, 11, 18} | set(range(80, 90)) | set(range(800, 900))
    )
    assert _expected_article("8,000") == "an"
    assert _expected_article("11,500") == "an"
    assert _expected_article("18,000") == "an"
    assert _expected_article("1,800") == "a"
    assert _expected_article("0.04") == "a"
    assert _expected_article("8.5") == "an"


# The article and the figure after it, wherever a power summary puts a
# number straight after "a" or "an".
_ARTICLE_FIGURE = re.compile(r"\b([Aa]n?) (-?[\d,]+(?:\.\d+)?)(?=%|-point)")


def _article_slips(text: str) -> list:
    return [
        (article, figure)
        for article, figure in _ARTICLE_FIGURE.findall(text)
        if article.lower() != _expected_article(figure)
    ]


_POINTS = [k / 100 for k in range(1, 101)] + [
    0.0004, 0.004, 0.085, 0.115, 0.185, 0.805, 0.895, 0.125,
]


@pytest.mark.parametrize("points", _POINTS, ids=lambda x: f"{x * 100:g}")
def test_the_reference_sentence_takes_the_right_article(points):
    """'To find a 8-point difference' is the case that was reported."""
    import dataclasses

    base = detectable_effect(500, discordance_rate=0.3)
    r = dataclasses.replace(
        base, reference_difference=points, n_for_reference=2000
    )
    text = r.summary()
    assert "To find a" in text or "To find an" in text
    found = _ARTICLE_FIGURE.findall(text)
    assert found, text
    assert _article_slips(text) == [], text


@pytest.mark.parametrize("points", _POINTS, ids=lambda x: f"{x * 100:g}")
@pytest.mark.parametrize("paired", [True, False])
def test_the_required_size_sentence_takes_the_right_article(points, paired):
    import dataclasses

    base = min_sample_size(0.05, discordance_rate=0.3, paired=paired) if paired \
        else min_sample_size(0.05, paired=False)
    text = dataclasses.replace(base, difference=points).summary()
    assert text.startswith("To detect a"), text
    assert _article_slips(text) == [], text


def test_the_eight_point_cases_read_an_in_full():
    """The four reported families, spelled out once in full."""
    import dataclasses

    base = detectable_effect(500, discordance_rate=0.3)
    for points, figure in [(0.08, "8"), (0.11, "11"), (0.18, "18"),
                           (0.80, "80"), (0.85, "85"), (0.89, "89")]:
        r = dataclasses.replace(
            base, reference_difference=points, n_for_reference=2000
        )
        assert f"To find an {figure}-point difference" in r.summary()
    for points, figure in [(0.01, "1"), (0.07, "7"), (0.10, "10"),
                           (0.12, "12"), (0.17, "17"), (0.19, "19"),
                           (0.79, "79"), (0.90, "90"), (1.0, "100")]:
        r = dataclasses.replace(
            base, reference_difference=points, n_for_reference=2000
        )
        assert f"To find a {figure}-point difference" in r.summary()


_RATES = [0.08, 0.11, 0.18, 0.8, 0.81, 0.85, 0.89, 0.05, 0.1, 0.5, 0.79, 0.9]


@pytest.mark.parametrize("rate", _RATES, ids=lambda x: f"{x:g}")
def test_rates_after_an_article_take_the_right_one(rate):
    """Alpha, the baseline and the discordance rate each follow "a" in some
    sentence. alpha=0.08 read "a 8% significance level"."""
    import dataclasses

    texts = []
    paired = detectable_effect(500, discordance_rate=0.3)
    texts.append(dataclasses.replace(paired, alpha=rate).summary())
    texts.append(dataclasses.replace(
        paired, discordance_rate=rate, n_discordant=int(rate * 500)
    ).summary())
    texts.append(dataclasses.replace(
        paired, discordance_rate=rate, n_discordant=0
    ).summary())
    independent = detectable_effect(500, paired=False)
    texts.append(dataclasses.replace(independent, baseline=rate).summary())
    texts.append(dataclasses.replace(independent, alpha=rate).summary())
    size = min_sample_size(0.05, paired=False)
    texts.append(dataclasses.replace(size, baseline=rate).summary())
    texts.append(dataclasses.replace(size, alpha=rate).summary())
    unreachable = detectable_effect(4, baseline=0.95, paired=False)
    assert not unreachable.attainable
    texts.append(dataclasses.replace(unreachable, baseline=rate).summary())
    for text in texts:
        assert _ARTICLE_FIGURE.search(text), text
        assert _article_slips(text) == [], text


def test_a_baseline_that_opens_a_sentence_is_capitalised():
    import dataclasses

    unreachable = detectable_effect(4, baseline=0.95, paired=False)
    assert not unreachable.attainable
    text = dataclasses.replace(unreachable, baseline=0.82).summary()
    assert (
        "An 82% baseline leaves room for a rise of at most 18 points and a "
        "drop of at most 82 points"
    ) in text
    text = dataclasses.replace(unreachable, baseline=0.95).summary()
    assert (
        "A 95% baseline leaves room for a rise of at most 5 points and a "
        "drop of at most 95 points"
    ) in text


# --------------------------------------------------------------------------
# STATS-04. An independent design is searched in both directions
#
# The pooled z test is two-sided, so a drop below the baseline counts as
# much as a rise above it. detectable_effect searched upward only, so 200
# items against a 96% baseline read as able to find nothing, although a
# drop of about 11.75 points reaches 80% power.
#
# The references solve each direction from the pooled formula written out
# above (_pooled_n_per_group, which takes a signed difference) by bisection,
# and the powers are checked against statsmodels, which takes a signed
# difference too.
# --------------------------------------------------------------------------

def _directional_root(n, baseline, sign, alpha=0.05, power=0.8):
    """The smallest change one way that reaches the power, or NaN.

    sign is +1 for a rise and -1 for a drop. A rise can go up to
    1 - baseline and a drop down to the baseline. When even the largest
    change that way needs more than n / 2 items a group, there is no root.
    """
    cap = 1 - baseline if sign > 0 else baseline
    if cap <= 1e-12:
        return math.nan
    if _pooled_n_per_group(baseline, sign * cap, alpha, power) > n / 2:
        return math.nan
    return _bisect_decreasing(
        lambda d: _pooled_n_per_group(baseline, sign * d, alpha, power),
        n / 2,
        1e-12,
        cap,
    )


def _same_or_both_nan(got, ref):
    if math.isnan(ref):
        return math.isnan(got)
    return got == pytest.approx(ref, rel=1e-9)


def test_a_near_ceiling_baseline_finds_a_drop():
    r = detectable_effect(200, baseline=0.96, paired=False)
    drop = _directional_root(200, 0.96, -1)
    assert math.isnan(_directional_root(200, 0.96, +1))
    assert r.attainable
    assert r.direction == "drop"
    assert r.difference == pytest.approx(drop, rel=1e-9)
    assert r.drop == r.difference
    assert math.isnan(r.rise)
    # statsmodels adds the far tail, so it runs a hair above 0.8.
    reached = power_proportions_2indep(
        -r.difference, 0.96, 100, return_results=False
    )
    assert reached == pytest.approx(0.8, abs=1e-5)
    text = r.summary()
    assert "no difference of any size" not in text
    assert (
        f"against a 96% baseline the smallest difference it could have "
        f"found is a drop of {drop * 100:.1f} points."
    ) in text
    assert (
        # Changed in 0.7.0. The limit is the normal approximation's, and the
        # summary names it. A plain winner can reach the power one way where
        # the approximation does not, as it does with 21 items in each group
        # and a 30% baseline.
        "On the normal approximation no rise reaches 80% power here, since a "
        "96% baseline leaves room for a rise of at most 4 points."
    ) in text


def test_a_low_baseline_reports_the_smaller_drop_and_the_rise():
    r = detectable_effect(400, baseline=0.10, paired=False)
    drop = _directional_root(400, 0.10, -1)
    rise = _directional_root(400, 0.10, +1)
    assert drop < rise
    assert r.direction == "drop"
    assert r.difference == pytest.approx(drop, rel=1e-9)
    assert r.rise == pytest.approx(rise, rel=1e-9)
    for signed in (-r.drop, r.rise):
        assert power_proportions_2indep(
            signed, 0.10, 200, return_results=False
        ) == pytest.approx(0.8, abs=1e-5)
    text = r.summary()
    assert f"is a drop of {drop * 100:.1f} points." in text
    # 9.97 points prints to one decimal as 10.0, trimmed to 10.
    rise_figure = f"{rise * 100:.1f}".rstrip("0").rstrip(".")
    assert rise_figure == "10"
    assert f"The smallest rise it could have found is {rise_figure} points." \
        in text


@pytest.mark.parametrize("baseline", [0.0, 0.02, 0.1, 0.3, 0.5, 0.7, 0.9,
                                      0.98, 1.0])
@pytest.mark.parametrize("n", [4, 6, 40, 200, 2000])
def test_independent_reach_is_the_smaller_of_the_two_directions(baseline, n):
    r = detectable_effect(n, baseline=baseline, paired=False)
    rise = _directional_root(n, baseline, +1)
    drop = _directional_root(n, baseline, -1)
    assert _same_or_both_nan(r.rise, rise), (r.rise, rise)
    assert _same_or_both_nan(r.drop, drop), (r.drop, drop)
    finite = [d for d in (rise, drop) if not math.isnan(d)]
    if not finite:
        assert not r.attainable
        assert math.isnan(r.difference)
        assert r.direction is None
        return
    assert r.attainable
    assert r.difference == pytest.approx(min(finite), rel=1e-9)
    if baseline == 0.5:
        expected = "either"
    elif math.isnan(drop) or (not math.isnan(rise) and rise < drop):
        expected = "rise"
    else:
        expected = "drop"
    assert r.direction == expected


def test_baselines_at_the_two_ends_mirror_each_other():
    """Swapping pass and fail leaves the pooled test unchanged."""
    low = detectable_effect(200, baseline=0.0, paired=False)
    high = detectable_effect(200, baseline=1.0, paired=False)
    assert low.attainable and high.attainable
    assert low.difference == high.difference
    assert (low.direction, high.direction) == ("rise", "drop")
    assert low.difference == pytest.approx(
        _directional_root(200, 0.0, +1), rel=1e-9
    )
    for b in (0.1, 0.3, 0.75):
        here = detectable_effect(500, baseline=b, paired=False)
        there = detectable_effect(500, baseline=1 - b, paired=False)
        assert here.drop == pytest.approx(there.rise, rel=1e-12)
        assert here.rise == pytest.approx(there.drop, rel=1e-12)


def test_an_even_baseline_reports_the_same_figure_either_way():
    r = detectable_effect(776, baseline=0.5, paired=False)
    assert r.direction == "either"
    assert r.rise == r.drop == r.difference
    assert "in either direction." in r.summary()
    assert "smallest rise" not in r.summary()


def test_no_difference_either_way_at_a_tiny_size():
    r = detectable_effect(4, baseline=0.95, paired=False)
    assert math.isnan(_directional_root(4, 0.95, +1))
    assert math.isnan(_directional_root(4, 0.95, -1))
    assert not r.attainable
    assert r.direction is None
    text = r.summary()
    assert (
        # Changed in 0.7.0. It read "So no difference of any size reaches that
        # power here." The score interval does reach it. Two passes of two
        # against none of two give z = 2, past 1.96, and at a drop of 95
        # points that table comes up 0.95 squared of the time, 90.25%. The
        # normal approximation alone puts it out of reach.
        "A 95% baseline leaves room for a rise of at most 5 points and a "
        "drop of at most 95 points. On the normal approximation neither "
        "reaches 80% power with this many items, so on that approximation no "
        "difference of any size reaches it here."
    ) in text
    assert NULL_SAYS_LITTLE in text


def test_no_difference_from_an_end_of_the_scale_at_a_tiny_size():
    r = detectable_effect(2, baseline=0.0, paired=False)
    assert math.isnan(_directional_root(2, 0.0, +1))
    assert not r.attainable
    assert (
        # Changed in 0.7.0. The summary says the limit is the normal
        # approximation's, in the same words at every size.
        "A 0% baseline leaves room for a rise of at most 100 points and none "
        "for a drop. On the normal approximation that rise does not reach "
        "80% power with this many items"
    ) in r.summary()


def test_min_sample_size_sizes_a_drop_when_only_a_drop_fits():
    """0.9 + 0.2 passes 1, and 0.9 - 0.2 is a real pass rate."""
    r = min_sample_size(0.2, baseline=0.9, paired=False)
    expected = samplesize_proportions_2indep_onetail(
        -0.2, 0.9, 0.8, alternative="two-sided"
    )
    assert r.n_per_group == math.ceil(expected)
    assert r.n_per_group == math.ceil(
        _pooled_n_per_group(0.9, -0.2, 0.05, 0.8)
    )
    assert r.direction == "drop"
    text = r.summary()
    assert text.startswith(
        f"To detect a 20-point drop at 80% power and a 5% significance "
        f"level from a 90% baseline you need roughly {r.n:,} items, "
        f"{r.n // 2:,} in each group."
    )
    assert (
        "A rise that large would put the other pass rate above 100%, so "
        "this is the size for a drop."
    ) in text


@pytest.mark.parametrize("mde, baseline", [(0.6, 0.5), (0.95, 0.9),
                                           (0.96, 0.05)])
def test_min_sample_size_refuses_a_difference_neither_way_allows(
        mde, baseline):
    with pytest.raises(ValueError, match="above 1 as a rise and below 0"):
        min_sample_size(mde, baseline=baseline, paired=False)


def test_min_sample_size_names_the_direction_it_sizes():
    """A rise when one fits, as the published tables do."""
    low = min_sample_size(0.05, baseline=0.3, paired=False)
    assert low.direction == "rise"
    assert low.n_per_group == math.ceil(samplesize_proportions_2indep_onetail(
        0.05, 0.3, 0.8, alternative="two-sided"
    ))
    text = low.summary()
    assert text.startswith("To detect a 5-point rise at 80% power")
    # Changed in 0.7.0. On small groups the tables can rank the two ways the
    # other way round, so the sentence names the approximation it holds on.
    assert (
        "On the normal approximation a drop of the same size would have more "
        "power, since pass rates further from 50% vary less."
    ) in text
    m = low.n_per_group
    assert power_proportions_2indep(-0.05, 0.3, m, return_results=False) \
        > power_proportions_2indep(0.05, 0.3, m, return_results=False)

    high = min_sample_size(0.05, baseline=0.7, paired=False)
    assert high.direction == "rise"
    assert (
        "On the normal approximation a drop of the same size would have less "
        "power, since pass rates nearer 50% vary more."
    ) in high.summary()
    m = high.n_per_group
    assert power_proportions_2indep(-0.05, 0.7, m, return_results=False) \
        < power_proportions_2indep(0.05, 0.7, m, return_results=False)

    even = min_sample_size(0.05, baseline=0.5, paired=False)
    assert even.direction == "either"
    assert even.summary().startswith("To detect a 5-point difference")
    assert " rise" not in even.summary() and " drop" not in even.summary()


def test_composing_the_two_in_one_direction_gives_back_the_size_or_a_little_more():
    """A drop from b is a rise from 1 - b, so that is how a drop is priced
    when a rise of the same size would also fit."""
    for baseline in (0.05, 0.1, 0.3, 0.7, 0.96):
        for per_group in (60, 200, 800):
            forward = detectable_effect(
                2 * per_group, baseline=baseline, paired=False
            )
            if not forward.attainable:
                continue
            d = forward.difference
            if forward.direction == "drop" and baseline + d <= 1:
                back = min_sample_size(d, baseline=1 - baseline, paired=False)
            else:
                back = min_sample_size(d, baseline=baseline, paired=False)
                assert back.direction in (forward.direction, "either")
            assert per_group <= back.n_per_group <= per_group + _INVERSE_SLACK


def test_the_reference_sentence_names_the_direction_it_prices():
    near_top = detectable_effect(200, baseline=0.96, paired=False)
    # A 5-point rise from 96% passes 100%, so five points are priced as a
    # drop.
    drop = 2 * math.ceil(_pooled_n_per_group(0.96, -0.05, 0.05, 0.8))
    assert near_top.n_for_reference == drop
    assert (
        f"To find a 5-point drop you would have needed roughly {drop:,} "
        f"items, and this eval ran 200."
    ) in near_top.summary()

    low = detectable_effect(400, baseline=0.1, paired=False)
    rise = 2 * math.ceil(_pooled_n_per_group(0.1, 0.05, 0.05, 0.8))
    assert low.n_for_reference == rise
    assert (
        f"To find a 5-point rise you would have needed roughly {rise:,} "
        f"items, and this eval ran 400."
    ) in low.summary()


# --------------------------------------------------------------------------
# INP-15. paired is True or False
#
# Any truthy value meant paired and any falsy one meant independent, so
# paired="no" gave the paired design and paired=None the independent one,
# where audit reads None as "infer from the data". These functions have no
# data to infer from.
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad", ["no", "yes", None, 0, 1, 1.0, [True], np.int64(1)], ids=repr
)
def test_paired_must_be_true_or_false(bad):
    with pytest.raises(ValueError, match="paired must be True or False"):
        detectable_effect(500, paired=bad)
    with pytest.raises(ValueError, match="paired must be True or False"):
        min_sample_size(0.05, paired=bad)


@pytest.mark.parametrize("flag", [np.bool_(True), np.bool_(False)])
def test_numpy_booleans_are_accepted_for_paired(flag):
    for r in (detectable_effect(500, paired=flag),
              min_sample_size(0.05, paired=flag)):
        assert r.paired is bool(flag)


# --------------------------------------------------------------------------
# 0.7.0. Item counts past what an int64 holds (INP-10)
#
# detectable_effect(10**30) raised "TypeError: loop of ufunc does not
# support argument 0 of type int which has no callable sqrt method", since
# numpy keeps an int past 2**64 as a Python object. The independent design
# ran, and returned 1e-12, the floor of its search bracket, at every size
# past about 8e24. 10**400 raised OverflowError. The references below are
# the large-n limits of the two power formulas, worked out here. Both
# variances settle at their value for a difference of zero, so the
# relative error of each limit is about the size of the difference.
# --------------------------------------------------------------------------

HUGE = [10**25, 10**30, 10**300]
HUGE_IDS = ["10**25", "10**30", "10**300"]


@pytest.mark.parametrize("n", [*HUGE, 1e30], ids=[*HUGE_IDS, "1e30"])
def test_a_huge_paired_eval_gets_the_limit_of_the_paired_formula(n):
    z, z_beta = _z(0.05, 0.8)
    r = detectable_effect(n, discordance_rate=0.3)
    expected = math.sqrt(0.3) * (z + z_beta) / math.sqrt(float(n))
    assert r.difference == pytest.approx(expected, rel=1e-9, abs=0)
    assert r.attainable
    assert r.n == int(n)


@pytest.mark.parametrize("n", HUGE, ids=HUGE_IDS)
@pytest.mark.parametrize("baseline", [0.5, 0.3, 0.9])
def test_a_huge_independent_eval_gets_the_limit_of_the_pooled_formula(
    n, baseline
):
    """At a difference near zero both variances are 2 p (1 - p), so the
    difference is (z + z_beta) sqrt(2 p (1 - p) / m) with m items a group.
    A rise and a drop are the same size there."""
    z, z_beta = _z(0.05, 0.8)
    r = detectable_effect(n, baseline=baseline, paired=False)
    per_group = float(n) / 2
    expected = (z + z_beta) * math.sqrt(
        2 * baseline * (1 - baseline) / per_group
    )
    # abs=0, since approx otherwise passes anything within 1e-12 of these.
    assert r.difference == pytest.approx(expected, rel=1e-9, abs=0)
    assert r.rise == pytest.approx(expected, rel=1e-9, abs=0)
    assert r.drop == pytest.approx(expected, rel=1e-9, abs=0)
    assert r.attainable


@pytest.mark.parametrize("n", HUGE, ids=HUGE_IDS)
def test_a_huge_independent_eval_on_a_zero_baseline_gets_its_limit(n):
    """From a baseline of 0 a rise to d has both variances equal to d to
    first order, so d = (z + z_beta) sqrt(d / m), which is
    d = (z + z_beta) ** 2 / m. No drop fits."""
    z, z_beta = _z(0.05, 0.8)
    r = detectable_effect(n, baseline=0.0, paired=False)
    expected = (z + z_beta) ** 2 / (float(n) / 2)
    assert r.difference == pytest.approx(expected, rel=1e-9, abs=0)
    assert r.direction == "rise"
    assert math.isnan(r.drop)


def _bisected_rise(n, baseline, alpha=0.05, power=0.8):
    """The smallest rise reaching the power, by plain bisection.

    The pooled test reaches the power when
    d sqrt(m) = z sqrt(2 pbar (1 - pbar)) + z_beta sqrt(p1 q1 + p2 q2),
    for m items a group. The difference of the two sides rises with d, so
    halving the bracket until it holds two neighbouring floats finds the
    root to the last bit, at any size.
    """
    z, z_beta = _z(alpha, power)
    root_m = math.sqrt(float(n) / 2)

    def excess(d):
        p2 = baseline + d
        pbar = (baseline + p2) / 2
        return (d * root_m - z * math.sqrt(2 * pbar * (1 - pbar))
                - z_beta * math.sqrt(baseline * (1 - baseline) + p2 * (1 - p2)))

    low, high = 0.0, 1.0 - baseline
    while True:
        mid = (low + high) / 2
        if mid in (low, high):
            return high
        if excess(mid) < 0:
            low = mid
        else:
            high = mid


@pytest.mark.parametrize("n", [
    10**3, 10**6, 10**9, 10**12, 10**13, 10**14, 10**18, 10**24, 10**25,
    10**100,
], ids=lambda n: f"10**{len(str(n)) - 1}")
@pytest.mark.parametrize("baseline", [0.5, 0.2, 0.0])
def test_the_independent_difference_holds_ten_figures_at_every_size(
    n, baseline
):
    """The search above 1e-6 runs on the difference, and the one below it on
    its log. A root of 2e-12 from the first search was off by 0.01%, since
    its tolerance was absolute. Each is held here to a bisection of the
    power condition."""
    r = detectable_effect(n, baseline=baseline, paired=False)
    assert r.rise == pytest.approx(_bisected_rise(n, baseline), rel=1e-10, abs=0)


def test_a_huge_eval_summary_prints_the_difference_compactly():
    """sqrt(0.3) (z + z_beta) / 1e150 is 1.53e-150, so 1.5e-148 points."""
    r = detectable_effect(10**300, discordance_rate=0.3)
    found = re.search(r"could have found is (\S+) points", r.summary())
    assert found is not None, r.summary()
    assert found.group(1) == "1.5e-148"


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("n", [10**400, 2**1024], ids=["10**400", "2**1024"])
def test_a_count_too_large_for_a_float_is_refused_in_words(n, paired):
    with pytest.raises(ValueError) as refused:
        detectable_effect(n, paired=paired)
    assert str(refused.value) == (
        "n must be small enough to compute with in floating point, got a "
        "whole number too large for a float. No eval runs that many items, "
        "so check how n was computed"
    )


# --------------------------------------------------------------------------
# 0.7.0. A baseline of -0.0 is a baseline of 0 (INP-19)
#
# It printed "from a -0% baseline" and kept the minus sign in the field.
# --------------------------------------------------------------------------

def test_a_negative_zero_baseline_reads_as_zero():
    signed = min_sample_size(0.05, baseline=-0.0, paired=False)
    plain = min_sample_size(0.05, baseline=0.0, paired=False)
    assert signed.summary() == plain.summary()
    assert "-0%" not in signed.summary()
    assert "from a 0% baseline" in signed.summary()
    assert math.copysign(1.0, signed.baseline) == 1.0
    found = detectable_effect(200, baseline=-0.0, paired=False)
    assert found.summary() == detectable_effect(
        200, baseline=0.0, paired=False
    ).summary()
    assert math.copysign(1.0, found.baseline) == 1.0


# --------------------------------------------------------------------------
# 0.7.0, second review. The out-of-reach sentence holds at the rate it was
# given. audit puts this summary beside a measured rate whose true value
# may be higher, so the sentence says the rate it rests on rather than
# that no difference can reach the power.
# --------------------------------------------------------------------------

def _connor_difference(n, rate, alpha=0.05, power=0.8):
    """The difference at which Connor's power formula gives ``power``,
    solved by brentq on the formula as published."""
    z, z_beta = _z(alpha, power)

    def shortfall(d):
        reach = math.sqrt(n) * d - z * math.sqrt(rate)
        return stats.norm.cdf(reach / math.sqrt(rate - d * d)) - power

    from scipy import optimize

    return optimize.brentq(shortfall, 1e-9, math.sqrt(rate) - 1e-12,
                           xtol=1e-15)


def test_the_out_of_reach_sentence_rests_on_the_rate_given():
    """40 pairs at a measured 7.5% rate. Connor's formula wants 11.8
    points, above the rate, so no difference reaches 80% power at that
    rate. The sentence keeps the 11.8 and says the rate it is read at."""
    r = detectable_effect(40, discordance_rate=0.075)
    assert not r.attainable
    assert r.difference == pytest.approx(_connor_difference(40, 0.075), rel=1e-9)
    assert round(r.difference * 100, 1) == 11.8
    text = r.summary()
    assert (
        " Reaching 80% power here would take a difference of 11.8 points. A "
        "difference can never exceed the discordance rate, so at a rate of "
        "7.5% no difference of any size reaches 80% power. A null result from "
        "this eval says little about the systems."
    ) in text
    assert "which here is" not in text


def test_the_out_of_reach_sentence_with_no_difference_at_all():
    r = detectable_effect(2, discordance_rate=0.5)
    assert not r.has_difference
    # Changed after the fifth review. Nothing reaches the power at 2 pairs
    # whatever the rate, so the sentence names the pairs as the cause.
    assert r.summary().startswith(
        "This eval ran 2 paired comparisons. No difference reaches 80% power "
        "at this size. That holds at every discordance rate, since 2 pairs "
        "are too few for any difference to reach it. A "
        "null result from this eval says little about the systems."
    )


# --------------------------------------------------------------------------
# 0.7.0, second review. A Decimal is a number. The module functions read a
# Decimal confidence as a float, and these read a Decimal power, alpha,
# baseline, rate, difference or count the same way. They said "power must
# be a number, got Decimal('0.8')".
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "name, value",
    [("power", "0.8"), ("power", "0.9"), ("alpha", "0.05"),
     ("alpha", "0.01"), ("discordance_rate", "0.3"), ("baseline", "0.3")],
)
def test_a_decimal_reads_as_the_number_it_holds(name, value):
    paired = name != "baseline"
    for function, first in ((detectable_effect, 500), (min_sample_size, 0.05)):
        given = function(first, paired=paired, **{name: decimal.Decimal(value)})
        plain = function(first, paired=paired, **{name: float(value)})
        assert given == plain
        assert type(getattr(given, name)) is float
        assert given.summary() == plain.summary()


def test_a_decimal_difference_or_count_reads_as_the_number_it_holds():
    assert min_sample_size(decimal.Decimal("0.05")) == min_sample_size(0.05)
    by_decimal = detectable_effect(decimal.Decimal(500))
    assert by_decimal == detectable_effect(500)
    assert type(by_decimal.n) is int
    with pytest.raises(ValueError, match="n must be a whole number of items"):
        detectable_effect(decimal.Decimal("500.5"))


@pytest.mark.parametrize("bad", ["NaN", "sNaN", "Infinity", "-Infinity"])
@pytest.mark.parametrize("name", ["power", "alpha", "baseline", "discordance_rate"])
def test_a_decimal_that_is_not_finite_is_refused_as_not_finite(name, bad):
    for call in _call(name, decimal.Decimal(bad)):
        with pytest.raises(ValueError, match=f"{name} must be a finite number"):
            call()


def test_a_decimal_out_of_range_gets_the_range_message():
    with pytest.raises(ValueError, match="power must be between 0 and 1, got 1.5"):
        detectable_effect(500, power=decimal.Decimal("1.5"))


# --------------------------------------------------------------------------
# 0.7.0, second review. A difference too small to size is refused in words.
# min_sample_size(1e-160) raised "OverflowError: cannot convert float
# infinity to integer" after a RuntimeWarning, where detectable_effect
# refuses a count too large for a float with a sentence.
# --------------------------------------------------------------------------

_TINY_MDE_OPENING = (
    "mde must be large enough to compute with in floating point, got "
)
_TINY_MDE_CLOSING = (
    ". Finding a difference that small would take more items than a float "
    "can hold. No eval runs that many items, so check how mde was computed"
)


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("mde", [1e-160, 1e-300, 5e-324])
def test_an_mde_too_small_to_size_is_refused_in_words(mde, paired):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError) as refused:
            min_sample_size(mde, paired=paired)
    assert str(refused.value) == f"{_TINY_MDE_OPENING}{mde}{_TINY_MDE_CLOSING}"


def test_a_paired_size_a_float_still_holds_comes_back():
    """1e-150 needs about 2.4e300 pairs at the default 30% rate. That is
    absurd and finite, so it comes back, as detectable_effect answers for
    a count of that size."""
    d = 1e-150
    z, z_beta = _z(0.05, 0.8)
    expected = (z * math.sqrt(0.3) + z_beta * math.sqrt(0.3 - d * d)) ** 2 / (d * d)
    r = min_sample_size(d)
    assert r.n == pytest.approx(expected, rel=1e-9)


def _independent_mde_for(per_group):
    """The mde at which the pooled formula on a 50% baseline asks for about
    ``per_group`` items a group. At an mde this small both variances are a
    half, to many more figures than this needs."""
    z, z_beta = _z(0.05, 0.8)
    numerator = (z + z_beta) * math.sqrt(0.5)
    return numerator / math.sqrt(per_group)


def test_an_independent_total_too_large_for_a_float_is_refused():
    """Each group fits in a float and the two together do not."""
    import warnings

    mde = _independent_mde_for(1.2e308)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError) as refused:
            min_sample_size(mde, paired=False)
    assert str(refused.value) == f"{_TINY_MDE_OPENING}{mde}{_TINY_MDE_CLOSING}"


def test_an_independent_total_a_float_holds_comes_back():
    r = min_sample_size(_independent_mde_for(4e307), paired=False)
    assert r.n == 2 * r.n_per_group
    assert r.n == pytest.approx(8e307, rel=1e-6)


# --------------------------------------------------------------------------
# 0.7.0, second review. min_sample_size says what composing it with
# detectable_effect gives back for a difference in reach. On a paired
# design that is n or n + 1. On an independent design, sized in the same
# direction, each group comes back as n / 2 rounded up or one item more. To
# size the drop detectable_effect reports, pass 1 - baseline.
# --------------------------------------------------------------------------

def test_the_roundtrip_the_docstring_describes():
    paired = detectable_effect(200)
    assert min_sample_size(paired.difference).n == 200
    found = detectable_effect(200, baseline=0.3, paired=False)
    assert found.direction == "drop"
    assert min_sample_size(found.difference, baseline=0.7, paired=False).n == 200
    # Sized from the same baseline, the same figure is a rise and needs more.
    assert min_sample_size(found.difference, baseline=0.3, paired=False).n > 200
    opening = " ".join(min_sample_size.__doc__.split("Parameters")[0].split())
    assert "paired design" in opening
    assert "same direction" in opening
    assert "pass 1 - baseline" in opening


# --------------------------------------------------------------------------
# 0.7.0, second review. The shortfall of the shipped McNemar test against
# Connor's formula, summed exactly over every table rather than simulated.
# examples/mcnemar_power_study.py prints the full set.
# --------------------------------------------------------------------------

def _exact_mcnemar_power(n, rate, difference, alpha=0.05):
    """The chance the shipped rule rejects, summed over every table.

    The discordant count D is binomial(n, rate), and given D the A-only
    count is binomial(D, q) with q = (rate + difference) / (2 rate). The
    rule is the exact binomial below 25 discordant pairs and the
    continuity-corrected chi-square from 25, rejecting at p below alpha.
    """
    weights = stats.binom.pmf(np.arange(n + 1), n, rate)
    q = (rate + difference) / (2 * rate)
    total = 0.0
    for count in range(1, n + 1):
        b = np.arange(count + 1)
        if count < 25:
            p = np.minimum(
                2 * stats.binom.cdf(np.minimum(b, count - b), count, 0.5), 1.0
            )
        else:
            p = stats.chi2.sf((np.abs(2 * b - count) - 1.0) ** 2 / count, 1)
        total += weights[count] * stats.binom.pmf(b[p < alpha], count, q).sum()
    return total


@pytest.mark.parametrize("n, figure", [(100, "0.757"), (220, "0.770")])
def test_the_documented_power_of_the_shipped_test_is_exact(n, figure):
    difference = _connor_difference(n, 0.3)
    assert detectable_effect(n).difference == pytest.approx(difference, rel=1e-9)
    assert f"{_exact_mcnemar_power(n, 0.3, difference):.3f}" == figure
    notes = " ".join(detectable_effect.__doc__.split())
    assert figure in notes
    assert "200,000" not in notes
    assert "examples/mcnemar_power_study.py" in notes


# --------------------------------------------------------------------------
# 0.7.0, third review. Composing min_sample_size with detectable_effect
# gives back n or slightly more, since sizes round up to whole items and
# the exact size can land a hair above a whole number. The docstring said
# it returned exactly where it started.
# --------------------------------------------------------------------------

def test_composing_the_two_gives_back_n_or_slightly_more():
    """On a paired design n comes back as n or n + 1. On an independent
    design, sized in the same direction, each group comes back as n / 2
    rounded up or one item more. So an odd total comes back as n + 1 and
    an even total as n or n + 2."""
    paired = set()
    for rate in (0.05, 0.3, 1.0):
        for n in range(2, 300):
            forward = detectable_effect(n, discordance_rate=rate)
            if not forward.attainable:
                continue
            back = min_sample_size(forward.difference, discordance_rate=rate)
            assert back.n in (n, n + 1), (rate, n, back.n)
            paired.add(back.n - n)
    assert paired == {0, 1}

    odd, even = set(), set()
    for baseline in (0.1, 0.3, 0.5, 0.96):
        for n in range(20, 80):
            forward = detectable_effect(n, baseline=baseline, paired=False)
            if not forward.attainable:
                continue
            drop = forward.direction == "drop"
            back = min_sample_size(
                forward.difference, baseline=1 - baseline if drop else baseline,
                paired=False,
            )
            half = math.ceil(n / 2)
            assert back.n_per_group in (half, half + 1), (baseline, n)
            (odd if n % 2 else even).add(back.n - n)
    assert odd == {1}
    assert even == {0, 2}


def test_the_docstring_says_what_composing_the_two_gives_back():
    opening = " ".join(min_sample_size.__doc__.split("Parameters")[0].split())
    assert "where it started" not in opening
    assert "n or n + 1" in opening
    assert "an odd total comes back one higher" in opening
    assert "an even total comes back as it was or two higher" in opening


# --------------------------------------------------------------------------
# 0.7.0, third review. An alpha so small that 1 - alpha / 2 rounds to 1 in
# floating point makes the critical value infinite. min_sample_size blamed
# mde for the size that came out, and detectable_effect raised
# "OverflowError: cannot convert float infinity to integer".
# --------------------------------------------------------------------------

_TINY_ALPHA_OPENING = (
    "alpha must be large enough to compute with in floating point, got "
)


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("alpha", [1e-16, 1e-17, 1e-300, 5e-324])
def test_an_alpha_too_small_for_a_critical_value_is_refused_in_words(
    alpha, paired
):
    import warnings

    assert 1 - alpha / 2 == 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError) as sized:
            min_sample_size(0.05, alpha=alpha, paired=paired)
        with pytest.raises(ValueError) as found:
            detectable_effect(500, alpha=alpha, paired=paired)
    message = str(sized.value)
    assert message.startswith(f"{_TINY_ALPHA_OPENING}{alpha}. ")
    assert "critical value" in message
    assert "mde" not in message
    assert str(found.value) == message


def test_an_alpha_whose_critical_value_a_float_holds_still_computes():
    """1 - 1.2e-16 / 2 rounds to the float just below 1, so the critical
    value is finite. The size is the formula's at that value."""
    alpha = 1.2e-16
    z, z_beta = _z(alpha, 0.8)
    assert math.isfinite(z)
    expected = (z * math.sqrt(0.3) + z_beta * math.sqrt(0.3 - 0.0025)) ** 2
    assert min_sample_size(0.05, alpha=alpha).n == math.ceil(expected / 0.0025)
    assert detectable_effect(500, alpha=alpha).attainable


# --------------------------------------------------------------------------
# 0.7.0, third review. A summary out of reach at the assumed rate says the
# rate was assumed, as one in reach does. It read "at a rate of 30% no
# difference of any size reaches 80% power" and never said 30% was assumed.
# --------------------------------------------------------------------------

_ASSUMED = (
    "The discordance rate was not supplied, so 30% was assumed. That is a "
    "conservative stand-in and it is not a measurement."
)


@pytest.mark.parametrize("n", [2, 10, 23])
def test_an_out_of_reach_summary_says_the_rate_was_assumed(n):
    r = detectable_effect(n)
    assert r.discordance_assumed
    assert not r.attainable
    text = r.summary()
    out_of_reach = "so at a rate of 30% no difference of any size reaches 80% power."
    if n == 2:
        # Changed after the fifth review. Nothing reaches the power at 2
        # pairs whatever the rate, so the rate is not named as the cause.
        out_of_reach = "That holds at every discordance rate, since 2 pairs"
    assert out_of_reach in text
    assert _ASSUMED in text
    assert text.index(out_of_reach) < text.index(_ASSUMED)


def test_an_out_of_reach_summary_at_a_given_rate_says_nothing_was_assumed():
    r = detectable_effect(10, discordance_rate=0.3)
    assert not r.attainable
    assert not r.discordance_assumed
    assert "assumed" not in r.summary()


# --------------------------------------------------------------------------
# 0.7.0, third review. A Decimal or Fraction count too large for a float is
# a finite whole number. It got the message for one that is not finite, or
# a raw OverflowError, where the int gets one about floating point.
# --------------------------------------------------------------------------

from fractions import Fraction  # noqa: E402


@pytest.mark.parametrize(
    "n",
    [decimal.Decimal("1e400"), decimal.Decimal("1.5E+400"),
     Fraction(10**400), Fraction(3 * 10**400, 2)],
    ids=["decimal", "decimal-mantissa", "fraction", "fraction-halves"],
)
def test_a_whole_number_too_large_for_a_float_gets_the_message_an_int_gets(n):
    # A negative count past float range is too few items, and
    # test_a_negative_count_past_float_range_is_too_few_items checks it.
    with pytest.raises(ValueError) as as_int:
        detectable_effect(int(n))
    with pytest.raises(ValueError) as refused:
        detectable_effect(n)
    assert str(refused.value) == str(as_int.value)
    assert str(refused.value).startswith(
        "n must be small enough to compute with in floating point"
    )


@pytest.mark.parametrize(
    "n", [decimal.Decimal("Infinity"), decimal.Decimal("-Infinity")]
)
def test_an_infinite_decimal_count_is_still_called_not_finite(n):
    with pytest.raises(ValueError, match="n must be a finite whole number"):
        detectable_effect(n)


# --------------------------------------------------------------------------
# 0.7.0, third review. The shortfall of the shipped McNemar test does not
# shrink steadily as the eval grows. Below 100 pairs it has no steady
# trend, and 200 pairs has more power than 220.
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "n, figure",
    [(24, "0.760"), (30, "0.772"), (50, "0.765"), (70, "0.763"),
     (200, "0.7705"), (220, "0.7696")],
)
def test_the_documented_power_off_the_trend_is_exact(n, figure):
    difference = _connor_difference(n, 0.3)
    places = len(figure) - 2
    assert f"{_exact_mcnemar_power(n, 0.3, difference):.{places}f}" == figure
    notes = " ".join(detectable_effect.__doc__.split())
    assert figure in notes


def test_24_pairs_is_the_fewest_with_a_difference_in_reach_at_the_default():
    assert detectable_effect(24).attainable
    assert not detectable_effect(23).attainable


def test_no_text_says_the_shortfall_grows_as_the_eval_shrinks():
    from pathlib import Path

    notes = " ".join(detectable_effect.__doc__.split())
    assert "grows as the eval shrinks" not in notes
    study = (
        Path(__file__).resolve().parents[1] / "examples" / "mcnemar_power_study.py"
    ).read_text(encoding="utf-8")
    flat = " ".join(study.split())
    assert "shrinks as the eval grows" not in flat
    for n, power in [(24, "0.7600"), (30, "0.7723"), (50, "0.7648"),
                     (70, "0.7630"), (200, "0.7705")]:
        assert re.search(rf"^ +{n} +0\.3 \| +0\.\d{{4}} +{power} ", study, re.M), n


# --------------------------------------------------------------------------
# 0.7.0, fourth review. Solving Connor's power formula for the difference
# squares it, and the square has a second root, where the power is
# 1 - power. Above a power of a half, on an eval of at least
# z^2 - z_beta^2 and at most z^2 pairs, that was the root
# detectable_effect returned. On any eval of at most z^2 pairs the power
# stays under a half at every difference, so nothing is in reach. 5 pairs
# at a 1% level read as able to find an 88-point difference at 90% power,
# and audit called that eval large enough for a 90-point effect.
#
# The references here are written from the published formulas and share no
# code with evalaudit.power. A difference in reach has to give the power
# asked for. A verdict of out of reach is checked on a grid of differences
# up to the cap, none of which may reach the power.
# --------------------------------------------------------------------------

from scipy.special import ndtr as _phi  # noqa: E402


def _connor_at(n, rate, d, z):
    """Connor's power at a difference. Where every discordant pair falls
    one way, b - c is n d for certain, and the test rejects exactly when
    sqrt(n) d clears z sqrt(rate)."""
    d = np.asarray(d, dtype=float)
    reach = math.sqrt(n) * d - z * math.sqrt(rate)
    spread = rate - d * d
    with np.errstate(divide="ignore", invalid="ignore"):
        power = _phi(reach / np.sqrt(spread))
    return np.where(spread > 0, power, np.where(reach > 0, 1.0, 0.0))


def _best_connor(n, rate, z, steps=4000):
    """The highest Connor power at any difference up to the rate, on a grid
    that ends at the rate itself."""
    return float(_connor_at(n, rate, rate * np.arange(1, steps + 1) / steps, z).max())


def _pooled_at(m, baseline, change, z):
    """Power of the pooled two-proportion z test at a signed change, for m
    items a group. A change that leaves both rates pinned cannot vary, and
    the test then rejects exactly when the change clears the critical
    value."""
    change = np.asarray(change, dtype=float)
    second = baseline + change
    pooled = (baseline + second) / 2
    null = 2 * pooled * (1 - pooled)
    alt = baseline * (1 - baseline) + second * (1 - second)
    reach = np.abs(change) * math.sqrt(m) - z * np.sqrt(np.maximum(null, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        power = _phi(reach / np.sqrt(alt))
    return np.where(alt > 0, power, np.where(reach > 0, 1.0, 0.0))


def _first_pooled_reach(m, baseline, sign, z, power, steps=20000):
    """The smallest change one way reaching the power, or NaN.

    A grid up to the cap finds the first point that reaches it, and
    bisection between it and the point before finds the change to the last
    bit. Nothing here assumes the power rises with the change.
    """
    cap = 1 - baseline if sign > 0 else baseline
    if cap <= 0:
        return math.nan
    grid = cap * np.arange(1, steps + 1) / steps
    hits = np.flatnonzero(_pooled_at(m, baseline, sign * grid, z) >= power)
    if hits.size == 0:
        return math.nan
    high = float(grid[hits[0]])
    low = float(grid[hits[0] - 1]) if hits[0] > 0 else 0.0
    for _ in range(200):
        mid = (low + high) / 2
        if mid in (low, high):
            break
        if _pooled_at(m, baseline, sign * mid, z) >= power:
            high = mid
        else:
            low = mid
    return high


@pytest.mark.parametrize(
    "n, rate, power, alpha",
    [(5, 1.0, 0.9, 0.01), (6, 1.0, 0.8, 0.01), (3, 1.0, 0.9, 0.05),
     (4, 0.7, 0.95, 0.01)],
)
def test_a_paired_eval_of_at_most_z_squared_pairs_has_nothing_in_reach(
    n, rate, power, alpha
):
    z = stats.norm.ppf(1 - alpha / 2)
    assert n <= z * z
    assert _best_connor(n, rate, z) < 0.5
    r = detectable_effect(n, discordance_rate=rate, power=power, alpha=alpha)
    assert not r.attainable
    assert math.isnan(r.difference)
    text = r.summary()
    assert f"No difference reaches {_rate(power)} power at this size." in text
    assert "smallest difference it could have found" not in text


def test_audit_does_not_call_a_five_pair_eval_large_enough():
    """Every one of 5 pairs is discordant, and Connor's power for a
    90-point difference at a 1% level is 0.10 there, far under the 90%
    asked for."""
    from evalaudit import audit

    z = stats.norm.ppf(1 - 0.01 / 2)
    assert float(_connor_at(5, 1.0, 0.9, z)) < 0.11
    report = audit(
        scores={"A": [1] * 5, "B": [0] * 5},
        config=dict(effect_of_interest=0.9, power=0.9, alpha=0.01, paired=True),
    )
    found = [f for f in report.findings if f.check == "power"]
    assert len(found) == 1
    assert found[0].title != "This eval was large enough for the effect at issue"
    assert "Nothing to do here" not in found[0].detail
    assert "No difference reaches 90% power at this size." in found[0].detail


# Two powers below a half as well, where the power can fall back under the
# target at larger differences. A level at or above the power is skipped,
# since both functions refuse it.
_GRID_POWERS = (0.1, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
_GRID_ALPHAS = (0.001, 0.01, 0.05, 0.1, 0.2)
_GRID_RATES = (0.05, 0.3, 0.7, 1.0)
# Every size up to 24 pairs, past z^2 at the strictest level here (10.8),
# then a spread up to 400.
_GRID_PAIRS = tuple(range(2, 25)) + (30, 50, 100, 200, 400)
_GRID_BASELINES = (0.0, 0.3, 0.9)
_GRID_ITEMS = (2, 3, 4, 6, 10, 30, 100, 400)


@pytest.mark.parametrize("power", _GRID_POWERS)
def test_every_paired_difference_in_reach_gives_the_requested_power(power):
    """And every verdict of out of reach holds on a grid of differences up
    to the rate, or the eval has too few pairs for the shipped test to
    reject. Composed with min_sample_size, a difference in reach gives
    back n or n + 1, as its docstring says."""
    seen = set()
    for alpha in _GRID_ALPHAS:
        if alpha >= power:
            continue
        z = stats.norm.ppf(1 - alpha / 2)
        for rate in _GRID_RATES:
            for n in _GRID_PAIRS:
                r = detectable_effect(
                    n, discordance_rate=rate, power=power, alpha=alpha
                )
                d = r.difference
                case = (alpha, rate, n, d)
                if n < _fewest_that_reject(alpha):
                    seen.add("too few to reject")
                    assert not r.attainable, case
                    assert math.isnan(d), case
                elif r.attainable:
                    seen.add("in reach")
                    assert 0 < d <= rate, case
                    assert float(_connor_at(n, rate, d, z)) == pytest.approx(
                        power, rel=1e-9
                    ), case
                    assert float(_connor_at(n, rate, d * (1 - 1e-6), z)) < power, case
                    back = min_sample_size(
                        d, discordance_rate=rate, power=power, alpha=alpha
                    )
                    assert back.n in (n, n + 1), (case, back.n)
                else:
                    seen.add("out of reach")
                    assert _best_connor(n, rate, z) < power, case
                    if math.isfinite(d):
                        # The figure quoted above the rate is a true root.
                        assert d > rate, case
                        assert float(_connor_at(n, rate, d, z)) == pytest.approx(
                            power, rel=1e-9
                        ), case
    assert seen == {"in reach", "out of reach", "too few to reject"}


@pytest.mark.parametrize("power", _GRID_POWERS)
def test_every_independent_difference_in_reach_gives_the_requested_power(power):
    """Each way on its own. A rise or drop that is found gives the power
    asked for and nothing smaller does, and one that is not found has no
    change that way reaching the power. Sized in the same direction, the
    difference reported comes back as n / 2 rounded up or one item more a
    group."""
    seen = set()
    for alpha in _GRID_ALPHAS:
        if alpha >= power:
            continue
        z = stats.norm.ppf(1 - alpha / 2)
        for baseline in _GRID_BASELINES:
            for n in _GRID_ITEMS:
                r = detectable_effect(
                    n, baseline=baseline, power=power, alpha=alpha, paired=False
                )
                m = n / 2
                for sign, found in ((1, r.rise), (-1, r.drop)):
                    case = (alpha, baseline, n, sign, found)
                    reference = _first_pooled_reach(m, baseline, sign, z, power)
                    if math.isnan(found):
                        assert math.isnan(reference), case
                        continue
                    assert float(_pooled_at(m, baseline, sign * found, z)) == (
                        pytest.approx(power, rel=1e-9)
                    ), case
                    assert float(
                        _pooled_at(m, baseline, sign * found * (1 - 1e-6), z)
                    ) < power, case
                    assert found == pytest.approx(reference, rel=1e-6), case
                assert r.attainable == (
                    math.isfinite(r.rise) or math.isfinite(r.drop)
                )
                if not r.attainable:
                    seen.add("out of reach")
                    continue
                seen.add("in reach")
                drop = r.direction == "drop"
                back = min_sample_size(
                    r.difference, baseline=1 - baseline if drop else baseline,
                    power=power, alpha=alpha, paired=False,
                )
                half = math.ceil(n / 2)
                assert back.n_per_group in (half, half + 1), (n, back.n_per_group)
    assert seen == {"in reach", "out of reach"}


def test_below_a_half_power_the_paired_difference_is_the_first_to_reach_it():
    """At 30% power and a level of 0.0001, 15 pairs at a rate of 1 sit
    under z^2 = 15.14, and are the fewest the exact test can reject on.
    Connor's power rises to a peak and falls back under 30% before the
    rate, so two differences give exactly 30%. The smaller one is the
    smallest difference reaching the power."""
    n, rate, power, alpha = 15, 1.0, 0.3, 1e-4
    assert _fewest_that_reject(alpha) == n
    z = stats.norm.ppf(1 - alpha / 2)
    grid = rate * np.arange(1, 100001) / 100000
    curve = _connor_at(n, rate, grid, z)
    hits = np.flatnonzero(curve >= power)
    assert hits.size and curve[hits[-1] + 1] < power
    low, high = float(grid[hits[0] - 1]), float(grid[hits[0]])
    for _ in range(200):
        mid = (low + high) / 2
        if mid in (low, high):
            break
        low, high = (low, mid) if _connor_at(n, rate, mid, z) >= power else (mid, high)
    r = detectable_effect(n, discordance_rate=rate, power=power, alpha=alpha)
    assert r.attainable
    assert r.difference == pytest.approx(high, rel=1e-9)
    back = min_sample_size(
        r.difference, discordance_rate=rate, power=power, alpha=alpha
    )
    assert back.n in (n, n + 1)


@pytest.mark.parametrize(
    "n, baseline, power, alpha",
    [(3, 0.0, 0.1, 0.05), (5, 0.1, 0.1, 0.01), (5, 0.9, 0.1, 0.01),
     (2, 0.1, 0.06, 0.05)],
)
def test_below_a_half_power_a_change_short_of_the_edge_is_found(
    n, baseline, power, alpha
):
    """Below a power of a half the pooled test's power can rise past the
    target and fall back under it before the pass rate reaches 100% or 0%.
    The largest change falling short does not mean every change does."""
    z = stats.norm.ppf(1 - alpha / 2)
    m = n / 2
    rise = _first_pooled_reach(m, baseline, 1, z, power)
    drop = _first_pooled_reach(m, baseline, -1, z, power)
    assert math.isfinite(rise) or math.isfinite(drop)
    edges = [(1, 1 - baseline), (-1, baseline)]
    assert all(
        cap <= 0 or float(_pooled_at(m, baseline, sign * cap, z)) < power
        for sign, cap in edges
    )
    r = detectable_effect(n, baseline=baseline, power=power, alpha=alpha,
                          paired=False)
    assert r.attainable
    assert _same_or_both_nan(r.rise, rise)
    assert _same_or_both_nan(r.drop, drop)
    for sign, found in ((1, r.rise), (-1, r.drop)):
        if math.isfinite(found):
            assert float(_pooled_at(m, baseline, sign * found, z)) == (
                pytest.approx(power, rel=1e-9)
            )


def test_the_power_where_every_discordant_pair_falls_one_way():
    """A difference equal to a rate of 1 leaves b - c nothing to vary. The
    test rejects exactly when sqrt(n) clears z, 1.96 at a 5% level."""
    assert _power_paired(3, 1.0, 1.0, 0.05) == 0.0
    assert _power_paired(4, 1.0, 1.0, 0.05) == 1.0


def test_the_docstrings_say_the_roundtrip_holds_for_a_difference_in_reach():
    opening = " ".join(min_sample_size.__doc__.split("Parameters")[0].split())
    assert "difference in reach" in opening
    inverse = " ".join(_power_paired.__doc__.split())
    assert "detectable_effect finds a difference in reach, the two invert" in inverse


# --------------------------------------------------------------------------
# 0.7.0, fourth review. Out of reach at the assumed rate, a lower rate keeps
# the eval out of reach. A paired difference grows with the square root of
# the rate while its cap is the rate, so only a higher rate can bring a
# difference in reach. The summary said a lower rate needs fewer pairs,
# which is the direction for a difference in reach.
# --------------------------------------------------------------------------

_LOWER_STAYS_OUT = (
    "A lower rate would leave this eval out of reach too, and only a higher "
    "one could bring a difference in reach. Supply the rate your own eval "
    "produced."
)
_NO_RATE_HELPS = (
    "At this size no rate brings a difference in reach, so the rate your "
    "own eval produced would not change this."
)


@pytest.mark.parametrize("n", [10, 23])
def test_out_of_reach_at_the_assumed_rate_a_lower_rate_stays_out(n):
    text = detectable_effect(n).summary()
    assert "The discordance rate was not supplied, so 30% was assumed." in text
    assert _LOWER_STAYS_OUT in text
    assert "a lower rate needs fewer pairs" not in text
    assert _NO_RATE_HELPS not in text
    for rate in (0.01, 0.05, 0.1, 0.2, 0.29, 0.3):
        assert not detectable_effect(n, discordance_rate=rate).attainable
    assert detectable_effect(n, discordance_rate=1.0).attainable


@pytest.mark.parametrize(
    "n, settings", [(2, {}), (3, {}), (5, dict(power=0.9, alpha=0.01))]
)
def test_with_nothing_in_reach_at_any_rate_the_summary_says_so(n, settings):
    r = detectable_effect(n, **settings)
    assert not r.has_difference
    text = r.summary()
    assert "was assumed. That is a conservative stand-in" in text
    # Changed after the fifth review. The sentence after "No difference
    # reaches" now says no rate changes it, for a supplied rate too, and
    # the assumed-rate sentence no longer says it a second time.
    assert _every_rate(n) in text
    assert _NO_RATE_HELPS not in text
    assert _LOWER_STAYS_OUT not in text
    assert "a lower rate needs fewer pairs" not in text
    for rate in (0.05, 0.3, 0.7, 1.0):
        assert not detectable_effect(
            n, discordance_rate=rate, **settings
        ).attainable


def test_in_reach_the_assumed_rate_sentence_keeps_its_direction():
    text = detectable_effect(500).summary()
    assert "since a lower rate needs fewer pairs and a higher one needs more" in text
    assert _LOWER_STAYS_OUT not in text


# --------------------------------------------------------------------------
# 0.7.0, fourth review. A negative count is too few items, whatever its
# type and size. One past float range was told it was too large for a
# float and that no eval runs that many items.
# --------------------------------------------------------------------------

_NEGATIVE_PAST_FLOAT = (
    "n must be at least 2 items, got a negative whole number too large for "
    "a float. One item leaves nothing to compare."
)


@pytest.mark.parametrize(
    "n",
    [-10**400, -10**5000, decimal.Decimal("-1e400"),
     decimal.Decimal("-1.5E+400"), Fraction(-10**400),
     Fraction(-3 * 10**400, 2)],
    ids=["int", "int-past-digit-limit", "decimal", "decimal-mantissa",
         "fraction", "fraction-halves"],
)
def test_a_negative_count_past_float_range_is_too_few_items(n):
    with pytest.raises(ValueError) as refused:
        detectable_effect(n)
    assert str(refused.value) == _NEGATIVE_PAST_FLOAT


@pytest.mark.parametrize(
    "n", [-5, -5.0, decimal.Decimal("-5"), Fraction(-5), np.int64(-5)],
    ids=["int", "float", "decimal", "fraction", "numpy"],
)
def test_a_negative_count_a_float_holds_is_printed(n):
    with pytest.raises(ValueError) as refused:
        detectable_effect(n)
    assert str(refused.value) == (
        "n must be at least 2 items, got -5. One item leaves nothing to "
        "compare."
    )


# --------------------------------------------------------------------------
# 0.7.0, fifth review. Below a power of a half the differences that reach
# the power can stop short of the cap, and audit called an effect past
# that end large enough, since it set the effect against the smallest
# difference alone. It now checks the power at the effect, from the
# formula the module sizes with. At a power of a half or more the verdict
# is the one the smallest difference gave.
#
# A paired eval that has nothing in reach at any rate said a difference
# can never exceed the discordance rate, which gives the cap as the cause.
# The number of pairs is the cause there.
# --------------------------------------------------------------------------

_LARGE_ENOUGH = "This eval was large enough for the effect at issue"
_PAST_THE_RUN = (
    "The effect at issue is larger than the smallest difference this eval "
    "could have found, and the eval still has under 10% power for it. When "
    "the power asked for is under a half, power can rise with the "
    "difference and then fall again. On this eval it falls back under 10% "
    "before the effect at issue."
)


def _every_rate(n):
    return (
        f"That holds at every discordance rate, since {n} pairs are too few "
        f"for any difference to reach it."
    )


def _power_finding(scores, **config):
    from evalaudit import audit

    found = [
        f for f in audit(scores=scores, config=config).findings
        if f.check == "power"
    ]
    assert len(found) == 1
    return found[0]


def _old_reached(effect, r):
    """The rule audit used before, the effect against the smallest
    difference that reaches the power, judged the way min_sample_size
    sizes it."""
    if r.paired:
        return bool(r.attainable and r.difference <= effect <= r.discordance_rate)
    if r.baseline + effect <= 1:
        root = r.rise
    elif r.baseline - effect >= 0:
        root = r.drop
    else:
        return False
    return bool(math.isfinite(root) and root <= effect)


# 15 pairs, the fewest the exact test can reject on at a level of 0.0001.
_LAST_PAIRS = dict(power=0.3, alpha=1e-4)
_PAST_THE_RUN_AT_30 = _PAST_THE_RUN.replace("10%", "30%")


@pytest.mark.parametrize(
    "effect, reached", [(0.98, True), (0.99, True), (0.9995, False)]
)
def test_audit_reads_the_power_at_a_paired_effect_below_a_half(effect, reached):
    """15 pairs, every one discordant, at 30% power and a level of 0.0001.
    Connor's power is 0.316 at 98 points, 0.345 at 99 and 0.268 at 99.95.
    The smallest difference reaching 30% is 97.4 points, under all three."""
    z = stats.norm.ppf(1 - 1e-4 / 2)
    assert (float(_connor_at(15, 1.0, effect, z)) >= 0.3) == reached
    r = detectable_effect(15, discordance_rate=1.0, **_LAST_PAIRS)
    assert r.attainable and r.difference < effect
    first = ([1, 0] * 8)[:15]
    f = _power_finding(
        {"A": first, "B": [1 - v for v in first]},
        effect_of_interest=effect, paired=True, **_LAST_PAIRS,
    )
    assert f.result.discordance_rate == 1.0
    assert (f.title == _LARGE_ENOUGH) == reached
    assert "Nothing to do here" not in f.detail


@pytest.mark.parametrize(
    "effect, reached", [(0.98, True), (0.99, True), (0.9995, False)]
)
def test_with_no_margin_an_effect_past_the_run_is_underpowered(effect, reached):
    """One system at a supplied rate of 1, so there is no interval to rule
    the effect out, and an effect past the run gets the critical finding."""
    z = stats.norm.ppf(1 - 1e-4 / 2)
    assert (float(_connor_at(15, 1.0, effect, z)) >= 0.3) == reached
    f = _power_finding(
        {"A": ([1, 0] * 8)[:15]}, effect_of_interest=effect,
        paired=True, discordance_rate=1.0, **_LAST_PAIRS,
    )
    if reached:
        assert (f.severity, f.title) == ("info", _LARGE_ENOUGH)
        assert _PAST_THE_RUN_AT_30 not in f.detail
    else:
        assert f.severity == "critical"
        assert f.title == "This eval had under 30% power for the effect at issue"
        assert "Nothing to do here" not in f.detail
        # Connor's size for the effect, rounded up to whole pairs.
        z_beta = stats.norm.ppf(0.3)
        needed = math.ceil(
            ((z + z_beta * math.sqrt(1 - effect**2)) / effect) ** 2
        )
        assert needed == 16
        # Changed in 0.7.0. The size is the approximation's, and the shipped
        # test can need more pairs, so the advice asks for room above it.
        assert (
            _PAST_THE_RUN_AT_30 + " Finding an effect of 99.95 points at 30% "
            "power would take roughly 16 paired comparisons. That size comes "
            "from the normal approximation. The test evalaudit runs can need "
            "more pairs, so size the next run with room above it before "
            "grading anything."
        ) in f.detail


@pytest.mark.parametrize(
    "n, baseline, power, alpha, effect, reached",
    [(3, 0.0, 0.1, 0.05, 0.5, True), (3, 0.0, 0.1, 0.05, 0.9, True),
     (3, 0.0, 0.1, 0.05, 0.99, False), (5, 0.9, 0.1, 0.01, 0.86, True),
     (5, 0.9, 0.1, 0.01, 0.89, False), (5, 0.9, 0.1, 0.01, 0.9, False),
     (2, 0.1, 0.06, 0.05, 0.5, True), (2, 0.1, 0.06, 0.05, 0.895, False)],
)
def test_below_a_half_an_independent_effect_is_judged_by_its_power(
    n, baseline, power, alpha, effect, reached
):
    """A rise when one fits and a drop otherwise, the way min_sample_size
    sizes it. On a 90% baseline every effect here is a drop. audit reads its
    baseline from scores and cannot build these designs, so the rule is
    checked directly. The smallest change that way is under every effect,
    so the old rule called them all reached."""
    from evalaudit.audit import _reached

    z = stats.norm.ppf(1 - alpha / 2)
    m = n / 2
    sign = 1 if baseline + effect <= 1 else -1
    assert (float(_pooled_at(m, baseline, sign * effect, z)) >= power) == reached
    assert _first_pooled_reach(m, baseline, sign, z, power) < effect
    r = detectable_effect(
        n, baseline=baseline, power=power, alpha=alpha, paired=False
    )
    assert _old_reached(effect, r)
    assert _reached(effect, r) == reached


def _sweep_effects(root, top, steps=40):
    """A grid up to top, with the root and the floats either side of it."""
    effects = [top * k / steps for k in range(1, steps + 1)]
    if math.isfinite(root):
        effects += [root, math.nextafter(root, 0.0), math.nextafter(root, 2.0)]
    return [e for e in effects if 0 < e <= 1]


def _one_way_reaches(n, rate, alpha, power, effect):
    """Whether a paired effect equals the rate and the shipped test, with
    every discordant pair one way, reaches the power there. Its power comes
    from _one_way_power below, worked out here. Since 0.7.0, round five,
    audit reads that power for an effect equal to the rate, as the summary
    does, where the formula puts the effect out of reach."""
    return effect == rate and _one_way_power(n, rate, alpha) >= power - 1e-9


@pytest.mark.parametrize("power", [0.5, 0.6, 0.8, 0.9, 0.95, 0.99])
def test_at_a_half_or_more_the_power_check_agrees_with_the_smallest_difference(
    power,
):
    """Paired effects run up to 1, past every rate but the last, so an
    effect above the rate is checked too."""
    from evalaudit.audit import _reached

    checked = 0
    for alpha in (0.001, 0.01, 0.05, 0.2):
        if alpha >= power:
            continue
        for rate in (0.05, 0.3, 1.0):
            for n in tuple(range(2, 13)) + (20, 50, 200, 1000):
                r = detectable_effect(
                    n, discordance_rate=rate, power=power, alpha=alpha
                )
                for effect in _sweep_effects(r.difference, 1.0):
                    expected = _old_reached(effect, r) or _one_way_reaches(
                        n, rate, alpha, power, effect)
                    assert _reached(effect, r) == expected, (
                        alpha, rate, n, effect
                    )
                    checked += 1
        for baseline in (0.1, 0.3, 0.5, 0.9):
            for n in (2, 3, 4, 6, 10, 30, 100, 400):
                r = detectable_effect(
                    n, baseline=baseline, power=power, alpha=alpha,
                    paired=False,
                )
                top = max(baseline, 1 - baseline)
                for root in (r.rise, r.drop):
                    for effect in _sweep_effects(root, top):
                        assert _reached(effect, r) == _old_reached(effect, r), (
                            alpha, baseline, n, effect
                        )
                        checked += 1
    assert checked > 5000


@pytest.mark.parametrize("power", [0.5, 0.6, 0.8, 0.9, 0.95, 0.99])
def test_at_a_half_or_more_the_power_at_the_effect_gives_the_same_verdict(
    power,
):
    """The power at the effect, from formulas written here, set against
    the target, agrees with audit's verdict wherever it is more than 1e-9
    from the target. Within that band is only rounding at the smallest
    difference. A paired effect above the rate is not reached, and neither
    is any effect on fewer pairs than the shipped test can reject on."""
    from evalaudit.audit import _reached

    checked = 0
    for alpha in (0.001, 0.01, 0.05, 0.2):
        if alpha >= power:
            continue
        z = stats.norm.ppf(1 - alpha / 2)
        for rate in (0.05, 0.3, 1.0):
            for n in tuple(range(2, 13)) + (20, 50, 200, 1000):
                r = detectable_effect(
                    n, discordance_rate=rate, power=power, alpha=alpha
                )
                for effect in _sweep_effects(r.difference, 1.0):
                    if effect > rate:
                        assert not _reached(effect, r)
                        continue
                    reference = float(_connor_at(n, rate, effect, z))
                    if n < _fewest_that_reject(alpha):
                        reference = 0.0
                    if effect == rate:
                        # The shipped test's power with every discordant
                        # pair one way, which the summary gives there.
                        reference = max(reference,
                                        _one_way_power(n, rate, alpha))
                    if abs(reference - power) < 1e-9:
                        continue
                    assert _reached(effect, r) == (reference >= power), (
                        alpha, rate, n, effect
                    )
                    checked += 1
        for baseline in (0.1, 0.3, 0.5, 0.9):
            for n in (2, 3, 4, 6, 10, 30, 100, 400):
                r = detectable_effect(
                    n, baseline=baseline, power=power, alpha=alpha,
                    paired=False,
                )
                top = max(baseline, 1 - baseline)
                for root in (r.rise, r.drop):
                    for effect in _sweep_effects(root, top):
                        sign = 1 if baseline + effect <= 1 else -1
                        reference = float(
                            _pooled_at(n / 2, baseline, sign * effect, z)
                        )
                        if abs(reference - power) < 1e-9:
                            continue
                        assert _reached(effect, r) == (reference >= power), (
                            alpha, baseline, n, effect
                        )
                        checked += 1
    assert checked > 3000


@pytest.mark.parametrize("power", [0.06, 0.1, 0.2, 0.3, 0.45])
def test_below_a_half_the_power_check_follows_the_power_at_the_effect(power):
    """Wherever the reference power is more than 1e-9 from the target, the
    verdict is that power against the target. Within that band is only
    rounding at the two ends of the run. The smallest difference itself
    reads as reached, as the summary quotes it. The reference is zero on
    fewer pairs than the shipped test can reject on."""
    from evalaudit.audit import _reached

    differ = 0
    for alpha in (0.01, 0.05):
        if alpha >= power:
            continue
        z = stats.norm.ppf(1 - alpha / 2)
        for rate in (0.3, 0.7, 1.0):
            for n in tuple(range(2, 13)) + (20, 50):
                r = detectable_effect(
                    n, discordance_rate=rate, power=power, alpha=alpha
                )
                if r.attainable:
                    assert _reached(r.difference, r)
                for effect in _sweep_effects(r.difference, 1.0, steps=60):
                    if effect > rate:
                        assert not _reached(effect, r)
                        continue
                    reference = float(_connor_at(n, rate, effect, z))
                    if n < _fewest_that_reject(alpha):
                        reference = 0.0
                    if abs(reference - power) < 1e-9:
                        continue
                    got = _reached(effect, r)
                    assert got == (reference >= power), (alpha, rate, n, effect)
                    differ += got != _old_reached(effect, r)
        for baseline in (0.0, 0.1, 0.5, 0.9):
            for n in (2, 3, 4, 5, 6, 10):
                r = detectable_effect(
                    n, baseline=baseline, power=power, alpha=alpha,
                    paired=False,
                )
                m = n / 2
                top = max(baseline, 1 - baseline)
                for root in (r.rise, r.drop):
                    for effect in _sweep_effects(root, top, steps=60):
                        sign = 1 if baseline + effect <= 1 else -1
                        reference = float(_pooled_at(m, baseline, sign * effect, z))
                        if abs(reference - power) < 1e-9:
                            continue
                        got = _reached(effect, r)
                        assert got == (reference >= power), (
                            alpha, baseline, n, effect
                        )
                        differ += got != _old_reached(effect, r)
    if power <= 0.2:
        assert differ > 0


@pytest.mark.parametrize(
    "n, settings",
    [(2, dict(discordance_rate=0.5)), (3, dict(discordance_rate=0.3)),
     (5, dict(discordance_rate=1.0, power=0.9, alpha=0.01))],
)
def test_with_nothing_in_reach_at_any_rate_the_summary_names_the_pairs(
    n, settings
):
    power = settings.get("power", 0.8)
    z = stats.norm.ppf(1 - settings.get("alpha", 0.05) / 2)
    for rate in (0.05, 0.3, 0.7, 1.0):
        assert _best_connor(n, rate, z) < power
    r = detectable_effect(n, **settings)
    assert not r.has_difference
    text = r.summary()
    assert (
        f"No difference reaches {_rate(power)} power at this size. "
        + _every_rate(n)
        + " A null result from this eval says little about the systems."
    ) in text
    assert "can never exceed the discordance rate" not in text


def test_with_nothing_in_reach_the_assumed_rate_is_named_once():
    text = detectable_effect(3).summary()
    assert _every_rate(3) in text
    assert (
        "The discordance rate was not supplied, so 30% was assumed. That is "
        "a conservative stand-in and it is not a measurement. The power is "
        "for McNemar's test."
    ) in text
    assert "can never exceed the discordance rate" not in text
    assert "rate your own eval produced" not in text


def test_a_figure_above_the_rate_keeps_the_cap_as_the_cause():
    text = detectable_effect(10, discordance_rate=0.3).summary()
    assert (
        "A difference can never exceed the discordance rate, so at a rate of "
        "30% no difference of any size reaches 80% power."
    ) in text
    assert "That holds at every discordance rate" not in text


def test_an_out_of_reach_finding_on_too_few_pairs_does_not_ask_for_the_rate():
    """3 pairs at the assumed 30%, with a 50-point effect. The effect is
    above the rate, and the eval is too small for any difference at any
    rate, so supplying the rate cannot bring it in reach."""
    f = _power_finding({"A": [1, 0, 1]}, effect_of_interest=0.5, paired=True)
    assert f.severity == "warning"
    assert f.title == "The effect at issue is out of reach for this design"
    assert _every_rate(3) in f.detail
    assert "Supply the rate" not in f.detail
    assert "would not change this" not in f.detail
    # Changed in 0.7.0. The shipped test can need more pairs than
    # min_sample_size gives, so the advice asks for room above its size.
    assert f.detail.endswith(
        "Check the effect of interest against the discordance rate in the "
        "summary above. Even at a rate that allows an effect this size, this "
        "eval has too few pairs for any difference to reach 80% power. "
        "Restate the effect, or, if you expect a rate at least that large, "
        "size a larger eval with room above the size min_sample_size gives at "
        "that rate."
    )


def test_an_out_of_reach_finding_with_a_figure_above_the_rate_asks_for_it():
    """10 pairs at the assumed 30% need a difference of 43 points, above the
    rate, so a higher rate could bring one in reach."""
    f = _power_finding({"A": [1, 0] * 5}, effect_of_interest=0.5, paired=True)
    assert f.title == "The effect at issue is out of reach for this design"
    assert f.result.has_difference
    assert "Supply the rate your own eval produced." in f.detail
    assert (
        "A rate supplied or assumed too low is the usual cause. Supply the "
        "rate the eval produced, or restate the effect."
    ) in f.detail
    assert "That holds at every discordance rate" not in f.detail


@pytest.mark.parametrize(
    "n, alpha, power", [(3, 0.05, 0.8), (3, 0.05, 0.1), (15, 1e-4, 0.3)]
)
def test_an_effect_of_one_short_of_power_points_at_no_missing_figure(
    n, alpha, power
):
    """An effect of 1 is every item passing on one side and failing on the
    other, at a rate of 1. Then b - c is n for certain, and the statistic
    is sqrt(3), under the 1.96 a 5% level needs, so 3 pairs have no power
    for it. 15 pairs at a level of 0.0001 give 3.873 against 3.891.
    min_sample_size takes differences below 1, so no size can be quoted,
    and the advice must not point at a figure. At 3 pairs nothing is in
    reach, so no smaller difference is there to fall back from."""
    z = stats.norm.ppf(1 - alpha / 2)
    assert math.sqrt(n) < z
    f = _power_finding(
        {"A": ([1, 0] * n)[:n]}, effect_of_interest=1.0, paired=True,
        discordance_rate=1.0, power=power, alpha=alpha,
    )
    assert f.severity == "critical"
    assert f.result.n_for_reference is None
    assert "figure" not in f.detail.split("No margin was measured here")[1]
    assert f.detail.endswith(
        "No size is quoted, since min_sample_size takes differences below 1. "
        "Restate the effect below 1 and size the next run off it before "
        "grading anything."
    )
    assert (_PAST_THE_RUN_AT_30 in f.detail) == (n == 15)
    assert ("falls back under" in f.detail) == (n == 15)


def test_an_independent_effect_past_the_run_names_its_way():
    """3 items at a 0% baseline, so the change is a rise. audit cannot
    build this design from scores, so the sentence is checked directly."""
    from evalaudit.audit import _past_the_run

    z = stats.norm.ppf(1 - 0.05 / 2)
    assert float(_pooled_at(1.5, 0.0, 0.99, z)) < 0.1
    r = detectable_effect(3, baseline=0.0, power=0.1, paired=False)
    assert r.rise < 0.99
    assert _past_the_run(0.99, r) == " " + _PAST_THE_RUN.replace(
        "smallest difference", "smallest rise"
    )
    assert _past_the_run(0.5, r) == ""


@pytest.mark.parametrize("power", [0.06, 0.1, 0.2, 0.3, 0.45])
def test_below_a_half_the_smallest_independent_change_reads_as_reached(power):
    """The summary quotes the smallest rise and drop, so each has to read
    as reached on the way it is judged. A drop is judged as one only when
    a rise that large does not fit. The power formula can round either
    side of the target at the root, so the root itself is the check."""
    from evalaudit.audit import _reached

    checked = 0
    for alpha in (0.001, 0.01, 0.05):
        if alpha >= power:
            continue
        for baseline in (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0):
            for n in tuple(range(2, 41)) + (100, 1000, 10**6):
                r = detectable_effect(
                    n, baseline=baseline, power=power, alpha=alpha,
                    paired=False,
                )
                if math.isfinite(r.rise):
                    assert _reached(r.rise, r), (alpha, baseline, n)
                    checked += 1
                if math.isfinite(r.drop) and baseline + r.drop > 1:
                    assert _reached(r.drop, r), (alpha, baseline, n)
                    checked += 1
    assert checked > 500


def test_the_advice_on_too_few_pairs_names_the_power_asked_for():
    """The same 3 pairs at 90% power, so the figure in the advice has to
    come from the config."""
    f = _power_finding(
        {"A": [1, 0, 1]}, effect_of_interest=0.5, paired=True, power=0.9
    )
    assert f.title == "The effect at issue is out of reach for this design"
    assert (
        "this eval has too few pairs for any difference to reach 90% power."
    ) in f.detail


def test_the_advice_on_too_few_pairs_follows_for_the_size_it_names():
    """min_sample_size answers at a rate that allows the effect and refuses
    at the rate in the summary, which is why the advice names both."""
    assert min_sample_size(0.5, discordance_rate=0.6).n > 3
    with pytest.raises(ValueError):
        min_sample_size(0.5, discordance_rate=0.3)


def test_an_out_of_reach_effect_of_one_is_restated_below_one():
    """min_sample_size takes differences below 1, so an effect of 1 has no
    size at any rate and the advice must not send the reader there with it."""
    with pytest.raises(ValueError, match="below 1"):
        min_sample_size(1.0, discordance_rate=1.0)
    f = _power_finding(
        {"A": [1, 0, 1]}, effect_of_interest=1.0, paired=True,
        discordance_rate=0.3,
    )
    assert f.title == "The effect at issue is out of reach for this design"
    assert f.detail.endswith(
        "Restate the effect below 1, since min_sample_size takes differences "
        "below 1, and size a larger eval at a discordance rate at least as "
        "large as the effect."
    )


@pytest.mark.parametrize(
    "n, rate, power, alpha, effect",
    [(20, 0.95, 0.05, 2e-6, 0.945), (18, 0.97, 0.07, 7.7e-6, 0.965),
     (15, 1.0, 0.3, 1e-4, 1.0)],
)
def test_a_paired_effect_past_the_run_at_other_rates_and_powers(
    n, rate, power, alpha, effect
):
    """The peak of the excess moves with the rate, and the run can end early
    at any power below a half. Connor's power at each effect is under the
    target, and the smallest difference is under the effect. Each size is
    the fewest pairs the exact test can reject on at its level."""
    from evalaudit.audit import _reached

    z = stats.norm.ppf(1 - alpha / 2)
    assert _fewest_that_reject(alpha) == n
    assert float(_connor_at(n, rate, effect, z)) < power
    r = detectable_effect(n, discordance_rate=rate, power=power, alpha=alpha)
    assert r.attainable and r.difference < effect <= rate
    assert not _reached(effect, r)
    f = _power_finding(
        {"A": ([1, 0] * n)[:n]}, effect_of_interest=effect, power=power,
        alpha=alpha, paired=True, discordance_rate=rate,
    )
    assert f.severity == "critical"
    assert f.title != _LARGE_ENOUGH


def test_an_effect_above_a_measured_rate_is_not_called_past_the_run():
    """2 of 10 pairs are discordant, so the measured rate is 20% and an
    effect of 45 points is above it. Its power is unknown, since the true
    rate may be higher, so nothing is said about power falling back."""
    f = _power_finding(
        {"A": [1] * 10, "B": [0, 0] + [1] * 8},
        effect_of_interest=0.45, power=0.1, paired=True,
    )
    assert f.result.discordance_rate == pytest.approx(0.2)
    assert f.result.difference < 0.45
    assert "falls back under" not in f.detail


def test_an_independent_drop_past_the_run_is_called_a_drop():
    """5 items at a 90% baseline, so an effect of 89 points only fits as a
    drop. The pooled test's power for it is under 10%."""
    from evalaudit.audit import _past_the_run

    z = stats.norm.ppf(1 - 0.01 / 2)
    assert float(_pooled_at(2.5, 0.9, -0.89, z)) < 0.1
    r = detectable_effect(5, baseline=0.9, power=0.1, alpha=0.01, paired=False)
    assert r.drop < 0.89
    assert _past_the_run(0.89, r) == " " + _PAST_THE_RUN.replace(
        "smallest difference", "smallest drop"
    )


# --------------------------------------------------------------------------
# 0.7.0, final review. A paired size below the count at which the shipped
# McNemar test can reject promised 80% power where the power is zero. Five
# discordant pairs all one way give an exact p-value of 0.0625, so no eval
# of 4 or 5 pairs rejects at a 5% level, and min_sample_size returned both.
#
# The references here are the shipped rule written out again, summed over
# every table the eval could produce.
# --------------------------------------------------------------------------

def _smallest_p(count):
    """The shipped test's p-value when every discordant pair falls one way."""
    if count < 25:
        return float(min(2 * stats.binom.cdf(0, count, 0.5), 1.0))
    return float(stats.chi2.sf((count - 1.0) ** 2 / count, 1))


@functools.lru_cache(maxsize=None)
def _fewest_that_reject(alpha, top=400):
    """The first count from which every larger one can reject at alpha."""
    blocked = [m for m in range(1, top + 1) if not _smallest_p(m) < alpha]
    assert blocked[-1] < top
    return blocked[-1] + 1


def _connor_size(difference, rate, alpha=0.05, power=0.8):
    """Connor's published size, before rounding up."""
    z, z_beta = _z(alpha, power)
    spread = math.sqrt(max(rate - difference**2, 0.0))
    return (z * math.sqrt(rate) + z_beta * spread) ** 2 / difference**2


def test_the_fewest_pairs_by_hand():
    """2 ** (1 - m) is the smallest exact p-value on m discordant pairs.
    The corrected chi-square takes over at 25 pairs and is the more
    conservative of the two there."""
    assert [_fewest_that_reject(a) for a in (0.1, 0.05, 0.01, 0.001)] == [
        5, 6, 8, 11
    ]
    # 2 ** -4 is 0.0625 exactly, and a p-value at the level does not reject.
    assert _fewest_that_reject(0.0625) == 6
    for alpha in (0.2, 0.1, 0.05, 0.0625, 0.01, 0.001, 1e-5):
        exact = 1
        while not 2.0 ** (1 - exact) < alpha:
            exact += 1
        assert _fewest_that_reject(alpha) == exact
    from evalaudit import compare_paired

    assert compare_paired([1] * 5, [0] * 5).p_value == 0.0625
    assert compare_paired([1] * 6, [0] * 6).p_value == 0.03125


@pytest.mark.parametrize("mde, rate, formula, n", [
    (0.999, 1.0, 4, 6), (0.97, 1.0, 5, 6), (0.95, 0.95, 5, 6),
    (0.9, 0.9, 6, 6), (0.8, 0.8, 7, 7),
])
def test_a_paired_size_is_one_the_test_can_reject_at(mde, rate, formula, n):
    assert math.ceil(_connor_size(mde, rate)) == formula
    r = min_sample_size(mde, discordance_rate=rate)
    assert r.n == n
    assert _exact_mcnemar_power(formula, rate, mde) == pytest.approx(
        0.0 if formula < 6 else _exact_mcnemar_power(n, rate, mde)
    )
    assert _exact_mcnemar_power(n, rate, mde) > 0.5


_FLOOR_ALPHAS = (0.2, 0.1, 0.0625, 0.05, 0.01, 0.001, 1e-5, 1.5e-6, 1e-6, 1e-8)


@pytest.mark.parametrize("alpha", _FLOOR_ALPHAS)
def test_every_paired_size_has_exact_power_above_zero(alpha):
    """The size is Connor's, rounded up, or the fewest pairs that can
    reject, whichever is larger. At 1e-6 the exact binomial alone would
    allow 21 pairs, and the chi-square that takes over at 25 cannot reject
    there until 26. At 0.001 and 1e-5 Connor's size is already at or above
    the fewest for every difference here."""
    fewest = _fewest_that_reject(alpha)
    raised = 0
    for power in (0.3, 0.5, 0.8, 0.95):
        if alpha >= power:
            continue
        for rate in (0.3, 0.6, 0.9, 1.0):
            for share in (0.2, 0.5, 0.8, 0.95, 0.999):
                mde = rate * share
                size = math.ceil(_connor_size(mde, rate, alpha, power))
                r = min_sample_size(
                    mde, discordance_rate=rate, alpha=alpha, power=power
                )
                assert r.n == max(size, fewest), (power, rate, mde)
                raised += size < fewest
                if r.n <= 60:
                    assert _exact_mcnemar_power(r.n, rate, mde, alpha) > 0
    assert (raised > 0) == (alpha not in (0.001, 1e-5))


@pytest.mark.parametrize("alpha", _FLOOR_ALPHAS)
def test_no_paired_difference_is_in_reach_below_the_fewest_pairs(alpha):
    # The first count on which the test can reject at all. Below it no table
    # rejects at any rate. At 1e-6 that is 21, though 25 cannot reject.
    fewest = _first_count_that_rejects(alpha)
    for power in (0.1, 0.5, 0.8, 0.95):
        if alpha >= power:
            continue
        for rate in (0.3, 1.0):
            for n in range(2, fewest):
                r = detectable_effect(
                    n, discordance_rate=rate, alpha=alpha, power=power
                )
                assert not r.attainable
                assert math.isnan(r.difference)
                assert _every_rate(n) in r.summary()
            first = [
                n for n in range(fewest, 400)
                if detectable_effect(
                    n, discordance_rate=rate, alpha=alpha, power=power
                ).attainable
            ][0]
            d = detectable_effect(
                first, discordance_rate=rate, alpha=alpha, power=power
            ).difference
            assert _exact_mcnemar_power(first, rate, min(d, rate), alpha) > 0


def test_five_pairs_reach_nothing_at_a_rate_of_one():
    """Connor's formula puts a 97-point difference in reach at 5 pairs. The
    exact test has no power there at any difference."""
    z, _ = _z(0.05, 0.8)
    assert float(_connor_at(5, 1.0, 0.97, z)) > 0.8
    assert _exact_mcnemar_power(5, 1.0, 1.0) == 0.0
    r = detectable_effect(5, discordance_rate=1.0)
    assert not r.attainable
    assert not r.has_difference
    assert detectable_effect(6, discordance_rate=1.0).attainable


def test_audit_does_not_call_a_five_item_eval_large_enough():
    """One system on 5 items, a supplied rate of 1 and a 97-point effect."""
    f = _power_finding(
        {"A": [1, 0, 1, 0, 1]}, effect_of_interest=0.97, paired=True,
        discordance_rate=1.0,
    )
    assert f.severity == "critical"
    assert f.title != _LARGE_ENOUGH
    assert "No difference reaches 80% power at this size." in f.detail
    assert "would take roughly 6 paired comparisons" in f.detail


def test_the_reference_size_is_one_min_sample_size_returns():
    """At 6% power Connor prices 5 points on a 5% rate at 4 pairs, and no
    eval of 4 pairs rejects."""
    assert math.ceil(_connor_size(0.05, 0.05, power=0.06)) == 4
    quoted = detectable_effect(50, discordance_rate=0.05, power=0.06)
    sized = min_sample_size(0.05, discordance_rate=0.05, power=0.06)
    assert quoted.n_for_reference == sized.n == 6


# --------------------------------------------------------------------------
# 0.7.0, final review. The docs and the paired summary called the reported
# difference a floor that the shipped test always falls short of. At 90%
# power or a 1% level the shipped test often meets the power there. Below
# about a dozen pairs the shortfall is far from slight.
# --------------------------------------------------------------------------

def _connor_root(n, rate, alpha, power):
    """The smallest difference Connor's formula gives the power at."""
    from scipy import optimize

    return optimize.brentq(
        lambda d: _connor_size(d, rate, alpha, power) - n, 1e-9, rate,
        xtol=1e-15,
    )


_FLOOR_WORDS = "Read the number as a floor on what the eval could have found."


def test_a_summary_says_floor_only_where_the_shipped_test_falls_short():
    """Exact power over every table. Wherever the summary calls the
    difference a floor, the shipped test has less power there than was
    asked for, and no more than 10 points less."""
    said = silent = over = 0
    for power, alpha in ((0.8, 0.05), (0.9, 0.05), (0.8, 0.01), (0.9, 0.01)):
        for rate in (0.05, 0.1, 0.2, 0.3, 0.5, 0.54, 0.7, 0.9, 0.95, 1.0):
            for n in (6, 8, 9, 11, 12, 14, 17, 20, 30, 40, 50, 70, 100, 144,
                      250):
                r = detectable_effect(
                    n, discordance_rate=rate, power=power, alpha=alpha
                )
                if not r.attainable:
                    continue
                exact = _exact_mcnemar_power(n, rate, r.difference, alpha)
                if _FLOOR_WORDS in r.summary():
                    said += 1
                    assert power - 0.10 < exact < power, (n, rate, exact)
                else:
                    silent += 1
                    over += exact >= power
                    assert "floor" not in r.summary()
                    assert "slightly worse" not in r.summary()
    assert said > 40 and silent > 40 and over > 10


@pytest.mark.parametrize("n, rate, power, alpha, exact", [
    (50, 0.2, 0.9, 0.05, 0.936), (70, 0.2, 0.9, 0.01, 0.975),
    (40, 0.3, 0.8, 0.01, 0.846),
])
def test_the_review_cases_are_not_called_a_floor(n, rate, power, alpha, exact):
    d = _connor_root(n, rate, alpha, power)
    assert _exact_mcnemar_power(n, rate, d, alpha) == pytest.approx(
        exact, abs=5e-4
    )
    assert exact > power
    r = detectable_effect(n, discordance_rate=rate, power=power, alpha=alpha)
    assert r.difference == pytest.approx(d, rel=1e-9)
    text = r.summary()
    assert _FLOOR_WORDS not in text
    # Each case has more power than asked for, so no sentence may say the
    # power falls short or the reach is worse.
    if n * rate < 12:
        assert _rough_guide(power) in text
    else:
        assert _either_way(power) in text
    assert "short of" not in text
    assert "usually a little worse" not in text


def test_a_summary_on_a_handful_of_pairs_says_the_shortfall_can_be_large():
    r = detectable_effect(7, discordance_rate=0.8)
    assert r.attainable
    assert _exact_mcnemar_power(7, 0.8, r.difference) < 0.6
    text = r.summary()
    assert "can be far from 80%, above or below" in text
    assert "slightly worse" not in text
    sized = min_sample_size(0.9, discordance_rate=0.9)
    assert sized.n == 6
    assert (
        "With this few pairs the normal approximation behind this size can "
        "be well off. At this size the power of the test evalaudit runs can "
        "be far from 80%, above or below."
    ) in sized.summary()
    larger = min_sample_size(0.5, discordance_rate=0.5)
    assert larger.n == 14
    assert "With this few pairs" not in larger.summary()


def test_the_docs_give_the_approximation_its_measured_limits():
    """Every figure is worked out here from the shipped rule."""
    notes = " ".join(detectable_effect.__doc__.split("Notes\n")[1].split())
    assert "in practice the shipped test needs a little more" not in notes
    assert "The difference reported here is a floor." not in notes
    # Away from the measured settings the notes give no direction, and the
    # counts they quote come from the study's ten other settings.
    assert "usually a little worse" not in notes
    assert "can be off either way" in notes
    others = ((50, 0.2, 0.9, 0.05), (100, 0.3, 0.9, 0.05),
              (500, 0.3, 0.9, 0.05), (40, 0.3, 0.8, 0.01),
              (100, 0.3, 0.8, 0.01), (500, 0.3, 0.8, 0.01),
              (70, 0.2, 0.9, 0.01), (500, 0.3, 0.9, 0.01),
              (100, 0.3, 0.5, 0.05), (17, 1.0, 0.8, 0.05))
    over = sum(
        _exact_mcnemar_power(n, rate, _connor_root(n, rate, alpha, power),
                             alpha) > power
        for n, rate, power, alpha in others
    )
    assert over == 4
    assert (
        "Of the ten such settings the study looks at, the shipped test falls "
        "short at six and goes over at four."
    ) in notes
    d = _connor_root(50, 0.2, 0.05, 0.9)
    assert f"{d * 100:.1f}" == "19.7"
    assert f"{_exact_mcnemar_power(50, 0.2, d):.3f}" == "0.936"
    assert (
        "50 pairs at 90% power, a 5% level and a 20% rate report 19.7 "
        "points, and the shipped test has a power of 0.936 there"
    ) in notes
    assert f"{_exact_mcnemar_power(6, 0.9, 0.9):.3f}" == "0.531"
    for doc in (detectable_effect.__doc__, min_sample_size.__doc__):
        text = " ".join(doc.split())
        assert "about a dozen pairs" in text
        assert "0.531" in text
    sizing = " ".join(min_sample_size.__doc__.split("Notes\n")[1].split())
    assert "the least a run could get away with" not in sizing
    assert "6 at a 5% level and 8 at 1%" in sizing
    assert _fewest_that_reject(0.05) == 6 and _fewest_that_reject(0.01) == 8
    assert math.ceil(_connor_size(0.197, 0.2, power=0.9)) == 50
    assert min_sample_size(0.197, discordance_rate=0.2, power=0.9).n == 50
    assert _exact_mcnemar_power(46, 0.2, 0.197) > 0.9
    assert (
        "A difference of 0.197 at 90% power, a 5% level and a 20% rate is "
        "sized at 50 pairs, and 46 pairs already give the shipped test 90%."
    ) in sizing


def test_the_study_prints_the_settings_the_docs_quote():
    from pathlib import Path

    study = (
        Path(__file__).resolve().parents[1] / "examples" / "mcnemar_power_study.py"
    ).read_text(encoding="utf-8")
    flat = " ".join(study.split())
    assert "the difference detectable_effect reports is a floor" not in flat
    for n, rate, power, alpha in ((50, 0.2, 0.9, 0.05), (70, 0.2, 0.9, 0.01),
                                  (40, 0.3, 0.8, 0.01)):
        exact = _exact_mcnemar_power(
            n, rate, _connor_root(n, rate, alpha, power), alpha
        )
        assert re.search(
            rf"^ +{n} +{rate} +{power} +{alpha} \| .* {exact:.4f} ", study, re.M
        ), (n, rate)
    for mde, rate, size in ((0.999, 1.0, 6), (0.9, 0.9, 6), (0.8, 0.8, 7)):
        exact = _exact_mcnemar_power(size, rate, mde)
        assert re.search(
            rf"^ +{mde} +{rate} \| +{size} +{exact:.4f}$", study, re.M
        ), (mde, rate)


# --------------------------------------------------------------------------
# 0.7.0, final review. min_sample_size refused a difference above the
# assumed rate by saying the rate was "higher than the one given", when no
# rate was given.
# --------------------------------------------------------------------------

def test_a_difference_above_the_assumed_rate_says_the_rate_was_assumed():
    with pytest.raises(ValueError) as refused:
        min_sample_size(0.35)
    message = str(refused.value)
    assert message == (
        "a difference of 0.35 cannot occur at a discordance rate of 0.3. "
        "Both come from the same discordant pairs, so the difference is at "
        "most the discordance rate. No discordance_rate was passed, so 0.3 "
        "was assumed. A difference of 0.35 needs a rate of at least 0.35, so "
        "pass the rate you expect if it is that high, or lower the difference"
    )
    assert min_sample_size(0.35, discordance_rate=0.35).n > 0


def test_a_difference_above_a_given_rate_keeps_its_message():
    with pytest.raises(ValueError) as refused:
        min_sample_size(0.35, discordance_rate=0.3)
    assert str(refused.value) == (
        "a difference of 0.35 cannot occur at a discordance rate of 0.3. "
        "Both come from the same discordant pairs, so the difference is at "
        "most the discordance rate. Either the rate is higher than the one "
        "given or the difference is not one these two systems can produce"
    )


# --------------------------------------------------------------------------
# 0.7.0, final review. Between levels of about 1.2e-7 and 1.6e-6 the exact
# binomial can reject on a few counts under 25 discordant pairs, and the
# chi-square that takes over at 25 cannot reject until a few counts later.
# The fewest pairs were the count from which every larger count rejects, so
# 22 pairs at 1e-6 were "too few for any difference to reach it" while the
# shipped test rejects on 22 pairs all one way.
# --------------------------------------------------------------------------

def _first_count_that_rejects(alpha, top=200):
    """The fewest discordant pairs on which the shipped test can reject."""
    return next(m for m in range(1, top) if _smallest_p(m) < alpha)


def _counts_that_cannot_reject(alpha, top=200):
    """Counts at or past the first rejecting one on which nothing rejects."""
    first = _first_count_that_rejects(alpha, top)
    return [m for m in range(first, top) if not _smallest_p(m) < alpha]


_GAP_ALPHAS = (1.5e-6, 1e-6, 5e-7, 2e-7, 1.2e-7)


@pytest.mark.parametrize("alpha", (0.1, 0.05, 0.01, 1e-5, 2e-6, 1.6e-6,
                                   *_GAP_ALPHAS, 1.19e-7, 1e-8))
def test_too_few_pairs_means_no_table_of_that_size_rejects(alpha):
    from evalaudit import compare_paired

    first = _first_count_that_rejects(alpha)
    # The shipped test itself agrees on where rejection starts.
    assert compare_paired([1] * first, [0] * first).p_value < alpha
    assert not compare_paired(
        [1] * (first - 1), [0] * (first - 1)).p_value < alpha
    for rate in (0.3, 0.9, 1.0):
        for n in range(2, first):
            r = detectable_effect(n, discordance_rate=rate, alpha=alpha)
            assert math.isnan(r.difference) and not r.attainable, (rate, n)
            assert _every_rate(n) in r.summary()
        for n in range(first, first + 8):
            r = detectable_effect(n, discordance_rate=rate, alpha=alpha)
            assert "too few for any difference" not in r.summary(), (rate, n)


def test_the_review_case_is_not_called_too_few_pairs():
    """At 1e-6 the shipped test rejects on 21 to 24 pairs all one way, and
    from 26. Only 25 cannot reject."""
    from evalaudit import compare_paired

    assert _first_count_that_rejects(1e-6) == 21
    assert _counts_that_cannot_reject(1e-6) == [25]
    notes = " ".join(detectable_effect.__doc__.split("Notes\n")[1].split())
    assert (
        "At 1e-6 it can reject on 21 to 24 pairs and from 26, and not on 25."
    ) in notes
    assert "which sets the fewest pairs at a level below about 1.6e-6" \
        not in notes
    assert compare_paired([1] * 22, [0] * 22).p_value == pytest.approx(
        2.0 ** -21, rel=1e-12)
    for n, figure in ((21, 0.990), (22, 0.989), (24, 0.988)):
        assert _exact_mcnemar_power(n, 1.0, 0.999, 1e-6) == pytest.approx(
            figure, abs=5e-4)
        text = detectable_effect(
            n, alpha=1e-6, discordance_rate=1.0).summary()
        assert "too few for any difference" not in text
        assert "rejects on no table" not in text


@pytest.mark.parametrize("alpha", _GAP_ALPHAS)
def test_every_pair_discordant_at_a_count_that_cannot_reject(alpha):
    """At a rate of 1 every pair is discordant, so the count is n. Where the
    shipped test rejects on no table of n discordant pairs, nothing is in
    reach at that rate, though more or fewer pairs could reject."""
    gap = _counts_that_cannot_reject(alpha)
    assert gap and gap[0] == 25
    for n in gap:
        assert _exact_mcnemar_power(n, 1.0, 0.999, alpha) == 0.0
        assert _exact_mcnemar_power(n, 1.0, 1.0, alpha) == 0.0
        r = detectable_effect(n, alpha=alpha, discordance_rate=1.0)
        assert not r.attainable and math.isnan(r.difference)
        text = r.summary()
        assert (
            f"This eval ran {n} paired comparisons. No difference reaches 80% "
            f"power at this size and rate. At a rate of 100% all {n} pairs "
            f"are discordant, and at this level the test evalaudit runs "
            f"rejects on no table of {n} discordant pairs. A null result "
            f"from this eval says little about the systems."
        ) in text
        assert "too few for any difference" not in text
        # At a lower rate some tables hold fewer discordant pairs, and the
        # test can reject on those. The normal approximation may still find
        # nothing on this many pairs, as at 25 pairs and 5e-7, and then it
        # says the limit is its own.
        lower = detectable_effect(n, alpha=alpha, discordance_rate=0.9)
        assert "rejects on no table" not in lower.summary()
        assert "too few for any difference" not in lower.summary()
        if math.isnan(lower.difference):
            assert _on_the_approximation(n, alpha) in lower.summary()
        assert _exact_mcnemar_power(n, 0.9, 0.9, alpha) > 0.0
    # A size is never one of these counts. At 1e-6 Connor's size for 99.9
    # points at a rate of 1 is 25, and the test has no power there.
    if alpha == 1e-6:
        assert math.ceil(_connor_size(0.999, 1.0, alpha)) == 25
        r = min_sample_size(0.999, discordance_rate=1.0, alpha=alpha)
        assert r.n == 26
        assert _exact_mcnemar_power(26, 1.0, 0.999, alpha) > 0.95


# --------------------------------------------------------------------------
# 0.7.0, final review. The paired summary said the shipped test's power
# "can fall well short" of the target with few discordant pairs, and that
# "the true reach is usually a little worse" elsewhere. At 50 pairs, 90%
# power, a 5% level and a 20% rate the exact power is 0.936, and at 70
# pairs, 90%, 1% and 20% it is 0.975. Only the settings the study measured
# at 80% power and a 5% level get a direction.
# --------------------------------------------------------------------------

def _rough_guide(power):
    return (
        f" This is the standard normal approximation for McNemar. With this "
        f"few discordant pairs the test evalaudit runs moves in coarse steps, "
        f"so its power at that difference can be far from {_rate(power)}, "
        f"above or below. Read the number as a rough guide."
    )


def _either_way(power):
    return (
        f" This is the standard normal approximation for McNemar. The "
        f"continuity-corrected and exact forms evalaudit actually uses can "
        f"have more or less than {_rate(power)} power at that difference, so "
        f"the true reach can be better or worse than this."
    )


@pytest.mark.parametrize("n, rate, power, alpha, above", [
    (50, 0.2, 0.9, 0.05, True), (7, 0.8, 0.8, 0.05, False),
    (40, 0.25, 0.9, 0.05, True), (6, 0.9, 0.8, 0.05, False),
])
def test_few_discordant_pairs_get_no_direction(n, rate, power, alpha, above):
    r = detectable_effect(n, discordance_rate=rate, power=power, alpha=alpha)
    assert r.attainable and round(n * rate) < 12
    exact = _exact_mcnemar_power(n, rate, _connor_root(n, rate, alpha, power),
                                 alpha)
    assert (exact > power) == above, exact
    text = r.summary()
    assert _rough_guide(power) in text
    assert "short of" not in text and "worse" not in text


@pytest.mark.parametrize("n, rate, power, alpha, above", [
    (70, 0.2, 0.9, 0.01, True), (100, 0.3, 0.9, 0.05, False),
    (40, 0.3, 0.8, 0.01, True), (500, 0.3, 0.8, 0.01, False),
    (17, 1.0, 0.8, 0.05, True), (100, 0.3, 0.5, 0.05, False),
])
def test_unmeasured_settings_get_no_direction(n, rate, power, alpha, above):
    r = detectable_effect(n, discordance_rate=rate, power=power, alpha=alpha)
    assert r.attainable and round(n * rate) >= 12
    exact = _exact_mcnemar_power(n, rate, _connor_root(n, rate, alpha, power),
                                 alpha)
    assert (exact > power) == above, exact
    text = r.summary()
    assert _either_way(power) in text
    assert "a little worse" not in text and "slightly worse" not in text
    assert _FLOOR_WORDS not in text


@pytest.mark.parametrize("n, rate, floor", [
    (12, 0.9, True), (2000, 0.3, True), (2000, 0.02, True), (400, 0.02, True),
    (1013, 0.37, True), (2001, 0.3, False), (5000, 0.3, False),
    (2000, 0.019, False), (12, 0.91, False), (30, 0.95, False),
])
def test_the_floor_is_said_only_where_the_study_measured_it(n, rate, floor):
    """The study swept 12 to 2,000 pairs and rates from 2% to 90% at 80%
    power and a 5% level, and the shipped test fell short at every one."""
    r = detectable_effect(n, discordance_rate=rate)
    assert r.attainable
    text = r.summary()
    if floor:
        assert _exact_mcnemar_power(n, rate, r.difference) < 0.8
        assert _FLOOR_WORDS in text
    else:
        assert _FLOOR_WORDS not in text
        assert _either_way(0.8) in text or _rough_guide(0.8) in text
        assert "slightly worse" not in text and "a little worse" not in text


@pytest.mark.parametrize("mde, rate, above", [
    (0.9, 0.9, False), (0.999, 1.0, True), (0.97, 1.0, True),
    (0.8, 0.8, False),
])
def test_a_small_size_gets_no_direction(mde, rate, above):
    r = min_sample_size(mde, discordance_rate=rate)
    assert r.n < 12
    assert (_exact_mcnemar_power(r.n, rate, mde) > 0.8) == above
    assert (
        " With this few pairs the normal approximation behind this size can "
        "be well off. At this size the power of the test evalaudit runs can "
        "be far from 80%, above or below."
    ) in r.summary()
    assert "far less" not in r.summary()


# --------------------------------------------------------------------------
# 0.7.0, final review. The normal approximation puts no difference in reach
# on at most z^2 pairs, whatever the rate, at 80% power. At a level of 1e-4
# or below that can be a count the shipped test rejects on. 22 pairs at
# 1e-6 were said to be "too few for any difference to reach it", where the
# test rejects on 22 pairs all one way with p = 2 ** -21.
# --------------------------------------------------------------------------

def _on_the_approximation(n, alpha, power=0.8):
    fewest = _first_count_that_rejects(alpha)
    return (
        f" No difference reaches {_rate(power)} power at this size on the "
        f"normal approximation, whatever the discordance rate. With this few "
        f"pairs that approximation is only a rough guide, and the test "
        f"evalaudit runs can reject on as few as {fewest} discordant pairs at "
        f"this level."
    )


@pytest.mark.parametrize("alpha, counts", [
    (1e-4, [15]), (1e-5, [18, 19]), (2e-6, [20, 21, 22]),
    (1e-6, [21, 22, 23]),
])
def test_a_limit_of_the_approximation_is_not_called_too_few_pairs(
    alpha, counts
):
    z2 = stats.norm.ppf(1 - alpha / 2) ** 2
    first = _first_count_that_rejects(alpha)
    # Worked out here, the counts the shipped test rejects on that sit at or
    # under z^2, where Connor's formula has no root at 80% power.
    assert [m for m in range(first, 40) if m <= z2] == counts
    for n in counts:
        assert _smallest_p(n) < alpha
        # At a rate of 1 and a difference of 0.999 the shipped test rejects
        # whenever every pair falls one way, which is nearly always.
        assert _exact_mcnemar_power(n, 1.0, 0.999, alpha) > 0.98
        for rate in (0.3, 0.9, 1.0):
            r = detectable_effect(n, alpha=alpha, discordance_rate=rate)
            assert math.isnan(r.difference) and not r.attainable
            text = r.summary()
            assert _on_the_approximation(n, alpha) in text, (n, rate)
            assert "too few for any difference" not in text
            assert "rejects on no table" not in text
    # The count just past them has a figure, and the one just under the
    # first rejecting count is still too few at every rate.
    assert detectable_effect(
        counts[-1] + 1, alpha=alpha, discordance_rate=1.0).has_difference
    below = detectable_effect(first - 1, alpha=alpha, discordance_rate=1.0)
    assert _every_rate(first - 1) in below.summary()


def test_too_few_pairs_is_worked_out_without_a_search():
    """The summary asks whether the count is below the fewest pairs on a
    result that may be built by hand, so that check must not loop."""
    from evalaudit.power import _fewest_pairs, _too_few_pairs

    for alpha in (0.2, 0.05, 0.01, 1e-4, 2e-6, 1e-6, 5e-7, 2e-7, 1.2e-7,
                  1e-7, 1e-8, 1e-12):
        first = _first_count_that_rejects(alpha)
        assert _fewest_pairs(alpha) == first
        for n in range(1, 80):
            assert _too_few_pairs(n, alpha) == (n < first), (alpha, n)
    # An alpha no test can reach answers at once.
    for alpha in (0.0, -1.0, float("nan")):
        assert _too_few_pairs(10**9, alpha)
    hand = PowerResult(
        difference=float("nan"), n=10**9, baseline=0.5, power=0.8,
        alpha=0.0, paired=True, solved_for="difference", attainable=False,
        discordance_rate=0.3,
    )
    assert "too few for any difference" in hand.summary()


@pytest.mark.parametrize("n, alpha, too_few", [
    (5, 0.05, True), (20, 1e-6, True), (22, 1e-6, False), (15, 1e-4, False),
])
def test_audit_says_whose_limit_puts_the_effect_out_of_reach(n, alpha, too_few):
    """An effect above a supplied rate is out of reach, and audit said the
    eval "has too few pairs for any difference to reach 80% power". On 22
    pairs at 1e-6 the shipped test rejects on 22 pairs all one way. Only
    the normal approximation finds nothing there."""
    assert (n < _first_count_that_rejects(alpha)) == too_few
    f = _power_finding(
        {"A": [1, 0] * (n // 2) + [1] * (n % 2)}, paired=True, alpha=alpha,
        discordance_rate=0.5, effect_of_interest=0.6,
    )
    assert f.title == "The effect at issue is out of reach for this design"
    opening = (
        "Check the effect of interest against the discordance rate in the "
        "summary above. Even at a rate that allows an effect this size, "
    )
    if too_few:
        assert (
            opening + "this eval has too few pairs for any difference to "
            "reach 80% power. "
        ) in f.detail
        assert _every_rate(n) in f.detail
    else:
        assert _exact_mcnemar_power(n, 1.0, 0.999, alpha) > 0.98
        assert (
            opening + "the normal approximation puts no difference in reach "
            "of 80% power on this many pairs. "
        ) in f.detail
        assert "too few pairs" not in f.detail
        assert _on_the_approximation(n, alpha) in f.detail


# --------------------------------------------------------------------------
# 0.7.0, round four. The cap sentence said that at the rate given no
# difference of any size reaches the power. That is the limit of the normal
# approximation. The shipped test has the most power at a difference equal
# to the rate, where every discordant pair falls one way, and there it can
# reach the power the approximation misses. On 220 pairs at a 5% rate and a
# 1% level it has 0.863. The summary now says so in those settings, and
# keeps the cap where the shipped test falls short as well.
# --------------------------------------------------------------------------

def _one_way_power(n, rate, alpha):
    """Exact power of the shipped rule when every discordant pair falls one
    way. m such pairs give an exact p-value of 2 * 0.5 ** m below 25 pairs
    and the corrected chi-square tail at (m - 1) ** 2 / m from 25. The count
    m is binomial(n, rate)."""
    m = np.arange(1, n + 1)
    p = np.where(
        m < 25, np.minimum(2 * 0.5 ** m, 1.0),
        stats.chi2.sf((m - 1.0) ** 2 / m, 1),
    )
    return float(stats.binom.pmf(m, n, rate)[p < alpha].sum())


def test_the_one_way_rule_is_the_one_compare_paired_runs():
    """m pairs all one way, against compare_paired's own p-value, at levels
    on both sides of the gap past 25 pairs."""
    from evalaudit import compare_paired

    for alpha in (0.05, 0.01, 1e-4, 1e-6):
        for m in range(1, 41):
            shipped = compare_paired([1] * m, [0] * m).p_value < alpha
            one_way = _one_way_power(m, 1.0, alpha) == pytest.approx(1.0)
            assert shipped == one_way, (alpha, m)


_CAP = (
    "A difference can never exceed the discordance rate, so at a rate of "
    "{rate} no difference of any size reaches {power} power."
)


@pytest.mark.parametrize("n, rate, alpha, power, points, figure", [
    (220, 0.05, 0.01, 0.8, "5.1 points", "86.3%"),
    (100, 0.1, 0.05, 0.9, "10 points", "94.2%"),
    (184, 0.05, 0.05, 0.9, "5.3 points", "90.2%"),
    (204, 0.05, 0.01, 0.8, "5.3 points", "80.4%"),
])
def test_the_cap_is_the_approximations_where_the_shipped_test_reaches_it(
    n, rate, alpha, power, points, figure
):
    r = detectable_effect(n, alpha=alpha, power=power, discordance_rate=rate)
    assert not r.attainable and r.has_difference
    assert r.difference == pytest.approx(
        _connor_difference(n, rate, alpha, power), rel=1e-9)
    z = stats.norm.ppf(1 - alpha / 2)
    assert float(_connor_at(n, rate, rate, z)) < power
    most = _one_way_power(n, rate, alpha)
    assert most == pytest.approx(_exact_mcnemar_power(n, rate, rate, alpha),
                                 abs=1e-12)
    assert most >= power
    assert f"{100 * most:.1f}%" == figure
    shown = f"{round(power * 100):g}%"
    text = r.summary()
    assert (
        f" On the normal approximation, reaching {shown} power here would "
        f"take a difference of {points}. A difference can never exceed the "
        f"discordance rate, so on that approximation no difference of any "
        f"size reaches {shown} power at a rate of {round(rate * 100):g}%. The "
        f"test evalaudit runs does better than the approximation when nearly "
        f"every discordant pair goes one way. At a difference equal to the "
        f"rate, where every one does, its power is {figure}. At any smaller "
        f"difference its power is lower."
    ) in text
    assert _CAP.format(rate=f"{round(rate * 100):g}%", power=shown) not in text
    assert NULL_SAYS_LITTLE not in text


@pytest.mark.parametrize("n, rate", [(40, 0.075), (10, 0.3), (23, 0.3),
                                     (220, 0.024)])
def test_the_cap_stays_where_the_shipped_test_falls_short_too(n, rate):
    """At these settings the shipped test has 0.076, 0.047, 0.731 and 0.434
    at a difference equal to the rate, all short of 80%."""
    r = detectable_effect(n, discordance_rate=rate)
    assert not r.attainable and r.has_difference
    assert _one_way_power(n, rate, 0.05) < 0.8
    text = r.summary()
    assert _CAP.format(rate=_rate(rate), power="80%") in text
    assert "On the normal approximation" not in text
    assert "its power is" not in text


_CAP_ALPHAS = [0.2, 0.05, 0.01, 1e-3, 1e-5]
_CAP_POWERS = [0.5, 0.8, 0.9, 0.95]
_CAP_RATES = [0.02, 0.05, 0.1, 0.3, 0.8, 1.0]
_CAP_SIZES = list(range(2, 41, 2)) + [50, 70, 100, 150, 184, 220, 400]


@pytest.mark.parametrize("alpha", _CAP_ALPHAS)
def test_every_cap_sentence_holds_for_the_shipped_test(alpha):
    """Every paired result with a figure above the rate either keeps the cap,
    where the shipped test has less than the power even with every
    discordant pair one way, or says the cap is the approximation's and
    quotes the shipped test's power there, which reaches the target."""
    z = stats.norm.ppf(1 - alpha / 2)
    seen = {"cap": 0, "approximation": 0}
    for power in _CAP_POWERS:
        for rate in _CAP_RATES:
            for n in _CAP_SIZES:
                r = detectable_effect(n, alpha=alpha, power=power,
                                      discordance_rate=rate)
                if r.attainable or not r.has_difference:
                    continue
                text = r.summary()
                most = _one_way_power(n, rate, alpha)
                shown = _rate(power)
                cap = _CAP.format(rate=_rate(rate), power=shown)
                assert float(_connor_at(n, rate, rate, z)) < power
                if most < power:
                    seen["cap"] += 1
                    assert cap in text, (n, rate, power)
                    assert "its power is" not in text
                else:
                    seen["approximation"] += 1
                    assert cap not in text, (n, rate, power)
                    assert (
                        f"so on that approximation no difference of any size "
                        f"reaches {shown} power at a rate of {_rate(rate)}. "
                    ) in text
                    quoted = re.search(r"its power is ([\d.]+)%\.", text)
                    assert quoted, (n, rate, power)
                    assert abs(float(quoted[1]) - 100 * most) <= 0.05 + 1e-9
    assert seen["cap"] > 0
    if alpha <= 0.01:
        assert seen["approximation"] > 0


def test_the_docs_quote_the_one_way_power():
    """The Notes give the case the cap sentence got wrong, with the power
    worked out here."""
    assert f"{_one_way_power(220, 0.05, 0.01):.3f}" == "0.863"
    assert round(_connor_difference(220, 0.05, 0.01) * 100, 1) == 5.1
    notes = " ".join(detectable_effect.__doc__.split())
    assert (
        "On 220 pairs at a 5% rate and a 1% level the formula wants 5.1 "
        "points, and the shipped test has 0.863 at 5 points."
    ) in notes


@pytest.mark.parametrize("n, alpha", [(21, 1e-3), (29, 1e-4), (35, 1e-5)])
def test_a_shipped_power_exactly_at_the_target_reaches_it(n, alpha):
    """On an odd count at a 50% rate with every discordant pair one way,
    the shipped test rejects on more than half the pairs being discordant,
    which has a chance of exactly a half. At 50% power that reaches the
    target, so the plain cap would be false."""
    first = next(m for m in range(1, n + 1) if 2 * 0.5 ** m < alpha)
    assert first == (n + 1) // 2
    for m in range(first, n + 1):
        p = 2 * 0.5 ** m if m < 25 else stats.chi2.sf((m - 1) ** 2 / m, 1)
        assert p < alpha
    exact = sum(math.comb(n, k) for k in range(first, n + 1)) / 2 ** n
    assert exact == 0.5
    r = detectable_effect(n, alpha=alpha, power=0.5, discordance_rate=0.5)
    assert not r.attainable and r.has_difference
    text = r.summary()
    assert _CAP.format(rate="50%", power="50%") not in text
    assert (
        "At a difference equal to the rate, where every one does, its power "
        "is 50%."
    ) in text


def test_a_tie_that_comes_out_a_hair_low_still_reaches_the_target(monkeypatch):
    """A power of exactly a half can come out one float below it. scipy
    gives the binomial tail beyond 30 of 61 at a half as 0.4999999999999999.
    A tie with the target that comes out that way is still read as reaching
    it, so the plain cap is not printed on floating-point error alone."""
    import evalaudit.power as power_module

    a_hair_low = 0.5 - 2.0 ** -54
    assert a_hair_low < 0.5
    monkeypatch.setattr(power_module, "_one_way_power",
                        lambda n, rate, alpha: a_hair_low)
    r = detectable_effect(29, alpha=1e-4, power=0.5, discordance_rate=0.5)
    text = r.summary()
    assert _CAP.format(rate="50%", power="50%") not in text
    assert "its power is 50%." in text


# --------------------------------------------------------------------------
# 0.7.0, round five. Where the summary gives the shipped test's power at a
# difference equal to the rate, it went on to say that a null result from
# the eval says little about the systems, and with an assumed rate that a
# lower rate would leave the eval out of reach too. The first sat beside a
# power the summary had just shown reaching the target, and audit now calls
# such an eval large enough for an effect equal to the rate. The second
# called out of reach what the shipped test reaches. The summary now says
# what holds. Below the rate the shipped test has less power, and the out
# of reach sentence is the approximation's.
# --------------------------------------------------------------------------

_LOWER_BELOW_THE_RATE = "At any smaller difference its power is lower."


@pytest.mark.parametrize("n, rate, alpha", [
    (220, 0.05, 0.01), (100, 0.1, 0.05), (184, 0.05, 0.05), (204, 0.05, 0.01),
    (19, 0.3, 0.3),
])
def test_below_the_rate_the_shipped_test_has_less_power(n, rate, alpha):
    """The power over every table falls at each step down from the rate to
    no difference at all."""
    shares = (1.0, 0.999, 0.99, 0.9, 0.5, 0.1, 0.0)
    powers = [_exact_mcnemar_power(n, rate, rate * share, alpha)
              for share in shares]
    assert powers[0] == pytest.approx(_one_way_power(n, rate, alpha),
                                      abs=1e-12)
    assert all(later < earlier for earlier, later in zip(powers, powers[1:]))


@pytest.mark.parametrize("alpha", _CAP_ALPHAS)
def test_only_the_plain_cap_says_a_null_result_says_little(alpha):
    """Over the grid the cap sentences were checked on, a summary that gives
    the shipped test's power at the rate says the power is lower below it,
    and one that keeps the plain cap says a null result says little."""
    seen = {"cap": 0, "approximation": 0}
    for power in _CAP_POWERS:
        for rate in _CAP_RATES:
            for n in _CAP_SIZES:
                r = detectable_effect(n, alpha=alpha, power=power,
                                      discordance_rate=rate)
                if r.attainable or not r.has_difference:
                    continue
                text = r.summary()
                if _one_way_power(n, rate, alpha) < power:
                    seen["cap"] += 1
                    assert NULL_SAYS_LITTLE in text, (n, rate, power)
                    assert _LOWER_BELOW_THE_RATE not in text
                else:
                    seen["approximation"] += 1
                    assert NULL_SAYS_LITTLE not in text, (n, rate, power)
                    assert (
                        f"where every one does, its power is "
                    ) in text
                    assert f". {_LOWER_BELOW_THE_RATE}" in text
    assert seen["cap"] > 0
    if alpha <= 0.01:
        assert seen["approximation"] > 0


_ASSUMED_LOWER = (
    "A lower rate would leave this eval out of reach too, and only a higher "
    "one could bring a difference in reach. Supply the rate your own eval "
    "produced."
)


@pytest.mark.parametrize("n, alpha, power, reaches", [
    (19, 0.3, 0.95, True), (28, 0.1, 0.95, True), (23, 0.05, 0.8, False),
])
def test_an_assumed_rate_says_whose_out_of_reach_it_means(
    n, alpha, power, reaches
):
    """With no rate given, 30% is assumed. Where the shipped test reaches
    the power at a difference equal to that rate, the sentence on a lower
    rate says it speaks of the approximation."""
    r = detectable_effect(n, alpha=alpha, power=power)
    assert r.discordance_assumed and r.discordance_rate == 0.3
    assert not r.attainable and r.has_difference
    most = _exact_mcnemar_power(n, 0.3, 0.3, alpha)
    assert (most >= power) == reaches
    text = r.summary()
    if reaches:
        assert f" On the approximation a{_ASSUMED_LOWER[1:]}" in text
        assert f" {_ASSUMED_LOWER}" not in text
        assert "its power is" in text
    else:
        assert f" {_ASSUMED_LOWER}" in text
        assert "On the approximation" not in text


# --------------------------------------------------------------------------
# 0.7.0, round seven. audit called an eval large enough on Connor's formula
# where the shipped McNemar test falls short. On 160 pairs at a 20% rate and
# a 5% level it has 0.777 at 10 points, summed over every table, against the
# 80% asked for. power._shipped_power works out that test's power at a
# difference, in the difference's direction, and audit reads it. The
# expected figures here sum over every table of n pairs, with each table's
# p-value taken from compare_paired itself.
# --------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def _compare_paired_p(b, c):
    """compare_paired's McNemar p-value for b pairs won by the first system
    alone and c by the second, with one pair of each agreeing kind."""
    from evalaudit import compare_paired

    x = np.array([1] * b + [0] * c + [1, 0])
    y = np.array([0] * b + [1] * c + [1, 0])
    return compare_paired(x, y, method="mcnemar").p_value


def _leading_power(n, rate, difference, alpha):
    """The chance compare_paired's McNemar test rejects with the first
    system ahead, over every table of n pairs. b pairs favour the first
    system and c the second, with chances (rate + d) / 2 and (rate - d) / 2,
    and the rest agree."""
    from scipy.special import gammaln, xlogy

    total = 0.0
    for b in range(n + 1):
        for c in range(min(b, n - b + 1)):
            if _compare_paired_p(b, c) >= alpha:
                continue
            m = b + c
            total += math.exp(
                gammaln(n + 1) - gammaln(b + 1) - gammaln(c + 1)
                - gammaln(n - m + 1) + xlogy(b, (rate + difference) / 2)
                + xlogy(c, (rate - difference) / 2) + xlogy(n - m, 1 - rate)
            )
    return total


def test_the_shipped_p_value_is_the_one_compare_paired_gives():
    """Every table of up to 44 pairs each way, and 300 drawn tables of up to
    400 discordant pairs, give compare_paired's own p-value."""
    from evalaudit.power import _mcnemar_p

    tables = [(b, c) for b in range(45) for c in range(45)]
    rng = np.random.default_rng(7)
    for _ in range(300):
        m = int(rng.integers(1, 401))
        b = int(rng.integers(0, m + 1))
        tables.append((b, m - b))
    b, c = (np.array(side) for side in zip(*tables))
    got = _mcnemar_p(b, c)
    for (one, other), p in zip(tables, got):
        assert p == _compare_paired_p(one, other), (one, other)


@pytest.mark.parametrize("alpha", [0.6, 0.3, 0.05, 0.01, 1e-4])
def test_the_shipped_power_sums_every_table(alpha):
    """At a level of 0.6 two discordant pairs both one way reject, at a p
    of a half, so the first count that rejects can be one past half."""
    from evalaudit.power import _shipped_power

    for n in (6, 7, 14, 24, 25, 26, 40, 61):
        for rate in (0.05, 0.2, 0.3, 0.5, 0.8, 1.0):
            for share in (0.2, 0.5, 0.9, 1.0):
                d = rate * share
                expected = _leading_power(n, rate, d, alpha)
                got = _shipped_power(n, rate, d, alpha)
                assert got == pytest.approx(expected, abs=1e-12), (
                    n, rate, d)


@pytest.mark.parametrize("n, rate, d, figure", [
    (160, 0.2, 0.1, 0.776979), (24, 0.3, 0.3, 0.771192),
    (25, 0.3, 0.3, 0.806512), (14, 0.5, 0.5, 0.788025),
    (7, 0.8, 0.8, 0.576717), (24, 0.31, 0.3, 0.746079),
])
def test_the_shipped_power_at_the_cases_audit_called_large_enough(
    n, rate, d, figure
):
    """Connor's formula reaches 80% at each of these but the 31% one, and
    the shipped test falls short at all but 25 pairs."""
    from evalaudit.power import _shipped_power

    assert _leading_power(n, rate, d, 0.05) == pytest.approx(figure, abs=1e-6)
    assert _shipped_power(n, rate, d, 0.05) == pytest.approx(figure, abs=1e-6)


def test_at_a_difference_equal_to_the_rate_it_is_the_one_way_power():
    from evalaudit.power import _one_way_power as shipped_one_way
    from evalaudit.power import _shipped_power

    for alpha in (0.05, 0.01, 1e-6):
        for rate in (0.05, 0.3, 1.0):
            for n in (5, 25, 220, 1000):
                assert _shipped_power(n, rate, rate, alpha) == \
                    shipped_one_way(n, rate, alpha)


def _whole_range_power(n, rate, difference, alpha):
    """The shipped test's power in the difference's direction, summed over
    every count of discordant pairs from 0 to n. For each count m the
    fewest pairs won by the leader at which the test rejects comes from the
    chi-square quantile, checked a step either side, with the exact
    binomial below 25 pairs written out here."""
    m = np.arange(n + 1)
    first = np.full(n + 1, n + 2)
    for count in range(1, min(n, 24) + 1):
        b = np.arange(count // 2 + 1, count + 1)
        p = np.minimum(2 * stats.binom.cdf(count - b, count, 0.5), 1.0)
        if (p < alpha).any():
            first[count] = b[p < alpha][0]
    big = m[25:]

    def rejects(b):
        p = stats.chi2.sf((2 * b - big - 1.0) ** 2 / big, 1)
        return (2 * b > big) & (b <= big) & (p < alpha)

    guess = np.floor((big + 1 + np.sqrt(big * stats.chi2.isf(alpha, 1))) / 2)
    for step in (-2, -1, 0, 1, 2, 3):
        b = guess + step
        hit = rejects(b) & (first[25:] > big)
        first[25:][hit] = b[hit]
    found = first[25:] <= big
    # The window starts low enough: one pair fewer never rejects.
    assert not (rejects(first[25:] - 1.0) & found).any()
    assert found.any()
    first = np.minimum(first, m + 1)
    q = (rate + difference) / (2 * rate)
    return float(np.sum(stats.binom.pmf(m, n, rate)
                        * stats.binom.sf(first - 1, m, q)))


@pytest.mark.parametrize("n", [2_001, 30_000, 400_000, 1_000_000])
def test_past_the_whole_range_the_sum_leaves_out_nothing_that_counts(n):
    """Above _WHOLE_RANGE pairs only the counts of discordant pairs that
    carry all but 1e-20 of the chance at each end are summed. The terms left
    out are not negative, so the figure can only come out low, and here it
    is within 1e-12 of the sum over every count. So it never calls a short
    eval large enough."""
    from evalaudit.power import _WHOLE_RANGE, _shipped_power

    assert n > _WHOLE_RANGE
    for rate, alpha in ((0.3, 0.05), (0.05, 0.01), (0.8, 0.05), (1.0, 0.05)):
        # About 2.5 standard errors, so the power is well inside (0, 1).
        d = 2.5 * math.sqrt(rate / n)
        whole = _whole_range_power(n, rate, d, alpha)
        got = _shipped_power(n, rate, d, alpha)
        assert got <= whole + 1e-12
        assert got == pytest.approx(whole, abs=1e-12), (n, rate, d)
        assert 0.05 < whole < 0.999


# --------------------------------------------------------------------------
# 0.7.0, round seven. With no rate supplied the summary called the assumed
# 30% "a conservative stand-in" in two places where it is not. Where the
# summary gives the shipped test's power at a difference equal to the rate,
# a lower true rate gives less, so the figure flatters. Where the difference
# it sizes is at or above 30%, a real difference that size needs a rate at
# least that large. And "a lower rate needs fewer pairs" was said beside a
# size at the fewest pairs the shipped test can reject on, which every lower
# rate needs too.
# --------------------------------------------------------------------------

_NOT_A_MEASUREMENT = (
    "The discordance rate was not supplied, so 30% was assumed. It is not a "
    "measurement."
)
_DEPENDS = "Supply the rate your own eval produced, since the figures here " \
    "depend on it."
_DIRECTION = (
    "Supply the rate your own eval produced, since a lower rate needs fewer "
    "pairs and a higher one needs more."
)


@pytest.mark.parametrize("n, alpha", [(19, 0.3), (28, 0.1)])
def test_a_shipped_figure_at_the_assumed_rate_is_not_called_conservative(
    n, alpha
):
    r = detectable_effect(n, alpha=alpha, power=0.95)
    assert _exact_mcnemar_power(n, 0.3, 0.3, alpha) >= 0.95
    text = r.summary()
    assert "its power is" in text
    assert _NOT_A_MEASUREMENT in text
    assert "conservative" not in text


def test_a_size_at_the_assumed_rate_itself_is_not_called_conservative():
    text = min_sample_size(0.3).summary()
    assert f"{_NOT_A_MEASUREMENT} {_DEPENDS}" in text
    assert "conservative" not in text
    assert "a lower rate needs fewer pairs" not in text
    with pytest.raises(ValueError):
        min_sample_size(0.3, discordance_rate=0.29)


def test_a_size_at_the_floor_does_not_say_a_lower_rate_needs_fewer():
    """29 points at 10% power need 6 pairs at 30%, and 6 at every rate from
    29% up to 40%, since 6 is the fewest the shipped test rejects on at 5%."""
    for rate in (0.29, 0.295, 0.3, 0.4):
        assert min_sample_size(0.29, power=0.1, discordance_rate=rate).n == 6
    text = min_sample_size(0.29, power=0.1).summary()
    assert "That is a conservative stand-in" in text
    assert _DEPENDS in text
    assert _DIRECTION not in text


def test_the_usual_assumed_summary_keeps_its_sentences():
    for text in (detectable_effect(500).summary(),
                 min_sample_size(0.05).summary(),
                 detectable_effect(23).summary()):
        assert "That is a conservative stand-in" in text
    assert _DIRECTION in detectable_effect(500).summary()
    assert _DIRECTION in min_sample_size(0.05).summary()


def test_a_lower_rate_needs_fewer_pairs_wherever_the_summary_says_so():
    """Over differences, powers and levels at the assumed rate, wherever the
    summary says a lower rate needs fewer pairs, the size at 30% is above
    the fewest pairs from which the shipped test always rejects, which no
    size goes below. The size at the lowest rate that holds the difference
    is at most the size at 30%, and at a rate of 1 it is at least that.
    Somewhere each is strict."""
    said = strict = 0
    for d in (0.02, 0.05, 0.1, 0.2, 0.25, 0.29, 0.3):
        for power in (2e-3, 0.06, 0.1, 0.31, 0.5, 0.8, 0.95):
            for alpha in (1e-3, 1e-6, 0.05, 0.3):
                if power <= alpha:
                    continue
                r = min_sample_size(d, power=power, alpha=alpha)
                if _DIRECTION not in r.summary():
                    continue
                said += 1
                assert r.n > _fewest_that_reject(alpha), (d, power, alpha)
                low = min_sample_size(d, power=power, alpha=alpha,
                                      discordance_rate=d).n
                high = min_sample_size(d, power=power, alpha=alpha,
                                       discordance_rate=1.0).n
                assert low <= r.n <= high, (d, power, alpha)
                strict += low < r.n < high
    assert said > 50 and strict > 50


# --------------------------------------------------------------------------
# 0.7.0, round eight. The summary read a shipped power up to 1e-9 below the
# target as reaching it, so a test that fell short by less than that was
# given as reaching the power. A power that close is now settled in exact
# arithmetic, so a tie reaches the target and a shortfall of any size does
# not. "A lower rate needs fewer pairs" was printed where every rate the
# difference allows below 30% needs as many pairs. And the smallest
# difference printed at one place beside a reference difference that it
# differs from and prints as.
# --------------------------------------------------------------------------

def _exact_one_way(n, rate, alpha):
    """The shipped test's power with every discordant pair one way, as a
    Fraction. m pairs all one way have the exact p-value 2 ** (1 - m)
    below 25 pairs and the corrected chi-square from 25. The rate is read
    as the decimal it was written as."""
    r = Fraction(repr(rate))
    total = Fraction(0)
    for m in range(1, n + 1):
        if m < 25:
            rejects = Fraction(2, 2 ** m) < Fraction(alpha)
        else:
            rejects = stats.chi2.sf((m - 1.0) ** 2 / m, 1) < alpha
        if rejects:
            total += math.comb(n, m) * r ** m * (1 - r) ** (n - m)
    return total


def test_a_one_way_power_a_hair_under_the_target_does_not_reach_it():
    """29 pairs at a 50% rate and a 1e-4 level. With every discordant pair
    one way the test rejects on 15 or more of them, a chance of exactly a
    half. A target 5e-10 above that is missed, so the summary gives the
    plain cap and no power for the test evalaudit runs."""
    assert _exact_one_way(29, 0.5, 1e-4) == Fraction(1, 2)
    target = 0.5 + 5e-10
    r = detectable_effect(29, alpha=1e-4, power=target, discordance_rate=0.5)
    assert not r.attainable and r.has_difference
    text = r.summary()
    assert "its power is" not in text
    assert _CAP.format(rate="50%", power=_rate(target)) in text
    below = detectable_effect(29, alpha=1e-4, power=0.5 - 5e-10,
                              discordance_rate=0.5)
    assert "its power is 50%." in below.summary()


@pytest.mark.parametrize("d, settings, pairs", [
    (0.299, {}, 24), (0.296, {}, 25), (0.293, {}, 25),
    (0.291, {"power": 0.6}, 17),
])
def test_no_direction_where_no_lower_rate_needs_fewer_pairs(d, settings,
                                                            pairs):
    """Connor's size, rounded up, is the same at the lowest rate the
    difference allows as at 30%, and it does not fall as the rate rises at
    these powers. So no lower rate needs fewer pairs, and the summary says
    only that the figures depend on the rate."""
    alpha = settings.get("alpha", 0.05)
    power = settings.get("power", 0.8)
    floor = _fewest_that_reject(alpha)
    for rate in (d, (d + 0.3) / 2, 0.3):
        size = math.ceil(_connor_size(d, rate, alpha, power))
        assert max(size, floor) == pairs, rate
    r = min_sample_size(d, **settings)
    assert r.n == pairs
    text = r.summary()
    assert _DEPENDS in text
    assert _DIRECTION not in text


def test_the_direction_is_said_exactly_where_a_lower_rate_needs_fewer():
    """At powers of a half or more the size never falls as the rate rises.
    There the summary gives the direction exactly where the lowest rate
    the difference allows needs fewer pairs than 30% and a rate of 1 needs
    more. At lower powers it gives it only where that holds too."""
    said = 0
    for d in np.linspace(0.005, 0.2995, 60):
        d = float(d)
        for power, alpha in ((0.5, 0.05), (0.8, 0.05), (0.95, 0.01),
                             (0.6, 0.3), (0.31, 1e-3), (0.06, 0.05)):
            r = min_sample_size(d, power=power, alpha=alpha)
            low = min_sample_size(d, power=power, alpha=alpha,
                                  discordance_rate=d).n
            high = min_sample_size(d, power=power, alpha=alpha,
                                   discordance_rate=1.0).n
            moves = low < r.n < high
            text = r.summary()
            if _DIRECTION in text:
                said += 1
                assert moves, (d, power, alpha)
            else:
                assert _DEPENDS in text
                if power >= 0.5:
                    assert not moves, (d, power, alpha)
    assert said > 200


def _every_table(n, rate, difference, alpha):
    """The shipped test's power over every table of n pairs, in fractions.
    b pairs go to the leading system and c to the other. The tables that
    reject are the ones compare_paired's p-value puts below the level, with
    the leader ahead. A difference at or above the rate puts every
    discordant pair one way. The rate and the difference are read as the
    decimals they were written as."""
    from evalaudit.power import _mcnemar_p

    r = Fraction(repr(rate))
    d = min(max(Fraction(repr(difference)), Fraction(0)), r)
    lead, lag, rest = (r + d) / 2, (r - d) / 2, 1 - r
    total = Fraction(0)
    for b in range(n + 1):
        for c in range(n + 1 - b):
            if b <= c or float(_mcnemar_p(b, c)) >= alpha:
                continue
            if difference >= rate and c:
                continue
            ways = math.factorial(n) // (
                math.factorial(b) * math.factorial(c)
                * math.factorial(n - b - c))
            total += ways * lead ** b * lag ** c * rest ** (n - b - c)
    return total


def test_the_exact_shipped_power_matches_a_sum_over_every_table():
    """The exact routine against every table, and the float sum against
    the exact routine."""
    from evalaudit.power import _exact_shipped_power, _shipped_power

    checked = 0
    for n in (0, 1, 6, 13, 24, 25, 31):
        for rate in (0.05, 0.3, 0.5, 1.0, 0.1234567):
            for share in (0.0, 0.4, 0.97, 1.0, 1.3):
                for alpha in (0.3, 0.05, 1e-3):
                    d = rate * share
                    exact = _exact_shipped_power(n, rate, d, alpha)
                    assert exact == _every_table(n, rate, d, alpha), (
                        n, rate, share, alpha)
                    float_sum = _shipped_power(n, rate, d, alpha)
                    assert abs(Fraction(float_sum) - exact) < Fraction(
                        1, 10 ** 14)
                    checked += 1
    assert checked == 525


def test_a_power_near_the_target_is_settled_exactly():
    """29 pairs, a 50% rate, a 1e-4 level, every discordant pair one way.
    The exact power is a half. A float figure a hair either side of a
    target of a half reaches it, and a target 5e-10 above does not, even
    where the float figure claims it. Outside the window the float figure
    decides as it stands. A NaN reaches nothing."""
    from evalaudit.power import (_NEAR_THE_TARGET, _exact_shipped_power,
                                 _shipped_reaches)

    assert _NEAR_THE_TARGET == 1e-9
    assert _exact_shipped_power(29, 0.5, 0.5, 1e-4) == Fraction(1, 2)
    for hair in (0.5 - 2.0 ** -54, 0.5, 0.5 + 2.0 ** -53):
        assert _shipped_reaches(29, 0.5, 0.5, 1e-4, 0.5, hair)
    above = 0.5 + 5e-10
    assert not _shipped_reaches(29, 0.5, 0.5, 1e-4, above, above)
    assert not _shipped_reaches(29, 0.5, 0.5, 1e-4, 0.5, 0.5 - 2e-9)
    assert _shipped_reaches(29, 0.5, 0.5, 1e-4, 0.5, 0.5 + 2e-9)
    assert not _shipped_reaches(29, 0.5, 0.5, 1e-4, 0.5, float("nan"))


def test_past_the_exact_limits_the_float_figure_decides_with_no_slack():
    """3,001 pairs is past the limit on pairs. A rate of 5e-324 is 1 over
    2e323, a denominator of 1,075 bits, past the limit on bits for 500
    pairs. There a figure one float under the target falls short and one at
    it reaches."""
    from evalaudit.power import _EXACT_PAIRS, _exact_fits, _shipped_reaches

    assert _EXACT_PAIRS == 3000
    assert _exact_fits(3000, 0.3, 0.05) and not _exact_fits(3001, 0.3, 0.05)
    assert _exact_fits(400, 0.3, 0.1) and not _exact_fits(500, 5e-324, 0.0)
    for n, rate, d in ((3001, 0.3, 0.05), (500, 5e-324, 0.0)):
        target = 0.8
        under = math.nextafter(target, 0.0)
        assert not _shipped_reaches(n, rate, d, 0.05, target, under)
        assert _shipped_reaches(n, rate, d, 0.05, target, target)


def _shown_smallest(text):
    found = re.search(
        r"the smallest difference it could have found is (\S+) points?\.",
        text)
    assert found, text
    return found.group(1)


def _apart(x, y):
    """The fewest places, from one, at which x and y on the points scale
    print apart, rounding half to even and trimming trailing zeros."""
    def at(v, places):
        q = decimal.Decimal(repr(float(v))).scaleb(2).quantize(
            decimal.Decimal(1).scaleb(-places),
            rounding=decimal.ROUND_HALF_EVEN)
        text = format(q, "f")
        return text.rstrip("0").rstrip(".") if "." in text else text
    places = 1
    while at(x, places) == at(y, places):
        places += 1
    return at(x, places)


def test_the_smallest_difference_parts_from_the_reference_it_prints_as():
    """At 30% and the defaults the reference sentence prices 5 points. From
    921 to 958 pairs the smallest difference rounds to 5.0 points without
    being 5 points, and 940 pairs are needed for 5 points. The summary
    printed "the smallest difference it could have found is 5 points"
    beside "To find a 5-point difference you would have needed roughly 940
    comparisons". The smallest difference now prints to the place where it
    parts from 5. Elsewhere it keeps one place."""
    parted = kept = 0
    for n in range(880, 1000):
        r = detectable_effect(n)
        d = _connor_root(n, 0.3, 0.05, 0.8)
        assert r.difference == pytest.approx(d, rel=1e-9, abs=1e-15)
        text = r.summary()
        shown = _shown_smallest(text)
        assert "To find a 5-point difference" in text
        if r.difference != 0.05 and round(r.difference * 100, 1) == 5.0:
            parted += 1
            assert shown == _apart(r.difference, 0.05), n
            assert shown != "5"
        else:
            kept += 1
            assert shown == f"{round(r.difference * 100, 1):g}", n
    assert parted >= 30 and kept > 50
    text = detectable_effect(930).summary()
    assert "the smallest difference it could have found is 5.03 points." \
        in text
    assert "you would have needed roughly 940 comparisons, and this eval " \
        "ran 930." in text


def test_a_smallest_difference_apart_from_the_reference_keeps_one_place():
    assert _shown_smallest(
        detectable_effect(220, discordance_rate=0.3).summary()) == "10.3"
    for n in (100, 500, 2000):
        root = _connor_root(n, 0.3, 0.05, 0.8)
        assert _shown_smallest(detectable_effect(n).summary()) == \
            f"{round(root * 100, 1):g}"


# --------------------------------------------------------------------------
# 0.7.0. compare_independent names a plain winner on 0/1 groups only when
# the score interval clears zero and Fisher's exact test rejects too. An
# independent figure is the interval's, and where it can be summed fast
# enough the summary gives the chance of a plain winner as well.
# --------------------------------------------------------------------------

_PLAIN_RULE = (
    "It names a plain winner only when Fisher's exact test rejects as well, "
    "which happens less often."
)
_NO_PLAIN_FIGURE = (
    " So these figures are the interval's, and a plain winner has somewhat "
    "less power."
)
_ODD_TOTAL = (
    " So these figures are the interval's. The chance of a plain winner is "
    "not worked out here, since an odd total does not split into equal "
    "groups."
)
_LARGE_TOTAL = (
    " So these figures are the interval's. The chance of a plain winner is "
    "not worked out above 10,000 items in each group."
)


def _fisher_fraction_by_hand(k1, n1, k2, n2):
    """Fisher's two-sided p-value, exactly, from integer table counts."""
    passes = k1 + k2
    seen = math.comb(n1, k1) * math.comb(n2, k2)
    total = 0
    for j in range(max(0, passes - n2), min(passes, n1) + 1):
        weight = math.comb(n1, j) * math.comb(n2, passes - j)
        if weight <= seen:
            total += weight
    return Fraction(total, math.comb(n1 + n2, passes))


def _plain_by_hand(high, low, m, alpha):
    """Whether compare_independent names the group with ``high`` passes of
    m a plain winner over the group with ``low``.

    The pooled z p-value is worked out the way compare_independent works
    it out, and Fisher's p-value as an exact fraction against the level as
    written. Both have to be below the level.
    """
    if high <= low:
        return False
    pooled = (high + low) / (2 * m)
    se = math.sqrt(pooled * (1 - pooled) * (1 / m + 1 / m))
    if se == 0:
        return False
    z = (high / m - low / m) / se
    if not 2 * stats.norm.sf(abs(z)) < alpha:
        return False
    return _fisher_fraction_by_hand(high, m, low, m) < Fraction(repr(alpha))


def _plain_power_by_hand(m, low_rate, high_rate, alpha):
    """The chance of a plain winner for the group at ``high_rate``, summed
    over every table two groups of m could produce."""
    counts = np.arange(m + 1)
    high = stats.binom.pmf(counts, m, high_rate)
    low = stats.binom.pmf(counts, m, low_rate)
    return float(sum(
        high[h] * low[k]
        for h in range(m + 1) for k in range(h)
        if _plain_by_hand(h, k, m, alpha)
    ))


@pytest.mark.parametrize("confidence", [0.95, 0.8])
def test_the_plain_winner_rule_is_compare_independents(confidence):
    """Table by table on groups of 1 to 9, the rule above names a winner
    exactly where compare_independent's summary does."""
    from evalaudit import compare_independent

    alpha = round(1 - confidence, 10)
    for m in range(1, 10):
        for high in range(m + 1):
            for low in range(m + 1):
                text = compare_independent(
                    [1] * high + [0] * (m - high), [1] * low + [0] * (m - low),
                    confidence=confidence,
                ).summary()
                named = text.endswith("System A is higher by this measure.")
                assert named == _plain_by_hand(high, low, m, alpha), (
                    m, high, low
                )


def test_min_sample_size_gives_the_chance_of_a_plain_winner():
    """116 items, 58 in each group, for 25 points from a half at 80% power.
    The interval clears zero on 79.9% of samples there, and a plain winner
    comes up on 74.3%."""
    r = min_sample_size(0.25, baseline=0.5, paired=False)
    assert r.n == 116
    by_hand = _plain_power_by_hand(58, 0.5, 0.75, 0.05)
    assert by_hand == pytest.approx(0.7434, abs=5e-5)
    assert r.plain_winner_power == pytest.approx(by_hand, abs=1e-12)
    text = r.summary()
    assert _PLAIN_RULE in text
    assert text.endswith(
        f" Summed over the tables groups of this size could produce, a plain "
        f"winner at that difference comes up {_rate(by_hand)} of the time."
    )


def test_min_sample_size_gives_the_chance_at_a_drop():
    """20 points down from 90% is sized as a drop, since a rise does not
    fit. The plain winner is the group at 90%."""
    r = min_sample_size(0.2, baseline=0.9, paired=False)
    assert r.direction == "drop" and r.n == 124
    by_hand = _plain_power_by_hand(62, 0.7, 0.9, 0.05)
    assert r.plain_winner_power == pytest.approx(by_hand, abs=1e-12)


@pytest.mark.parametrize("n, baseline, way", [
    (116, 0.5, "either"), (200, 0.9, "rise"), (60, 0.3, "drop"),
])
def test_detectable_effect_gives_the_chance_of_a_plain_winner(n, baseline,
                                                              way):
    """At a drop the group at the baseline is the one that leads."""
    r = detectable_effect(n, baseline=baseline, paired=False)
    assert r.direction == way
    if way == "drop":
        low, high = baseline - r.difference, baseline
    else:
        low, high = baseline, baseline + r.difference
    by_hand = _plain_power_by_hand(n // 2, low, high, 0.05)
    assert r.plain_winner_power == pytest.approx(by_hand, abs=1e-12)
    assert by_hand < r.power
    text = r.summary()
    assert _PLAIN_RULE in text
    assert text.endswith(
        f" Summed over the tables these groups could produce, a plain winner "
        f"at the smallest difference above comes up {_rate(by_hand)} of the "
        f"time."
    )


# Changed in 0.7.0. Where the chance is not worked out, a plain winner can
# have more power than the figures, so only the out-of-reach case, where it
# was summed and falls short, still says it has less.
@pytest.mark.parametrize("result, ending", [
    (detectable_effect(101, paired=False), _ODD_TOTAL),
    (detectable_effect(2_000_000, paired=False), _LARGE_TOTAL),
    (detectable_effect(4, baseline=0.95, paired=False), _NO_PLAIN_FIGURE),
    (min_sample_size(0.01, paired=False), _LARGE_TOTAL),
], ids=["odd", "large", "out-of-reach", "large-size"])
def test_without_a_plain_figure_the_summary_says_the_power_is_the_intervals(
    result, ending
):
    """An odd total splits unevenly, and past the size the sum runs to it
    would take too long. Out of reach there is no difference to sum at."""
    assert result.plain_winner_power is None
    text = result.summary()
    assert _PLAIN_RULE in text
    assert text.endswith(ending)


def test_no_independent_summary_calls_the_interval_the_verdict():
    """The summary used to say compare_independent reads its verdict from
    the score interval, which clears zero exactly when the test rejects. A
    plain winner needs Fisher's exact test as well."""
    for r in (detectable_effect(500, paired=False),
              min_sample_size(0.05, paired=False)):
        assert "reads its verdict from" not in r.summary()


def test_the_plain_winner_limit_is_where_the_sum_stops():
    from evalaudit.power import _PLAIN_GROUPS

    inside = detectable_effect(2 * _PLAIN_GROUPS, paired=False)
    outside = detectable_effect(2 * _PLAIN_GROUPS + 2, paired=False)
    assert inside.plain_winner_power is not None
    assert outside.plain_winner_power is None


def _zero_one_scores(k, n):
    return [1] * k + [0] * (n - k)


def test_audit_reads_an_independent_effect_on_a_plain_winner():
    """58 per group against a 50% baseline. The formula reaches 80% power
    at 25 points, and a plain winner comes up 74.3% of the time there. 0.6.0
    called this eval large enough."""
    by_hand = _plain_power_by_hand(58, 0.5, 0.75, 0.05)
    f = _power_finding(
        {"new": _zero_one_scores(35, 58), "old": _zero_one_scores(29, 58)},
        effect_of_interest=0.25, paired=False, seed=0,
    )
    assert f.severity == "critical"
    assert f.title == "This eval had under 80% power for the effect at issue"
    assert (
        f" On the normal approximation the score interval reaches 80% power "
        f"at the effect at issue, and the figures above are that "
        f"approximation's. Summed over the tables this eval could produce, a "
        f"plain winner at the effect comes up {_rate(by_hand)} of the time, "
        f"so this eval falls short of 80%. The size the summary quotes for "
        f"the effect is the interval's as well. Size the next run with room "
        f"above that figure before grading anything."
    ) in f.detail


def test_audit_calls_an_independent_eval_large_enough_on_a_plain_winner():
    by_hand = _plain_power_by_hand(58, 0.5, 0.8, 0.05)
    assert by_hand >= 0.8
    f = _power_finding(
        {"new": _zero_one_scores(35, 58), "old": _zero_one_scores(29, 58)},
        effect_of_interest=0.3, paired=False, seed=0,
    )
    assert (f.severity, f.title) == ("info", _LARGE_ENOUGH)
    # Changed in 0.7.0 with the sentence it looks for, in the test below.
    assert "this check does not work out" not in f.detail


def test_audit_says_when_a_plain_winner_is_not_worked_out():
    from evalaudit.power import _PLAIN_GROUPS

    m = _PLAIN_GROUPS + 1
    # A margin of 0.1 points, whose interval includes zero, so the finding
    # reads the design.
    f = _power_finding(
        {"new": _zero_one_scores(m // 2 + 10, m),
         "old": _zero_one_scores(m // 2, m)},
        effect_of_interest=0.05, paired=False, seed=0,
    )
    assert (f.severity, f.title) == ("info", _LARGE_ENOUGH)
    # Changed in 0.7.0. The verdict is the approximation's, and a plain
    # winner can have more power than that gives, so none is said to have
    # less. 10,001 items in each group against 0% at 90% power give 95.0%.
    assert (
        "The verdict that this eval was large enough is the normal "
        "approximation's, and at this size this check does not work out the "
        "chance of a plain winner."
    ) in f.detail


# --------------------------------------------------------------------------
# 0.7.0. Two boundaries settled exactly. The shipped test under 25 pairs at
# a level equal to one of its p-values, and the chance of a plain winner
# against the target.
# --------------------------------------------------------------------------

def _mcnemar_fraction_by_hand(wins, losses):
    m = wins + losses
    tail = sum(math.comb(m, i) for i in range(min(wins, losses) + 1))
    return min(Fraction(2 * tail, 2 ** m), Fraction(1))


def test_the_first_rejecting_win_is_exact_at_every_attained_level():
    """For each count under 25 and each p-value it can give, the fewest
    wins that reject at a level equal to that p-value. A tie does not
    reject. On 15 pairs with 11 won the float p-value sat one unit in the
    last place under the level, and 11 read as rejecting."""
    from evalaudit.power import _first_rejecting

    levels = 0
    for m in range(1, 25):
        for lost in range(m // 2 + 1):
            alpha = float(_mcnemar_fraction_by_hand(m - lost, lost))
            level = Fraction(repr(alpha))
            if not 0 < alpha < 1:
                continue
            levels += 1
            expected = next(
                (wins for wins in range(m // 2 + 1, m + 1)
                 if _mcnemar_fraction_by_hand(wins, m - wins) < level),
                m + 1,
            )
            assert _first_rejecting(np.array([m]), alpha)[0] == expected, (
                m, lost)
    assert levels > 100


def test_the_power_at_an_attained_level_is_compare_paireds():
    """15 pairs that all differ, at a level equal to the p-value of 11
    against 4. compare_paired rejects from 12 wins up, and so does the
    power."""
    from evalaudit import compare_paired
    from evalaudit.power import _exact_shipped_power, _shipped_power

    alpha = 0.11846923828125
    rejecting = [
        wins for wins in range(8, 16)
        if compare_paired([1] * wins + [0] * (15 - wins),
                          [0] * wins + [1] * (15 - wins),
                          confidence=0.88153076171875).p_value < alpha
    ]
    assert rejecting == [12, 13, 14, 15]
    by_hand = sum(
        Fraction(math.comb(15, wins)) * Fraction(3, 4) ** wins
        * Fraction(1, 4) ** (15 - wins) for wins in rejecting
    )
    assert _exact_shipped_power(15, 1.0, 0.5, alpha) == by_hand
    assert _shipped_power(15, 1.0, 0.5, alpha) == pytest.approx(
        float(by_hand), abs=1e-13)


def _plain_fraction_by_hand(m, low, high, alpha):
    """The chance of a plain winner as an exact fraction, over every table.
    The two rates are fractions."""
    return sum(
        math.comb(m, h) * high ** h * (1 - high) ** (m - h)
        * math.comb(m, k) * low ** k * (1 - low) ** (m - k)
        for h in range(m + 1) for k in range(h)
        if _plain_by_hand(h, k, m, alpha)
    )


@pytest.mark.parametrize("m, baseline, difference, alpha", [
    (4, "0", "0.95", 0.05), (4, "1", "0.9", 0.05), (6, "0.5", "0.5", 0.05),
    (9, "0.3", "0.45", 0.1), (9, "0.9", "0.65", 0.1), (12, "0.25", "0.6", 0.05),
    (25, "0.2", "0.35", 0.05), (7, "0.7", "0.30000000000000004", 0.05),
])
def test_the_exact_plain_chance_is_the_sum_over_every_table(
        m, baseline, difference, alpha):
    from evalaudit._types import _independent_way
    from evalaudit.power import _exact_plain_winner_power, _plain_figure

    base, step = Fraction(baseline), Fraction(difference)
    way = _independent_way(float(baseline), float(difference))
    if way == "drop":
        low, high = base - step, base
    else:
        low, high = base, min(base + step, Fraction(1))
    expected = _plain_fraction_by_hand(m, low, high, alpha)
    got = _exact_plain_winner_power(
        m, float(baseline), float(difference), way, alpha
    )
    assert got == expected
    assert _plain_figure(2 * m, float(baseline), float(difference), way,
                         alpha) == pytest.approx(float(expected), abs=1e-14)


def _small_audit(m, new, effect, target):
    """An independent audit of m items a group. The old system passes none
    and the new one passes ``new``, a margin whose interval holds the effect
    and is not settled, so the finding reads the design."""
    return _power_finding(
        {"new": _zero_one_scores(new, m), "old": _zero_one_scores(0, m)},
        effect_of_interest=effect, paired=False, power=target, seed=0,
    )


@pytest.mark.parametrize("m, new, effect, target", [
    (4, 3, 0.94, 0.78074896), (4, 3, 0.95, 0.81450625),
    (10, 2, 0.5, 0.623046875),
])
def test_a_plain_chance_exactly_on_the_target_reaches_it(m, new, effect,
                                                         target):
    """The chance equals the target as written. The float sum came out a
    hair under it, and the finding was critical."""
    from evalaudit.power import _plain_figure

    exact = _plain_fraction_by_hand(m, Fraction(0), Fraction(repr(effect)),
                                    0.05)
    assert exact == Fraction(repr(target))
    assert _plain_figure(2 * m, 0.0, effect, "rise", 0.05) < target
    f = _small_audit(m, new, effect, target)
    assert (f.severity, f.title) == ("info", _LARGE_ENOUGH)


@pytest.mark.parametrize("m, new, effect, target", [
    (10, 1, 0.38, 0.31768697919840844), (10, 3, 0.56, 0.7592967425808034),
])
def test_a_plain_chance_a_hair_under_the_target_falls_short(m, new, effect,
                                                            target):
    """The float sum reads at or over the target, and the exact chance is
    under it. The finding prints a figure that reads below the target."""
    from evalaudit.power import _plain_figure

    exact = _plain_fraction_by_hand(m, Fraction(0), Fraction(repr(effect)),
                                    0.05)
    assert 0 < Fraction(repr(target)) - exact < Fraction(1, 10 ** 15)
    assert _plain_figure(2 * m, 0.0, effect, "rise", 0.05) >= target
    f = _small_audit(m, new, effect, target)
    assert f.severity == "critical"
    shown, goal = re.search(
        r"a plain winner at the effect comes up ([\d.]+)% of the time, so "
        r"this eval falls short of ([\d.]+)%\.", f.detail
    ).groups()
    assert Fraction(shown) < Fraction(goal)


# --------------------------------------------------------------------------
# 0.7.0. An independent figure is the pooled z test's normal approximation,
# and the approximation can fall short where the test does not. A summary
# said "no difference of any size reaches that power here" with 10 items in
# each group, where the interval clears zero on 82.8% of samples at 50
# points. The summary now says whose limit that is, and audit reads an
# independent effect on the chance of a plain winner in both directions.
# --------------------------------------------------------------------------

def _interval_power_by_hand(m, low_rate, high_rate, alpha):
    """The chance that the score interval clears zero with the group at
    ``high_rate`` ahead, which is the pooled z test rejecting."""
    counts = np.arange(m + 1)
    h, k = np.meshgrid(counts, counts, indexing="ij")
    pooled = (h + k) / (2 * m)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (h - k) / m / np.sqrt(pooled * (1 - pooled) * 2 / m)
        rejects = (h > k) & (2 * stats.norm.sf(np.abs(z)) < alpha)
    weights = np.outer(stats.binom.pmf(counts, m, high_rate),
                       stats.binom.pmf(counts, m, low_rate))
    return float(weights[rejects].sum())


_THE_APPROXIMATION = (
    "The power is for the pooled two-proportion z test, on its normal "
    "approximation, and the test can reject more or less often than that "
    "approximation says."
)


@pytest.mark.parametrize("m, baseline, power, alpha, clears", [
    (10, 0.5, 0.8, 0.05, 0.828), (2, 0.95, 0.8, 0.05, 0.9025),
    (1, 0.0, 0.8, 0.05, 0.0), (10, 0.6, 0.9, 0.05, 0.945),
    (15, 0.4, 0.95, 0.01, 0.966),
])
def test_out_of_reach_is_the_normal_approximations_verdict(
        m, baseline, power, alpha, clears):
    """No change reaches the power on the approximation, or as a plain
    winner. The interval can still reach it. At the largest change it clears
    zero on 82.8% of samples at the first setting and on 90.25%, which is
    0.95 squared, at the second. Each time 80% was asked for."""
    r = detectable_effect(2 * m, baseline=baseline, power=power, alpha=alpha,
                          paired=False)
    assert not r.attainable
    ends = [(baseline, 1.0), (0.0, baseline)]
    interval = max(_interval_power_by_hand(m, *end, alpha) for end in ends)
    assert interval == pytest.approx(clears, abs=5e-4)
    assert max(_plain_power_by_hand(m, *end, alpha) for end in ends) < power
    text = r.summary()
    shown = _rate(power)
    assert (
        f" {shown} power with this many items, so on that approximation no "
        f"difference of any size reaches it here. Summed over the tables "
        f"these groups could produce, a plain winner falls short of {shown} "
        f"at every difference too. {NULL_SAYS_LITTLE}"
    ) in text
    assert ". On the normal approximation " in text
    assert "So no difference of any size" not in text
    assert _THE_APPROXIMATION in text
    assert text.endswith(_NO_PLAIN_FIGURE)


@pytest.mark.parametrize("m, baseline, power, alpha, where, smaller", [
    (16, 0.5, 0.95, 0.05, "a rise or drop of 50 points", "change"),
    (19, 0.5, 0.9, 0.01, "a rise or drop of 50 points", "change"),
    (17, 0.4, 0.95, 0.01, "a rise of 60 points", "rise"),
    (17, 0.6, 0.95, 0.01, "a drop of 60 points", "drop"),
    # Both ways reach it here, and the better one is named.
    (20, 0.48, 0.99, 0.05, "a rise of 52 points", "rise"),
    (20, 0.52, 0.99, 0.05, "a drop of 52 points", "drop"),
])
def test_out_of_reach_says_where_a_plain_winner_reaches_the_power(
        m, baseline, power, alpha, where, smaller):
    """The largest change gives a plain winner its best chance, and there it
    comes up at least as often as was asked for. 0.6.0 said that no
    difference of any size reaches the power, and that a null result says
    little."""
    r = detectable_effect(2 * m, baseline=baseline, power=power, alpha=alpha,
                          paired=False)
    assert not r.attainable and r.plain_winner_power is None
    best = max(_plain_power_by_hand(m, baseline, 1.0, alpha),
               _plain_power_by_hand(m, 0.0, baseline, alpha))
    assert best >= power
    text = r.summary()
    assert (
        f" {_rate(power)} power with this many items, so on that "
        f"approximation no difference of any size reaches it here. Summed "
        f"over the tables these groups could produce, a plain winner does "
        f"better than that. It comes up {_rate(best)} of the time at {where}, "
        f"and less often at any smaller {smaller}."
    ) in text
    assert NULL_SAYS_LITTLE not in text
    assert "falls short" not in text
    # The closing sentence would say a plain winner has less power than the
    # figures here, and it has more.
    assert _NO_PLAIN_FIGURE not in text
    assert text.endswith(_PLAIN_RULE)


def test_a_tie_at_the_largest_change_reaches_the_power():
    """15 items in each group and 50 points. One group passes every item, so
    the chance of a plain winner is a sum of binomial counts over 2 ** 15.
    A target of exactly that is reached, and one float above it is not."""
    chance = Fraction(sum(
        math.comb(15, k) for k in range(15) if _plain_by_hand(15, k, 15, 0.05)
    ), 2 ** 15)
    target = float(chance)
    assert Fraction(repr(target)) == chance
    for power, reached in ((target, True), (math.nextafter(target, 1), False)):
        r = detectable_effect(30, power=power, paired=False)
        assert not r.attainable
        text = r.summary()
        assert ("a plain winner does better than that" in text) == reached
        assert ("a plain winner falls short of" in text) != reached


@pytest.mark.parametrize("n", [21, 4])
def test_out_of_reach_on_an_odd_total_names_the_approximation_alone(n):
    """21 items do not split into equal groups, so the chance of a plain
    winner is not worked out. 4 items do, and it is."""
    r = detectable_effect(n, baseline=0.5, paired=False)
    assert not r.attainable
    text = r.summary()
    assert (
        "On the normal approximation neither reaches 80% power with this "
        "many items, so on that approximation no difference of any size "
        "reaches it here."
    ) in text
    assert ("a plain winner falls short" in text) == (n == 4)
    # Changed in 0.7.0. On an odd total a plain winner can still reach the
    # power, as on 27 items at 90%, so nothing is said on a null result.
    assert (NULL_SAYS_LITTLE in text) == (n == 4)


@pytest.mark.parametrize("m, baseline, power, alpha", [
    (21, 0.3, 0.8, 0.05), (18, 0.4, 0.9, 0.05), (18, 0.6, 0.9, 0.05),
    (100, 0.96, 0.8, 0.05), (60, 0.1, 0.8, 0.05),
])
def test_the_way_out_of_reach_names_the_approximation(m, baseline, power,
                                                      alpha):
    """One way is in reach and the other is not. With 21 items in each group
    a plain winner comes up 80.2% of the time at a 30-point drop from 30%,
    and the summary said no drop reaches 80%."""
    r = detectable_effect(2 * m, baseline=baseline, power=power, alpha=alpha,
                          paired=False)
    assert r.attainable
    way = "rise" if math.isnan(r.rise) else "drop"
    assert math.isnan(getattr(r, way))
    end = (baseline, 1.0) if way == "rise" else (0.0, baseline)
    chance = _plain_power_by_hand(m, *end, alpha)
    text = r.summary()
    assert (
        f" On the normal approximation no {way} reaches {_rate(power)} power "
        f"here, since "
    ) in text
    assert f" No {way} reaches" not in text
    further = (
        f" Summed over the tables these groups could produce, a plain winner "
        f"still comes up {_rate(chance)} of the time at a {way} that large."
    )
    assert (further in text) == (chance >= power)
    assert (m in (21, 18)) == (chance >= power)
    assert _THE_APPROXIMATION in text


def test_no_room_for_a_change_is_not_the_approximations_limit():
    """A drop from 0% cannot happen, whatever the test."""
    text = detectable_effect(100, baseline=0.0, paired=False).summary()
    assert (
        " No drop reaches 80% power here, since a 0% baseline leaves no room "
        "for a drop."
    ) in text


def test_every_independent_summary_names_the_approximation():
    for r in (detectable_effect(116, paired=False),
              detectable_effect(101, paired=False),
              detectable_effect(2_000_000, paired=False),
              min_sample_size(0.25, paired=False),
              min_sample_size(0.01, paired=False)):
        assert _THE_APPROXIMATION in r.summary()
    assert "z test" not in detectable_effect(116).summary()


@pytest.mark.parametrize("changes", [
    {"n": 0}, {"alpha": 0.0}, {"alpha": math.nan}, {"baseline": math.nan},
    {"baseline": 1.5}, {"power": math.nan}, {"n": 21},
])
def test_an_out_of_reach_result_built_by_hand_still_prints(changes):
    """The sum needs equal groups, a level and two rates it can use. A
    result built by hand without them prints the approximation's verdict."""
    r = detectable_effect(20, paired=False)
    text = dataclasses.replace(r, **changes).summary()
    assert "a plain winner falls short" not in text
    assert "a plain winner does better" not in text


# audit. The scores below put a margin beside the design that is not
# settled and that the effect fits inside, so the finding reads the design.

_SHORT_ON_THE_FORMULA = (
    "On the normal approximation the score interval falls short of {power} "
    "power at the effect at issue. Summed over the tables this eval could "
    "produce, a plain winner at the effect comes up {chance} of the time, so "
    "this eval reaches {power}. "
)


@pytest.mark.parametrize("m, new, old, effect, power, alpha", [
    (25, 4, 0, 0.35, 0.8, 0.01), (16, 9, 8, 0.5, 0.95, 0.05),
])
def test_audit_calls_an_eval_large_enough_where_a_plain_winner_reaches_it(
        m, new, old, effect, power, alpha):
    """With 25 items in each group, a 1% level and an effect of 35 points
    from 0%, a plain winner comes up 82.7% of the time. The approximation
    falls short of 80%, and the finding was critical."""
    baseline = old / m
    by_hand = _plain_power_by_hand(m, baseline, baseline + effect, alpha)
    assert _power_independent(m, baseline, effect, alpha) < power <= by_hand
    f = _power_finding(
        {"new": _zero_one_scores(new, m), "old": _zero_one_scores(old, m)},
        effect_of_interest=effect, paired=False, power=power, alpha=alpha,
        confidence=1 - alpha, seed=0,
    )
    assert (f.severity, f.title) == ("info", _LARGE_ENOUGH)
    said = _SHORT_ON_THE_FORMULA.format(power=_rate(power),
                                        chance=_rate(by_hand))
    size = (
        "The size the summary quotes for the effect is that approximation's, "
        "and the items this eval ran were enough. "
    )
    quoted = f"you would have needed roughly {f.result.n_for_reference:,} "
    assert (quoted in f.detail) == f.result.attainable
    assert said + (size if f.result.attainable else "") in f.detail
    assert (size in f.detail) == f.result.attainable
    assert NULL_SAYS_LITTLE not in f.detail


@pytest.mark.parametrize("alpha, power", [
    (0.05, 0.8), (0.05, 0.9), (0.05, 0.4), (0.01, 0.8), (0.1, 0.5),
])
def test_audit_reads_an_independent_effect_on_the_plain_winner_everywhere(
        alpha, power):
    """Large enough exactly where a plain winner comes up as often as was
    asked for, on either side of the approximation's own verdict. Each
    critical finding gives the chance, and it reads below the target."""
    seen = {}
    for m in (4, 7, 12, 16, 21, 25, 30):
        for old in sorted({0, 1, m // 3, m // 2, m}):
            for effect in (0.1, 0.25, 0.3, 0.35, 0.45, 0.6, 0.8):
                baseline = old / m
                if baseline + effect <= 1:
                    ends = (baseline, baseline + effect)
                elif baseline - effect >= 0:
                    ends = (baseline - effect, baseline)
                else:
                    continue
                chance = _plain_power_by_hand(m, *ends, alpha)
                if abs(chance - power) < 1e-9:
                    continue
                f = _power_finding(
                    {"only": _zero_one_scores(old, m)},
                    effect_of_interest=effect, paired=False, power=power,
                    alpha=alpha, seed=0,
                )
                case = (m, old, effect, chance)
                step = effect if ends[0] == baseline else -effect
                formula = _pooled_at(m, baseline, step,
                                     stats.norm.ppf(1 - alpha / 2))
                key = (bool(formula >= power), chance >= power)
                seen[key] = seen.get(key, 0) + 1
                if chance >= power:
                    assert (f.severity, f.title) == ("info", _LARGE_ENOUGH), \
                        case
                    assert ("falls short of" in f.detail) == (
                        "so this eval reaches" in f.detail), case
                else:
                    assert f.severity == "critical", case
                    assert f.title == (
                        f"This eval had under {_rate(power)} power for the "
                        f"effect at issue"), case
                    shown = re.search(
                        r"a plain winner at the effect comes up ([\d.]+)% of "
                        r"the time", f.detail)
                    assert shown, case
                    assert float(shown.group(1)) == pytest.approx(
                        100 * chance, abs=0.051), case
                    assert float(shown.group(1)) < 100 * power, case
    assert seen[(True, True)] > 5 and seen[(False, False)] > 20
    assert seen.get((True, False), 0) + seen.get((False, True), 0) > 0


def test_audit_says_whose_shortfall_it_is_past_the_size_the_sum_runs_to():
    """10,001 items in each group against a baseline of 0%. The effect is 10
    items in 10,001, and a winner is plain from 6 passes against none, which
    comes up 93.3% of the time. The approximation gives 88.6%, so at 90%
    power the shortfall is the approximation's own."""
    from evalaudit.power import _PLAIN_GROUPS

    m = _PLAIN_GROUPS + 1
    effect = 10 / m
    assert not _plain_by_hand(5, 0, m, 0.05) and _plain_by_hand(6, 0, m, 0.05)
    assert stats.binom.sf(5, m, effect) > 0.93
    assert 0.88 < _power_independent(m, 0.0, effect, 0.05) < 0.9
    f = _power_finding(
        {"new": _zero_one_scores(5, m), "old": _zero_one_scores(0, m)},
        effect_of_interest=effect, paired=False, power=0.9, seed=0,
    )
    assert f.severity == "critical"
    assert f.title == (
        "On the normal approximation this eval had under 90% power for the "
        "effect at issue"
    )
    assert (
        " The verdict that this eval had under 90% power is the normal "
        "approximation's, and at this size this check does not work out the "
        "chance of a plain winner."
    ) in f.detail
    assert "a plain winner at the effect comes up" not in f.detail


def test_the_fall_below_a_half_is_the_approximations():
    """Below a power of a half the approximation can rise past the target
    and fall back under it. The chance of a plain winner only grows with the
    difference. With 3 items in each group it is zero at every one, since 3
    passes against none have a Fisher p-value of 1/10."""
    z = stats.norm.ppf(1 - 0.01 / 2)
    assert float(_pooled_at(3, 0.0, 0.99, z)) < 0.2
    assert _plain_power_by_hand(3, 0.0, 1.0, 0.01) == 0.0
    f = _power_finding({"only": [0] * 3}, effect_of_interest=0.99,
                       paired=False, power=0.2, alpha=0.01, seed=0)
    assert f.severity == "critical"
    assert (
        " On this eval it falls back under 20% before the effect at issue. "
        "That fall is the normal approximation's. A plain winner never comes "
        "up less often at a larger difference."
    ) in f.detail


def _against_none_by_hand(m, effect):
    """The chance of a plain winner over a group that passes none of m, at a
    5% level, as an exact fraction. It takes 6 passes, whose Fisher p-value
    is under 1/20, while 5 passes are over it."""
    assert not _plain_by_hand(5, 0, m, 0.05) and _plain_by_hand(6, 0, m, 0.05)
    e = Fraction(repr(effect))
    return 1 - sum(
        math.comb(m, h) * e ** h * (1 - e) ** (m - h) for h in range(6)
    )


def _just_over(m, effects):
    """An effect whose float sum comes out over its exact chance, and that
    sum. As a target it is a hair more than the eval has."""
    from evalaudit.power import _plain_figure

    for effect in effects:
        figure = _plain_figure(2 * m, 0.0, effect, "rise", 0.05)
        if _against_none_by_hand(m, effect) < Fraction(repr(figure)):
            return effect, figure
    raise AssertionError("no float sum over its exact chance")


@pytest.mark.parametrize("m, exact_decides", [
    (26, True), (100, True), (750, True), (751, False),
])
def test_a_near_tie_is_settled_exactly_up_to_750_items_a_group(m,
                                                               exact_decides):
    """At a target a hair over the exact chance the eval falls short, and
    the float sum reads as reaching it. The exact sum settles that up to 750
    items in each group. Above that the float sum decides, as the docstring
    says, so the eval reads as large enough."""
    from evalaudit.power import _EXACT_PLAIN_GROUPS, _plain_reaches

    assert _EXACT_PLAIN_GROUPS == 750
    effects = [round(k / (20 * m), 6) for k in range(80, 200)]
    effect, target = _just_over(m, effects)
    exact = _against_none_by_hand(m, effect)
    assert 0 < Fraction(repr(target)) - exact < Fraction(1, 10 ** 13)
    assert _plain_reaches(m, 0.0, effect, "rise", 0.05, target,
                          target) is not exact_decides
    f = _small_audit(m, 1, effect, target)
    assert f.severity == ("critical" if exact_decides else "info")


@pytest.mark.parametrize("n, baseline, power, alpha", [
    (50, 0.0, 0.8, 0.01), (42, 0.3, 0.8, 0.05), (101, 0.5, 0.8, 0.05),
    (40_000, 0.5, 0.9, 0.05),
])
def test_the_smallest_independent_difference_is_the_approximations(
        n, baseline, power, alpha):
    """The summary said a smaller difference has a chance below 80%. With 25
    items in each group and a 1% level the smallest difference from 0% is
    36.1 points, and at 35 points a plain winner comes up 82.7% of the
    time. The bound holds on the approximation alone."""
    r = detectable_effect(n, baseline=baseline, power=power, alpha=alpha,
                          paired=False)
    if n == 50:
        assert r.difference > 0.36
        assert _plain_power_by_hand(25, 0.0, 0.35, alpha) > 0.82
    text = r.summary()
    assert (
        f" That figure is the normal approximation's. A smaller difference "
        f"could still reach significance here, with a chance below "
        f"{_rate(power)} on that approximation."
    ) in text
    assert f"with a chance below {_rate(power)}. " not in text


@pytest.mark.parametrize("m, old, effect, power, quoted", [
    (40, 20, 0.15, 0.8, True), (10, 5, 0.25, 0.8, False),
    (10_001, 0, 10 / 10_001, 0.9, True),
])
def test_the_next_independent_run_needs_room_above_the_size(
        m, old, effect, power, quoted):
    """The size for the effect is the approximation's. An eval sized off it
    gives a plain winner less often than was asked for, and this check would
    find that eval short as well. 340 items are quoted for 15 points from a
    half, and a plain winner comes up 77.8% of the time on them."""
    f = _power_finding(
        {"only": _zero_one_scores(old, m)}, effect_of_interest=effect,
        paired=False, power=power, seed=0,
    )
    assert f.severity == "critical"
    size = f.result.n_for_reference
    if m == 40:
        assert size == 340
        chance = _plain_power_by_hand(170, 0.5, 0.65, 0.05)
        assert chance == pytest.approx(0.778, abs=5e-4)
        again = _power_finding(
            {"only": _zero_one_scores(85, 170)}, effect_of_interest=effect,
            paired=False, power=power, seed=0,
        )
        assert again.severity == "critical"
    assert f.result.attainable == quoted
    which = "The size the summary quotes for the effect is" if quoted else (
        f"would take roughly {size:,} items. That size is"
    )
    assert (
        f" {which} the normal approximation's. A plain winner can need more "
        f"items, so size the next run with room above it before grading "
        f"anything."
    ) in f.detail
    assert "off that figure" not in f.detail


@pytest.mark.parametrize("m, old, effect", [(100, 50, 0.25), (60, 0, 0.3)])
def test_an_eval_both_reckonings_find_large_enough_has_no_shortfall(
        m, old, effect):
    """The sentence on the approximation falling short belongs only where it
    does. Here it reaches 80% and so does a plain winner."""
    p = old / m
    assert _interval_power_by_hand(m, p, p + effect, 0.05) > 0.8
    assert _plain_power_by_hand(m, p, p + effect, 0.05) > 0.8
    f = _power_finding(
        {"new": _zero_one_scores(old, m), "old": _zero_one_scores(old, m)},
        effect_of_interest=effect, paired=False, seed=0,
    )
    assert f.result.rise <= effect
    assert (f.severity, f.title) == ("info", _LARGE_ENOUGH)
    assert "falls short of" not in f.detail
    assert "were enough" not in f.detail


def _shipped_mcnemar_by_hand(n, rate, effect, alpha):
    """The chance that McNemar's test rejects for the system ahead, exact
    below 25 changed items and the corrected chi-square from there, summed
    over every table n pairs could produce."""
    total = 0.0
    for changed in range(1, n + 1):
        wins = np.arange(changed + 1)
        if changed < 25:
            p = np.minimum(1.0, 2.0 * stats.binom.cdf(
                np.minimum(wins, changed - wins), changed, 0.5))
        else:
            gap = np.maximum(np.abs(2 * wins - changed) - 1, 0)
            p = stats.chi2.sf(gap ** 2 / changed, 1)
        ahead = (p < alpha) & (2 * wins > changed)
        chances = stats.binom.pmf(wins, changed, (1 + effect / rate) / 2)
        total += stats.binom.pmf(changed, n, rate) * chances[ahead].sum()
    return total


@pytest.mark.parametrize("n, rate, power, chance", [
    (39, 0.3, 0.9, 0.910), (51, 1.0, 0.8, 0.801), (9, 1.0, 0.8, 0.802),
])
def test_a_smaller_paired_difference_can_reach_the_power(
        n, rate, power, chance):
    """The summary said a smaller difference has a chance below 90%. On 39
    pairs at a 30% rate the smallest difference is 26.97 points, and the
    test evalaudit runs has 91.0% power a hair under it. So away from the
    settings the study measured the bound is the approximation's."""
    r = detectable_effect(n, discordance_rate=rate, power=power)
    below = r.difference * (1 - 1e-6)
    exact = _shipped_mcnemar_by_hand(n, rate, below, 0.05)
    assert exact == pytest.approx(chance, abs=6e-4)
    assert exact > power
    text = r.summary()
    assert (
        f" A smaller difference could still reach significance here, with a "
        f"chance below {_rate(power)} on the normal approximation. "
    ) in text
    assert "slightly worse" not in text


@pytest.mark.parametrize("n, rate", [(12, 0.9), (100, 0.2), (400, 0.3)])
def test_a_smaller_paired_difference_falls_short_where_it_was_measured(
        n, rate):
    """At 80% power and a 5% level the test falls short of the approximation
    at every setting the study looked at, so the bound holds for the test."""
    r = detectable_effect(n, discordance_rate=rate)
    exact = _shipped_mcnemar_by_hand(n, rate, r.difference, 0.05)
    assert exact < 0.8
    text = r.summary()
    assert "The true reach is slightly worse." in text
    assert (
        " A smaller difference could still reach significance here, with a "
        "chance below 80%. "
    ) in text


# --------------------------------------------------------------------------
# 0.7.0. Advice and figures that ran past what the shipped rules give. The
# next paired run was sized off a figure this check then calls too small. An
# odd total or a very large one was said to give a plain winner less power
# than the figures. The approximation was not named beside the other way.
# --------------------------------------------------------------------------

def _split_pairs(n, wins, losses):
    """0/1 scores on n shared items, one system alone right on ``wins`` and
    the other alone right on ``losses``. The rest agree, half of them 1."""
    both = (n - wins - losses) // 2
    none = n - wins - losses - both
    return {
        "new": [1] * wins + [0] * losses + [1] * both + [0] * none,
        "old": [0] * wins + [1] * losses + [1] * both + [0] * none,
    }


_ROOM_FOR_PAIRS = (
    " comes from the normal approximation. The test evalaudit runs can need "
    "more pairs, so size the next run with room above it before grading "
    "anything."
)


def test_the_next_paired_run_needs_room_above_the_size():
    """200 pairs with 60 discordant and an effect of 5 points. The summary
    quotes 940 pairs. The test evalaudit runs has 78.4% power on them, so an
    eval of that size gets the critical finding as well, and the advice must
    not be to size the next run off that figure."""
    f = _power_finding(_split_pairs(200, 31, 29), effect_of_interest=0.05,
                       paired=True, seed=0)
    assert f.severity == "critical"
    assert math.ceil(_connor_size(0.05, 0.3)) == 940
    assert f.result.n_for_reference == 940
    assert "you would have needed roughly 940 comparisons" in f.detail
    assert f.detail.endswith(
        " The size the summary quotes for the effect" + _ROOM_FOR_PAIRS
    )
    assert "off that figure" not in f.detail

    power = _shipped_mcnemar_by_hand(940, 0.3, 0.05, 0.05)
    assert power == pytest.approx(0.78414, abs=5e-6)
    again = _power_finding(_split_pairs(940, 153, 129),
                           effect_of_interest=0.05, paired=True, seed=0)
    assert again.severity == "critical"
    assert "the test evalaudit runs has 78.4% power there" in again.detail
    assert "Size the next run with room above that figure" in again.detail


def test_a_paired_size_given_by_the_finding_itself_asks_for_room_too():
    """10 pairs at a supplied rate of 30% have nothing in reach, so the
    summary quotes no size and the finding gives it."""
    f = _power_finding({"only": [1, 0] * 5}, effect_of_interest=0.2,
                       paired=True, discordance_rate=0.3)
    size = math.ceil(_connor_size(0.2, 0.3))
    assert (f.severity, f.result.attainable) == ("critical", False)
    assert f.result.n_for_reference == size
    assert _shipped_mcnemar_by_hand(size, 0.3, 0.2, 0.05) < 0.8
    assert f.detail.endswith(
        f" Finding an effect of 20 points at 80% power would take roughly "
        f"{size} paired comparisons. That size" + _ROOM_FOR_PAIRS
    )


def test_advice_that_names_min_sample_size_asks_for_room_as_well():
    """The effect is above the rate, so no figure is quoted and the advice
    names min_sample_size. Its size at a rate of 40% for 20 points leaves
    the shipped test short too."""
    size = min_sample_size(0.2, discordance_rate=0.4).n
    assert _shipped_mcnemar_by_hand(size, 0.4, 0.2, 0.05) < 0.8
    measured = _power_finding(_split_pairs(20, 2, 1), effect_of_interest=0.2,
                              paired=True, seed=0)
    assert measured.severity == "critical"
    assert measured.result.discordance_rate == 0.15
    assert measured.detail.endswith(
        " Size the next run with room above the size min_sample_size gives "
        "at the rate you expect before grading anything."
    )


@pytest.mark.parametrize("mde, rate, power, chance", [
    (0.05, 0.3, 0.8, 0.784), (0.2, 0.4, 0.8, 0.761), (0.197, 0.2, 0.9, 0.937),
])
def test_a_paired_size_says_the_shipped_test_can_miss_the_power(
        mde, rate, power, chance):
    """The size is Connor's. The test evalaudit runs has 78.4% power on the
    940 pairs quoted for 5 points at 80%, and 93.7% on the 50 quoted for
    19.7 points at 90%. The summary gave the size with nothing on that."""
    r = min_sample_size(mde, discordance_rate=rate, power=power)
    assert r.n >= 12
    exact = _shipped_mcnemar_by_hand(r.n, rate, mde, 0.05)
    assert exact == pytest.approx(chance, abs=6e-4)
    text = r.summary()
    assert (
        f" This size comes from the normal approximation. The test evalaudit "
        f"runs can have more or less than {_rate(power)} power with this many "
        f"pairs, so leave room above that size. "
    ) in text
    assert "With this few pairs" not in text
    small = min_sample_size(0.9, discordance_rate=0.9).summary()
    assert "leave room above" not in small and "With this few pairs" in small


def test_the_size_of_an_independent_eval_keeps_its_own_words():
    assert "leave room above" not in min_sample_size(
        0.05, paired=False).summary()


def _uneven_plain_power(n1, n2, rate1, rate2, confidence):
    """The chance that compare_independent names the first group the winner,
    read from its own summary on every table of the two sizes."""
    from evalaudit import compare_independent

    total = 0.0
    for h in range(n1 + 1):
        for k in range(n2 + 1):
            if h * n2 <= k * n1:
                continue
            text = compare_independent(
                _zero_one_scores(h, n1), _zero_one_scores(k, n2),
                confidence=confidence,
            ).summary()
            if text.endswith("System A is higher by this measure."):
                total += (stats.binom.pmf(h, n1, rate1)
                          * stats.binom.pmf(k, n2, rate2))
    return total


def test_an_odd_total_out_of_reach_makes_no_claim_on_a_plain_winner():
    """27 items at 90% power. The approximation puts every difference out of
    reach, and a plain winner comes up at least 91.0% of the time at 50
    points, whichever group leads. The summary said a plain winner has less
    power than the figures, and that a null result says little."""
    for sizes, chance in (((13, 14), 0.910), ((14, 13), 0.954)):
        assert _uneven_plain_power(*sizes, 1.0, 0.5, 0.95) == pytest.approx(
            chance, abs=6e-4)
    r = detectable_effect(27, power=0.9, paired=False)
    assert not r.attainable
    text = r.summary()
    assert (
        "On the normal approximation neither reaches 90% power with this "
        "many items, so on that approximation no difference of any size "
        "reaches it here. The power is for the pooled two-proportion z test"
    ) in text
    assert NULL_SAYS_LITTLE not in text
    assert "less power" not in text
    assert text.endswith(_ODD_TOTAL)


@pytest.mark.parametrize("n, baseline, power, alpha", [
    (101, 0.5, 0.8, 0.05), (27, 0.5, 0.5, 0.05), (33, 0.0, 0.9, 0.05),
])
def test_an_odd_total_in_reach_makes_no_claim_on_a_plain_winner(
        n, baseline, power, alpha):
    r = detectable_effect(n, baseline=baseline, power=power, alpha=alpha,
                          paired=False)
    assert r.attainable and r.plain_winner_power is None
    text = r.summary()
    assert text.endswith(_ODD_TOTAL)
    assert "less power" not in text


def test_a_plain_winner_can_beat_the_figure_on_an_odd_total_in_reach():
    """One such setting, so the sentence that it has less power is false."""
    r = detectable_effect(33, baseline=0.0, power=0.9, paired=False)
    assert r.direction == "rise"
    for sizes in ((16, 17), (17, 16)):
        assert _uneven_plain_power(*sizes, r.difference, 0.0, 0.95) > 0.9


def test_a_very_large_total_makes_no_claim_on_a_plain_winner():
    """10,001 items in each group against a baseline of 0%, at 90% power.
    A winner is plain from 6 passes against none. That comes up 95.0% of
    the time at the smallest difference, and the summary said it had
    somewhat less power than 90%."""
    m = 10_001
    assert not _plain_by_hand(5, 0, m, 0.05) and _plain_by_hand(6, 0, m, 0.05)
    r = detectable_effect(2 * m, baseline=0.0, power=0.9, paired=False)
    assert stats.binom.sf(5, m, r.difference) == pytest.approx(0.95, abs=1e-3)
    size = min_sample_size(0.0005, baseline=0.0, power=0.9, paired=False)
    assert size.n > 2 * m
    assert stats.binom.sf(5, size.n // 2, 0.0005) > 0.9
    for result in (r, size):
        assert result.plain_winner_power is None
        text = result.summary()
        assert text.endswith(_LARGE_TOTAL)
        assert "less power" not in text


@pytest.mark.parametrize("n, alpha", [(15, 1e-4), (22, 1e-6)])
def test_a_null_says_little_only_where_the_shipped_test_falls_short(n, alpha):
    """At a rate of 1 every pair goes one way at 100 points, and the test
    evalaudit runs then rejects every time. The approximation finds nothing
    in reach on this many pairs. At a rate of 30% the test falls short at
    every difference as well, and the sentence stays."""
    assert _smallest_p(n) < alpha
    sure = detectable_effect(n, alpha=alpha, discordance_rate=1.0)
    assert math.isnan(sure.difference)
    text = sure.summary()
    assert _on_the_approximation(n, alpha) in text
    assert NULL_SAYS_LITTLE not in text
    # Every pair would have to be discordant and one way, or nearly.
    assert _exact_mcnemar_power(n, 0.3, 0.3, alpha) < 0.8
    short = detectable_effect(n, alpha=alpha, discordance_rate=0.3).summary()
    assert _on_the_approximation(n, alpha) + " " + NULL_SAYS_LITTLE in short


def test_a_drop_can_have_more_power_where_the_approximation_says_less():
    """8 items in each group for 40 points from 60% at 50% power. Over the
    tables the interval clears zero on 44.7% of samples at the drop and on
    40.6% at the rise, and a plain winner comes up on 23.9% and 17.4%."""
    assert min_sample_size(0.4, baseline=0.6, power=0.5, paired=False).n == 16
    for by_hand, rise, drop in (
        (_interval_power_by_hand, 0.406, 0.447),
        (_plain_power_by_hand, 0.174, 0.239),
    ):
        assert by_hand(8, 0.6, 1.0, 0.05) == pytest.approx(rise, abs=6e-4)
        assert by_hand(8, 0.2, 0.6, 0.05) == pytest.approx(drop, abs=6e-4)


@pytest.mark.parametrize("mde, baseline, power, word, why", [
    (0.4, 0.6, 0.5, "less", "nearer 50% vary more"),
    (0.4, 0.4, 0.5, "more", "further from 50% vary less"),
    (0.05, 0.7, 0.8, "less", "nearer 50% vary more"),
    (0.05, 0.3, 0.8, "more", "further from 50% vary less"),
])
def test_the_other_way_is_compared_on_the_approximation(mde, baseline, power,
                                                        word, why):
    r = min_sample_size(mde, baseline=baseline, power=power, paired=False)
    assert r.direction == "rise"
    z = stats.norm.ppf(1 - 0.05 / 2)
    drop, rise = (float(_pooled_at(r.n // 2, baseline, change, z))
                  for change in (-mde, mde))
    assert drop < rise if word == "less" else drop > rise
    assert (
        f" On the normal approximation a drop of the same size would have "
        f"{word} power, since pass rates {why}."
    ) in r.summary()


@pytest.mark.parametrize("baseline", [0.499, 0.501])
def test_the_other_way_is_left_out_where_the_approximation_reverses(baseline):
    """Near a power equal to the level the approximation can rank the two
    ways against the reason given. One item in each group, 49.9 points and a
    1% level give 1.560% and 1.560%, apart in the third figure."""
    r = min_sample_size(0.499, baseline=baseline, power=0.013, alpha=0.01,
                        paired=False)
    assert (r.n, r.direction) == (2, "rise")
    z = stats.norm.ppf(1 - 0.01 / 2)
    rise = float(_pooled_at(1, baseline, 0.499, z))
    drop = float(_pooled_at(1, baseline, -0.499, z))
    assert (drop > rise) == (baseline > 0.5)
    assert "drop of the same size" not in r.summary()


def _floats_around(exact):
    """The largest float whose decimal is at or under a fraction, and the
    next float up."""
    under = float(exact)
    while Fraction(repr(under)) > exact:
        under = math.nextafter(under, 0)
    while Fraction(repr(math.nextafter(under, 1))) <= exact:
        under = math.nextafter(under, 1)
    return under, math.nextafter(under, 1)


def _sure_leader_by_hand(m, baseline, alpha):
    """The chance of a plain winner over a group at the baseline as written,
    when the leading group passes every item. An exact fraction."""
    p = Fraction(repr(baseline))
    return sum(
        math.comb(m, k) * p ** k * (1 - p) ** (m - k)
        for k in range(m) if _plain_by_hand(m, k, m, alpha)
    )


@pytest.mark.parametrize("m, baseline, alpha", [
    (20, 0.8, 0.01), (40, 0.8, 0.4), (20, 0.9, 0.2), (10, 0.7, 0.1),
    (30, 0.6, 0.05), (20, 0.35, 0.01),
])
def test_the_largest_rise_is_read_as_the_whole_of_what_is_left(m, baseline,
                                                               alpha):
    """1 - 0.8 is 0.19999999999999996 in floats, so the exact sum put the
    leading group at a hair under 100%. A chance that ties the target then
    read as short of it."""
    from evalaudit.power import _plain_at_the_limit

    exact = _sure_leader_by_hand(m, baseline, alpha)
    for target, reached in zip(_floats_around(exact), (True, False)):
        assert (Fraction(repr(target)) <= exact) == reached
        chance, got = _plain_at_the_limit(2 * m, baseline, "rise", alpha,
                                          target)
        assert chance == pytest.approx(float(exact), abs=1e-13)
        assert got == reached


@pytest.mark.parametrize("new", [15, 16, 17])
def test_audit_reads_a_tie_at_the_largest_rise_as_reached(new):
    """20 items in each group, a baseline of 80%, 20 points and a 1% level.
    The target is the largest float at or under the exact chance, and the
    finding was critical. One float higher the eval falls short."""
    exact = _sure_leader_by_hand(20, 0.8, 0.01)
    assert float(exact) == pytest.approx(0.0866925, abs=1e-7)
    for target, reached in zip(_floats_around(exact), (True, False)):
        f = _power_finding(
            {"new": _zero_one_scores(new, 20),
             "old": _zero_one_scores(16, 20)},
            effect_of_interest=0.2, paired=False, power=target, alpha=0.01,
            confidence=0.99, seed=0,
        )
        assert (f.severity == "info") == reached
        assert (f.title == _LARGE_ENOUGH) == reached


def test_the_summary_gives_a_tie_at_the_largest_rise():
    power = 0.9920578627251851
    assert Fraction(repr(power)) <= _sure_leader_by_hand(40, 0.8, 0.4)
    text = detectable_effect(80, baseline=0.8, power=power, alpha=0.4,
                             paired=False).summary()
    assert (
        " a plain winner still comes up 99.2% of the time at a rise that "
        "large."
    ) in text


def test_audit_makes_no_claim_on_a_plain_winner_it_did_not_work_out():
    """10,001 items in each group, a baseline of 0% and the smallest
    difference at 90% power. The eval is large enough on the approximation.
    The finding said a plain winner has somewhat less power, and it comes up
    95.0% of the time there."""
    m = 10_001
    effect = detectable_effect(2 * m, baseline=0.0, power=0.9,
                               paired=False).difference
    assert stats.binom.sf(5, m, effect) == pytest.approx(0.95, abs=1e-3)
    f = _power_finding(
        {"only": _zero_one_scores(0, m)}, effect_of_interest=effect,
        paired=False, power=0.9, seed=0,
    )
    assert (f.severity, f.title) == ("info", _LARGE_ENOUGH)
    assert "less power" not in f.detail
    assert (
        "The verdict that this eval was large enough is the normal "
        "approximation's, and at this size this check does not work out the "
        "chance of a plain winner."
    ) in f.detail


def test_the_caution_on_a_paired_size_changes_at_a_dozen_pairs():
    """57 points at a 60% rate come out at 12 pairs, and 60 points at 11 or
    fewer. Each size gets one caution."""
    dozen = min_sample_size(0.57, discordance_rate=0.6)
    fewer = min_sample_size(0.6, discordance_rate=0.6)
    assert dozen.n == math.ceil(_connor_size(0.57, 0.6)) == 12
    assert fewer.n < 12
    assert "leave room above that size" in dozen.summary()
    assert "With this few pairs" not in dozen.summary()
    assert "leave room above that size" not in fewer.summary()
    assert "With this few pairs" in fewer.summary()


@pytest.mark.parametrize("n, worked_out", [
    (12_000, True), (20_000, True), (20_002, False),
])
def test_the_chance_of_a_plain_winner_is_given_up_to_10_000_a_group(
        n, worked_out):
    r = detectable_effect(n, baseline=0.0, power=0.9, paired=False)
    assert (r.plain_winner_power is not None) == worked_out
    text = r.summary()
    assert text.endswith(_LARGE_TOTAL) != worked_out
    # A winner over a group that passes none is plain from 6 passes.
    chance = stats.binom.sf(5, n // 2, r.difference)
    assert text.endswith(
        f" at the smallest difference above comes up {_rate(chance)} of the "
        f"time."
    ) == worked_out
