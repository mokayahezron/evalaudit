"""Independent references for the comparison methods in evalaudit.compare.

Every reference value in this file comes from outside the function under
test. scipy and statsmodels give the McNemar p-values. A constrained maximum
likelihood fitted with scipy.optimize gives the nuisance rates behind both
score intervals. Enumerating every bootstrap resample gives the exact
bootstrap p-value. The production code only ever sits on one side of a
comparison.

Three things are pinned here.

McNemar against Tango (EA-015). compare_paired reports a p-value from
McNemar's test, exact below 25 discordant pairs and continuity corrected at
25 or more. Its interval is Tango's score interval, which at a difference of
zero is the uncorrected McNemar statistic. The two procedures are both
valid, and near the boundary they disagree about zero. The sweep below
measures how often, so the disagreement is documented in one place.

The score intervals against a brute-force fit (EA-019). The constrained
rates come from closed forms, a cubic for two independent groups and a
quadratic for paired data. Here they are checked against a direct numerical
maximisation of the constrained likelihood. At each reported bound the
score statistic, computed from that fit, has to equal the critical value.

The bootstrap p-value against exact enumeration (EA-018). For three to six
items every resample can be listed, so the bootstrap p-value the
definition describes can be computed without Monte Carlo error. The
production value at a large n_boot has to land within the binomial Monte
Carlo band around it.
"""

import itertools

import numpy as np
import pytest
from scipy import optimize, special, stats
from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar

from evalaudit import compare_independent, compare_paired
from evalaudit.compare import (
    _EXACT_BELOW,
    _bootstrap_p,
    _constrained_rates,
    _tango_score,
)


def _table(n_a_only, n_b_only, n):
    """0/1 scores with the given discordant counts.

    The concordant items split evenly between both-pass and both-fail.
    McNemar and Tango ignore them except through n.
    """
    k = n - n_a_only - n_b_only
    both = k // 2
    a = [1] * n_a_only + [0] * n_b_only + [1] * both + [0] * (k - both)
    b = [0] * n_a_only + [1] * n_b_only + [1] * both + [0] * (k - both)
    return np.array(a), np.array(b)


def _sm_p(n_a_only, n_b_only, *, exact, correction=True):
    """statsmodels McNemar on the 2x2 table. Concordant cells do not enter."""
    table = [[0, n_a_only], [n_b_only, 0]]
    return float(sm_mcnemar(table, exact=exact, correction=correction).pvalue)


def _uncorrected_score_z(n_a_only, n_b_only):
    """(b - c) / sqrt(b + c), the McNemar statistic without the correction."""
    return (n_a_only - n_b_only) / np.sqrt(n_a_only + n_b_only)


# --------------------------------------------------------------------------
# Brute-force constrained maximum likelihood, test-only
#
# The likelihoods are concave in the one free rate, so a bounded scalar
# maximiser finds the global maximum. On a smooth maximum it locates the
# argument to about the square root of machine precision, roughly 1e-8,
# which is why the comparisons below allow 1e-6 and no more.
# --------------------------------------------------------------------------

_FIT_TOL = 1e-6


def _maximise(nll, lo, hi):
    res = optimize.minimize_scalar(
        nll, bounds=(lo, hi), method="bounded", options={"xatol": 1e-13}
    )
    return float(res.x)


def _independent_nll(x1, n1, x2, n2, delta):
    def nll(q1):
        q2 = q1 - delta
        return -(
            special.xlogy(x1, q1)
            + special.xlogy(n1 - x1, 1.0 - q1)
            + special.xlogy(x2, q2)
            + special.xlogy(n2 - x2, 1.0 - q2)
        )

    return nll


def _independent_mle(x1, n1, x2, n2, delta):
    """Rates (q1, q2) maximising the binomial likelihood with q1 - q2 = delta."""
    nll = _independent_nll(x1, n1, x2, n2, delta)
    q1 = _maximise(nll, max(0.0, delta), min(1.0, 1.0 + delta))
    return q1, q1 - delta


def _independent_score(x1, n1, x2, n2, delta):
    """Mee's score statistic, from the definition and the brute-force fit."""
    q1, q2 = _independent_mle(x1, n1, x2, n2, delta)
    var = q1 * (1 - q1) / n1 + q2 * (1 - q2) / n2
    return (x1 / n1 - x2 / n2 - delta) / np.sqrt(var)


def _paired_nll(b, c, n, delta):
    # q is the B-only rate, q + delta the A-only rate, the rest concordant.
    def nll(q):
        return -(
            special.xlogy(b, q + delta)
            + special.xlogy(c, q)
            + special.xlogy(n - b - c, 1.0 - 2.0 * q - delta)
        )

    return nll


def _paired_nuisance(b, c, n, delta):
    """B-only rate maximising the multinomial likelihood at difference delta."""
    return _maximise(
        _paired_nll(b, c, n, delta), max(0.0, -delta), (1.0 - delta) / 2.0
    )


def _paired_score(b, c, n, delta):
    """Tango's score statistic, from the definition and the brute-force fit.

    Under the hypothesis the A-only and B-only rates are q + delta and q, so
    (b - c) / n has variance (2q + delta - delta^2) / n.
    """
    q = _paired_nuisance(b, c, n, delta)
    return (b - c - n * delta) / np.sqrt(n * (2.0 * q + delta - delta**2))


# --------------------------------------------------------------------------
# EA-015. McNemar's p-value and Tango's interval are different procedures
# --------------------------------------------------------------------------

def test_the_reported_table_against_scipy_and_statsmodels():
    """n=200, 39 pairs for A and 23 for B.

    62 discordant pairs is past the exact cutoff, so the package reports the
    continuity-corrected chi-square. That p is above 0.05. The uncorrected
    statistic, which is what the Tango interval inverts at zero, is below
    0.05, so the interval clears zero.
    """
    b, c, n = 39, 23, 200
    r = compare_paired(*_table(b, c, n))

    corrected = _sm_p(b, c, exact=False, correction=True)
    uncorrected = _sm_p(b, c, exact=False, correction=False)
    exact = stats.binomtest(b, b + c, 0.5).pvalue

    assert r.method == "mcnemar" and r.n_discordant == 62
    assert r.p_value == pytest.approx(corrected, rel=1e-12)
    assert r.p_value == pytest.approx(0.056780, abs=5e-7)
    assert exact == pytest.approx(0.055897, abs=5e-7)
    assert uncorrected == pytest.approx(0.042153, abs=5e-7)

    z = _uncorrected_score_z(b, c)
    assert z == pytest.approx(2.032002, abs=5e-7)
    assert 2 * stats.norm.sf(z) == pytest.approx(uncorrected, rel=1e-12)

    # The interval the summary prints, 0.3% to 15.7%.
    assert round(r.ci_low * 100, 1) == 0.3
    assert round(r.ci_high * 100, 1) == 15.7
    assert r.p_value > 0.05 and not r.crosses_zero


@pytest.mark.parametrize("n", [4, 10, 20, 40, 100, 400])
def test_exact_p_of_one_eighth_beside_an_interval_clear_of_zero(n):
    """Four pairs for A and none for B.

    The exact binomial gives 2 * 0.5^4 = 0.125 whatever n is. The
    uncorrected statistic is 4 / sqrt(4) = 2, past 1.96, so Tango's interval
    excludes zero at every n.
    """
    r = compare_paired(*_table(4, 0, n))
    assert r.p_value == stats.binomtest(4, 4, 0.5).pvalue == 0.125
    assert r.p_value == _sm_p(4, 0, exact=True)
    assert _uncorrected_score_z(4, 0) == 2.0 > stats.norm.ppf(0.975)
    assert r.ci_low > 0
    assert not r.crosses_zero


@pytest.mark.parametrize(
    "b, c", [(17, 7), (7, 17), (12, 12), (24, 0), (18, 7), (7, 18), (25, 0)]
)
def test_mcnemar_is_exact_below_25_discordant_pairs_and_corrected_from_25(b, c):
    r = compare_paired(*_table(b, c, 100))
    if b + c < _EXACT_BELOW:
        expected = stats.binomtest(b, b + c, 0.5).pvalue
        assert r.p_value == pytest.approx(_sm_p(b, c, exact=True), rel=1e-12)
    else:
        expected = _sm_p(b, c, exact=False, correction=True)
    assert _EXACT_BELOW == 25
    assert r.p_value == pytest.approx(expected, rel=1e-12)


def test_the_threshold_changes_the_answer():
    """Guards the branch. At 25 pairs the exact and corrected p differ."""
    r = compare_paired(*_table(18, 7, 100))
    assert r.p_value != pytest.approx(
        stats.binomtest(18, 25, 0.5).pvalue, rel=1e-6
    )


def _sweep(confidence):
    """Every split of 0 to 40 pairs each way, at three sizes of eval."""
    alpha = 1 - confidence
    rows = []
    for n in (40, 100, 400):
        for b in range(41):
            for c in range(41):
                if b + c > n:
                    continue
                r = compare_paired(*_table(b, c, n), confidence=confidence)
                if b + c == 0:
                    uncorrected_rejects = False
                else:
                    uncorrected_rejects = (
                        _sm_p(b, c, exact=False, correction=False) < alpha
                    )
                rows.append(
                    (n, b, c, r.p_value, not r.crosses_zero, uncorrected_rejects)
                )
    return rows


@pytest.mark.parametrize("confidence", [0.90, 0.95, 0.99])
def test_the_interval_clears_zero_exactly_when_uncorrected_mcnemar_rejects(
    confidence,
):
    """Tango's statistic at zero is (b - c) / sqrt(b + c).

    So the interval excludes zero on exactly the tables where the
    uncorrected McNemar test, computed here by statsmodels, rejects at
    1 - confidence.
    """
    mismatched = [
        (n, b, c) for n, b, c, _, excludes, rejects in _sweep(confidence)
        if excludes != rejects
    ]
    assert mismatched == []


@pytest.mark.parametrize("confidence", [0.90, 0.95, 0.99])
def test_interval_and_p_value_disagreement_is_measured(confidence):
    """How often the reported p-value and the interval disagree about zero.

    The direction is always the same. The interval clears zero and the
    exact or continuity-corrected p-value does not reach 1 - confidence.
    The reverse never happens, since both reported tests are more
    conservative than the uncorrected statistic the interval inverts.

    The disagreement depends only on the discordant counts, so it is one or
    two splits for each total. At 95% it is 0 and 4, 0 and 5, 1 and 7, and
    so on up to 24 and 40 in this sweep.
    """
    alpha = 1 - confidence
    rows = _sweep(confidence)

    interval_only = [
        (n, b, c, p) for n, b, c, p, excludes, _ in rows
        if excludes and not p < alpha
    ]
    test_only = [
        (n, b, c, p) for n, b, c, p, excludes, _ in rows
        if p < alpha and not excludes
    ]
    assert test_only == []
    assert interval_only, "the sweep should reach the boundary"

    # Predicted without the package. The interval side is the uncorrected
    # statsmodels test. The p-value side is scipy's exact binomial below 25
    # pairs and the corrected statsmodels chi-square from 25.
    predicted = []
    for n, b, c, _, _, rejects in rows:
        if not rejects:
            continue
        m = b + c
        if m < _EXACT_BELOW:
            p = stats.binomtest(b, m, 0.5).pvalue
        else:
            p = _sm_p(b, c, exact=False, correction=True)
        if not p < alpha:
            predicted.append((n, b, c))
    assert [(n, b, c) for n, b, c, _ in interval_only] == predicted

    # Measured on this sweep of 4,223 tables. Tables that disagree, distinct
    # splits among them, and the largest p-value beside a clear interval.
    pairs = sorted({(min(b, c), max(b, c)) for _, b, c, _ in interval_only})
    worst = max(p for *_, p in interval_only)
    measured = {
        0.90: (162, 31, 0.25),
        0.95: (156, 30, 0.125),
        0.99: (134, 26, 0.0164),
    }[confidence]
    assert len(rows) == 4223
    assert (len(interval_only), len(pairs), round(worst, 4)) == measured


def test_disagreement_rate_over_every_split_up_to_100_pairs():
    """The figure the compare_paired docstring quotes.

    Over all 5,150 splits of 1 to 100 discordant pairs, the 95% interval
    clears zero on 3,836. On 100 of those the reported p-value is 0.05 or
    more. The procedures here are scipy's exact binomial below 25 pairs,
    statsmodels' corrected chi-square from 25, and the statsmodels
    uncorrected test for the interval side, which the sweep above shows is
    the same decision as the interval.
    """
    splits = excludes = disagree = 0
    for m in range(1, 101):
        for b in range(m + 1):
            c = m - b
            splits += 1
            if not _sm_p(b, c, exact=False, correction=False) < 0.05:
                continue
            excludes += 1
            if m < _EXACT_BELOW:
                p = stats.binomtest(b, m, 0.5).pvalue
            else:
                p = _sm_p(b, c, exact=False, correction=True)
            disagree += not p < 0.05
    assert (splits, excludes, disagree) == (5150, 3836, 100)

    doc = " ".join(compare_paired.__doc__.split())
    assert "Over all 5,150 splits of 1 to 100 discordant pairs" in doc
    assert "cleared zero on 3,836" in doc
    assert "0.05 or more on 100 of those" in doc


@pytest.mark.parametrize("confidence", [0.90, 0.95, 0.99])
def test_independent_score_interval_agrees_with_the_pooled_z_test(confidence):
    """PowerResult.summary says this, so it is checked against statsmodels.

    On two independent groups of 0/1 scores the score interval clears zero
    exactly when the pooled two-proportion z test rejects at 1 - confidence.
    Every table with groups of 5, 12 and 30 items is checked.
    """
    from statsmodels.stats.proportion import proportions_ztest

    alpha = 1 - confidence
    mismatched = []
    for n1, n2 in [(5, 5), (5, 12), (12, 30), (30, 30)]:
        for x1 in range(n1 + 1):
            for x2 in range(n2 + 1):
                x = np.array([1] * x1 + [0] * (n1 - x1))
                y = np.array([1] * x2 + [0] * (n2 - x2))
                r = compare_independent(
                    x, y, method="score", confidence=confidence
                )
                if x1 + x2 in (0, n1 + n2):
                    rejects = False
                else:
                    _, p = proportions_ztest([x1, x2], [n1, n2])
                    rejects = p < alpha
                if (not r.crosses_zero) != rejects:
                    mismatched.append((x1, n1, x2, n2))
    assert mismatched == []


def test_compare_paired_docstring_says_the_verdict_reads_the_interval():
    doc = " ".join(compare_paired.__doc__.split())
    assert "The verdict in ``summary()`` reads the interval." in doc
    assert "The ``p_value`` comes from a different procedure" in doc
    assert "can disagree" in doc
    assert "Tango's score interval" in doc


def test_the_22_11_90_table_contains_zero():
    """A comment in test_compare said this interval cleared zero by 0.003.

    The lower bound is -0.00299, so the interval contains zero, which is
    what that test asserts.
    """
    r = compare_paired(*_table(22, 11, 90), method="mcnemar")
    assert r.ci_low == pytest.approx(-0.002988, abs=5e-6)
    assert r.crosses_zero
    assert r.p_value == pytest.approx(
        _sm_p(22, 11, exact=False, correction=True), rel=1e-12
    )


# --------------------------------------------------------------------------
# EA-019. The score intervals against a brute-force constrained fit
# --------------------------------------------------------------------------

_INDEPENDENT_TABLES = [
    # x1, n1, x2, n2
    (0, 10, 0, 10),     # both 0/n
    (10, 10, 10, 10),   # both n/n
    (0, 10, 10, 10),    # opposite edges
    (10, 10, 0, 12),
    (0, 7, 3, 9),       # one 0/n cell, unequal sizes
    (5, 5, 2, 8),       # one n/n cell, unequal sizes
    (6, 12, 6, 12),     # equal proportions
    (15, 30, 5, 10),    # equal proportions, unequal sizes
    (1, 3, 2, 4),       # tiny
    (2, 5, 1, 2),
    (40, 50, 25, 50),
    (130, 200, 30, 60),
    (7, 400, 1, 25),    # very unequal sizes
]

_DELTAS = [-0.9, -0.5, -0.2, -0.05, 0.0, 0.05, 0.2, 0.5, 0.9]


@pytest.mark.parametrize("x1, n1, x2, n2", _INDEPENDENT_TABLES)
@pytest.mark.parametrize("delta", _DELTAS)
def test_constrained_rates_are_the_constrained_maximum_likelihood(
    x1, n1, x2, n2, delta
):
    """Farrington and Manning's closed form against scipy.optimize."""
    got_q1, got_q2 = _constrained_rates(x1 / n1, n1, x2 / n2, n2, delta)
    ref_q1, ref_q2 = _independent_mle(x1, n1, x2, n2, delta)

    assert got_q1 - got_q2 == pytest.approx(delta, abs=1e-12)
    assert got_q1 == pytest.approx(ref_q1, abs=_FIT_TOL)
    assert got_q2 == pytest.approx(ref_q2, abs=_FIT_TOL)

    # The closed form has to be at least as likely as what the optimiser
    # found. A rate off the maximum loses likelihood quadratically, so
    # anything other than the true maximiser fails this.
    nll = _independent_nll(x1, n1, x2, n2, delta)
    assert nll(got_q1) <= nll(ref_q1) + 1e-9


def test_constrained_rates_at_zero_are_the_pooled_rate():
    """At delta=0 the root is the pooled rate, which is the z test's."""
    for x1, n1, x2, n2 in _INDEPENDENT_TABLES:
        q1, q2 = _constrained_rates(x1 / n1, n1, x2 / n2, n2, 0.0)
        pooled = (x1 + x2) / (n1 + n2)
        assert q1 == pytest.approx(pooled, abs=1e-12)
        assert q2 == pytest.approx(pooled, abs=1e-12)


_PAIRED_TABLES = [
    # b (A only), c (B only), n
    (0, 0, 30),
    (4, 0, 20),
    (0, 4, 20),
    (20, 0, 20),        # every pair discordant, all one way
    (10, 10, 20),       # every pair discordant, balanced
    (3, 3, 50),         # equal rates
    (39, 23, 200),
    (13, 1, 60),
    (22, 11, 90),
    (1, 0, 3),          # tiny
    (2, 5, 9),
    (30, 5, 100),
]


@pytest.mark.parametrize("b, c, n", _PAIRED_TABLES)
@pytest.mark.parametrize("delta", _DELTAS)
def test_tango_score_matches_a_brute_force_nuisance_fit(b, c, n, delta):
    """Tango's quadratic nuisance estimate, checked through the statistic.

    _tango_score does not expose its nuisance rate, so the statistic built
    from it is compared with the statistic built from the brute-force fit.
    A wrong nuisance rate changes the variance and so the statistic.
    """
    got = _tango_score(b, c, n, delta)
    ref = _paired_score(b, c, n, delta)
    assert got == pytest.approx(ref, rel=_FIT_TOL, abs=1e-9)


@pytest.mark.parametrize("b, c, n", _PAIRED_TABLES)
def test_tango_score_at_zero_is_uncorrected_mcnemar(b, c, n):
    if b + c == 0:
        assert _tango_score(b, c, n, 0.0) == 0.0
    else:
        assert _tango_score(b, c, n, 0.0) == pytest.approx(
            _uncorrected_score_z(b, c), rel=1e-12
        )


def _check_bounds(score, d_hat, lo, hi, z):
    """At each interior bound the statistic is the critical value.

    Just inside the bound the data do not reject, and just outside they do.
    A bound at -1 or 1 means nothing on that side is rejected, so the
    statistic just inside the edge has to fall short of the critical value.
    """
    if lo > -1.0:
        assert score(lo) == pytest.approx(z, rel=_FIT_TOL)
        step = 1e-4 * (d_hat - lo)
        assert score(lo + step) < z < score(lo - 1e-4)
    else:
        assert score(-1.0 + 1e-7) <= z
    if hi < 1.0:
        assert score(hi) == pytest.approx(-z, rel=_FIT_TOL)
        step = 1e-4 * (hi - d_hat)
        assert score(hi - step) > -z > score(hi + 1e-4)
    else:
        assert score(1.0 - 1e-7) >= -z


@pytest.mark.parametrize("b, c, n", _PAIRED_TABLES)
@pytest.mark.parametrize("confidence", [0.80, 0.95, 0.99])
def test_tango_bounds_are_where_the_score_reaches_the_critical_value(
    b, c, n, confidence
):
    r = compare_paired(*_table(b, c, n), method="mcnemar", confidence=confidence)
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    _check_bounds(
        lambda d: _paired_score(b, c, n, d), (b - c) / n, r.ci_low, r.ci_high, z
    )


@pytest.mark.parametrize("x1, n1, x2, n2", _INDEPENDENT_TABLES)
@pytest.mark.parametrize("confidence", [0.80, 0.95, 0.99])
def test_mee_bounds_are_where_the_score_reaches_the_critical_value(
    x1, n1, x2, n2, confidence
):
    x = np.array([1] * x1 + [0] * (n1 - x1))
    y = np.array([1] * x2 + [0] * (n2 - x2))
    r = compare_independent(x, y, method="score", confidence=confidence)
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    _check_bounds(
        lambda d: _independent_score(x1, n1, x2, n2, d),
        x1 / n1 - x2 / n2,
        r.ci_low,
        r.ci_high,
        z,
    )


# --------------------------------------------------------------------------
# EA-018. The bootstrap p-value against exact enumeration
#
# _bootstrap_p takes the resampled estimates, not centred on anything, and
# reads the null value 0 off them. It counts the share at or below zero and
# the share at or above zero, so a resample landing exactly on zero counts
# for both sides. It doubles the smaller share for a two-sided p, caps it at
# 1, and floors it at 1 / n_boot, the smallest share a finite number of
# resamples can show. That is the p-value at which the percentile interval
# would just touch zero.
# --------------------------------------------------------------------------

def _all_resample_sums(d):
    """Sum of every one of the n^n equally likely ordered resamples."""
    d = np.asarray(d)
    idx = np.array(list(itertools.product(range(d.size), repeat=d.size)))
    return d[idx].sum(axis=1)


def _exact_tails(d):
    """P(resample mean <= 0) and P(resample mean >= 0), counted exactly.

    The differences are whole numbers, so every sum is exact and a resample
    lands on zero exactly when it should.
    """
    sums = _all_resample_sums(d)
    return float(np.mean(sums <= 0)), float(np.mean(sums >= 0))


def _exact_bootstrap_p(d):
    low, high = _exact_tails(d)
    return min(2 * min(low, high), 1.0)


# Six items each, 46,656 resamples. Until 0.7.0 most of these cases had 3
# to 5 items. compare_paired now refuses a paired interval on fewer than 6
# items that differ at 95%, since no test of the difference can reject
# there, so every case carries 6.
_BOOT_CASES = [
    [-1, 2, 3, 1, -2, 4],
    [-1, 3, 4, 5, -2, 1],
    [-4, 1, 1, 2, 3, -1],
    [-3, -1, 2, 5, 1, 2],
    [3, -1, -2, -4, -5, 1],  # the smaller tail is the upper one
    [2, -1, 3, -6, 4, 1],
]


@pytest.mark.parametrize("d", _BOOT_CASES, ids=str)
def test_bootstrap_p_matches_exact_enumeration(d):
    n_boot = 200_000
    low, high = _exact_tails(d)
    tail = min(low, high)
    exact = _exact_bootstrap_p(d)
    # Monte Carlo standard error of the doubled tail share.
    se = 2 * np.sqrt(tail * (1 - tail) / n_boot)
    # The case has to leave room to tell the tails apart and to be far from
    # the cap, or min() and the cap bias the estimate.
    assert abs(high - low) > 20 * se / 2
    assert exact < 1 - 10 * se

    r = compare_paired(d, [0] * len(d), method="bootstrap", n_boot=n_boot, seed=7)
    assert abs(r.p_value - exact) < 5 * se, (
        f"bootstrap p {r.p_value:.5f}, exact {exact:.5f}, se {se:.5f}"
    )


def test_bootstrap_p_two_groups_matches_exact_enumeration():
    """4 items a side, 256 x 256 equally likely resamples. Until 0.7.0 this
    used 3 a side, which compare_independent now refuses at 95%, since only
    20 ways exist to split 6 items into two groups of 3."""
    x = np.array([0, 3, 5, 4])
    y = np.array([1, 2, -1, 3])
    sums_x = _all_resample_sums(x)
    sums_y = _all_resample_sums(y)
    diff = sums_x[:, None] - sums_y[None, :]
    low, high = float(np.mean(diff <= 0)), float(np.mean(diff >= 0))
    exact = min(2 * min(low, high), 1.0)
    n_boot = 200_000
    tail = min(low, high)
    se = 2 * np.sqrt(tail * (1 - tail) / n_boot)
    assert abs(high - low) > 10 * se and exact < 1 - 10 * se

    r = compare_independent(x, y, method="bootstrap", n_boot=n_boot, seed=3)
    assert abs(r.p_value - exact) < 5 * se


def test_bootstrap_p_counts_a_resample_on_zero_for_both_tails():
    """2 of 10 at or below zero, 9 of 10 at or above. p is 2 x 0.2."""
    boot = np.array([-1.0, 0.0] + [1.0] * 8)
    assert _bootstrap_p(boot) == pytest.approx(0.4, abs=1e-15)


def test_bootstrap_p_is_capped_at_one():
    assert _bootstrap_p(np.array([-2.0, -1.0, 0.0, 1.0, 2.0])) == 1.0


def test_bootstrap_p_is_floored_at_one_resample():
    boot = np.linspace(0.1, 1.0, 400)
    assert _bootstrap_p(boot) == 1 / 400
    assert _bootstrap_p(-boot) == 1 / 400


@pytest.mark.parametrize("d", _BOOT_CASES, ids=str)
def test_bootstrap_p_is_symmetric_in_sign(d):
    """Flipping every difference flips every resample, and p stays put."""
    d = np.asarray(d, dtype=float)
    zeros = np.zeros_like(d)
    up = compare_paired(d, zeros, method="bootstrap", n_boot=5000, seed=11)
    down = compare_paired(-d, zeros, method="bootstrap", n_boot=5000, seed=11)
    assert up.p_value == down.p_value
    assert up.difference == -down.difference
    assert (up.ci_low, up.ci_high) == pytest.approx((-down.ci_high, -down.ci_low))


def test_bootstrap_p_with_no_effect_is_one():
    """Differences symmetric about zero.

    Exactly, each tail holds 0.537 of the resamples, so the doubled share is
    past 1 and the cap applies. At 20,000 resamples the shares are within
    0.01 of that, far from 0.5. Six items, since five or fewer are refused
    now.
    """
    d = [-3, -2, -1, 1, 2, 3]
    low, high = _exact_tails(d)
    assert low == high and 0.53 < low < 0.54
    r = compare_paired(d, [0] * 6, method="bootstrap", n_boot=20_000, seed=5)
    assert r.p_value == 1.0


@pytest.mark.parametrize("sign", [1, -1])
def test_bootstrap_p_with_every_difference_one_way_is_the_floor(sign):
    """No resample reaches zero, so the share is 0 and the floor applies.
    Six items, since five or fewer are refused now."""
    d = [sign * v for v in (1, 2, 3, 5, 7, 11)]
    assert min(_exact_tails(d)) == 0.0
    r = compare_paired(d, [0] * 6, method="bootstrap", n_boot=4000, seed=2)
    assert r.p_value == 1 / 4000


# --------------------------------------------------------------------------
# The small-sample minimums (AUD-C6, INP-03). A paired interval is refused
# below the fewest items that differ at which some sign-flip test of the
# difference can reject, and an independent bootstrap below the fewest
# items at which some permutation test can. Both floors are found here by
# listing every sign pattern or every split, in exact fractions.
# --------------------------------------------------------------------------

from fractions import Fraction  # noqa: E402
from functools import lru_cache  # noqa: E402

from evalaudit import InsufficientDataError  # noqa: E402


def _sign_flip_floor(m):
    """The smallest two-sided p a sign-flip test of the mean can give on m
    items that differ, from all 2^m sign patterns of 1, 2, ..., m."""
    d = np.arange(1, m + 1)
    signs = np.array(list(itertools.product((1, -1), repeat=m)))
    totals = np.abs((signs * d).sum(axis=1))
    return Fraction(int(np.sum(totals >= d.sum())), 2**m)


@lru_cache(maxsize=None)
def _permutation_floor(na, nb):
    """The smallest two-sided p a permutation test of the difference in
    means can give on groups of na and nb, from every split of na + nb
    distinct values. The top na against the rest is the most extreme."""
    pooled = np.arange(na + nb)
    # Compare na * nb times the difference in means, which is a whole number.
    def gap(mask):
        return nb * pooled[mask].sum() - na * pooled[~mask].sum()

    top = np.zeros(na + nb, dtype=bool)
    top[nb:] = True
    observed = abs(gap(top))
    hits = total = 0
    for chosen in itertools.combinations(range(na + nb), na):
        mask = np.zeros(na + nb, dtype=bool)
        mask[list(chosen)] = True
        total += 1
        hits += int(abs(gap(mask)) >= observed)
    return Fraction(hits, total)


#
# Changed in 0.7.0 after the second review. A test rejects when its p-value
# is below 1 - confidence, the rule summary() uses, so a floor equal to the
# level does not count. That moves the paired minimum at 50% and 75% and
# refuses groups of 3 and 3 at 90%.

@pytest.mark.parametrize("confidence", [0.5, 0.75, 0.8, 0.9, 0.95, 0.975, 0.99, 0.995])
def test_the_paired_minimum_is_the_first_count_a_sign_flip_test_rejects_at(confidence):
    alpha = 1 - Fraction(repr(confidence))
    need = next(m for m in range(1, 12) if _sign_flip_floor(m) < alpha)
    assert _sign_flip_floor(need) == Fraction(2, 2**need)
    short = np.arange(1, need, dtype=float) / 10
    enough = np.arange(1, need + 1, dtype=float) / 10
    methods = ["bootstrap"] + (["wilcoxon"] if need - 1 >= 3 else [])
    for method in methods:
        with pytest.raises(InsufficientDataError) as refused:
            compare_paired(short, np.zeros(short.size), method=method,
                           confidence=confidence, n_boot=200, seed=0)
        if short.size >= 2:
            assert f"at least {need} items" in str(refused.value)
        r = compare_paired(enough, np.zeros(need), method=method,
                           confidence=confidence, n_boot=200, seed=0)
        assert r.n == need
    if need - 1 >= 3:
        # scipy's exact signed-rank p on the short sample is the floor, and
        # it does not reach the level.
        exact = stats.wilcoxon(short, method="exact").pvalue
        assert exact == pytest.approx(float(_sign_flip_floor(need - 1)), rel=1e-12)
        assert exact >= float(alpha)


@pytest.mark.parametrize("confidence", [0.9, 0.95, 0.99])
def test_the_independent_minimum_is_the_first_split_a_permutation_test_rejects_at(
    confidence
):
    alpha = 1 - Fraction(repr(confidence))
    for na in range(2, 6):
        for nb in range(2, 12):
            floor = _permutation_floor(min(na, nb), max(na, nb))
            assert floor == Fraction(2, int(special.comb(na + nb, na, exact=True)))
            a = np.arange(na) + 100.0
            b = np.arange(nb) * 1.0
            if floor < alpha:
                compare_independent(a, b, method="bootstrap", n_boot=200,
                                    seed=0, confidence=confidence)
            else:
                with pytest.raises(InsufficientDataError, match=f"got {na} and {nb}"):
                    compare_independent(a, b, method="bootstrap", n_boot=200,
                                        seed=0, confidence=confidence)


# --------------------------------------------------------------------------
# The resampling distribution itself, worked out exactly in whole numbers.
# The bootstrap on the same scores in another unit has to land on it. In
# tenths the p-value used to miss the resamples that tie at zero.
# --------------------------------------------------------------------------

def _distribution_of_the_sum(values):
    """The chance of each sum of len(values) draws with replacement.

    Repeated convolution in exact fractions, with no resampling."""
    n = len(values)
    one = {}
    for value in values:
        one[int(value)] = one.get(int(value), Fraction(0)) + Fraction(1, n)
    total = {0: Fraction(1)}
    for _ in range(n):
        wider = {}
        for s, p in total.items():
            for v, q in one.items():
                wider[s + v] = wider.get(s + v, Fraction(0)) + p * q
        total = wider
    return total


def _quantile(distribution, share):
    """The smallest value whose cumulative chance reaches ``share``."""
    reached = Fraction(0)
    for value in sorted(distribution):
        reached += distribution[value]
        if reached >= share:
            return value
    raise AssertionError("the chances must add to 1")


def _tails(distribution):
    low = sum(p for v, p in distribution.items() if v <= 0)
    high = sum(p for v, p in distribution.items() if v >= 0)
    return low, high


@pytest.mark.parametrize("unit", [1, 10, 3, 7], ids=lambda u: f"over-{u}")
def test_the_paired_bootstrap_matches_the_exact_resampling_distribution(unit):
    a = np.array([5, 8, 8, 5, 7, 8, 5, 2, 6, 8])
    b = np.array([4, 7, 7, 5, 6, 7, 6, 3, 5, 7])
    exact = _distribution_of_the_sum(a - b)
    assert sum(exact.values()) == 1
    low, high = _tails(exact)
    tail = float(min(low, high))
    # 2.2% of resamples fall below zero and 2.7% on it, so the 2.5% point is
    # zero itself, and leaving out the ties would halve the p-value.
    assert 0.02 < float(low - exact[0]) < 0.023
    assert 0.026 < float(exact[0]) < 0.028
    assert _quantile(exact, Fraction(1, 40)) == 0
    top = _quantile(exact, Fraction(39, 40))

    n_boot = 200_000
    se = 2 * np.sqrt(tail * (1 - tail) / n_boot)
    r = compare_paired(a / unit, b / unit, method="bootstrap", n_boot=n_boot,
                       seed=13)
    assert abs(r.p_value - 2 * tail) < 5 * se
    assert r.ci_low == 0.0
    assert r.ci_high == pytest.approx(top / (10 * unit), rel=1e-12)


@pytest.mark.parametrize("unit", [1, 10, 3, 7], ids=lambda u: f"over-{u}")
def test_the_independent_bootstrap_matches_the_exact_resampling_distribution(unit):
    """Groups of 6 and 9. A difference of means is zero when 9 times one sum
    equals 6 times the other, which whole numbers decide exactly."""
    a = np.array([3, 5, 4, 5, 3, 4])
    b = np.array([3, 4, 2, 4, 3, 5, 2, 3, 4])
    difference = {}
    for s, p in _distribution_of_the_sum(a).items():
        for t, q in _distribution_of_the_sum(b).items():
            key = 9 * s - 6 * t
            difference[key] = difference.get(key, Fraction(0)) + p * q
    low, high = _tails(difference)
    tail = float(min(low, high))
    assert float(difference[0]) > 0.015, "ties at zero must matter here"

    n_boot = 200_000
    se = 2 * np.sqrt(tail * (1 - tail) / n_boot)
    r = compare_independent(a / unit, b / unit, method="bootstrap",
                            n_boot=n_boot, seed=13)
    assert abs(r.p_value - 2 * tail) < 5 * se
