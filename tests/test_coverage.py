"""Coverage of intervals that had no coverage test, and exact coverage where
it can be computed.

Two kinds of test live here.

Exact tests list every dataset a design can produce and weight each by its
probability, so the coverage they compute has no Monte Carlo error. Each
also checks the package against the method's definition as an inverted
test, written here without the package. A wrong bound on any dataset with
positive probability changes the coverage, so an interval built at 98.5%
instead of 95% fails these with certainty.

Simulation tests draw R datasets from a fixed seed. Each docstring states
the band and where it comes from. The convention is a false-alarm rate of
0.001, two-sided. That is the chance a correct implementation, run on a
fresh seed, would land outside the band. When the true coverage of a
correct implementation is known exactly, the band is the binomial
quantiles at that coverage. When it is only estimated, from
``examples/coverage_validation_study.py`` on independent seeds, the band
is that estimate plus or minus 3.29 standard errors of the difference
between two independent estimates, sqrt(c (1 - c) / R + se_study ** 2).
3.29 is the normal quantile for 0.0005 in each tail. Power is reported
against a shift of the true coverage by 1.5 and 3 points either way.

Seeds were fixed before the first run.
"""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, special, stats

from evalaudit import (
    cohens_kappa,
    compare_independent,
    length_bias,
    position_bias,
    rater_agreement,
    score_ci,
)

Z95 = stats.norm.ppf(0.975)
FALSE_ALARM = 0.001
Z_BAND = stats.norm.isf(FALSE_ALARM / 2)   # 3.2905


def binomial_band(trials, rate):
    """Rates a correct implementation with known coverage ``rate`` lands
    outside with probability at most FALSE_ALARM."""
    low = stats.binom.ppf(FALSE_ALARM / 2, trials, rate) / trials
    high = stats.binom.isf(FALSE_ALARM / 2, trials, rate) / trials
    return low, high


def estimated_band(trials, rate, study_se):
    """Band around a coverage estimated by the validation study."""
    se = math.sqrt(rate * (1 - rate) / trials + study_se ** 2)
    return rate - Z_BAND * se, rate + Z_BAND * se


# --------------------------------------------------------------------------
# Exact coverage
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "p, n, coverage",
    [(0.5, 50, 0.9351), (0.9, 50, 0.9703), (0.3, 200, 0.9466)],
)
def test_wilson_exact_coverage(p, n, coverage):
    """Exact coverage of score_ci's Wilson interval at the three settings
    of the simulation test in test_scores.py.

    Every count k from 0 to n is scored and weighted by its binomial
    probability, so there is no Monte Carlo error. The reference is the
    Wilson interval's definition. It holds p exactly when the score
    statistic |k - n p| / sqrt(n p (1 - p)) is at most z. That gives the
    same yes or no for every k. The exact coverages are 0.9351, 0.9703 and
    0.9466. The swing around 0.95 comes from Wilson's discreteness, which
    is a property of the method. The simulation test in test_scores.py now
    uses a band built around each of these figures.
    """
    k = np.arange(n + 1)
    pmf = stats.binom.pmf(k, n, p)
    package = np.array([
        score_ci([1] * j + [0] * (n - j), method="wilson").ci_low <= p
        <= score_ci([1] * j + [0] * (n - j), method="wilson").ci_high
        for j in k
    ])
    definition = np.abs(k - n * p) <= Z95 * np.sqrt(n * p * (1 - p))
    np.testing.assert_array_equal(package, definition)
    assert float(pmf @ package) == pytest.approx(coverage, abs=5e-5)


def _position_frame(n, k):
    """n randomised judgements, the first k won by the option shown first."""
    frame = pd.DataFrame({
        "pair_id": [f"p{i}" for i in range(n)],
        "option_a": [f"p{i}x" for i in range(n)],
        "option_b": [f"p{i}y" for i in range(n)],
    })
    frame["winner"] = np.where(
        np.arange(n) < k, frame["option_a"], frame["option_b"]
    )
    return frame


@pytest.mark.parametrize("n", [40, 120])
def test_position_bias_clopper_pearson_covers_at_least_nominal(n):
    """Clopper-Pearson is conservative by construction. Its exact coverage
    is at least 95% at every true rate.

    Every count from 0 to n is run through position_bias once. Coverage at
    each of 49 rates from 0.02 to 0.98 is then the binomial weight of the
    counts whose interval holds that rate. No Monte Carlo error, so the
    floor of 0.95 is the theorem itself, with no slack.

    The floor alone cannot catch an interval that is too wide. So the test
    also checks every count against the definition, without the package.
    A rate p is inside the interval for k exactly when neither one-sided
    exact binomial test rejects at 2.5%, that is P(X >= k) > 0.025 and
    P(X <= k) > 0.025 under p. An interval built at 98.5% fails that check.
    The examples study gives minimum coverages of 0.9548 at n = 60, 0.9537
    at 180 and 0.9512 at 400 over a finer grid.
    """
    k = np.arange(n + 1)
    bounds = np.array([
        (r.ci_low, r.ci_high)
        for r in (position_bias(_position_frame(n, j)) for j in k)
    ])
    for p in np.linspace(0.02, 0.98, 49):
        package = (bounds[:, 0] <= p) & (p <= bounds[:, 1])
        definition = (stats.binom.sf(k - 1, n, p) > 0.025) & (
            stats.binom.cdf(k, n, p) > 0.025
        )
        np.testing.assert_array_equal(package, definition, err_msg=f"p={p}")
        assert stats.binom.pmf(k, n, p) @ package >= 0.95, f"p={p}"


def _constrained_rates(k1, n1, k2, n2, delta):
    """Maximum likelihood rates under p1 - p2 = delta, by a bounded search
    over p2. Written here so the reference does not reuse the cubic."""
    def nll(p2):
        p1 = p2 + delta
        return -(special.xlogy(k1, p1) + special.xlog1py(n1 - k1, -p1)
                 + special.xlogy(k2, p2) + special.xlog1py(n2 - k2, -p2))

    lo = max(0.0, -delta) + 1e-12
    hi = min(1.0, 1.0 - delta) - 1e-12
    p2 = optimize.minimize_scalar(
        nll, bounds=(lo, hi), method="bounded", options={"xatol": 1e-13}
    ).x
    return p2 + delta, p2


@pytest.mark.parametrize(
    "n1, n2, p1, p2, coverage",
    [(40, 40, 0.6, 0.4, 0.9483), (25, 60, 0.5, 0.5, 0.9493)],
)
def test_independent_score_interval_exact_coverage(n1, n2, p1, p2, coverage):
    """Exact coverage of the Mee score interval in compare_independent.

    Every pair of counts is scored and weighted by the product of two
    binomials, so there is no Monte Carlo error. The reference is the
    definition. The true difference delta is inside the interval exactly
    when |p1_hat - p2_hat - delta| / sqrt(q1 (1 - q1) / n1 + q2 (1 - q2) /
    n2) is at most z, with q1 and q2 the rates that maximise the likelihood
    under p1 - p2 = delta. Here those come from scipy's bounded search, not
    the package's cubic. Every table must get the same answer both ways.

    Exact coverage is 0.9483 at 40 and 40 with rates 0.6 and 0.4, and
    0.9493 at 25 and 60 with both rates 0.5. The method sits within 0.2
    points of 95% at both, well inside the 1.5 points this suite treats as
    miscalibration. An interval built at 98.5% would change hundreds of
    tables and fail the table-by-table check.
    """
    delta = p1 - p2
    weight = np.outer(
        stats.binom.pmf(np.arange(n1 + 1), n1, p1),
        stats.binom.pmf(np.arange(n2 + 1), n2, p2),
    )
    package = np.zeros(weight.shape, dtype=bool)
    definition = np.zeros(weight.shape, dtype=bool)
    for k1 in range(n1 + 1):
        for k2 in range(n2 + 1):
            r = compare_independent(
                [1] * k1 + [0] * (n1 - k1), [1] * k2 + [0] * (n2 - k2),
                method="score",
            )
            package[k1, k2] = r.ci_low <= delta <= r.ci_high
            gap = k1 / n1 - k2 / n2 - delta
            if gap == 0:
                definition[k1, k2] = True
                continue
            q1, q2 = _constrained_rates(k1, n1, k2, n2, delta)
            se = math.sqrt(q1 * (1 - q1) / n1 + q2 * (1 - q2) / n2)
            definition[k1, k2] = abs(gap) <= Z95 * se
    np.testing.assert_array_equal(package, definition)
    exact = float((weight * package).sum())
    assert exact == pytest.approx(coverage, abs=5e-5)
    assert abs(exact - 0.95) <= 0.015


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------

def test_t_interval_covers_on_normal_data():
    """score_ci(method='t') on 10 normal scores, 10,000 datasets, seed 3101.

    On normal data the t interval's coverage is exactly 95% by theory, so
    the band is the binomial one at 0.95 and R = 10,000. Its standard error
    is sqrt(0.95 * 0.05 / 10000) = 0.0022, and the 0.0005 quantiles in each
    tail give 0.9427 to 0.9570. Power, the chance a shifted interval fails:
    0.999 at 93.5%, 1.000 at 96.5%, 1.000 at 92% and 98%. The validation
    study measured 0.9505 at n = 10 and 0.9493 at n = 80, 20,000 each.
    """
    rng = np.random.default_rng(3101)
    trials = 10_000
    covered = 0
    for _ in range(trials):
        r = score_ci(rng.normal(0.6, 0.15, 10), method="t")
        covered += r.ci_low <= 0.6 <= r.ci_high
    low, high = binomial_band(trials, 0.95)
    assert (low, high) == pytest.approx((0.9427, 0.9570), abs=1e-4)
    assert low <= covered / trials <= high, f"coverage {covered / trials:.4f}"


@pytest.mark.parametrize(
    "n_a, sd_a, n_b, sd_b, seed, study, study_se",
    [
        (30, 1.0, 90, 2.0, 3102, 0.9500, 0.0015),
        (8, 1.0, 12, 3.0, 3103, 0.9494, 0.0015),
    ],
    ids=["30-and-90", "8-and-12"],
)
def test_welch_interval_covers_on_normal_data(
    n_a, sd_a, n_b, sd_b, seed, study, study_se
):
    """compare_independent(method='t'), Welch's interval, on normal groups
    with unequal spreads, 10,000 datasets each.

    Welch's degrees of freedom are an approximation, so the coverage of a
    correct implementation has to be estimated. The validation
    study measured 0.9500 at 30 and 90 and 0.9494 at 8 and 12, each from
    20,000 datasets with a standard error of 0.0015. The band is that
    estimate plus or minus 3.29 times sqrt(c (1 - c) / 10000 + 0.0015 **
    2). The square root is 0.002646 at 0.9500 and 0.002656 at 0.9494, so
    the half-width is 3.29 times that, 0.0087 in both cases, and the bands
    are 0.9413 to 0.9587 and 0.9407 to 0.9581. Power, the exact binomial
    chance that a run of 10,000 lands outside the band when the true
    coverage is shifted: 0.995 at 1.5 points below, and 1.00 at 1.5 points
    above and at 3 points either way.
    """
    rng = np.random.default_rng(seed)
    trials = 10_000
    covered = 0
    for _ in range(trials):
        a = rng.normal(0.5, sd_a, n_a)
        b = rng.normal(0.0, sd_b, n_b)
        r = compare_independent(a, b, method="t")
        covered += r.ci_low <= 0.5 <= r.ci_high
    low, high = estimated_band(trials, study, study_se)
    assert low <= covered / trials <= high, f"coverage {covered / trials:.4f}"


def test_length_bias_profile_interval_covers():
    """length_bias's profile likelihood interval on the logistic slope, 200
    pairs, 4,000 datasets, seed 3104.

    Lengths are normal with mean 500 and SD 70 for each option, so the
    difference has SD 99. The judge picks the first option with
    probability expit(0.2 + 0.01 * difference), so the true slope is 0.01
    per character, about 1 on the log-odds scale per SD of difference. The
    validation study measured 0.9537 from 4,000 datasets on another seed,
    standard error 0.0033. The band is 0.9537 plus or minus 3.29 times
    sqrt(0.9537 * 0.0463 / 4000 + 0.0033 ** 2). The square root is
    0.00468, so the half-width is 3.29 times 0.00468 = 0.0154, and the
    band is 0.9383 to 0.9691. Power, the exact binomial chance that a run
    of 4,000 lands outside the band when the true coverage is shifted:
    about 0.46 at 1.5 points below, 0.44 at 1.5 above, and 1.00 at 3
    points either way. A slope that cannot be fitted counts as a failure,
    and none is expected here.

    Until 0.7.0 this was the Wald interval, which the study measured at
    0.9585 on the study's own seed.
    """
    rng = np.random.default_rng(3104)
    trials, n, slope = 4000, 200, 0.01
    covered = 0
    for _ in range(trials):
        len_a = rng.normal(500.0, 70.0, n)
        len_b = rng.normal(500.0, 70.0, n)
        chose_a = (
            rng.random(n) < special.expit(0.2 + slope * (len_a - len_b))
        ).astype(int)
        r = length_bias(chose_a, np.column_stack([len_a, len_b]))
        assert np.isfinite(r.ci_low) and np.isfinite(r.ci_high)
        covered += r.ci_low <= slope <= r.ci_high
    low, high = estimated_band(trials, 0.9537, 0.0033)
    assert low <= covered / trials <= high, f"coverage {covered / trials:.4f}"


# --------------------------------------------------------------------------
# Small-sample coverage of the agreement intervals
#
# The kappa and alpha docstrings say their 95% interval runs narrow below
# about 40 items. These hold that figure at 20 items against
# examples/small_n_agreement_coverage_study.py, on seeds of their own. Two
# raters label each item from the joint distribution below, which gives a
# population kappa of 0.6104 and alpha of 0.6101 from the definitions
# written out here. A sample with no interval counts as a miss.
# --------------------------------------------------------------------------

SMALL_N_JOINT = np.array([[0.75, 0.05], [0.07, 0.13]])


def _population_kappa(joint):
    observed = float(np.trace(joint))
    expected = float(joint.sum(axis=1) @ joint.sum(axis=0))
    return (observed - expected) / (1 - expected)


def _population_alpha(joint):
    pooled = (joint.sum(axis=1) + joint.sum(axis=0)) / 2
    return 1 - (1 - float(np.trace(joint))) / (1 - float((pooled ** 2).sum()))


def _small_n_misses(trials, n, seed, target, interval):
    """Share of samples covered, and share with the target under the
    lower bound."""
    rng = np.random.default_rng(seed)
    covered = below = 0
    for _ in range(trials):
        cells = rng.choice(4, size=n, p=SMALL_N_JOINT.ravel())
        low, high = interval(cells // 2, cells % 2, int(rng.integers(2 ** 32)))
        if low == low and high == high:
            covered += low <= target <= high
            below += target < low
    return covered / trials, below / trials


def test_population_targets_of_the_small_n_study():
    assert _population_kappa(SMALL_N_JOINT) == pytest.approx(0.6104, abs=5e-5)
    assert _population_alpha(SMALL_N_JOINT) == pytest.approx(0.6101, abs=5e-5)


def test_cohens_kappa_interval_runs_narrow_at_twenty_items():
    """cohens_kappa at 20 items, 3,000 samples, 1,000 resamples each, seed
    3601.

    The study measured coverage 0.8125 with standard error 0.0062, and the
    population kappa under the lower bound in 0.0545 of samples, standard
    error 0.0036. The bands are 0.7814 to 0.8436 and 0.0364 to 0.0726. A
    correct 95% interval lands far outside the first, and one whose misses
    split evenly puts 0.025 below the second. Power against a shift of 1.5
    points is about 0.01 and against 3 points about 0.44, so this holds
    the documented figure rather than pinning it.
    """
    target = _population_kappa(SMALL_N_JOINT)

    def interval(a, b, seed):
        r = cohens_kappa(a, b, n_boot=1000, seed=seed)
        return r.ci_low, r.ci_high

    coverage, below = _small_n_misses(3000, 20, 3601, target, interval)
    low, high = estimated_band(3000, 0.8125, 0.0062)
    assert low <= coverage <= high, f"coverage {coverage:.4f}"
    low, high = estimated_band(3000, 0.0545, 0.0036)
    assert low <= below <= high, f"below {below:.4f}"


def test_alpha_interval_runs_narrow_at_twenty_items():
    """rater_agreement at 20 items graded twice, 800 samples, 1,000
    resamples each, seed 3602.

    The study measured coverage 0.8087 with standard error 0.0062, and the
    population alpha under the lower bound in 0.0558 of samples, standard
    error 0.0036. The bands are 0.7586 to 0.8588 and 0.0266 to 0.0850. A
    correct 95% interval lands far outside the first. 800 samples keep the
    run near ten seconds, so power against a shift of 3 points is under
    0.1 and this holds the documented figure rather than pinning it.
    """
    target = _population_alpha(SMALL_N_JOINT)

    def interval(a, b, seed):
        n = len(a)
        frame = pd.DataFrame({
            "item_id": np.r_[np.arange(n), np.arange(n)],
            "rater_id": ["a"] * n + ["b"] * n,
            "rating": np.r_[a, b],
        })
        r = rater_agreement(frame, n_boot=1000, seed=seed)
        return r.ci_low, r.ci_high

    coverage, below = _small_n_misses(800, 20, 3602, target, interval)
    low, high = estimated_band(800, 0.8087, 0.0062)
    assert low <= coverage <= high, f"coverage {coverage:.4f}"
    low, high = estimated_band(800, 0.0558, 0.0036)
    assert low <= below <= high, f"below {below:.4f}"
