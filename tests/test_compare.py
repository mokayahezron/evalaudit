"""Tests for evalaudit.compare.

Written before the implementation. Make these pass.

McNemar tests are validated against statsmodels as an independent
implementation. The paired bootstrap has a coverage test in the same
style as test_scores.py.
"""

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar
from statsmodels.stats.weightstats import CompareMeans, DescrStatsW

from evalaudit import ComparisonResult
from evalaudit.compare import (
    compare_paired,
    compare_independent,
    _signed_rank_trim,
    _tie_correction,
)


# --------------------------------------------------------------------------
# McNemar, binary paired data
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "a, b",
    [
        # large discordant count, chi-square path
        ([1]*60 + [0]*20 + [1]*10 + [0]*10, [1]*60 + [1]*20 + [0]*10 + [0]*10),
        # another large-count case
        ([1]*40 + [0]*30 + [1]*15 + [0]*15, [1]*40 + [1]*30 + [0]*15 + [0]*15),
    ],
    ids=["large-1", "large-2"],
)
def test_mcnemar_matches_statsmodels_large(a, b):
    """Chi-square with continuity correction when discordant >= 25."""
    r = compare_paired(a, b, method="mcnemar")

    a_arr, b_arr = np.array(a, dtype=bool), np.array(b, dtype=bool)
    table = np.array([
        [(a_arr & b_arr).sum(), (a_arr & ~b_arr).sum()],
        [(~a_arr & b_arr).sum(), (~a_arr & ~b_arr).sum()],
    ])
    sm = sm_mcnemar(table, exact=False, correction=True)

    assert r.p_value == pytest.approx(sm.pvalue, abs=1e-6)
    assert r.binary is True
    assert r.paired is True
    assert r.method == "mcnemar"


@pytest.mark.parametrize(
    "a, b",
    [
        # small discordant count, exact binomial path
        ([1]*8 + [0]*1 + [1]*1 + [0]*10, [1]*8 + [1]*1 + [0]*1 + [0]*10),
        # very few discordant pairs
        ([1]*5 + [0]*2 + [1]*3 + [0]*10, [1]*5 + [1]*2 + [0]*3 + [0]*10),
        # edge: all discordant in one direction
        ([1]*3 + [0]*0 + [1]*5 + [0]*12, [1]*3 + [1]*0 + [0]*5 + [0]*12),
    ],
    ids=["small-1", "small-2", "one-direction"],
)
def test_mcnemar_matches_statsmodels_exact(a, b):
    """Exact binomial test when discordant < 25."""
    r = compare_paired(a, b, method="mcnemar")

    a_arr, b_arr = np.array(a, dtype=bool), np.array(b, dtype=bool)
    table = np.array([
        [(a_arr & b_arr).sum(), (a_arr & ~b_arr).sum()],
        [(~a_arr & b_arr).sum(), (~a_arr & ~b_arr).sum()],
    ])
    sm = sm_mcnemar(table, exact=True)

    assert r.p_value == pytest.approx(sm.pvalue, abs=1e-6)
    assert r.n_discordant is not None
    assert r.n_discordant < 25


def test_mcnemar_discordant_count():
    """n_discordant should equal b + c from the contingency table."""
    a = [1, 1, 1, 0, 0, 0, 1, 0, 1, 0]
    b = [1, 0, 1, 1, 0, 0, 1, 1, 1, 0]
    r = compare_paired(a, b, method="mcnemar")
    a_arr, b_arr = np.array(a, dtype=bool), np.array(b, dtype=bool)
    expected_disc = int((a_arr & ~b_arr).sum() + (~a_arr & b_arr).sum())
    assert r.n_discordant == expected_disc


def test_mcnemar_identical_systems():
    """Two identical score vectors should have p near 1 and difference 0."""
    scores = [1, 0, 1, 1, 0, 0, 1, 1, 0, 1]
    r = compare_paired(scores, scores, method="mcnemar")
    assert r.difference == pytest.approx(0.0)
    assert r.p_value == pytest.approx(1.0)
    assert r.n_discordant == 0


def test_auto_picks_mcnemar_for_binary():
    a = [1, 0, 1, 1, 0, 0, 1, 0]
    b = [0, 0, 1, 1, 1, 0, 1, 0]
    r = compare_paired(a, b)
    assert r.method == "mcnemar"
    assert r.binary is True


# --------------------------------------------------------------------------
# Paired bootstrap, continuous data
# --------------------------------------------------------------------------

def test_auto_picks_bootstrap_for_continuous():
    rng = np.random.default_rng(0)
    a = rng.normal(3.0, 1.0, 50)
    b = rng.normal(2.8, 1.0, 50)
    r = compare_paired(a, b, seed=1)
    assert r.method == "bootstrap"
    assert r.binary is False


def test_paired_bootstrap_deterministic():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 60)
    b = rng.normal(0.3, 1, 60)
    r1 = compare_paired(a, b, method="bootstrap", seed=42, n_boot=2000)
    r2 = compare_paired(a, b, method="bootstrap", seed=42, n_boot=2000)
    assert r1.ci_low == r2.ci_low
    assert r1.ci_high == r2.ci_high


def test_paired_bootstrap_difference_is_mean_diff():
    rng = np.random.default_rng(2)
    a = rng.normal(5.0, 1.0, 80)
    b = rng.normal(4.5, 1.0, 80)
    r = compare_paired(a, b, method="bootstrap", seed=7)
    assert r.difference == pytest.approx(float(np.mean(a) - np.mean(b)))
    assert r.ci_low < r.difference < r.ci_high


def test_paired_bootstrap_coverage():
    """The 95% bootstrap CI on the paired difference should cover the true
    difference about 95% of the time.

    Band arithmetic. A correct implementation covers about 0.9431 here.
    That is 37,723 of 40,000 datasets on seed 2502, drawn the way this test
    draws them, standard error 0.0012. It sits under 0.95 because the
    bootstrap spread divides by n and uses normal tails.
    bootstrap_test_references in examples/coverage_validation_study.py is
    that run, and it reproduces the count. The same script's main run
    found 0.9406 with a standard
    error of 0.0022 over 12,000 datasets on seeds 2404 and 2420, which
    agrees. The band is 0.94307 plus or minus 3.29 times
    sqrt(0.94307 * 0.05693 / 2000 + 0.00116 ** 2) = 0.0175, so 0.9256 to
    0.9605, rounded out to 0.925 and 0.961. The false-alarm rate is 0.001.
    Seed 20 gives 0.9465. Power against a true coverage moved by 3 and 1.5
    points down and 1.5 and 3 up is 0.97, 0.28, 0.24, 1.00. Each dataset
    costs about 0.9 ms, so 2,000 keeps the test near 2 s where 4,000 would
    take about 3.5 s. Until 0.7.0 this ran 400 datasets, where the band was
    0.91 to 0.981 and a 1.5-point move was caught 10% of the time or less.
    """
    rng = np.random.default_rng(20)
    true_diff = 0.5
    covered = 0
    trials = 2000
    for _ in range(trials):
        base = rng.normal(0, 1, 80)
        a = base + rng.normal(0, 0.3, 80)
        b = base + rng.normal(-true_diff, 0.3, 80)
        r = compare_paired(
            a, b, method="bootstrap", n_boot=1000,
            seed=int(rng.integers(1_000_000)),
        )
        if r.ci_low <= true_diff <= r.ci_high:
            covered += 1
    rate = covered / trials
    assert 0.925 <= rate <= 0.961, f"coverage was {rate:.4f}"


def test_paired_bootstrap_interval_narrows():
    rng = np.random.default_rng(3)
    a_small = rng.normal(0, 1, 40)
    b_small = rng.normal(0.2, 1, 40)
    a_large = rng.normal(0, 1, 4000)
    b_large = rng.normal(0.2, 1, 4000)
    r_small = compare_paired(a_small, b_small, seed=1)
    r_large = compare_paired(a_large, b_large, seed=1)
    assert r_large.width < r_small.width


# --------------------------------------------------------------------------
# Wilcoxon signed-rank
# --------------------------------------------------------------------------

def test_wilcoxon_runs():
    rng = np.random.default_rng(5)
    # Both systems see the same 50 items, so they share the item difficulty
    # term. Drawing a and b independently would leave nothing for a paired
    # test to exploit and the shift would not clear significance.
    difficulty = rng.normal(3.0, 1.0, 50)
    a = difficulty + rng.normal(0.0, 0.3, 50)
    b = difficulty + rng.normal(-0.5, 0.3, 50)
    r = compare_paired(a, b, method="wilcoxon")
    assert r.method == "wilcoxon"
    assert r.p_value < 0.05
    assert r.ci_low < r.difference < r.ci_high


# --------------------------------------------------------------------------
# Summary verdicts
# --------------------------------------------------------------------------

def test_summary_states_crosses_zero():
    a = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    b = [0, 1, 0, 1, 1, 0, 1, 0, 1, 0]
    r = compare_paired(a, b, method="mcnemar")
    assert "includes zero" in r.summary()


def test_summary_states_direction_when_clear():
    rng = np.random.default_rng(10)
    a = rng.normal(5.0, 0.5, 200)
    b = rng.normal(3.0, 0.5, 200)
    r = compare_paired(a, b, method="bootstrap", seed=1)
    s = r.summary()
    assert "includes zero" not in s
    assert "System A" in s


def test_summary_reports_confidence_level():
    rng = np.random.default_rng(11)
    a = rng.normal(0, 1, 60)
    b = rng.normal(0, 1, 60)
    r90 = compare_paired(a, b, method="bootstrap", confidence=0.90, seed=1)
    r99 = compare_paired(a, b, method="bootstrap", confidence=0.99, seed=1)
    assert "90%" in r90.summary()
    assert "99%" in r99.summary()


def test_summary_reports_discordant_for_binary():
    a = [1, 1, 0, 0, 1, 0, 1, 0, 1, 1]
    b = [1, 0, 1, 0, 1, 0, 0, 1, 1, 1]
    r = compare_paired(a, b, method="mcnemar")
    # The whole sentence, both counts included. "changed between systems"
    # alone is also the tail of "No items changed between systems", the
    # empty-table sentence, so it passes when the summary says the opposite.
    # The leading space stops "14 of 10" from matching.
    assert " 4 of 10 items changed between systems." in r.summary()


# --------------------------------------------------------------------------
# Independent samples
# --------------------------------------------------------------------------

def test_independent_continuous():
    rng = np.random.default_rng(6)
    a = rng.normal(3.0, 1.0, 60)
    b = rng.normal(2.5, 1.0, 50)
    r = compare_independent(a, b, seed=1)
    assert r.paired is False
    assert r.difference == pytest.approx(float(np.mean(a) - np.mean(b)))


def test_independent_binary():
    a = [1]*30 + [0]*20
    b = [1]*20 + [0]*30
    r = compare_independent(a, b)
    assert r.paired is False
    assert r.binary is True


def test_independent_summary_says_independent():
    rng = np.random.default_rng(7)
    a = rng.normal(0, 1, 40)
    b = rng.normal(0, 1, 30)
    r = compare_independent(a, b, seed=1)
    assert "independent" in r.summary()


# --------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------

def test_paired_rejects_empty():
    with pytest.raises(ValueError):
        compare_paired([], [])


def test_paired_rejects_length_mismatch():
    with pytest.raises(ValueError):
        compare_paired([1, 0, 1], [1, 0])


def test_independent_rejects_empty():
    with pytest.raises(ValueError):
        compare_independent([], [1, 0])


def test_rejects_unknown_method():
    with pytest.raises(ValueError):
        compare_paired([1, 0], [0, 1], method="nonsense")


# --------------------------------------------------------------------------
# Pairing has to actually be used
# --------------------------------------------------------------------------

def test_pairing_narrows_interval_on_correlated_data():
    """Paired analysis of correlated data must beat the independent one.

    Both calls see the same two vectors. The paired interval cancels the
    shared per-item difficulty, so it should come out several times
    narrower. If the two widths land close together, compare_paired is
    throwing the pairing away and computing an independent interval, which
    is the failure that passes every other test in this file.
    """
    rng = np.random.default_rng(31)
    n = 200
    difficulty = rng.normal(0.0, 1.0, n)          # shared by both systems
    a = difficulty + rng.normal(0.0, 0.05, n)
    b = difficulty + rng.normal(-0.2, 0.05, n)

    corr = float(np.corrcoef(a, b)[0, 1])
    assert corr > 0.95, f"test data is not correlated enough, r={corr:.3f}"

    r_paired = compare_paired(a, b, method="bootstrap", seed=1, n_boot=4000)
    r_indep = compare_independent(a, b, method="bootstrap", seed=1, n_boot=4000)

    # Same point estimate, so any difference in width comes from the pairing.
    assert r_paired.difference == pytest.approx(r_indep.difference, abs=1e-9)
    assert r_paired.paired is True
    assert r_indep.paired is False
    assert r_paired.width < 0.25 * r_indep.width, (
        f"paired width {r_paired.width:.4f} against independent "
        f"{r_indep.width:.4f}; the pairing is being ignored"
    )


# --------------------------------------------------------------------------
# The exact/chi-square switch at 25 discordant pairs
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "n_a_only, n_b_only, expect_exact",
    [
        (17, 7, True),    # 24 discordant, still exact
        (18, 7, False),   # 25 discordant, switches to chi-square
    ],
    ids=["24-discordant-exact", "25-discordant-chisquare"],
)
def test_mcnemar_threshold_is_at_25(n_a_only, n_b_only, expect_exact):
    """24 discordant pairs takes the exact path, 25 takes chi-square.

    Both paths return a p-value, so an off-by-one here runs the wrong test
    and reports the answer with no complaint. Pin the boundary from both
    sides by checking the p-value against each statsmodels path.
    """
    n_concordant = 20
    a = [1] * n_a_only + [0] * n_b_only + [1] * n_concordant + [0] * n_concordant
    b = [0] * n_a_only + [1] * n_b_only + [1] * n_concordant + [0] * n_concordant

    r = compare_paired(a, b, method="mcnemar")
    assert r.n_discordant == n_a_only + n_b_only

    a_arr, b_arr = np.array(a, dtype=bool), np.array(b, dtype=bool)
    table = np.array([
        [(a_arr & b_arr).sum(), (a_arr & ~b_arr).sum()],
        [(~a_arr & b_arr).sum(), (~a_arr & ~b_arr).sum()],
    ])
    p_exact = sm_mcnemar(table, exact=True).pvalue
    p_chi2 = sm_mcnemar(table, exact=False, correction=True).pvalue

    # Guard: the two paths have to disagree here, or this test proves nothing.
    # These splits keep them about 3-5% apart in relative terms.
    assert abs(p_exact - p_chi2) / p_chi2 > 0.01

    if expect_exact:
        assert r.p_value == pytest.approx(p_exact, rel=1e-8)
        assert r.p_value != pytest.approx(p_chi2, rel=1e-3)
    else:
        assert r.p_value == pytest.approx(p_chi2, rel=1e-8)
        assert r.p_value != pytest.approx(p_exact, rel=1e-3)


# --------------------------------------------------------------------------
# Nothing changed between the two systems
# --------------------------------------------------------------------------

def test_zero_discordant_pairs_is_reported_honestly():
    """Two systems that agree on every item give McNemar an empty table.

    There is no division to do and no evidence in either direction. The
    call must return rather than raise, and the summary must say the table
    was empty instead of dressing a conventional p-value up as a result.
    """
    a = [1, 1, 0, 0, 1, 0, 1, 1, 0, 0]
    r = compare_paired(a, list(a), method="mcnemar")

    assert r.n_discordant == 0
    assert r.difference == pytest.approx(0.0)
    assert not np.isnan(r.p_value)

    s = r.summary().lower()
    assert "no items changed" in s
    assert "cannot support any claim" in s
    # It must not read as a verdict for either system.
    assert "system a is higher" not in s
    assert "system b is higher" not in s


# --------------------------------------------------------------------------
# The binary paired interval itself
# --------------------------------------------------------------------------

def _paired_binary_table(n_a_only, n_b_only, n):
    """Build two score vectors with the given discordant counts.

    The concordant items are split evenly between both-pass and both-fail,
    which McNemar ignores anyway.
    """
    n_concordant = n - n_a_only - n_b_only
    n_both = n_concordant // 2
    n_neither = n_concordant - n_both
    a = [1] * n_a_only + [0] * n_b_only + [1] * n_both + [0] * n_neither
    b = [0] * n_a_only + [1] * n_b_only + [1] * n_both + [0] * n_neither
    return a, b


@pytest.mark.parametrize(
    "n, p_a, p_b, rho, low, high",
    [
        (100, 0.75, 0.60, 0.6, 0.939, 0.962),
        # high pass rates, few discordant pairs
        (100, 0.95, 0.90, 0.8, 0.940, 0.963),
    ],
    ids=["moderate-rates", "high-rates"],
)
def test_mcnemar_coverage(n, p_a, p_b, rho, low, high):
    """The 95% interval on the paired difference in proportions should cover
    the true difference about 95% of the time.

    Each item gets a shared draw with probability rho and an independent one
    otherwise, so the two systems agree on most items while the marginal
    pass rates stay exactly p_a and p_b. That keeps the true difference
    known while the data stay correlated the way real paired evals are.

    The second setting is the one that strains the interval. Pass rates near
    1 leave few discordant pairs, and that is where a normal approximation
    on the difference starts to under-cover.

    Band arithmetic. The coverage of a correct implementation is known
    exactly here. The interval depends only on the two discordant counts,
    so test_mcnemar_exact_coverage_reference lists all 5,151 pairs of them
    at n = 100 and weights each by its multinomial probability. That gives
    0.950783 for the first setting and 0.951833 for the second.
    examples/coverage_validation_study.py simulated 0.9504 and 0.9522,
    standard errors 0.0022 and 0.0021, which agree. With the coverage
    exact, each band is the binomial 0.0005 and 0.9995 quantiles of 4,000
    draws at it. Those are 0.93925 to 0.96175 and 0.94025 to 0.96250,
    rounded out to 0.939 to 0.962 and 0.940 to 0.963. The false-alarm rate
    is 0.001 by construction, and 0.0007 and 0.0006 after rounding. Seed 21
    gives 0.9540 and 0.95225. Power against a true coverage moved by 3 and
    1.5 points down and 1.5 and 3 up is 1.00, 0.79, 0.90, 1.00 for the
    first and 1.00, 0.78, 0.90, 1.00 for the second. Until 0.7.0 this ran
    400 datasets, where the band was 0.913 to 0.988 and a 1.5-point move
    was caught 5% of the time or less.
    """
    rng = np.random.default_rng(21)
    true_diff = p_a - p_b
    trials = 4000
    covered = 0
    for _ in range(trials):
        shared = rng.random(n)
        u_a = np.where(rng.random(n) < rho, shared, rng.random(n))
        u_b = np.where(rng.random(n) < rho, shared, rng.random(n))
        a = (u_a < p_a).astype(int)
        b = (u_b < p_b).astype(int)
        r = compare_paired(a, b, method="mcnemar")
        if r.ci_low <= true_diff <= r.ci_high:
            covered += 1
    rate = covered / trials
    assert low <= rate <= high, f"coverage was {rate:.4f}"


@pytest.mark.parametrize(
    "n, p_a, p_b, rho, coverage",
    [
        (100, 0.75, 0.60, 0.6, 0.950783),
        (100, 0.95, 0.90, 0.8, 0.951833),
    ],
    ids=["moderate-rates", "high-rates"],
)
def test_mcnemar_exact_coverage_reference(n, p_a, p_b, rho, coverage):
    """The exact coverage test_mcnemar_coverage takes its bands from.

    Under the design in that test an item passes both systems with
    probability rho ** 2 * min(p_a, p_b) + (1 - rho ** 2) * p_a * p_b, so
    the a-only and b-only rates are p_a and p_b minus that. The interval
    depends on the two discordant counts alone. The true difference is
    inside it exactly when Tango's score at the true difference is within
    z, and every pair of counts is weighted by its multinomial probability,
    so the coverage has no Monte Carlo error. compare_paired is checked
    against the score on every table with probability above 1e-4.
    """
    from evalaudit.compare import _tango_score

    both = rho ** 2 * min(p_a, p_b) + (1 - rho ** 2) * p_a * p_b
    rates = [p_a - both, p_b - both, 1 - (p_a - both) - (p_b - both)]
    true_diff = p_a - p_b
    z = stats.norm.ppf(0.975)
    total = 0.0
    exact = 0.0
    checked = 0
    for b_only in range(n + 1):
        for a_only in range(n + 1 - b_only):
            p = float(stats.multinomial.pmf(
                [a_only, b_only, n - a_only - b_only], n, rates
            ))
            inside = abs(_tango_score(a_only, b_only, n, true_diff)) <= z
            total += p
            exact += p * inside
            if p > 1e-4:
                a, b = _paired_binary_table(a_only, b_only, n)
                r = compare_paired(a, b, method="mcnemar")
                assert (r.ci_low <= true_diff <= r.ci_high) == inside
                checked += 1
    assert total == pytest.approx(1.0, abs=1e-12)
    assert checked > 100
    assert exact == pytest.approx(coverage, abs=5e-7)


@pytest.mark.parametrize(
    "n_a_only, n_b_only, n, significant",
    [
        (30, 5, 100, True),
        (5, 30, 100, True),     # same table the other way round
        (20, 2, 80, True),
        (40, 10, 200, True),
        (13, 1, 60, True),      # exact path
        (12, 2, 60, True),      # exact path
        (10, 8, 50, False),
        (15, 13, 100, False),
        (25, 20, 120, False),
        (22, 11, 90, False),    # p = 0.082, lower bound -0.003, contains zero
        (5, 5, 40, False),
        (1, 0, 40, False),
        (0, 0, 30, False),      # empty table
    ],
)
def test_interval_agrees_with_test(n_a_only, n_b_only, n, significant):
    """The interval and the p-value are two views of the same evidence.

    A p-value under 0.05 has to come with an interval that clears zero, and
    a p-value over 0.05 with one that contains it. Disagreement means one of
    the two is wrong, and the interval is the number people quote.

    These tables sit clear of the boundary on purpose. The reported p-value
    is the exact binomial or the continuity-corrected chi-square, and both
    are conservative next to the score statistic the interval inverts, so
    the two can genuinely differ for a reported p between about 0.05 and
    0.08. See test_significant_p_always_clears_zero for the half of the
    claim that holds everywhere.
    """
    a, b = _paired_binary_table(n_a_only, n_b_only, n)
    r = compare_paired(a, b, method="mcnemar")

    assert (r.p_value < 0.05) is significant, f"p was {r.p_value:.4f}"
    if significant:
        assert not r.crosses_zero, (
            f"p={r.p_value:.4f} rejects but the interval "
            f"({r.ci_low:.4f}, {r.ci_high:.4f}) contains zero"
        )
    else:
        assert r.crosses_zero, (
            f"p={r.p_value:.4f} does not reject but the interval "
            f"({r.ci_low:.4f}, {r.ci_high:.4f}) excludes zero"
        )


def test_significant_p_always_clears_zero():
    """Sweep the tables and check that a significant p never carries an
    interval that contains zero.

    This is the direction that holds for every table, since the reported
    p-value is conservative against the statistic the interval inverts. If
    it ever fails, the interval and the test have come apart.
    """
    for n in (30, 60, 100):
        for n_a_only in range(0, 16):
            for n_b_only in range(0, 16):
                if n_a_only + n_b_only > n:
                    continue
                a, b = _paired_binary_table(n_a_only, n_b_only, n)
                r = compare_paired(a, b, method="mcnemar")
                if r.p_value < 0.05:
                    assert not r.crosses_zero, (
                        f"n={n} b={n_a_only} c={n_b_only}: p={r.p_value:.4f} "
                        f"rejects but the interval keeps zero "
                        f"({r.ci_low:.4f}, {r.ci_high:.4f})"
                    )


# --------------------------------------------------------------------------
# The independent binary path
# --------------------------------------------------------------------------

def test_independent_interval_and_test_never_disagree():
    """On independent binary data the interval is the test inverted.

    The pooled variance in the two-proportion z test is the maximum
    likelihood estimate under a difference of zero, which makes that test
    the score test at zero and the interval its exact inversion. So unlike
    the paired case, where the exact binomial is conservative against the
    statistic the interval inverts, this holds in both directions for every
    table.
    """
    for n_a, n_b in [(30, 30), (40, 25)]:
        for k_a in range(n_a + 1):
            for k_b in range(n_b + 1):
                a = [1] * k_a + [0] * (n_a - k_a)
                b = [1] * k_b + [0] * (n_b - k_b)
                r = compare_independent(a, b)
                assert r.method == "score"
                assert (r.p_value < 0.05) is (not r.crosses_zero), (
                    f"{k_a}/{n_a} against {k_b}/{n_b}: p={r.p_value:.5f} "
                    f"but the interval is ({r.ci_low:.5f}, {r.ci_high:.5f})"
                )


# --------------------------------------------------------------------------
# Degenerate group sizes
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "a, b",
    [
        ([1.5], [1.0, 2.0, 3.0]),
        ([1.0, 2.0, 3.0], [1.5]),
        ([1.5], [2.5]),
    ],
    ids=["first-group-of-one", "second-group-of-one", "both-groups-of-one"],
)
def test_independent_t_rejects_single_item_group(a, b):
    """Welch's t needs a variance, and one item does not have one.

    Without the guard this divides by n - 1 and dies with a bare
    ZeroDivisionError from inside the library.
    """
    with pytest.raises(ValueError, match="at least 2 items per group"):
        compare_independent(a, b, method="t")


def test_independent_bootstrap_refuses_single_item_group():
    """The bootstrap refuses a group of one as well (0.7.0).

    Before 0.7.0 this test pinned the opposite. It ran the bootstrap and
    checked only the point difference. A group of one resamples to the same
    mean every time, so its sampling error never enters the interval and the
    interval reads narrower than the data support.
    """
    from evalaudit import InsufficientDataError

    with pytest.raises(InsufficientDataError, match="at least 2 items"):
        compare_independent([1.5], [1.0, 2.0, 3.0], method="bootstrap", seed=1)


# --------------------------------------------------------------------------
# Independent bootstrap, continuous data
#
# A percentile bootstrap written out here must give the same bounds from the
# same seed. On a large normal sample the interval must land near Welch's,
# taken from statsmodels. A simulation on normal data with unequal group
# sizes checks that the 95% interval covers the true difference about 95% of
# the time. On skewed data it covers less than that. The skewed test measures
# that shortfall and guards against it growing.
# --------------------------------------------------------------------------

def reference_independent_bootstrap(a, b, confidence, n_boot, seed):
    """Percentile bootstrap of mean(a) - mean(b), each group resampled on
    its own. Draws A's index matrix first and then B's, from one generator."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    draws_a = rng.integers(0, a.size, size=(n_boot, a.size))
    draws_b = rng.integers(0, b.size, size=(n_boot, b.size))
    diffs = a[draws_a].mean(axis=1) - b[draws_b].mean(axis=1)
    tail = (1 - confidence) / 2
    return np.quantile(diffs, tail), np.quantile(diffs, 1 - tail)


# Changed in 0.7.0 wave 5. The small case was 2 and 6, which a permutation
# test cannot split apart at 95% or 99%, so the bootstrap now refuses it.
# 4 and 6 is the smallest case with a group of 6 that runs at all three.
@pytest.mark.parametrize("confidence", [0.90, 0.95, 0.99])
@pytest.mark.parametrize("n_a, n_b", [(15, 40), (40, 15), (4, 6)])
def test_independent_bootstrap_matches_reference(n_a, n_b, confidence):
    rng = np.random.default_rng(11)
    a = rng.exponential(1.2, n_a)
    b = rng.normal(0.8, 0.5, n_b)
    r = compare_independent(
        a, b, method="bootstrap", confidence=confidence, n_boot=3000, seed=5,
    )
    lo, hi = reference_independent_bootstrap(a, b, confidence, 3000, 5)
    assert r.method == "bootstrap"
    assert r.paired is False
    assert r.confidence == confidence
    assert r.ci_low == pytest.approx(lo, abs=1e-12)
    assert r.ci_high == pytest.approx(hi, abs=1e-12)


def test_independent_bootstrap_near_welch_on_large_normal_sample():
    """With many items per group the bootstrap distribution of the
    difference is close to normal, so its percentile interval should sit
    close to Welch's. The tolerance is a tenth of Welch's half-width, which
    is several times the Monte Carlo error from 4000 resamples."""
    rng = np.random.default_rng(8)
    a = rng.normal(0.3, 1.0, 1000)
    b = rng.normal(0.0, 2.0, 1600)
    r = compare_independent(a, b, method="bootstrap", n_boot=4000, seed=2)
    lo, hi = statsmodels_means(a, b).tconfint_diff(alpha=0.05, usevar="unequal")
    tol = 0.1 * (hi - lo) / 2
    assert r.ci_low == pytest.approx(lo, abs=tol)
    assert r.ci_high == pytest.approx(hi, abs=tol)


TRUE_INDEPENDENT_DIFF = 0.5


def independent_bootstrap_coverage(draw, trials=1000):
    """Share of trials whose 95% bootstrap CI contains TRUE_INDEPENDENT_DIFF.
    With 1000 trials the standard error of the rate is about 0.007."""
    rng = np.random.default_rng(44)
    covered = 0
    for _ in range(trials):
        a, b = draw(rng)
        r = compare_independent(
            a, b, method="bootstrap", n_boot=1000,
            seed=int(rng.integers(1_000_000)),
        )
        if r.ci_low <= TRUE_INDEPENDENT_DIFF <= r.ci_high:
            covered += 1
    return covered / trials


def test_independent_bootstrap_coverage_normal():
    """Normal data with unequal sizes and unequal spreads. The small group is
    the tight one.

    This test runs 1000 trials and measures 0.941. The exact 95% interval on
    941 of 1000 is 0.925 to 0.955. It contains 0.95, so this run on its own
    cannot tell its coverage apart from 95%.

    A separate run of 5000 trials is recorded on line 49 of
    examples/independent_bootstrap_coverage_study.py. It measured 0.9406,
    and its exact 95% interval, 0.9337 to 0.9470, excludes 0.95. The
    5,000-trial study includes the same first 1,000 trials used by this
    test. It extends the simulation rather than providing an independent
    replication.

    Band arithmetic. An independent run in
    examples/coverage_validation_study.py, 5,000 datasets on seed 2408,
    measured 0.9400 with a standard error of 0.0034. The band is 0.9400
    plus or minus 3.29 times sqrt(0.94 * 0.06 / 1000 + 0.0034 ** 2) =
    0.0271, so 0.913 to 0.968, a false-alarm rate of 0.001. The low edge
    stays at the old 0.92, which fails a correct implementation about 0.4%
    of the time on a fresh seed. Power against a true coverage moved by 3
    and 1.5 points down and 1.5 and 3 up: 0.85, 0.25, 0.02, 0.62.
    """
    rate = independent_bootstrap_coverage(lambda rng: (
        rng.normal(0.5, 1.0, 30), rng.normal(0.0, 2.0, 90),
    ))
    assert 0.92 <= rate <= 0.968, f"coverage was {rate:.3f}"


def test_independent_bootstrap_skewed_undercoverage_guard():
    """A regression guard on a known shortfall. It does not show nominal
    coverage.

    On right-skewed data at small sizes the percentile bootstrap covers less
    than it claims. Exponential scores with means 1.5 and 1.0 on 40 and 120
    items cover at 0.929 here. The exact 95% interval on 929 of 1000 is
    0.911 to 0.944, which excludes 0.95. The same procedure at 5000 trials,
    in examples/independent_bootstrap_coverage_study.py, records 0.926 at
    25 and 60 items, 0.930 at 40 and 120, and 0.945 at 100 and 300. The
    figures given here before, 0.920, 0.927 and 0.945, came from a
    5000-trial run whose seed was not recorded, so that run cannot be
    repeated. That does not show its figures were wrong. The shortfall is
    documented in the compare_independent docstring and the README.

    This test fails if coverage drops further. Its upper bound sits above
    0.95, so it still passes if the shortfall closes, and it cannot tell
    the documentation has gone stale. Rerun the example script and check
    the documented figures whenever the bootstrap changes.

    Band arithmetic. An independent run in
    examples/coverage_validation_study.py, 5,000 datasets on seed 2409,
    measured 0.9284 with a standard error of 0.0036. The band is 0.9284
    plus or minus 3.29 times sqrt(0.9284 * 0.0716 / 1000 + 0.0036 ** 2) =
    0.0293, so 0.899 to 0.958, a false-alarm rate of 0.001. The low edge
    stays at the old 0.91, which fails a correct implementation about 1.2%
    of the time on a fresh seed. The upper edge, 0.958, still sits above
    0.95. Power against a true coverage moved by 3 and 1.5 points down and
    1.5 and 3 up: 0.88, 0.33, 0.02, 0.50.
    """
    rate = independent_bootstrap_coverage(lambda rng: (
        rng.exponential(1.5, 40), rng.exponential(1.0, 120),
    ))
    assert 0.91 <= rate <= 0.958, f"coverage was {rate:.3f}"


# --------------------------------------------------------------------------
# Welch's t, continuous independent samples
#
# The interval is checked against statsmodels CompareMeans, which shares no
# code with compare_independent. The p-value is checked against
# scipy.stats.ttest_ind with equal_var=False, and against statsmodels as
# well. Since 0.7.0 the implementation computes the p-value itself from the
# Welch t and degrees of freedom, so both checks are independent of it.
#
# Every fixture has unequal variances and unequal group sizes. On equal
# variances with equal sizes Welch and Student agree, so a fixture like that
# passes whichever of the two the code computes.
# --------------------------------------------------------------------------

# Each case is (items in A, spread of A, items in B, spread of B).
WELCH_CASES = {
    # The small group is the tight one. Student's pooled variance is carried
    # by the wide group, and its interval comes out about twice as wide.
    "small-tight-vs-large-wide": (12, 0.05, 70, 0.30),
    # The small group is the wide one. Student's interval comes out well
    # under half as wide.
    "small-wide-vs-large-tight": (12, 0.30, 70, 0.05),
}


def welch_samples(case):
    n_a, sd_a, n_b, sd_b = WELCH_CASES[case]
    rng = np.random.default_rng(3)
    return rng.normal(0.62, sd_a, n_a), rng.normal(0.55, sd_b, n_b)


def statsmodels_means(a, b):
    return CompareMeans(DescrStatsW(a), DescrStatsW(b))


@pytest.mark.parametrize("case", sorted(WELCH_CASES))
def test_welch_fixtures_can_tell_welch_from_student(case):
    """The fixtures, checked for the property they exist to have.

    If the Welch and Student intervals came out close, an implementation
    computing Student's would pass every Welch test below.
    """
    a, b = welch_samples(case)
    means = statsmodels_means(a, b)
    welch_lo, welch_hi = means.tconfint_diff(alpha=0.05, usevar="unequal")
    student_lo, student_hi = means.tconfint_diff(alpha=0.05, usevar="pooled")
    ratio = (welch_hi - welch_lo) / (student_hi - student_lo)
    assert not 0.67 < ratio < 1.5, (
        f"Welch and Student widths are within a factor of {ratio:.2f}"
    )


@pytest.mark.parametrize("case", sorted(WELCH_CASES))
def test_welch_interval_matches_statsmodels(case):
    a, b = welch_samples(case)
    r = compare_independent(a, b, method="t")
    lo, hi = statsmodels_means(a, b).tconfint_diff(alpha=0.05, usevar="unequal")
    assert r.method == "t"
    assert r.paired is False
    assert r.binary is False
    assert r.n == a.size + b.size
    assert r.difference == pytest.approx(a.mean() - b.mean(), abs=1e-12)
    assert r.ci_low == pytest.approx(lo, abs=1e-10)
    assert r.ci_high == pytest.approx(hi, abs=1e-10)


@pytest.mark.parametrize("case", sorted(WELCH_CASES))
def test_welch_p_value_matches_scipy_and_statsmodels(case):
    a, b = welch_samples(case)
    r = compare_independent(a, b, method="t")
    assert r.p_value == pytest.approx(
        stats.ttest_ind(a, b, equal_var=False).pvalue, abs=1e-12
    )
    assert r.p_value == pytest.approx(
        statsmodels_means(a, b).ttest_ind(usevar="unequal")[1], abs=1e-10
    )


@pytest.mark.parametrize("confidence", [0.50, 0.80, 0.90, 0.99])
def test_welch_interval_follows_the_confidence_level(confidence):
    """None of these levels is 0.95, so a critical value fixed at the
    default fails every case."""
    a, b = welch_samples("small-tight-vs-large-wide")
    r = compare_independent(a, b, method="t", confidence=confidence)
    lo, hi = statsmodels_means(a, b).tconfint_diff(
        alpha=1 - confidence, usevar="unequal"
    )
    assert r.confidence == confidence
    assert r.ci_low == pytest.approx(lo, abs=1e-10)
    assert r.ci_high == pytest.approx(hi, abs=1e-10)


def test_welch_at_two_items_per_group():
    """The smallest groups the single-item guard lets through.

    The spreads differ by a factor of twenty, so the Welch-Satterthwaite
    degrees of freedom sit near 1 where Student would use 2.
    """
    a = np.array([0.40, 0.44])
    b = np.array([0.10, 0.90])
    r = compare_independent(a, b, method="t")
    lo, hi = statsmodels_means(a, b).tconfint_diff(alpha=0.05, usevar="unequal")
    assert r.ci_low == pytest.approx(lo, abs=1e-10)
    assert r.ci_high == pytest.approx(hi, abs=1e-10)
    assert r.p_value == pytest.approx(
        stats.ttest_ind(a, b, equal_var=False).pvalue, abs=1e-12
    )


# --------------------------------------------------------------------------
# Public surface
# --------------------------------------------------------------------------

def test_comparisons_return_comparison_result():
    """Both entry points return the same public type.

    It is named for what it is rather than for the paired case, since
    compare_independent returns one too.
    """
    paired = compare_paired([1, 0, 1, 1], [0, 0, 1, 1])
    independent = compare_independent([1, 0, 1, 1], [0, 0, 1])
    assert isinstance(paired, ComparisonResult)
    assert isinstance(independent, ComparisonResult)
    assert paired.paired is True
    assert independent.paired is False


# --------------------------------------------------------------------------
# Wilcoxon, exact distribution
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "n, critical",
    [
        (6, 0), (7, 2), (8, 3), (9, 5), (10, 8), (11, 10), (12, 13),
        (13, 17), (14, 21), (15, 25), (16, 29), (17, 34), (18, 40),
        (20, 52), (25, 89),
    ],
)
def test_signed_rank_trim_matches_published_table(n, critical):
    """The number of Walsh averages trimmed is the test's critical value.

    These are the published two-sided 5% critical values for the signed-rank
    statistic, the same ones printed in the back of a statistics textbook.
    They are an outside check on the distribution built by
    _signed_rank_counts, in the same spirit as checking McNemar against
    statsmodels.
    """
    assert _signed_rank_trim(n, 0.95, exact=True) == critical


def test_wilcoxon_uses_the_exact_p_value_when_it_applies():
    """Below the size cap, with no ties, the p-value is the exact one."""
    rng = np.random.default_rng(4)
    d = rng.normal(0.4, 1.0, 30)
    r = compare_paired(d, np.zeros(30), method="wilcoxon")
    assert r.p_value == pytest.approx(
        stats.wilcoxon(d, method="exact").pvalue, rel=1e-12
    )


def test_wilcoxon_falls_back_together_past_the_size_cap():
    """Over the cap both the test and the interval use the approximation.

    The point is that they move together. A p-value from the exact
    distribution next to an interval from the normal approximation would be
    two different tests printed on one line.
    """
    rng = np.random.default_rng(5)
    d = rng.normal(0.3, 1.0, 80)
    r = compare_paired(d, np.zeros(80), method="wilcoxon")
    assert r.p_value == pytest.approx(
        stats.wilcoxon(d, method="approx").pvalue, rel=1e-12
    )


def test_wilcoxon_interval_and_test_agree():
    """The interval clears zero exactly when the signed-rank test rejects.

    Both now come from the same distribution, so this holds sample by
    sample rather than on average.
    """
    rng = np.random.default_rng(3)
    for _ in range(250):
        n = int(rng.integers(6, 51))
        d = rng.normal(rng.uniform(-0.9, 0.9), 1.0, n)
        r = compare_paired(d, np.zeros(n), method="wilcoxon")
        assert (r.p_value < 0.05) is (not r.crosses_zero), (
            f"n={n}: p={r.p_value:.5f} but the interval is "
            f"({r.ci_low:.4f}, {r.ci_high:.4f})"
        )


def test_wilcoxon_drops_tied_items_everywhere_or_nowhere():
    """Items the two systems tied on leave the test, the estimate and the
    interval together.

    The signed-rank test drops zero differences, so if the Walsh averages
    kept them the interval would be built on a different set of items than
    the p-value beside it.
    """
    d = np.array([0.0, 0.0, 1.0, -2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    r = compare_paired(d, np.zeros(len(d)), method="wilcoxon")
    nonzero = d[d != 0]
    assert r.p_value == pytest.approx(
        stats.wilcoxon(nonzero, method="exact").pvalue, rel=1e-12
    )
    assert (r.p_value < 0.05) is (not r.crosses_zero)


def test_wilcoxon_coverage():
    """The exact interval should cover the true shift about 95% of the time.

    Band arithmetic. On continuous symmetric data the exact signed-rank
    interval covers at exactly its achieved level, which at n = 20 is one
    minus twice the null probability of a rank sum at or below the trim of
    52. That probability is 25,397 of the 1,048,576 sign patterns, so the
    level is 0.951559. examples/coverage_validation_study.py computes it
    from a generating function and measured 0.9522 over 10,000 datasets.
    The band is the binomial 0.0005 and 0.9995 quantiles of 1,600 draws at
    0.951559, 0.93312 to 0.96813, rounded out to 0.933 and 0.969. The
    false-alarm rate is 0.001 by construction, and 0.0007 after rounding.
    Seed 11 gives 0.9500. Power against a true coverage moved by 3 and 1.5
    points down and 1.5 and 3 up is 0.96, 0.27, 0.29, 1.00. Each dataset
    costs about 1.2 ms, so 1,600 keeps the test near 2 s where 4,000 would
    take about 5 s. Until 0.7.0 this ran 400 datasets, where the band was
    0.912 to 0.983 and a 1.5-point move was caught 2% of the time.
    """
    rng = np.random.default_rng(11)
    true_shift = 0.5
    trials = 1600
    covered = 0
    for _ in range(trials):
        d = rng.normal(true_shift, 1.0, 20)
        r = compare_paired(d, np.zeros(20), method="wilcoxon")
        if r.ci_low <= true_shift <= r.ci_high:
            covered += 1
    rate = covered / trials
    assert 0.933 <= rate <= 0.969, f"coverage was {rate:.4f}"


# --------------------------------------------------------------------------
# Wilcoxon on binary data, where every difference is the same size
# --------------------------------------------------------------------------

def test_wilcoxon_uses_the_tie_corrected_variance():
    """Rubric scores where every item that moved, moved by the same amount.

    The differing items all differ by 2, so their ranks are one large tie
    and the variance correction is at its biggest. Without it the interval
    would be drawn from a wider distribution than the p-value printed
    beside it. Binary data would show the same structure and is the reason
    the correction exists, but compare_paired refuses that combination now,
    so the case is built from a 1 to 5 scale instead.
    """
    a = np.array([5.0] * 25 + [1.0] * 11 + [4.0] * 4 + [3.0] * 20)
    b = np.array([3.0] * 25 + [3.0] * 11 + [3.0] * 4 + [3.0] * 20)
    d = a - b
    # Three distinct shifts clears the guard, and 36 of the 40 differing
    # items still share one magnitude, so the tie group stays large.
    assert set(np.unique(d)) == {-2.0, 0.0, 1.0, 2.0}

    r = compare_paired(a, b, method="wilcoxon")
    differing = d[d != 0]

    # The p-value is scipy's approximation on the items that differ.
    assert r.p_value == pytest.approx(
        stats.wilcoxon(differing, method="approx").pvalue, rel=1e-12
    )

    # Two tie groups, 36 differences of size 2 and 4 of size 1.
    n = differing.size
    assert n == 40
    correction = float(36**3 - 36) + float(4**3 - 4)
    assert _tie_correction(differing) == correction

    z = stats.norm.ppf(0.975)
    spread = n * (n + 1) * (2 * n + 1) - correction / 2
    expected = int(np.floor(n * (n + 1) / 4 - z * np.sqrt(spread / 24)))
    assert _signed_rank_trim(n, 0.95, False, correction) == expected

    # Leaving the correction out would trim from a different distribution.
    assert _signed_rank_trim(n, 0.95, False) != expected


def test_wilcoxon_refuses_binary_data():
    """Binary scores and the signed-rank interval do not go together.

    Every difference is -1, 0 or 1, so every Walsh average is one of five
    values and the interval can only land on that lattice. On 600 simulated
    binary samples it put a bound exactly on zero beside a rejecting p-value
    on 27% of them, 59% of those where the p-value rejected
    (examples/compare_docstring_claims_study.py). Returning a number that
    argues with the number beside it is
    worse than refusing, so compare_paired refuses and names the method
    that handles this data properly.
    """
    a = np.array([1.0] * 25 + [0.0] * 11 + [1.0] * 20 + [0.0] * 14)
    b = np.array([0.0] * 25 + [1.0] * 11 + [1.0] * 20 + [0.0] * 14)

    with pytest.raises(ValueError, match="mcnemar"):
        compare_paired(a, b, method="wilcoxon")

    # The message has to name the cause, not just refuse.
    with pytest.raises(ValueError, match="distinct non-zero differences"):
        compare_paired(a, b, method="wilcoxon")
    with pytest.raises(ValueError, match="three-value lattice"):
        compare_paired(a, b, method="wilcoxon")

    # The route the caller is pointed at works on the same data.
    assert compare_paired(a, b, method="mcnemar").method == "mcnemar"
    assert compare_paired(a, b).method == "mcnemar"


def test_wilcoxon_refuses_scores_that_only_look_binary():
    """A rubric using two of its levels is the 0/1 problem in disguise.

    Scores of 3 and 5 differ by plus or minus 2, which gives Walsh averages
    of -2, 0 and 2. That is the same three-value lattice 0/1 data produces,
    so the guard has to catch it on the shape of the differences rather
    than on the scores being 0 and 1.
    """
    a = [3.0, 5.0, 3.0, 5.0, 5.0, 3.0, 5.0, 5.0]
    b = [5.0, 5.0, 3.0, 3.0, 5.0, 5.0, 3.0, 3.0]
    assert set(np.unique(np.asarray(a) - np.asarray(b))) == {-2.0, 0.0, 2.0}

    with pytest.raises(ValueError, match="distinct"):
        compare_paired(a, b, method="wilcoxon")

    # McNemar is not the way out here, since this is not 0/1 data.
    with pytest.raises(ValueError, match="binary 0/1"):
        compare_paired(a, b, method="mcnemar")
    # Changed in 0.7.0 wave 5. These 8 items differ on 5, below the 6 a
    # paired interval needs at 95%, so the bootstrap way out is shown on
    # the same items twice over.
    with pytest.raises(InsufficientDataError, match="at least 6 items"):
        compare_paired(a, b, method="bootstrap", seed=1)
    assert compare_paired(a * 2, b * 2, method="bootstrap", seed=1).method == "bootstrap"


def test_wilcoxon_reports_the_analysed_item_count():
    """Tied items leave the test, so they leave the reported n as well.

    Counting them would overstate how much evidence the interval rests on.

    Changed in 0.7.0 wave 5. Three items differed, which a paired interval
    now refuses at 95%, so three more differing items replace three ties.
    """
    a = [5.0, 4, 1, 6, 2, 0.5, 3, 3, 3, 3, 3, 3]
    b = [3.0, 3, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3]
    differing = int(np.sum(np.asarray(a) != np.asarray(b)))
    assert differing == 6

    r = compare_paired(a, b, method="wilcoxon")
    assert r.n == differing
    assert f"n={differing}" in r.summary()


def test_wilcoxon_counts_nothing_when_every_item_ties():
    """No item carried a signed difference, so the analysed count is zero."""
    r = compare_paired([2.5, 4.0, 3.5], [2.5, 4.0, 3.5], method="wilcoxon")
    assert r.n == 0
    assert r.p_value == pytest.approx(1.0)
    assert r.difference == pytest.approx(0.0)


# --------------------------------------------------------------------------
# Counts of one
# --------------------------------------------------------------------------

def test_one_changed_item_is_counted_in_the_singular():
    """One item, and it changed. The summary said "1 of 1 items changed"."""
    r = compare_paired([1], [0])
    assert (r.method, r.n, r.n_discordant) == ("mcnemar", 1, 1)
    assert r.summary() == (
        "Difference 100.0% (95% CI: -58.7% to 100.0%, paired, n=1). The "
        "interval includes zero, so the data cannot show that either system "
        "is better. That does not mean the two are level. 1 of 1 item changed "
        "between systems."
    )


# --------------------------------------------------------------------------
# Missing scores
#
# A NaN used to flow through to NaN bounds. The comparison then read as one
# whose interval clears zero, because a NaN fails every test of crossing it,
# and the audit printed a direction off a margin nobody measured.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_paired_rejects_non_finite_scores(bad):
    with pytest.raises(ValueError, match="finite"):
        compare_paired([0.2, bad, 0.8], [0.1, 0.3, 0.7])
    with pytest.raises(ValueError, match="finite"):
        compare_paired([0.1, 0.3, 0.7], [0.2, bad, 0.8])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_independent_rejects_non_finite_scores(bad):
    with pytest.raises(ValueError, match="finite"):
        compare_independent([0.2, bad, 0.8], [0.1, 0.3, 0.7, 0.5])
    with pytest.raises(ValueError, match="finite"):
        compare_independent([0.1, 0.3, 0.7, 0.5], [0.2, bad, 0.8])


# Each message names the argument that holds the bad score. One is counted in
# the singular and two in the plural, and each message is compared whole.

def test_paired_names_a_when_it_holds_one_non_finite_score():
    with pytest.raises(ValueError) as refused:
        compare_paired([0.2, np.nan, 0.8], [0.1, 0.3, 0.7])
    assert str(refused.value) == (
        "a must be finite numbers, got 1 missing or infinite value, at "
        "position 1. Drop or fill that item before computing an interval"
    )


def test_paired_names_b_when_it_holds_one_non_finite_score():
    with pytest.raises(ValueError) as refused:
        compare_paired([0.1, 0.3, 0.7], [0.2, np.inf, 0.8])
    assert str(refused.value) == (
        "b must be finite numbers, got 1 missing or infinite value, at "
        "position 1. Drop or fill that item before computing an interval"
    )


def test_paired_counts_two_non_finite_scores_from_the_first():
    with pytest.raises(ValueError) as refused:
        compare_paired([0.1, np.nan, -np.inf], [0.2, 0.3, 0.8])
    assert str(refused.value) == (
        "a must be finite numbers, got 2 missing or infinite values, the "
        "first at position 1. Drop or fill those items before computing an "
        "interval"
    )


def test_independent_names_a_when_it_holds_one_non_finite_score():
    with pytest.raises(ValueError) as refused:
        compare_independent([0.2, -np.inf, 0.8], [0.1, 0.3, 0.7, 0.5])
    assert str(refused.value) == (
        "a must be finite numbers, got 1 missing or infinite value, at "
        "position 1. Drop or fill that item before computing an interval"
    )


def test_independent_names_b_when_it_holds_one_non_finite_score():
    with pytest.raises(ValueError) as refused:
        compare_independent([0.1, 0.3, 0.7, 0.5], [0.2, np.nan, 0.8])
    assert str(refused.value) == (
        "b must be finite numbers, got 1 missing or infinite value, at "
        "position 1. Drop or fill that item before computing an interval"
    )


def test_independent_counts_two_non_finite_scores_from_the_first():
    with pytest.raises(ValueError) as refused:
        compare_independent([0.1, 0.3, 0.7, 0.5], [np.nan, 0.3, np.inf])
    assert str(refused.value) == (
        "b must be finite numbers, got 2 missing or infinite values, the "
        "first at position 0. Drop or fill those items before computing an "
        "interval"
    )


# --------------------------------------------------------------------------
# 0.7.0 input and minimum-data rules (EA-006, EA-007, EA-008, EA-009,
# EA-010, EA-014, EA-025, EA-026, EA-029, NEW-04)
#
# Reference values come from scipy, statsmodels, hand calculation or
# exhaustive enumeration, never from the function under test.
# --------------------------------------------------------------------------

import math  # noqa: E402
import re  # noqa: E402
import warnings  # noqa: E402
from contextlib import contextmanager  # noqa: E402

import pandas as pd  # noqa: E402

from evalaudit import InsufficientDataError  # noqa: E402


@contextmanager
def no_runtime_warnings():
    """A stray RuntimeWarning fails the test, so a refusal that comes after
    a NaN or a division by zero has already happened does not pass."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


@contextmanager
def recorded_warnings():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield caught


# EA-006. One paired item, or differences that are all the same, give the
# paired bootstrap a resampling distribution that is one point. It returned
# an interval of width zero, and audit read that as "The headline margin
# clears zero" for two systems scored on a single item.

@pytest.mark.parametrize("method", ["bootstrap", "auto"])
def test_paired_bootstrap_refuses_a_single_item(method):
    with no_runtime_warnings(), pytest.raises(InsufficientDataError) as refused:
        compare_paired([0.9], [0.1], method=method, seed=0)
    message = str(refused.value)
    assert message.startswith("a and b must hold at least 6 paired items")
    assert "got 1" in message
    assert "sampling error" in message


@pytest.mark.parametrize(
    "a, b, shown",
    [
        # Binary fractions, so every difference is exactly 0.25 in floats.
        ([0.5, 0.75, 1.0, 1.25, 1.5], [0.25, 0.5, 0.75, 1.0, 1.25], "0.25"),
        ([0.75] * 5, [0.25] * 5, "0.5"),
        ([0.5, 0.6, 0.7], [0.5, 0.6, 0.7], "0"),
    ],
    ids=["shifted-copy", "two-constants", "identical-systems"],
)
@pytest.mark.parametrize("method", ["bootstrap", "auto"])
def test_paired_bootstrap_refuses_identical_differences(a, b, shown, method):
    d = np.asarray(a) - np.asarray(b)
    assert np.all(d == d[0]), "the fixture must have one difference"
    with no_runtime_warnings(), pytest.raises(InsufficientDataError) as refused:
        compare_paired(a, b, method=method, seed=0)
    message = str(refused.value)
    assert message.startswith("a - b must vary across items")
    assert f"differences that are all {shown}" in message
    assert "sampling error" in message


@pytest.mark.parametrize(
    "a, b",
    [([1, 0, 1, 1], [1, 0, 1, 1]), ([1, 1, 1], [0, 0, 0]), ([1], [0])],
    ids=["no-changes", "every-item-moved-up", "one-item"],
)
def test_paired_bootstrap_on_binary_points_to_mcnemar(a, b):
    with pytest.raises(InsufficientDataError) as refused:
        compare_paired(a, b, method="bootstrap", seed=0)
    assert "method='mcnemar'" in str(refused.value)
    assert compare_paired(a, b).method == "mcnemar"


@pytest.mark.parametrize(
    "a, b, n1, n2",
    [
        ([1.5], [1.0, 2.0, 3.0], 1, 3),
        ([1.0, 2.0, 3.0], [1.5], 3, 1),
        ([0.9], [0.1], 1, 1),
    ],
    ids=["first-group-of-one", "second-group-of-one", "both-groups-of-one"],
)
@pytest.mark.parametrize("method", ["bootstrap", "auto"])
def test_independent_bootstrap_refuses_a_group_of_one(a, b, n1, n2, method):
    """A group of one resamples to the same mean every time, so the interval
    leaves that group's sampling error out and reads narrower than it is."""
    with no_runtime_warnings(), pytest.raises(InsufficientDataError) as refused:
        compare_independent(a, b, method=method, seed=0)
    message = str(refused.value)
    assert message.startswith("a and b must each hold at least 2 items")
    assert f"got {n1} and {n2}" in message
    assert "sampling error" in message


@pytest.mark.parametrize(
    "a, b",
    [([0.5] * 3, [0.5] * 4), ([0.5] * 3, [0.75] * 4)],
    ids=["same-constant", "different-constants"],
)
@pytest.mark.parametrize("method", ["bootstrap", "auto"])
def test_independent_bootstrap_refuses_two_constant_groups(a, b, method):
    with no_runtime_warnings(), pytest.raises(InsufficientDataError) as refused:
        compare_independent(a, b, method=method, seed=0)
    message = str(refused.value)
    assert message.startswith("a and b must not both be constant")
    assert "sampling error" in message


def test_independent_bootstrap_on_constant_binary_groups_points_to_score():
    with pytest.raises(InsufficientDataError) as refused:
        compare_independent([1] * 5, [0] * 6, method="bootstrap", seed=0)
    assert "method='score'" in str(refused.value)
    assert compare_independent([1] * 5, [0] * 6).method == "score"


def test_independent_bootstrap_with_one_constant_group_matches_reference():
    """One constant group is fine. The other group's spread is the whole
    interval, and the bounds match the bootstrap written out in this file."""
    a = np.array([0.5] * 6)
    b = np.random.default_rng(2).normal(0.3, 0.2, 9)
    r = compare_independent(a, b, method="bootstrap", n_boot=3000, seed=5)
    lo, hi = reference_independent_bootstrap(a, b, 0.95, 3000, 5)
    assert r.ci_low == pytest.approx(lo, abs=1e-12)
    assert r.ci_high == pytest.approx(hi, abs=1e-12)


def test_paired_bootstrap_at_two_items_matches_enumeration():
    """Two differences, -0.3 and 0.5, give resample means -0.3, 0.1 and 0.5
    with probabilities 1/4, 1/2 and 1/4. Each end carries more than 2.5%,
    so the 95% percentile interval would be -0.3 to 0.5.

    Changed in 0.7.0 wave 5. That interval came back before. Two items
    that differ give a sign-flip test 4 patterns and a smallest p of 0.5,
    so it is now refused, and the enumeration is why."""
    a, b = [0.2, 0.8], [0.5, 0.3]
    with pytest.raises(InsufficientDataError) as refused:
        compare_paired(a, b, method="bootstrap", n_boot=20000, seed=1)
    message = str(refused.value)
    assert message.startswith("a and b must differ on at least 6 items")
    assert "got 2." in message
    assert "cannot reach p below 0.5," in message


# EA-009. Welch's t on constant groups.

@pytest.mark.parametrize(
    "a, b",
    [([0.5] * 3, [0.5] * 4), ([0.5] * 3, [0.75] * 4), ([2.0] * 2, [-1.0] * 2)],
    ids=["same-constant", "different-constants", "two-each"],
)
def test_welch_refuses_two_constant_groups(a, b):
    """No variance in either group means no standard error. This used to
    die with a bare ZeroDivisionError."""
    with no_runtime_warnings(), pytest.raises(InsufficientDataError) as refused:
        compare_independent(a, b, method="t")
    message = str(refused.value)
    assert message.startswith("a and b must not both be constant for the t method")


@pytest.mark.parametrize("constant_first", [True, False])
def test_welch_with_one_constant_group_matches_scipy(constant_first):
    """One constant group leaves the other's variance as the whole standard
    error, and the Welch degrees of freedom fall to that group's n - 1.

    The reference interval is the Welch-Satterthwaite formula worked out
    here by hand. scipy's ttest_ind result gained df and
    confidence_interval in SciPy 1.11, and the package supports 1.9, so
    only its p-value is read (TESTS-4)."""
    const = np.array([0.5] * 5)
    varied = np.array([0.7, 0.8, 0.6, 0.9, 0.65, 0.75])
    a, b = (const, varied) if constant_first else (varied, const)
    with no_runtime_warnings():
        r = compare_independent(a, b, method="t")
    v_a = a.var(ddof=1) / a.size
    v_b = b.var(ddof=1) / b.size
    df = (v_a + v_b) ** 2 / (v_a**2 / (a.size - 1) + v_b**2 / (b.size - 1))
    assert df == pytest.approx(varied.size - 1, abs=1e-12)
    se = math.sqrt(v_a + v_b)
    half_welch = stats.t.ppf(0.975, df) * se
    assert r.ci_low == pytest.approx(a.mean() - b.mean() - half_welch, abs=1e-12)
    assert r.ci_high == pytest.approx(a.mean() - b.mean() + half_welch, abs=1e-12)
    assert r.p_value == pytest.approx(
        2 * stats.t.sf(abs(a.mean() - b.mean()) / se, df), abs=1e-12
    )
    # scipy warns about precision loss on the constant group. The warning
    # is about its own moment code and says nothing about the answer.
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        ref = stats.ttest_ind(a, b, equal_var=False)
    assert r.p_value == pytest.approx(ref.pvalue, abs=1e-12)
    # By hand from the definition, as a check on scipy too.
    half = stats.t.ppf(0.975, varied.size - 1) * varied.std(ddof=1) / math.sqrt(varied.size)
    diff = a.mean() - b.mean()
    assert r.ci_low == pytest.approx(diff - half, abs=1e-12)
    assert r.ci_high == pytest.approx(diff + half, abs=1e-12)


def test_welch_with_tiny_but_real_spread_still_computes():
    a = np.array([0.5, 0.5 + 1e-12, 0.5, 0.5 + 2e-12])
    b = np.array([0.25, 0.25, 0.25 + 3e-12, 0.25])
    r = compare_independent(a, b, method="t")
    lo, hi = statsmodels_means(a, b).tconfint_diff(alpha=0.05, usevar="unequal")
    assert r.ci_low == pytest.approx(lo, abs=1e-14)
    assert r.ci_high == pytest.approx(hi, abs=1e-14)
    assert r.ci_low < r.ci_high


def test_welch_refuses_groups_whose_variances_underflow():
    """Scores near 1e-170 vary, but their squared deviations fall below the
    smallest float, so both variances are exactly 0. The degrees of freedom
    then divided zero by zero in Python floats, a bare ZeroDivisionError."""
    a = [1e-170, 2e-170, 3e-170]
    b = [1e-170, 1.5e-170, 4e-170]
    assert np.var(a, ddof=1) == 0.0 and np.var(b, ddof=1) == 0.0
    with no_runtime_warnings(), pytest.raises(ValueError) as refused:
        compare_independent(a, b, method="t")
    assert str(refused.value).startswith("a and b must vary by enough")
    assert not isinstance(refused.value, InsufficientDataError)


def test_welch_single_item_refusal_is_insufficient_data_and_names_no_bootstrap():
    """The bootstrap refuses a group of one now too, so the t refusal no
    longer sends the caller there."""
    with pytest.raises(InsufficientDataError) as refused:
        compare_independent([1.5], [1.0, 2.0, 3.0], method="t")
    assert "at least 2 items per group" in str(refused.value)
    assert "bootstrap" not in str(refused.value)


# NEW-04. Welch's t on 0/1 data can print a bound past 100%. score_ci
# already refuses t on 0/1 data for that reason.

def test_welch_refuses_binary_data_that_ran_past_100_percent():
    """19 of 20 against 0 of 20. Welch gave 84.5% to 105.5%. The score
    interval on the same data stays inside 100%."""
    a, b = [1] * 19 + [0], [0] * 20
    with pytest.raises(ValueError) as refused:
        compare_independent(a, b, method="t")
    message = str(refused.value)
    assert message.startswith("a and b must be continuous scores for the t method")
    assert "method='score'" in message
    assert not isinstance(refused.value, InsufficientDataError)
    assert compare_independent(a, b, method="score").ci_high <= 1.0


@pytest.mark.parametrize(
    "a, b",
    [([1, 0, 1, 1], [0, 0, 1]), ([True, False, True], [False, False, True])],
    ids=["ints", "bools"],
)
def test_welch_refuses_any_binary_pair(a, b):
    with pytest.raises(ValueError, match=re.escape("method='score'")):
        compare_independent(a, b, method="t")


def test_welch_still_runs_when_only_one_group_is_binary():
    """A continuous group that happens to hold 0s and 1s is not 0/1 data."""
    a = np.array([0.0, 1.0, 1.0, 0.0, 1.0])
    b = np.array([0.2, 0.5, 0.9, 0.4])
    r = compare_independent(a, b, method="t")
    lo, hi = statsmodels_means(a, b).tconfint_diff(alpha=0.05, usevar="unequal")
    assert r.ci_low == pytest.approx(lo, abs=1e-10)
    assert r.ci_high == pytest.approx(hi, abs=1e-10)


# Every path at n = 0, 1 and 2, on constant data and on a tiny real spread.
# Each row says what the call does. "ok" means finite bounds and a p-value.
#
# Changed in 0.7.0 wave 5. A paired interval needs 6 items that differ at
# 95%, and an independent bootstrap needs groups a permutation test can
# split apart, so the two-item rows are refused. The tiny spread gained a
# sixth item, so it still shows a real spread of 1e-12 is not rounding.
#
# Changed in 0.7.0 after the second review. The signed-rank refusal for
# fewer than three distinct differences raises InsufficientDataError, since
# the data are valid and too uniform for the method, so its rows read I.

TINY_A = [0.5, 0.5 + 1e-12, 0.5, 0.5 + 2e-12, 0.5, 0.5 + 1e-12]
TINY_B = [0.25] * 6
PATH_CASES = {
    "empty": ([], []),
    "all-zero": ([0] * 5, [0] * 5),
    "all-one": ([1] * 5, [1] * 5),
    "same-constant": ([0.5] * 5, [0.5] * 5),
    "different-constants": ([0.75] * 5, [0.25] * 5),
    "constant-differences": ([0.5, 0.75, 1.0, 1.25, 1.5], [0.25, 0.5, 0.75, 1.0, 1.25]),
    "singletons": ([0.9], [0.1]),
    "binary-singletons": ([1], [0]),
    "two-binary": ([1, 0], [0, 1]),
    "two-continuous": ([0.2, 0.8], [0.5, 0.3]),
    "tiny-spread": (TINY_A, TINY_B),
}
OK, TIED = "ok", "tied"
I, V = InsufficientDataError, ValueError

PAIRED_OUTCOMES = {
    # case: (auto, mcnemar, bootstrap, wilcoxon)
    "empty": (V, V, V, V),
    "all-zero": (OK, OK, I, TIED),
    "all-one": (OK, OK, I, TIED),
    "same-constant": (I, V, I, TIED),
    "different-constants": (I, V, I, I),
    "constant-differences": (I, V, I, I),
    "singletons": (I, V, I, I),
    "binary-singletons": (OK, OK, I, I),
    "two-binary": (OK, OK, I, I),
    "two-continuous": (I, V, I, I),
    "tiny-spread": (OK, V, OK, OK),
}
INDEPENDENT_OUTCOMES = {
    # case: (auto, score, bootstrap, t)
    "empty": (V, V, V, V),
    "all-zero": (OK, OK, I, V),
    "all-one": (OK, OK, I, V),
    "same-constant": (I, V, I, I),
    "different-constants": (I, V, I, I),
    "constant-differences": (OK, V, OK, OK),
    "singletons": (I, V, I, I),
    "binary-singletons": (OK, OK, I, V),
    "two-binary": (OK, OK, I, V),
    "two-continuous": (I, V, I, OK),
    "tiny-spread": (OK, V, OK, OK),
}


def _check_outcome(call, outcome):
    with no_runtime_warnings():
        if outcome in (OK, TIED):
            r = call()
            if outcome == OK:
                assert math.isfinite(r.ci_low) and math.isfinite(r.ci_high)
                assert math.isfinite(r.p_value)
                assert r.has_interval
            else:
                assert r.n == 0 and math.isnan(r.ci_low) and math.isnan(r.ci_high)
            return r
        with pytest.raises(outcome) as refused:
            call()
        if outcome is V:
            assert not isinstance(refused.value, InsufficientDataError)
        return None


_PAIRED_ROWS = [
    (case, method, outcome)
    for case, outcomes in PAIRED_OUTCOMES.items()
    for method, outcome in zip(("auto", "mcnemar", "bootstrap", "wilcoxon"), outcomes)
]
_INDEPENDENT_ROWS = [
    (case, method, outcome)
    for case, outcomes in INDEPENDENT_OUTCOMES.items()
    for method, outcome in zip(("auto", "score", "bootstrap", "t"), outcomes)
]


@pytest.mark.parametrize(
    "case, method, outcome", _PAIRED_ROWS,
    ids=[f"{c}-{m}" for c, m, _ in _PAIRED_ROWS],
)
def test_every_paired_path_at_small_and_constant_samples(case, method, outcome):
    a, b = PATH_CASES[case]
    _check_outcome(lambda: compare_paired(a, b, method=method, seed=0), outcome)


@pytest.mark.parametrize(
    "case, method, outcome", _INDEPENDENT_ROWS,
    ids=[f"{c}-{m}" for c, m, _ in _INDEPENDENT_ROWS],
)
def test_every_independent_path_at_small_and_constant_samples(case, method, outcome):
    a, b = PATH_CASES[case]
    _check_outcome(lambda: compare_independent(a, b, method=method, seed=0), outcome)


# EA-010 (AUDIT 7). Wilcoxon when every item ties.

def test_wilcoxon_all_tied_reports_no_interval():
    """It printed 'Difference 0.000 (95% CI: 0.000 to 0.000, paired, n=0)',
    a zero-width interval from no data. The pinned numbers stay (n=0, p=1,
    difference 0) and the bounds are NaN."""
    r = compare_paired([2.5, 4.0, 3.5], [2.5, 4.0, 3.5], method="wilcoxon")
    assert (r.n, r.p_value, r.difference) == (0, 1.0, 0.0)
    assert math.isnan(r.ci_low) and math.isnan(r.ci_high)
    assert r.crosses_zero is True
    assert r.has_interval is False
    assert r.summary() == (
        "Every item tied, so the signed-rank test and its interval have "
        "nothing to rank (paired, n=0). The data say nothing about which "
        "system is better."
    )


# An undefined interval never reads as a pass. crosses_zero is True
# whenever the interval does not exclude zero, including when a bound is
# NaN or infinite. A NaN fails every comparison, so the old test read a NaN
# interval as clearing zero.

@pytest.mark.parametrize(
    "low, high",
    [
        (float("nan"), float("nan")),
        (0.1, float("nan")),
        (float("nan"), -0.1),
        (float("-inf"), float("inf")),
        (0.1, float("inf")),
        (float("-inf"), -0.1),
    ],
    ids=["both-nan", "nan-high", "nan-low", "both-infinite", "inf-high", "inf-low"],
)
@pytest.mark.parametrize("binary", [True, False])
def test_non_finite_bounds_never_clear_zero(low, high, binary):
    r = ComparisonResult(
        difference=0.2, ci_low=low, ci_high=high, p_value=0.01, n=50,
        method="bootstrap", binary=binary, paired=True,
    )
    assert r.crosses_zero is True
    assert r.has_interval is False
    text = r.summary()
    assert "no interval" in text
    assert "nan" not in text.lower() and "inf" not in text.lower()
    assert "System A is higher" not in text
    assert "System B is higher" not in text


def test_summary_with_no_difference_says_so():
    r = ComparisonResult(
        difference=float("nan"), ci_low=float("nan"), ci_high=float("nan"),
        p_value=float("nan"), n=6, method="t", binary=False, paired=False,
    )
    text = r.summary()
    assert text.startswith("No difference could be computed (independent, n=6).")
    assert "nan" not in text.lower()


def test_finite_bounds_keep_the_old_crossing_rule():
    def result(low, high):
        return ComparisonResult(
            difference=0.1, ci_low=low, ci_high=high, p_value=0.5, n=10,
            method="bootstrap", binary=False, paired=True,
        )
    assert result(-0.1, 0.3).crosses_zero is True
    assert result(0.0, 0.3).crosses_zero is True
    assert result(-0.3, 0.0).crosses_zero is True
    assert result(0.01, 0.3).crosses_zero is False
    assert result(-0.3, -0.01).crosses_zero is False


# EA-007. One score per item.

NOT_ONE_DIMENSIONAL = [
    (np.array([[1, 0], [1, 1], [0, 1]]), "an array of shape (3, 2)"),
    (np.array([[0.2], [0.4], [0.6]]), "an array of shape (3, 1)"),
    (np.zeros((3, 2, 2)), "an array of shape (3, 2, 2)"),
    ([[1, 0], [1]], "a nested sequence at position 0"),
    (0.5, "a single value"),
    (pd.DataFrame({"x": [1, 0, 1]}), "a DataFrame of shape (3, 1)"),
]
_NOT_1D_IDS = ["binary-3x2", "column-3x1", "cube", "ragged", "scalar", "frame"]
GOOD = [1, 0, 1]


@pytest.mark.parametrize("bad, shape_text", NOT_ONE_DIMENSIONAL, ids=_NOT_1D_IDS)
@pytest.mark.parametrize("which", ["a", "b"])
@pytest.mark.parametrize("method", ["auto", "mcnemar", "bootstrap", "wilcoxon"])
def test_paired_refuses_scores_that_are_not_one_dimensional(bad, shape_text, which, method):
    """A 3x2 binary array against another used to be read as six items."""
    a, b = (bad, GOOD) if which == "a" else (GOOD, bad)
    with no_runtime_warnings(), pytest.raises(ValueError) as refused:
        compare_paired(a, b, method=method, seed=0)
    message = str(refused.value)
    assert message.startswith(f"{which} must be one-dimensional, one score per item")
    assert shape_text in message


@pytest.mark.parametrize("bad, shape_text", NOT_ONE_DIMENSIONAL, ids=_NOT_1D_IDS)
@pytest.mark.parametrize("which", ["a", "b"])
@pytest.mark.parametrize("method", ["auto", "score", "bootstrap", "t"])
def test_independent_refuses_scores_that_are_not_one_dimensional(bad, shape_text, which, method):
    """A continuous 3x2 against a 2x2 used to die with an IndexError."""
    a, b = (bad, GOOD) if which == "a" else (GOOD, bad)
    with no_runtime_warnings(), pytest.raises(ValueError) as refused:
        compare_independent(a, b, method=method, seed=0)
    message = str(refused.value)
    assert message.startswith(f"{which} must be one-dimensional, one score per item")
    assert shape_text in message


def test_one_dimensional_inputs_agree_across_containers():
    base_a = [0.2, 0.9, 0.4, 0.7, 0.55, 0.3]
    base_b = [0.1, 0.8, 0.5, 0.4, 0.35, 0.2]
    containers = (list, tuple, np.array, pd.Series)
    paired = {compare_paired(f(base_a), f(base_b), seed=3, n_boot=500).ci_low for f in containers}
    indep = {compare_independent(f(base_a), f(base_b), seed=3, n_boot=500).ci_low for f in containers}
    assert len(paired) == 1
    assert len(indep) == 1


# EA-008 and EA-014. Values that are not numbers, and results that overflow.

@pytest.mark.parametrize("bad", [None, pd.NA], ids=["None", "pd.NA"])
@pytest.mark.parametrize("which", ["a", "b"])
def test_missing_values_get_the_positional_refusal(bad, which):
    good = [0.1, 0.3, 0.7]
    holed = [0.2, bad, 0.8]
    for fn in (compare_paired, compare_independent):
        a, b = (holed, good) if which == "a" else (good, holed)
        with pytest.raises(ValueError) as refused:
            fn(a, b)
        assert str(refused.value) == (
            f"{which} must be finite numbers, got 1 missing or infinite "
            f"value, at position 1. Drop or fill that item before computing "
            f"an interval"
        )


@pytest.mark.parametrize(
    "bad, shown",
    [
        ("0", "the string '0' at position 1"),
        ("1", "the string '1' at position 1"),
        ("x", "the string 'x' at position 1"),
        (object(), "a value of type object at position 1"),
    ],
    ids=["zero-string", "one-string", "word", "object"],
)
@pytest.mark.parametrize("which", ["a", "b"])
def test_non_numbers_are_refused_by_name(bad, shown, which):
    good = [1, 0, 1]
    holed = [1, bad, 0]
    for fn in (compare_paired, compare_independent):
        a, b = (holed, good) if which == "a" else (good, holed)
        with pytest.raises(ValueError) as refused:
            fn(a, b)
        message = str(refused.value)
        assert message.startswith(f"{which} must be numbers")
        assert shown in message


def test_booleans_count_as_zero_and_one():
    a = [True, False, True, True, False, True]
    b = [False, False, True, True, True, False]
    ints = lambda v: [int(x) for x in v]  # noqa: E731
    for fn in (compare_paired, compare_independent):
        r = fn(a, b)
        expected = fn(ints(a), ints(b))
        assert r.binary is True
        assert (r.difference, r.ci_low, r.ci_high, r.p_value) == (
            expected.difference, expected.ci_low, expected.ci_high, expected.p_value,
        )


@pytest.mark.parametrize(
    "fn, a, b, method",
    [
        (compare_paired, [1e308, -1e308, 1e308], [-1e308, 1e308, 0.0], "bootstrap"),
        (compare_paired, [1e308, 9e307, 8e307, 1e300], [0.0, 1.0, 2.0, 3.0], "bootstrap"),
        (compare_paired, [1e308, -1e308, 1e308, 0.5], [-1e308, 1e308, 0.0, 0.1], "wilcoxon"),
        (compare_independent, [1e308, 1e308, 0.0], [-1e308, -1e308, 0.0], "bootstrap"),
        (compare_independent, [1e308, 1e308, 0.0], [-1e308, -1e308, 0.0], "t"),
        (compare_independent, [1e200, -1e200, 3e200], [0.0, 1.5, 2.0], "t"),
    ],
    ids=[
        "paired-difference-overflows", "paired-mean-overflows",
        "wilcoxon-overflows", "independent-bootstrap-overflows",
        "welch-overflows", "welch-variance-overflows",
    ],
)
def test_extreme_finite_scores_never_give_an_infinite_or_nan_result(fn, a, b, method):
    """Each score is finite but the arithmetic overflows. These came back
    as NaN or infinite bounds, and a NaN interval read as clearing zero."""
    with recorded_warnings() as caught, pytest.raises(ValueError) as refused:
        fn(a, b, method=method, seed=0)
    message = str(refused.value)
    assert message.startswith("a and b must be small enough")
    assert "overflow" in message
    assert not isinstance(refused.value, InsufficientDataError)
    assert all(issubclass(w.category, RuntimeWarning) for w in caught)


# EA-026. n_boot is checked at the top of both functions.

N_BOOT_REFUSALS = [
    (0, "n_boot must be at least 1, got 0"),
    (-1, "n_boot must be at least 1, got -1"),
    (True, "n_boot must be a whole number, got True"),
    (1.5, "n_boot must be a whole number, got 1.5"),
    ("100", "n_boot must be a whole number, got '100'"),
]


@pytest.mark.parametrize(
    "n_boot, clause", N_BOOT_REFUSALS,
    ids=["zero", "negative", "bool", "float", "string"],
)
@pytest.mark.parametrize("method", ["bootstrap", "auto"])
def test_paired_n_boot_is_validated(n_boot, clause, method):
    """n_boot=0 used to raise a bare IndexError."""
    with pytest.raises(ValueError, match=re.escape(clause)):
        compare_paired([0.2, 0.5, 0.9], [0.1, 0.7, 0.3], method=method, n_boot=n_boot, seed=0)


@pytest.mark.parametrize(
    "n_boot, clause", N_BOOT_REFUSALS,
    ids=["zero", "negative", "bool", "float", "string"],
)
@pytest.mark.parametrize("method", ["bootstrap", "t"])
def test_independent_n_boot_is_validated(n_boot, clause, method):
    with pytest.raises(ValueError, match=re.escape(clause)):
        compare_independent([0.2, 0.5, 0.9], [0.1, 0.7, 0.3], method=method, n_boot=n_boot, seed=0)


def test_numpy_integer_n_boot_is_accepted():
    # Changed in 0.7.0 wave 5. Four items were below the paired minimum,
    # so two more were added.
    a, b = [0.2, 0.5, 0.9, 0.4, 0.6, 0.1], [0.1, 0.7, 0.3, 0.2, 0.8, 0.15]
    for fn in (compare_paired, compare_independent):
        x = fn(a, b, method="bootstrap", n_boot=np.int64(400), seed=1)
        y = fn(a, b, method="bootstrap", n_boot=400, seed=1)
        assert (x.ci_low, x.ci_high) == (y.ci_low, y.ci_high)


# EA-029. The caller's data are never written to.

@pytest.mark.parametrize(
    "fn, method",
    [
        (compare_paired, "mcnemar"), (compare_paired, "bootstrap"),
        (compare_paired, "wilcoxon"), (compare_independent, "score"),
        (compare_independent, "bootstrap"), (compare_independent, "t"),
    ],
)
def test_does_not_mutate_the_callers_arrays_or_series(fn, method):
    if method in ("mcnemar", "score"):
        da, db = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0, 1.0, 0.0]
    else:
        da, db = [0.2, 0.9, 0.4, 0.7, 0.55, 0.3], [0.1, 0.8, 0.5, 0.4, 0.35, 0.25]
    arr_a, arr_b = np.array(da), np.array(db)
    arr_a.setflags(write=False)
    arr_b.setflags(write=False)
    ser_a = pd.Series(da, index=range(20, 26))
    ser_b = pd.Series(db, index=range(40, 46))
    before_a, before_b = ser_a.copy(deep=True), ser_b.copy(deep=True)
    fn(arr_a, arr_b, method=method, seed=0)
    fn(ser_a, ser_b, method=method, seed=0)
    assert np.array_equal(arr_a, np.array(da))
    assert np.array_equal(arr_b, np.array(db))
    pd.testing.assert_series_equal(ser_a, before_a)
    pd.testing.assert_series_equal(ser_b, before_b)


# EA-025. The docstrings state the missing-data and alignment rules.

def test_docstrings_state_the_missing_data_rule():
    def doc(fn):
        return " ".join(fn.__doc__.split())

    for fn in (compare_paired, compare_independent):
        assert "Missing values" in doc(fn)
        assert "Nothing is dropped" in doc(fn)
        assert "Booleans count as 0 and 1" in doc(fn)
    assert "paired by position" in doc(compare_paired)
    assert "index is ignored" in doc(compare_paired)


# --------------------------------------------------------------------------
# 0.7.0 wave 2. The bootstrap's representation tolerance. Values within 4
# ulps of the largest operand count as equal when the bootstrap minimum
# asks whether the data vary.
#
# A difference of two rounded decimals carries up to about one ulp of the
# larger operand. Differences that are equal in decimal can therefore differ
# as floats, and the exact-equality minimum let them through. The fixtures
# show decimal equality with the decimal module and count ulps by stepping
# np.nextafter, never by asking the package.
# --------------------------------------------------------------------------

from decimal import Decimal  # noqa: E402


def decimal_differences(a, b):
    """Each a_i - b_i in decimal, from the shortest repr of each float."""
    return {Decimal(repr(float(x))) - Decimal(repr(float(y))) for x, y in zip(a, b)}


def stepped(base, k):
    """``base`` moved k floats away from zero, one np.nextafter at a time."""
    value = base
    for _ in range(k):
        value = np.nextafter(value, math.copysign(math.inf, base))
    return float(value)


SHIFTED_BY_A_DECIMAL = [
    # The 0.6.0 reproduction, and the same shift on operands near 10 and 100.
    # Near 10 the differences spread over 128 ulps of their own size and one
    # ulp of the operands, so only an operand-sized tolerance catches them.
    [0.1, 0.2, 0.3, 0.7, 0.9, 1.3],
    [10.1, 10.2, 10.3, 10.7, 10.9, 11.3],
    [100.1, 100.2, 100.3, 100.7, 100.9, 101.3],
]


@pytest.mark.parametrize("a", SHIFTED_BY_A_DECIMAL, ids=["near-1", "near-10", "near-100"])
@pytest.mark.parametrize("method", ["bootstrap", "auto"])
def test_paired_bootstrap_refuses_a_decimal_shift_that_differs_by_rounding(a, method):
    """0.6.0 printed "Difference 0.100 (95% CI: 0.100 to 0.100, paired, n=6).
    System A is higher" on the first row, with bounds 0.09999999999999998
    and 0.10000000000000003."""
    b = [round(x - 0.1, 10) for x in a]
    d = np.asarray(a) - np.asarray(b)
    assert not np.all(d == d[0]), "the fixture must differ as floats"
    assert decimal_differences(a, b) == {Decimal("0.1")}
    with no_runtime_warnings(), pytest.raises(InsufficientDataError) as refused:
        compare_paired(a, b, method=method, seed=0)
    message = str(refused.value)
    assert message.startswith("a - b must vary across items for a bootstrap interval")
    assert "got 6 differences that differ only by floating-point rounding" in message
    assert "sampling error" in message
    assert "shifted copy" in message


@pytest.mark.parametrize("k, refused", [(4, True), (5, False)], ids=["four-ulps", "five-ulps"])
def test_paired_tolerance_is_four_ulps_of_the_larger_operand(k, refused):
    """b is zero, so each difference is its a exactly and the spread is k
    ulps of the largest operand by construction.

    Changed in 0.7.0 wave 5. Two more items at the base value, since four
    items that differ are below the paired minimum. The spread is still k
    ulps."""
    base = 0.75
    a = [base, stepped(base, k), base, stepped(base, 2), base, base]
    b = [0.0] * 6
    if refused:
        with pytest.raises(InsufficientDataError):
            compare_paired(a, b, method="bootstrap", seed=0)
    else:
        r = compare_paired(a, b, method="bootstrap", seed=0)
        assert base <= r.ci_low < r.ci_high <= stepped(base, k)


def test_paired_tolerance_reads_the_operands_and_not_the_differences():
    """The operands near 1e6 set the scale. Differences near 0.5 that spread
    over 4 ulps of 1e6 (about 4.7e-10) are within the rounding those
    operands can carry, though the spread is millions of ulps of 0.5."""
    big = 1e6
    a = [big + 0.5, stepped(big, 4) + 0.5, big + 0.5, stepped(big, 2) + 0.5]
    b = [big] * 4
    d = np.asarray(a) - np.asarray(b)
    assert np.ptp(d) / np.spacing(0.5) > 1e6
    with pytest.raises(InsufficientDataError) as refused:
        compare_paired(a, b, method="bootstrap", seed=0)
    assert "floating-point rounding" in str(refused.value)


def reference_paired_bootstrap(a, b, confidence, n_boot, seed):
    """Percentile bootstrap of the mean difference, one resample at a time,
    each sum taken by math.fsum so it is correctly rounded."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    idx = np.random.default_rng(seed).integers(0, d.size, size=(n_boot, d.size))
    means = np.array([math.fsum(d[row]) / d.size for row in idx])
    tail = 100 * (1 - confidence) / 2
    return float(np.percentile(means, tail)), float(np.percentile(means, 100 - tail))


def test_paired_bootstrap_still_computes_on_a_real_spread_of_1e_12():
    """1e-12 on operands near 1 is about 4500 ulps of them. That is spread,
    so the bootstrap runs. The dyadic fixture keeps every sum exact, so the
    bounds match the reference to the last bit."""
    a = [1.0, 1.0 + 1e-12, 1.0, 1.0 + 3e-12, 1.0 + 2e-12, 1.0]
    b = [0.5] * 6
    r = compare_paired(a, b, method="bootstrap", n_boot=2000, seed=3)
    assert 0.5 <= r.ci_low < r.ci_high <= 0.5 + 3e-12

    step = 2.0 ** -40
    a = [1.0, 1.0 + step, 1.0, 1.0 + 3 * step, 1.0 + 2 * step, 1.0]
    r = compare_paired(a, b, method="bootstrap", n_boot=2000, seed=3)
    assert (r.ci_low, r.ci_high) == reference_paired_bootstrap(a, b, 0.95, 2000, 3)


@pytest.mark.parametrize("method", ["bootstrap", "auto"])
def test_independent_bootstrap_refuses_groups_constant_up_to_rounding(method):
    """Each group is one decimal value. 0.3 - 0.2 lands one float below
    0.1, and 0.7 - 0.2 one float below 0.5."""
    a = [0.3 - 0.2, 0.1, 0.2 - 0.1]
    b = [0.6 - 0.1, 0.5, 0.7 - 0.2]
    assert len(set(a)) > 1 and len(set(b)) > 1
    assert Decimal("0.3") - Decimal("0.2") == Decimal("0.1")
    assert Decimal("0.7") - Decimal("0.2") == Decimal("0.5")
    with no_runtime_warnings(), pytest.raises(InsufficientDataError) as refused:
        compare_independent(a, b, method=method, seed=0)
    message = str(refused.value)
    assert message.startswith("a and b must not both be constant for a bootstrap interval")
    assert "floating-point rounding" in message
    assert "sampling error" in message


def test_independent_bootstrap_with_one_group_constant_up_to_rounding_still_runs():
    """The bootstrap allows one constant group beside one that varies. A
    group that is constant only up to rounding is still the constant one."""
    a = [0.3 - 0.2, 0.1, 0.2 - 0.1]
    b = np.random.default_rng(4).normal(0.3, 0.2, 8)
    r = compare_independent(a, b, method="bootstrap", n_boot=3000, seed=5)
    lo, hi = reference_independent_bootstrap(a, b, 0.95, 3000, 5)
    assert r.ci_low < r.ci_high
    assert r.ci_low == pytest.approx(lo, abs=1e-12)
    assert r.ci_high == pytest.approx(hi, abs=1e-12)


def test_exactly_equal_differences_keep_the_old_message():
    """The rounding clause is only for differences that differ as floats."""
    with pytest.raises(InsufficientDataError) as refused:
        compare_paired([0.75] * 4, [0.25] * 4, method="bootstrap", seed=0)
    message = str(refused.value)
    assert "got 4 differences that are all 0.5." in message
    assert "rounding" not in message


# --------------------------------------------------------------------------
# Wave 3 item 6. Welch and the Wilcoxon guard read rounding as no spread.
#
# The bootstrap minimums treat a spread of at most 4 ulps of the largest
# operand as no spread. Welch's both-constant refusal and the Wilcoxon
# count of distinct shifts tested exact equality, so ulp noise counted as
# variation there.
# --------------------------------------------------------------------------

A_SHIFT = [0.1, 0.2, 0.3, 0.7, 0.9, 1.3]
B_SHIFT = [round(x - 0.1, 10) for x in A_SHIFT]


def test_the_decimal_shift_fixture_is_one_difference_in_decimal():
    assert all(Decimal(repr(x)) - Decimal(repr(y)) == Decimal("0.1")
               for x, y in zip(A_SHIFT, B_SHIFT))
    d = np.subtract(A_SHIFT, B_SHIFT)
    assert np.unique(d).size == 3, "as floats the shift takes three values"


def test_wilcoxon_counts_a_decimal_shift_as_one_difference():
    """Three float values of one decimal shift passed the three-distinct
    guard, and the interval came out a few ulps wide around 0.1."""
    with no_runtime_warnings(), pytest.raises(ValueError) as refused:
        compare_paired(A_SHIFT, B_SHIFT, method="wilcoxon")
    message = str(refused.value)
    assert message.startswith(
        "wilcoxon needs at least 3 distinct non-zero differences between "
        "the two systems and got 1."
    )
    assert "floating-point rounding" in message
    assert "three-value lattice" in message


def test_wilcoxon_counts_a_difference_of_rounding_noise_as_a_tie():
    """0.3 against 0.1 + 0.2 differs by one ulp. That is no shift."""
    a = [0.3, 2.0, 5.0, 1.0]
    b = [0.1 + 0.2, 1.0, 3.0, 1.0]
    assert a[0] - b[0] != 0
    with pytest.raises(ValueError) as refused:
        compare_paired(a, b, method="wilcoxon")
    assert "and got 2." in str(refused.value)


def test_wilcoxon_still_runs_on_shifts_a_1e_12_apart():
    """Shifts near 0.1 spread by 1e-12, which is thousands of ulps of the
    operands. That is spread in the data, and the test runs as before."""
    a = [0.5 + k * 1e-12 for k in range(8)]
    b = [0.4] * 8
    assert np.unique(np.subtract(a, b)).size == 8
    r = compare_paired(a, b, method="wilcoxon")
    d = np.subtract(a, b)
    assert r.p_value == pytest.approx(
        stats.wilcoxon(d, method="exact").pvalue, rel=1e-12
    )
    assert r.ci_low < r.ci_high


def test_wilcoxon_keeps_its_message_on_exact_shifts():
    """Guard. Two exact distinct shifts keep the 0.6.0 message, with no word
    about rounding."""
    a = [3.0, 5.0, 3.0, 5.0, 5.0, 3.0, 5.0, 5.0]
    b = [5.0, 5.0, 3.0, 3.0, 5.0, 5.0, 3.0, 3.0]
    with pytest.raises(ValueError) as refused:
        compare_paired(a, b, method="wilcoxon")
    assert "rounding" not in str(refused.value)
    assert "and got 2." in str(refused.value)


def test_welch_refuses_two_groups_constant_up_to_rounding():
    x = [0.3 - 0.2, 0.1, 0.2 - 0.1, 0.1, 0.3 - 0.2]
    assert len(set(x)) == 2
    with no_runtime_warnings(), pytest.raises(InsufficientDataError) as refused:
        compare_independent(x, [0.2] * 4, method="t")
    message = str(refused.value)
    assert message.startswith(
        "a and b must not both be constant for the t method"
    )
    assert "up to floating-point rounding" in message


def test_welch_with_one_group_constant_up_to_rounding_still_runs():
    """One varying group carries the standard error, as with an exactly
    constant group."""
    x = [0.3 - 0.2, 0.1, 0.2 - 0.1, 0.1, 0.3 - 0.2]
    y = [0.2, 0.5, 0.3, 0.9]
    r = compare_independent(x, y, method="t")
    assert r.ci_low < r.ci_high


def test_welch_still_runs_on_groups_spread_by_1e_12():
    x = [1.0, 1.0 + 1e-12, 1.0, 1.0 + 3e-12]
    y = [2.0, 2.0 + 2e-12, 2.0, 2.0 + 1e-12]
    r = compare_independent(x, y, method="t")
    assert r.ci_low < r.ci_high
    welch = stats.ttest_ind(x, y, equal_var=False)
    assert r.p_value == pytest.approx(welch.pvalue, rel=1e-6)


def test_welch_keeps_its_message_on_exactly_constant_groups():
    with pytest.raises(InsufficientDataError) as refused:
        compare_independent([0.5] * 3, [0.75] * 4, method="t")
    assert "rounding" not in str(refused.value)


# --------------------------------------------------------------------------
# 0.7.0. compare_paired pairs items by position, so two pandas
# Series whose indexes hold the same labels in another order are refused
# (E2E-04). Arrays, and Series whose indexes match or share no such
# relation, pair by position as before.
# --------------------------------------------------------------------------

def _e2e_scenario_a():
    """Scenario A of the end-to-end run. Two systems on 300 shared items,
    binary scores, built from seed 101 exactly as the scenario built them."""
    rng = np.random.default_rng(101)
    difficulty = rng.normal(size=300)
    a = (rng.random(300) < 1 / (1 + np.exp(-(1.2 + difficulty)))).astype(int)
    b = (rng.random(300) < 1 / (1 + np.exp(-(0.2 + difficulty)))).astype(int)
    return a, b


def _e2e_series():
    """The two systems as Series indexed by item id, the second with its
    rows shuffled by seed 300. Each id still carries its own score."""
    new, old = _e2e_scenario_a()
    ids = [f"q{i}" for i in range(300)]
    new_s = pd.Series(new, index=ids)
    perm = np.random.default_rng(300).permutation(300)
    old_s = pd.Series(old, index=ids).iloc[perm]
    return new_s, old_s


def test_paired_series_with_the_same_ids_in_another_order_are_refused():
    """E2E-04, the module part. Before 0.7.0 the shuffled Series were paired
    by position with no notice, and the table changed from 135 discordant
    items to 155."""
    new_s, old_s = _e2e_series()
    assert compare_paired(new_s.to_numpy(), old_s.reindex(new_s.index).to_numpy()).n_discordant == 135
    assert compare_paired(new_s.to_numpy(), old_s.to_numpy()).n_discordant == 155

    with pytest.raises(ValueError) as refused:
        compare_paired(new_s, old_s)
    assert not isinstance(refused.value, InsufficientDataError)
    assert str(refused.value) == (
        "a and b must list the items in the same order, got two pandas "
        "Series whose indexes hold the same labels in a different order. "
        "evalaudit pairs items by position and does not align them on the "
        "index, so these would pair different items with each other. The "
        f"first mismatch is at position 0, with 'q0' in a and "
        f"{old_s.index[0]!r} in b. Align them first, for example with "
        "b.reindex(a.index), or sort both with sort_index()"
    )


def test_following_the_alignment_advice_gives_the_aligned_table():
    new_s, old_s = _e2e_series()
    aligned = compare_paired(new_s, old_s.reindex(new_s.index))
    assert aligned.n_discordant == 135
    by_sort = compare_paired(new_s.sort_index(), old_s.sort_index())
    assert by_sort.n_discordant == 135


@pytest.mark.parametrize("method", ["auto", "mcnemar", "bootstrap", "wilcoxon"])
def test_every_paired_method_refuses_series_in_another_order(method):
    rng = np.random.default_rng(15)
    if method in ("auto", "mcnemar"):
        a = rng.integers(0, 2, 40)
        b = rng.integers(0, 2, 40)
    else:
        a = rng.normal(0.6, 0.1, 40)
        b = rng.normal(0.5, 0.1, 40)
    ids = [f"item{i}" for i in range(40)]
    a_s = pd.Series(a, index=ids)
    b_s = pd.Series(b, index=ids).iloc[::-1]
    with pytest.raises(ValueError, match="evalaudit pairs items by position"):
        compare_paired(a_s, b_s, method=method, seed=0)


def test_paired_series_in_the_same_order_pair_as_arrays_do():
    new, old = _e2e_scenario_a()
    ids = [f"q{i}" for i in range(300)]
    from_series = compare_paired(pd.Series(new, index=ids), pd.Series(old, index=ids))
    from_arrays = compare_paired(new, old)
    assert from_series == from_arrays


# Changed in 0.7.0 wave 5. The middle case, q1 to q6 beside q0 to q5,
# shares five labels at shifted positions. It paired by position, so each
# item met its neighbour. It is now refused, in the test below this one.
@pytest.mark.parametrize("index_b", [
    [f"x{i}" for i in range(6)],          # no label in common
    list(range(6)),                       # integer labels against strings
])
def test_paired_series_whose_indexes_differ_in_their_labels_pair_by_position(index_b):
    a = [0.9, 0.1, 0.4, 0.7, 0.3, 0.8]
    b = [0.5, 0.2, 0.6, 0.4, 0.1, 0.9]
    a_s = pd.Series(a, index=[f"q{i}" for i in range(6)])
    b_s = pd.Series(b, index=index_b)
    assert compare_paired(a_s, b_s, seed=3) == compare_paired(a, b, seed=3)


def test_paired_series_sharing_labels_at_shifted_positions_are_refused():
    a = [0.9, 0.1, 0.4, 0.7, 0.3, 0.8]
    b = [0.5, 0.2, 0.6, 0.4, 0.1, 0.9]
    a_s = pd.Series(a, index=[f"q{i}" for i in range(6)])
    b_s = pd.Series(b, index=[f"q{i}" for i in range(1, 7)])
    with pytest.raises(ValueError) as refused:
        compare_paired(a_s, b_s, seed=3)
    message = str(refused.value)
    assert "share labels but hold them at different positions" in message
    assert "The first mismatch is at position 0, with 'q0' in a and 'q1' in b." in message


def test_a_series_against_an_array_pairs_by_position():
    a = [0.9, 0.1, 0.4, 0.7, 0.3, 0.8]
    b = [0.5, 0.2, 0.6, 0.4, 0.1, 0.9]
    a_s = pd.Series(a, index=[5, 4, 3, 2, 1, 0])
    assert compare_paired(a_s, np.array(b), seed=3) == compare_paired(a, b, seed=3)
    assert compare_paired(np.array(b), a_s, seed=3) == compare_paired(b, a, seed=3)


def test_repeated_labels_in_another_order_are_refused():
    a_s = pd.Series([0.9, 0.1, 0.4], index=["x", "x", "y"])
    b_s = pd.Series([0.5, 0.2, 0.6], index=["x", "y", "x"])
    with pytest.raises(ValueError, match="same labels in a different order"):
        compare_paired(a_s, b_s, seed=0)


def test_compare_independent_does_not_pair_and_ignores_series_order():
    new_s, old_s = _e2e_series()
    assert compare_independent(new_s, old_s) == compare_independent(
        new_s.to_numpy(), old_s.to_numpy()
    )


def test_compare_paired_docstring_says_items_pair_by_position():
    doc = " ".join(compare_paired.__doc__.split())
    assert "Items are paired by position" in doc
    assert "same labels in a different order are refused" in doc


# --------------------------------------------------------------------------
# 0.7.0. An interval whose two ends print the same says how wide it is,
# the way score_ci's summary does (wave3-X item 6 limitation).
# --------------------------------------------------------------------------

from evalaudit import score_ci  # noqa: E402


def _decimal_shift_differences():
    """The wave 3 fixture. b is a minus 0.1, rounded to ten places, so every
    difference is 0.1 in decimal and the floats spread over a few ulps."""
    a = np.array([0.1, 0.2, 0.3, 0.7, 0.9, 1.3])
    return a - np.round(a - 0.1, 10)


_SPAN = re.compile(r" The interval spans (0\.0*[1-9][0-9]?)\.")


@pytest.mark.parametrize("method", ["t", "bootstrap"])
def test_an_interval_too_narrow_to_print_says_its_width(method):
    d = _decimal_shift_differences()
    r = compare_independent(d, [0.2] * 4, method=method, seed=0)
    assert 0 < r.width < 1e-15
    text = r.summary()
    head = "Difference -0.100 (95% CI: -0.100 to -0.100, independent, n=10)."
    assert text.startswith(head)
    found = _SPAN.match(text[len(head):])
    assert found, text
    # Two significant figures of the real width, worked out here.
    assert float(found.group(1)) == pytest.approx(r.width, rel=0.05)
    assert text.endswith(" System B is higher by this measure.")


def test_score_ci_and_compare_both_say_the_width_on_the_fixture():
    d = _decimal_shift_differences()
    assert " The interval spans 0.0000000000000000" in score_ci(d, method="t").summary()
    assert " The interval spans 0.0000000000000000" in compare_independent(
        d, [0.2] * 4, method="t"
    ).summary()


def test_a_hand_built_binary_interval_too_narrow_to_print_says_its_width():
    r = ComparisonResult(
        difference=0.1, ci_low=0.1, ci_high=0.1 + 1e-12, p_value=0.01, n=80,
        method="mcnemar", binary=True, paired=True, n_discordant=12,
    )
    assert r.summary() == (
        "Difference 10.0% (95% CI: 10.0% to 10.0%, paired, n=80). The "
        "interval spans 0.0000000001 points. System A is higher by this "
        "measure. 12 of 80 items changed between systems."
    )


def test_an_interval_with_a_printed_width_gets_no_span_sentence():
    rng = np.random.default_rng(4)
    r = compare_independent(rng.normal(0.6, 0.1, 30), rng.normal(0.5, 0.1, 30), method="t")
    assert "The interval spans" not in r.summary()
    r = compare_paired([1] * 40 + [0] * 10, [1] * 35 + [0] * 15)
    assert "The interval spans" not in r.summary()


# --------------------------------------------------------------------------
# 0.7.0. The signed-rank path reads a difference within floating-point
# rounding of zero as a tie, and two differences within rounding of each
# other as one size, by the rule the guard and the bootstrap minimum use
# (STATS-01). Before this the rule ran in the guard only, and the test, the
# estimate and the interval read the raw floats.
# --------------------------------------------------------------------------

_REAL_A = [3.0, 2.0, 4.0, 1.0, 5.0, 2.0, 4.0, 3.0]
_REAL_B = [2.0, 3.0, 3.0, 2.0, 4.0, 1.0, 5.0, 1.0]


def test_wilcoxon_reads_rounding_ties_as_ties():
    """0.1 + 0.2 is one ulp above 0.3, so twelve items that tie in decimal
    differ by 5.6e-17 as floats. They entered the test as twelve positive
    ranks and the summary called System A higher on p=0.028. Written as
    exact ties the same data gave p=0.366 and no winner."""
    assert 0.1 + 0.2 != 0.3
    b = np.r_[[0.3] * 12, _REAL_B]
    rounded = compare_paired(np.r_[[0.1 + 0.2] * 12, _REAL_A], b, method="wilcoxon")
    exact = compare_paired(np.r_[[0.3] * 12, _REAL_A], b, method="wilcoxon")
    assert rounded == exact
    # scipy on the eight items that really differ, picked out by hand. The
    # magnitudes tie, so scipy takes its normal approximation.
    d = np.subtract(_REAL_A, _REAL_B)
    assert rounded.n == 8
    assert rounded.p_value == pytest.approx(
        stats.wilcoxon(d, method="approx").pvalue, rel=1e-12
    )
    assert rounded.p_value == pytest.approx(0.366, abs=5e-4)
    assert rounded.crosses_zero


def test_wilcoxon_reads_negative_rounding_noise_as_ties():
    """The mirror case. Noise below zero turned a clear winner into
    'cannot show', with a bound printed as -0.000000000000000056."""
    real_a = [3.0, 5.0, 4.0, 6.0, 5.0, 7.0, 6.0, 4.0]
    real_b = [1.0, 2.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0]
    noisy = compare_paired(
        np.r_[[0.3] * 12, real_a], np.r_[[0.1 + 0.2] * 12, real_b],
        method="wilcoxon",
    )
    exact = compare_paired(
        np.r_[[0.3] * 12, real_a], np.r_[[0.3] * 12, real_b], method="wilcoxon"
    )
    assert noisy == exact
    d = np.subtract(real_a, real_b)
    assert exact.p_value == pytest.approx(
        stats.wilcoxon(d, method="approx").pvalue, rel=1e-12
    )
    assert not exact.crosses_zero and exact.difference > 0


def test_wilcoxon_ranks_differences_equal_up_to_rounding_as_one_size():
    """b = round(a - 0.1, 10) gives six differences that are all 0.1 in
    decimal and land on three floats. They have one size, so they share a
    rank and the test takes the tie-corrected approximation. Read as three
    sizes they went to the exact distribution and a different p-value."""
    base = np.array([0.3, 0.7, 1.3, 0.9, 1.1, 0.2])
    shifted = np.round(base - 0.1, 10)
    assert np.unique(base - shifted).size > 1
    other_a = np.array([2.0, 1.0, 3.0, 2.5, 1.5, 2.25])
    other_b = np.array([1.5, 1.3, 2.3, 2.25, 1.65, 1.8])
    r = compare_paired(
        np.r_[base, other_a], np.r_[shifted, other_b], method="wilcoxon"
    )
    tied = np.r_[[0.1] * 6, other_a - other_b]
    assert r.n == 12
    assert r.p_value == pytest.approx(
        stats.wilcoxon(tied, method="approx").pvalue, rel=1e-12
    )
    assert r.p_value != pytest.approx(
        stats.wilcoxon(tied, method="exact").pvalue, rel=1e-6
    )


def test_wilcoxon_keeps_a_tiny_difference_that_is_not_rounding():
    """1e-12 on scores as large as 5 is about 1100 ulps, far past rounding,
    so those twelve items still count."""
    b = np.r_[[0.3] * 12, _REAL_B]
    r = compare_paired(np.r_[[0.3 + 1e-12] * 12, _REAL_A], b, method="wilcoxon")
    assert r.n == 20


# --------------------------------------------------------------------------
# 0.7.0. summary() says when the interval and the method's own test
# disagree about zero, by the rule audit uses for its borderline finding,
# for every method (STATS-02). On a rating scale the signed-rank test can
# reject while the Hodges-Lehmann interval keeps zero as an end point.
# --------------------------------------------------------------------------

_DISAGREE = (
    "The test and the interval disagree about zero, so read the direction "
    "as borderline until more items settle it."
)


def test_wilcoxon_summary_says_when_the_test_rejects_and_the_interval_keeps_zero():
    """16 of 19 items favour B on a 5-point scale. The tie-corrected test
    gives p=0.010 and the interval is -1 to 0, closed at zero."""
    a = np.array([3.0] * 19)
    b = np.array([5.0] + [4.0] * 15 + [2.0] * 2 + [1.0])
    r = compare_paired(a, b, method="wilcoxon")
    assert r.p_value == pytest.approx(
        stats.wilcoxon(a - b, method="approx").pvalue, rel=1e-12
    )
    assert r.p_value < 0.05 and r.crosses_zero
    # Changed in 0.7.0 when the signed-rank summary began to name its
    # estimate and its count. It began "Difference -1.000 (95% CI: -1.000
    # to 0.000, paired, n=19)."
    assert r.summary() == (
        "Hodges-Lehmann shift -1.000 (95% CI: -1.000 to 0.000, paired, n=19 "
        "items that differ). The "
        "interval includes zero, so the data cannot show that either system "
        "is better. That does not mean the two are level. The signed-rank "
        "test gives p=0.0100, which rejects a difference of zero at the 5% "
        "level. " + _DISAGREE
    )


def test_mcnemar_summary_says_when_the_interval_clears_zero_and_the_test_does_not():
    """39 against 23 discordant pairs. Tango's interval excludes zero, and
    the continuity-corrected McNemar p-value is 0.057 (DOCS-5)."""
    a = [1] * 39 + [0] * 23 + [1] * 69 + [0] * 69
    b = [0] * 39 + [1] * 23 + [1] * 69 + [0] * 69
    r = compare_paired(a, b)
    sm = sm_mcnemar([[69, 39], [23, 69]], exact=False, correction=True)
    assert r.p_value == pytest.approx(sm.pvalue, rel=1e-9)
    assert not r.crosses_zero
    assert r.summary() == (
        "Difference 8.0% (95% CI: 0.3% to 15.7%, paired, n=200). System A is "
        "higher by this measure. 62 of 200 items changed between systems. "
        "McNemar's test gives p=0.0568, which does not reject a difference "
        "of zero at the 5% level. " + _DISAGREE
    )


_TESTS = [
    ("mcnemar", True, True, "McNemar's test"),
    ("bootstrap", True, False, "The bootstrap test on the same resamples"),
    ("wilcoxon", True, False, "The signed-rank test"),
    ("score", False, True, "The pooled two-proportion z test"),
    ("bootstrap", False, False, "The bootstrap test on the same resamples"),
    ("t", False, False, "Welch's t test"),
]


@pytest.mark.parametrize("method, paired, binary, test", _TESTS)
def test_every_method_names_its_own_test_when_the_two_disagree(
    method, paired, binary, test
):
    clears = ComparisonResult(
        difference=0.2, ci_low=0.01, ci_high=0.39, p_value=0.07, n=60,
        method=method, binary=binary, paired=paired,
    )
    assert clears.summary().endswith(
        f" {test} gives p=0.0700, which does not reject a difference of zero "
        f"at the 5% level. " + _DISAGREE
    )
    keeps = ComparisonResult(
        difference=0.2, ci_low=-0.01, ci_high=0.41, p_value=0.03, n=60,
        method=method, binary=binary, paired=paired,
    )
    assert keeps.summary().endswith(
        f" {test} gives p=0.0300, which rejects a difference of zero at the "
        f"5% level. " + _DISAGREE
    )


@pytest.mark.parametrize("method, paired, binary, test", _TESTS)
@pytest.mark.parametrize("low, high, p", [(0.01, 0.39, 0.03), (-0.01, 0.41, 0.07)])
def test_no_disagreement_sentence_when_the_interval_and_the_test_agree(
    method, paired, binary, test, low, high, p
):
    r = ComparisonResult(
        difference=0.2, ci_low=low, ci_high=high, p_value=p, n=60,
        method=method, binary=binary, paired=paired,
    )
    assert "disagree about zero" not in r.summary()
    assert test not in r.summary()


def test_the_disagreement_sentence_reads_the_level_it_was_given():
    r = ComparisonResult(
        difference=0.2, ci_low=0.01, ci_high=0.39, p_value=0.03, n=60,
        method="t", binary=False, paired=False, confidence=0.99,
    )
    assert r.summary().endswith(
        " Welch's t test gives p=0.0300, which does not reject a difference "
        "of zero at the 1% level. " + _DISAGREE
    )


def test_a_missing_p_value_beside_an_interval_clear_of_zero_is_borderline():
    r = ComparisonResult(
        difference=0.2, ci_low=0.01, ci_high=0.39, p_value=float("nan"), n=60,
        method="t", binary=False, paired=False,
    )
    assert r.summary().endswith(
        " Welch's t test gave no p-value, so nothing backs the interval about "
        "zero. Read the direction as borderline until more items settle it."
    )
    assert "p=nan" not in r.summary()


def test_the_summary_sentence_follows_the_rule_audit_uses():
    """One rule for both, so a report and the summary inside it never
    differ on whether a margin is borderline."""
    from evalaudit.audit import _borderline

    for p in (0.01, 0.04, 0.0499999, 0.05, 0.0500001, 0.06, 0.5, float("nan")):
        for low, high in ((0.01, 0.39), (-0.01, 0.41), (0.0, 0.4), (-0.4, 0.0)):
            for confidence in (0.95, 0.99, 0.9):
                r = ComparisonResult(
                    difference=0.2, ci_low=low, ci_high=high, p_value=p, n=60,
                    method="t", binary=False, paired=False,
                    confidence=confidence,
                )
                said = (
                    "disagree about zero" in r.summary()
                    or "gave no p-value" in r.summary()
                )
                assert said is _borderline(r), (p, low, high, confidence)


def test_the_empty_discordant_table_gets_no_disagreement_sentence():
    r = compare_paired([1, 0, 1, 1], [1, 0, 1, 1])
    assert r.n_discordant == 0
    assert "disagree" not in r.summary()


def test_compare_paired_docstring_gives_the_rating_scale_disagreement_rate():
    doc = " ".join(compare_paired.__doc__.split())
    assert "examples/wilcoxon_likert_study.py" in doc
    assert "cannot agree with its own p-value" not in doc
    assert "summary() says so" in doc


# --------------------------------------------------------------------------
# 0.7.0. A paired interval needs enough items that differ for some test of
# the difference to reject at its level, and an independent bootstrap needs
# enough ways to split the items (AUD-C6, INP-03). Below that the interval
# excluded zero on up to half of the samples with no difference at all. The
# minimums are checked here against brute force in
# tests/test_compare_references.py.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["bootstrap", "wilcoxon"])
@pytest.mark.parametrize("confidence, need", [(0.95, 6), (0.99, 8), (0.9, 5)])
def test_paired_intervals_refuse_fewer_differing_items_than_the_level_needs(
    method, confidence, need
):
    short = np.arange(1, need, dtype=float) / 10
    with pytest.raises(InsufficientDataError) as refused:
        compare_paired(short, np.zeros(short.size), method=method,
                       confidence=confidence, n_boot=500, seed=0)
    message = str(refused.value)
    assert message.startswith(f"a and b must differ on at least {need} items")
    assert f"got {need - 1}." in message
    enough = np.arange(1, need + 1, dtype=float) / 10
    r = compare_paired(enough, np.zeros(need), method=method,
                       confidence=confidence, n_boot=500, seed=0)
    assert r.n == need


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_the_inp03_and_aud_c6_cases_are_refused(n):
    """n=3 under wilcoxon gave 'System A is higher' beside its own exact
    p of 0.25. Two items under the bootstrap gave an interval from the
    smaller difference to the larger, which covers half the time."""
    d = np.arange(1, n + 1, dtype=float) / 10
    for method in ("bootstrap", "wilcoxon") if n >= 3 else ("bootstrap",):
        with pytest.raises(InsufficientDataError, match="at least 6 items"):
            compare_paired(d, np.zeros(n), method=method, seed=0)
    with pytest.raises(InsufficientDataError, match="at least 6 items"):
        compare_paired([0.5, 0.7], [0.2, 0.1], seed=0)


@pytest.mark.parametrize("method", ["bootstrap", "wilcoxon"])
def test_items_that_tie_do_not_count_toward_the_paired_minimum(method):
    """20 tied items and 4 that differ, all one way. A sign test on the 4
    gives p=0.125, so no test of the difference can reject at 5%."""
    a = np.r_[[0.4] * 20, [0.9, 0.8, 0.7, 0.6]]
    b = np.r_[[0.4] * 20, [0.1, 0.2, 0.3, 0.4]]
    assert stats.binomtest(4, 4).pvalue == pytest.approx(0.125)
    with pytest.raises(InsufficientDataError) as refused:
        compare_paired(a, b, method=method, seed=0)
    assert "got 4." in str(refused.value)


def test_rounding_ties_do_not_count_toward_the_paired_minimum():
    a = np.r_[[0.1 + 0.2] * 12, [0.9, 0.8, 0.7, 0.6, 0.5]]
    b = np.r_[[0.3] * 12, [0.1, 0.2, 0.3, 0.4, 0.45]]
    with pytest.raises(InsufficientDataError) as refused:
        compare_paired(a, b, method="bootstrap", seed=0)
    message = str(refused.value)
    assert "got 5." in message
    assert "within floating-point rounding of zero count as ties" in message


def test_paired_bootstrap_on_four_discordant_pairs_points_to_mcnemar():
    """Four discordant pairs in 200, all one way. A resample with none of
    them has probability (196/200)**200 = 0.018, under 0.025, so the
    interval cleared zero where McNemar's exact p is 0.125."""
    a = [1] * 4 + [1] * 100 + [0] * 96
    b = [0] * 4 + [1] * 100 + [0] * 96
    assert (196 / 200) ** 200 < 0.025
    with pytest.raises(InsufficientDataError) as refused:
        compare_paired(a, b, method="bootstrap", seed=0)
    assert "method='mcnemar'" in str(refused.value)
    assert compare_paired(a, b).p_value == pytest.approx(
        stats.binomtest(4, 4).pvalue
    )


@pytest.mark.parametrize("na, nb", [(2, 2), (2, 3), (3, 3), (2, 7), (3, 4), (7, 2)])
def test_independent_bootstrap_refuses_groups_too_small_to_split_apart(na, nb):
    a = np.arange(na) + 10.0
    b = np.arange(nb) * 1.0
    with pytest.raises(InsufficientDataError) as refused:
        compare_independent(a, b, method="bootstrap", seed=0)
    message = str(refused.value)
    assert message.startswith("a and b must hold enough items")
    assert f"got {na} and {nb}." in message
    assert "0.05" in message


@pytest.mark.parametrize("na, nb", [(2, 8), (3, 5), (4, 4), (8, 2)])
def test_independent_bootstrap_runs_once_the_groups_can_split_apart(na, nb):
    r = compare_independent(np.arange(na) + 10.0, np.arange(nb) * 1.0,
                            method="bootstrap", seed=0)
    assert r.n == na + nb


def test_independent_bootstrap_minimum_follows_the_level():
    a, b = np.arange(4) + 10.0, np.arange(5) * 1.0
    compare_independent(a, b, method="bootstrap", seed=0)
    with pytest.raises(InsufficientDataError, match="got 4 and 5"):
        compare_independent(a, b, method="bootstrap", seed=0, confidence=0.99)
    compare_independent(a, np.arange(6) * 1.0, method="bootstrap", seed=0,
                        confidence=0.99)


def test_independent_refusal_names_sizes_that_would_do():
    with pytest.raises(InsufficientDataError) as refused:
        compare_independent([1.0, 2.0, 3.0], [0.5, 0.25, 0.75], seed=0)
    message = str(refused.value)
    assert "4 in each group" in message
    assert "5 beside a group of 3" in message


def test_the_t_and_score_methods_keep_their_own_small_sample_behaviour():
    """Welch and the score interval are parametric or exact in their own
    terms, so the minimum is for the bootstraps only."""
    a, b = [1.0, 2.0], [0.5, 0.25, 0.75]
    r = compare_independent(a, b, method="t")
    welch = stats.ttest_ind(a, b, equal_var=False)
    interval = welch.confidence_interval(0.95)
    assert (r.method, r.n) == ("t", 5)
    assert r.difference == 1.0
    assert r.p_value == pytest.approx(welch.pvalue, rel=1e-12)
    assert (r.ci_low, r.ci_high) == pytest.approx(
        (interval.low, interval.high), rel=1e-9
    )

    # One pass of two against one of three. The pooled z test comes from
    # statsmodels. The score statistic has to equal the critical value at
    # each bound, with the pass rates that maximise the likelihood there
    # found by a numerical search.
    from scipy import optimize
    from statsmodels.stats.proportion import proportions_ztest

    def score_statistic(delta):
        def minus_log_likelihood(q):
            return -(np.log(q) + np.log1p(-q)
                     + np.log(q - delta) + 2 * np.log1p(delta - q))

        low, high = max(0.0, delta), min(1.0, 1.0 + delta)
        q = optimize.minimize_scalar(
            minus_log_likelihood, bounds=(low + 1e-12, high - 1e-12),
            method="bounded", options={"xatol": 1e-12},
        ).x
        variance = q * (1 - q) / 2 + (q - delta) * (1 - q + delta) / 3
        return (1 / 2 - 1 / 3 - delta) / np.sqrt(variance)

    r = compare_independent([1, 0], [0, 0, 1], method="score")
    assert (r.method, r.n) == ("score", 5)
    assert r.difference == pytest.approx(1 / 2 - 1 / 3, rel=1e-12)
    assert r.p_value == pytest.approx(
        proportions_ztest([1, 1], [2, 3])[1], rel=1e-9
    )
    at_bounds = [score_statistic(r.ci_low), score_statistic(r.ci_high)]
    z = stats.norm.ppf(0.975)
    assert at_bounds == pytest.approx([z, -z], rel=1e-6)


# --------------------------------------------------------------------------
# 0.7.0. Large evals with the default n_boot (INP-09). The index matrix is
# drawn in row blocks once one draw would pass the budget. Below it nothing
# changed, and above it the blocks come off the same generator in order.
# --------------------------------------------------------------------------

import evalaudit.scores as _scores_module  # noqa: E402


def _single_draw_paired(x, y, n_boot, seed, confidence=0.95):
    """The 0.6.0 paired bootstrap, written out here."""
    rng = np.random.default_rng(seed)
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    boot = d[idx].mean(axis=1)
    alpha = 1 - confidence
    lo = float(np.percentile(boot, 100 * alpha / 2))
    hi = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    tail = min(float(np.mean(boot <= 0)), float(np.mean(boot >= 0)))
    return lo, hi, float(min(max(2 * tail, 1.0 / n_boot), 1.0))


def _single_draw_independent(x, y, n_boot, seed, confidence=0.95):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    idx_a = rng.integers(0, x.size, size=(n_boot, x.size))
    idx_b = rng.integers(0, y.size, size=(n_boot, y.size))
    boot = x[idx_a].mean(axis=1) - y[idx_b].mean(axis=1)
    alpha = 1 - confidence
    lo = float(np.percentile(boot, 100 * alpha / 2))
    hi = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    tail = min(float(np.mean(boot <= 0)), float(np.mean(boot >= 0)))
    return lo, hi, float(min(max(2 * tail, 1.0 / n_boot), 1.0))


@pytest.mark.parametrize("n, n_boot, seed", [(30, 2000, 0), (57, 999, 3), (200, 10000, 8)])
def test_paired_bootstrap_is_bit_identical_to_the_single_draw(n, n_boot, seed):
    rng = np.random.default_rng(n)
    x, y = rng.normal(0.6, 0.2, n), rng.normal(0.5, 0.2, n)
    r = compare_paired(x, y, n_boot=n_boot, seed=seed)
    assert (r.ci_low, r.ci_high, r.p_value) == _single_draw_paired(x, y, n_boot, seed)


@pytest.mark.parametrize("n, n_boot, seed", [(30, 2000, 0), (57, 999, 3)])
def test_independent_bootstrap_is_bit_identical_to_the_single_draw(n, n_boot, seed):
    rng = np.random.default_rng(n)
    x, y = rng.normal(0.6, 0.2, n), rng.normal(0.5, 0.2, n + 7)
    r = compare_independent(x, y, n_boot=n_boot, seed=seed)
    assert (r.ci_low, r.ci_high, r.p_value) == _single_draw_independent(
        x, y, n_boot, seed
    )


class _RecordingGenerator:
    """A numpy Generator that records the shape of every index draw."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.shapes = []

    def integers(self, low, high, size):
        self.shapes.append(size)
        return self.rng.integers(low, high, size=size)


def test_blocked_draws_stay_inside_the_budget_and_match_the_single_draw(monkeypatch):
    monkeypatch.setattr(_scores_module, "_DRAW_BUDGET", 1000)
    rng = np.random.default_rng(1)
    x, y = rng.normal(0.6, 0.2, 57), rng.normal(0.5, 0.2, 64)
    recorder = _RecordingGenerator(4)
    means = _scores_module._resample_means(x, 999, recorder)
    assert len(recorder.shapes) > 1
    assert all(rows * cols <= 1000 for rows, cols in recorder.shapes)
    assert sum(rows for rows, _ in recorder.shapes) == 999
    single = np.random.default_rng(4).integers(0, 57, size=(999, 57))
    assert np.array_equal(means, x[single].mean(axis=1))
    # And through the public functions, still under the small budget.
    lo, hi, p = _single_draw_paired(x, y[:57], 999, 3)
    r = compare_paired(x, y[:57], n_boot=999, seed=3)
    assert (r.ci_low, r.ci_high, r.p_value) == (lo, hi, p)
    lo, hi, p = _single_draw_independent(x, y, 999, 3)
    r = compare_independent(x, y, n_boot=999, seed=3)
    assert (r.ci_low, r.ci_high, r.p_value) == (lo, hi, p)


def test_a_draw_inside_the_budget_is_one_block():
    recorder = _RecordingGenerator(0)
    _scores_module._resample_means(np.arange(100.0), 1000, recorder)
    assert recorder.shapes == [(1000, 100)]


def test_one_item_more_than_the_budget_holds_is_one_row_per_block(monkeypatch):
    monkeypatch.setattr(_scores_module, "_DRAW_BUDGET", 50)
    recorder = _RecordingGenerator(0)
    _scores_module._resample_means(np.arange(80.0), 7, recorder)
    assert recorder.shapes == [(1, 80)] * 7


def test_a_million_items_compare_without_a_memory_error():
    """The single draw at the default n_boot needs 74.5 GiB for the index
    alone. A short run shows the blocked path end to end."""
    rng = np.random.default_rng(0)
    x = rng.random(1_000_000)
    r = compare_paired(x, x[::-1].copy(), n_boot=40, seed=0)
    assert r.n == 1_000_000
    assert r.has_interval


# --------------------------------------------------------------------------
# 0.7.0. One order check for every function that pairs by position (API-1,
# INP-08, INP-17). It compares labels position by position, with two
# missing labels counted as the same, so nullable index dtypes and NaN
# labels behave, and it refuses any shared label found at two different
# positions.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("dtype_a, dtype_b", [
    ("Int64", "int64"), ("int64", "Int64"), ("Float64", "float64"),
    ("float64", "Float64"), ("Int64", "float64"),
])
def test_nullable_index_dtypes_in_the_same_order_pair_by_position(dtype_a, dtype_b):
    """0.7.0 before this crashed with IndexError, because Index.equals is
    False between a nullable and a numpy dtype holding the same labels."""
    a = pd.Series([1, 0, 1, 1, 0, 1], index=pd.Index(range(6), dtype=dtype_a))
    b = pd.Series([0, 0, 1, 0, 0, 1], index=pd.Index(range(6), dtype=dtype_b))
    assert list(a.index) == list(b.index) and not a.index.equals(b.index)
    assert compare_paired(a, b) == compare_paired(a.to_numpy(), b.to_numpy())
    assert compare_paired(b, a) == compare_paired(b.to_numpy(), a.to_numpy())


def test_missing_index_labels_in_the_same_place_pair_by_position():
    a = pd.Series([1, 0, 1, 1, 0, 1],
                  index=pd.Index([pd.NA, 1, 2, 3, 4, 5], dtype="Int64"))
    b = pd.Series([0, 0, 1, 0, 0, 1], index=[np.nan, 1.0, 2.0, 3.0, 4.0, 5.0])
    assert compare_paired(a, b) == compare_paired(a.to_numpy(), b.to_numpy())


def test_missing_index_labels_out_of_place_are_refused():
    a = pd.Series([1, 0, 1, 1, 0, 1, 1, 0],
                  index=[np.nan, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    b = pd.Series([0, 0, 1, 0, 0, 1, 1, 1],
                  index=[7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, np.nan])
    with pytest.raises(ValueError, match="same labels in a different order"):
        compare_paired(a, b)


def _near_permutation():
    """200 items, B differs from A on 12. B's rows are shuffled and one of
    its ids is renamed, so the two indexes share 199 labels."""
    rng = np.random.default_rng(1)
    ids = [f"q{i:03d}" for i in range(200)]
    a = pd.Series(rng.integers(0, 2, 200), index=ids)
    b = a.copy()
    flip = rng.choice(200, 12, replace=False)
    b.iloc[flip] = 1 - b.iloc[flip]
    shuffled = b.sample(frac=1, random_state=0)
    return a, b, shuffled.rename(index={shuffled.index[0]: "q999"})


def test_series_sharing_most_labels_in_another_order_are_refused():
    """INP-08. With one id renamed the old check let this through, and the
    summary counted 98 changed items where 12 changed."""
    a, b, renamed = _near_permutation()
    assert compare_paired(a, b).n_discordant == 12
    with pytest.raises(ValueError) as refused:
        compare_paired(a, renamed)
    message = str(refused.value)
    assert message.startswith(
        "a and b must list the items in the same order, got two pandas "
        "Series whose indexes share labels but hold them at different "
        "positions."
    )
    assert "a.index.intersection(b.index)" in message
    assert ".to_numpy()" in message
    shared = a.index.intersection(renamed.index)
    assert compare_paired(a.loc[shared], renamed.loc[shared]).n_discordant == 12


def test_shared_labels_in_the_same_positions_pair_by_position():
    """A renamed id in place leaves every shared label where it was, so the
    labels agree with the positions and nothing is refused."""
    x = [0.9, 0.1, 0.4, 0.7, 0.3, 0.8]
    y = [0.5, 0.2, 0.6, 0.4, 0.1, 0.9]
    a = pd.Series(x, index=["q0", "q1", "q2", "q3", "q4", "q5"])
    b = pd.Series(y, index=["q0", "q1", "q2", "q3", "q4", "x5"])
    assert compare_paired(a, b, seed=3) == compare_paired(x, y, seed=3)


def test_the_order_check_is_one_function():
    """compare_paired, audit, judge_validation, length_bias and
    cohens_kappa all call the same check."""
    import inspect

    import evalaudit.agreement as agreement
    import evalaudit.audit as audit_module
    import evalaudit.compare as compare_module
    import evalaudit.judge as judge

    for module in (compare_module, audit_module, judge, agreement):
        assert "_check_same_order" in inspect.getsource(module)
    assert not hasattr(audit_module, "_check_series_order")


# --------------------------------------------------------------------------
# 0.7.0. Masked arrays, confidence levels and seeds (INP-18, INP-10, INP-19)
# --------------------------------------------------------------------------

def test_a_masked_entry_is_refused_as_missing():
    a = np.ma.array([0.9, 0.1, 0.4, 0.7, 0.3, 0.8, 0.6],
                    mask=[False, False, True, False, False, False, False])
    b = np.array([0.5, 0.2, 0.6, 0.4, 0.1, 0.9, 0.3])
    with pytest.raises(ValueError, match="at position 2"):
        compare_paired(a, b, seed=0)
    with pytest.raises(ValueError, match="at position 2"):
        compare_independent(a, b, seed=0)


def test_a_masked_array_with_nothing_masked_reads_as_its_values():
    x = [0.9, 0.1, 0.4, 0.7, 0.3, 0.8, 0.6]
    y = [0.5, 0.2, 0.6, 0.4, 0.1, 0.9, 0.3]
    assert compare_paired(np.ma.array(x), y, seed=1) == compare_paired(x, y, seed=1)


@pytest.mark.parametrize("call", [
    lambda c: compare_paired([1, 0, 1, 1], [0, 0, 1, 0], confidence=c),
    lambda c: compare_independent([1, 0, 1, 1], [0, 0, 1], confidence=c),
])
def test_a_confidence_that_is_not_a_number_is_refused_in_words(call):
    with pytest.raises(ValueError) as refused:
        call("0.95")
    message = str(refused.value)
    assert message.startswith("confidence must be in (0, 1), got '0.95'")
    assert "a number" in message


@pytest.mark.parametrize("seed", [-1, 1.5, True, "1", [1, 2]])
@pytest.mark.parametrize("call", [
    lambda s: compare_paired([0.9, 0.1, 0.4, 0.7, 0.3, 0.8],
                             [0.5, 0.2, 0.6, 0.4, 0.1, 0.9], seed=s),
    lambda s: compare_independent([0.9, 0.1, 0.4, 0.7], [0.5, 0.2, 0.6, 0.4],
                                  seed=s),
    lambda s: compare_paired([1, 0, 1, 1], [0, 0, 1, 0], seed=s),
])
def test_a_seed_that_is_not_a_whole_number_is_refused_in_words(seed, call):
    """numpy refused -1 and 1.5 in its own words, and only when something
    resampled, so a McNemar call took them silently. True and a list were
    read as seeds. All four are refused here, for every method, the way
    audit refuses them."""
    with pytest.raises(ValueError) as refused:
        call(seed)
    assert str(refused.value).startswith(
        f"seed must be None or a non-negative whole number, got {seed!r}"
    )


def test_numpy_seed_objects_still_seed():
    x = [0.9, 0.1, 0.4, 0.7, 0.3, 0.8]
    y = [0.5, 0.2, 0.6, 0.4, 0.1, 0.9]
    by_int = compare_paired(x, y, seed=5)
    assert compare_paired(x, y, seed=np.random.SeedSequence(5)) == by_int
    assert compare_paired(x, y, seed=np.int64(5)) == by_int
    compare_paired(x, y, seed=np.random.default_rng(5))


def test_a_float32_confidence_prints_the_level_it_was_written_as():
    r = compare_paired([1, 0, 1, 1], [0, 0, 1, 0], confidence=np.float32(0.95))
    assert r.confidence == 0.95
    assert "(95% CI:" in r.summary()


# --------------------------------------------------------------------------
# 0.7.0, second review. The signed-rank path reads data tied up to rounding
# the way it reads exact ties, and its refusal for too few distinct
# differences points only to a method that runs on the same items.
# --------------------------------------------------------------------------

import itertools  # noqa: E402
from fractions import Fraction  # noqa: E402

_EVERY_ITEM_TIED = (
    "Every item tied, so the signed-rank test and its interval have nothing "
    "to rank (paired, n=0). The data say nothing about which system is "
    "better."
)

# A rubric the two systems use two levels of. The differences are -2, 0
# and 2, and 5 of the 8 items differ.
_RUBRIC_A = [3.0, 5.0, 3.0, 5.0, 5.0, 3.0, 5.0, 5.0]
_RUBRIC_B = [5.0, 5.0, 3.0, 3.0, 5.0, 5.0, 3.0, 3.0]


@pytest.mark.parametrize(
    "a",
    [[0.1 + 0.2] * 10, [0.1 + 0.2] * 5 + [0.3] * 5],
    ids=["all-rounding", "half-rounding"],
)
def test_wilcoxon_reads_data_tied_up_to_rounding_as_every_item_tied(a):
    """0.1 + 0.2 against 0.3 is one ulp apart as floats and no difference
    in decimal. The same items written as exact ties give the every-item-
    tied result, so these must too. They raised a refusal that said 'got
    0' distinct differences."""
    b = [0.3] * 10
    assert np.count_nonzero(np.subtract(a, b)) > 0, "the floats differ"
    exact = compare_paired([0.3] * 10, b, method="wilcoxon")
    with no_runtime_warnings():
        rounded = compare_paired(a, b, method="wilcoxon")
    assert exact.summary() == _EVERY_ITEM_TIED
    assert rounded.summary() == _EVERY_ITEM_TIED
    assert (rounded.n, rounded.difference, rounded.p_value) == (0, 0.0, 1.0)
    assert math.isnan(rounded.ci_low) and math.isnan(rounded.ci_high)
    assert (rounded.method, rounded.paired) == ("wilcoxon", True)


def test_too_few_distinct_differences_is_an_insufficient_data_error():
    """The data are valid and too uniform for the method, which is what
    InsufficientDataError is for. It is still a ValueError."""
    with pytest.raises(InsufficientDataError) as refused:
        compare_paired(_RUBRIC_A, _RUBRIC_B, method="wilcoxon")
    assert isinstance(refused.value, ValueError)
    assert str(refused.value).startswith(
        "wilcoxon needs at least 3 distinct non-zero differences between "
        "the two systems and got 2."
    )


@pytest.mark.parametrize(
    "a, b, reason",
    [
        # One decimal shift of 0.1 on every item, three floats apart.
        (A_SHIFT, B_SHIFT, "every item differs by the same amount"),
        # 5 of 8 items differ, and a paired interval at 95% needs 6.
        (_RUBRIC_A, _RUBRIC_B, "they differ on 5 items"),
        ([0.9, 0.5, 0.4], [0.4, 0.5, 0.9], "they differ on 2 items"),
    ],
    ids=["one-shift", "rubric", "three-items"],
)
def test_the_wilcoxon_refusal_does_not_point_to_a_bootstrap_that_refuses(
    a, b, reason
):
    with pytest.raises(InsufficientDataError):
        compare_paired(a, b, method="bootstrap", seed=0)
    with pytest.raises(InsufficientDataError) as refused:
        compare_paired(a, b, method="wilcoxon")
    message = str(refused.value)
    assert "method='bootstrap'" not in message
    assert "The bootstrap would refuse these items too" in message
    assert reason in message


def test_the_wilcoxon_refusal_points_to_the_bootstrap_when_it_runs():
    """Twice the rubric items, so 10 of 16 differ, above the 6 needed."""
    a, b = _RUBRIC_A * 2, _RUBRIC_B * 2
    with pytest.raises(InsufficientDataError) as refused:
        compare_paired(a, b, method="wilcoxon")
    assert "Use method='bootstrap'" in str(refused.value)
    assert compare_paired(a, b, method="bootstrap", seed=1).method == "bootstrap"


def test_the_wilcoxon_refusal_on_binary_scores_points_to_mcnemar_only():
    a = [1.0] * 25 + [0.0] * 11 + [1.0] * 20 + [0.0] * 14
    b = [0.0] * 25 + [1.0] * 11 + [1.0] * 20 + [0.0] * 14
    with pytest.raises(InsufficientDataError) as refused:
        compare_paired(a, b, method="wilcoxon")
    message = str(refused.value)
    assert "Use method='mcnemar'" in message
    assert "bootstrap" not in message
    assert compare_paired(a, b, method="mcnemar").method == "mcnemar"


# --------------------------------------------------------------------------
# 0.7.0, second review. The minimums use the strict rule the summary uses.
# A test rejects when its p-value is below 1 - confidence, so a sample
# whose smallest possible p-value equals 1 - confidence cannot reject and
# is refused. At 90%, 95% and 99% the paired minimums do not move. Groups
# of 3 and 3 at 90% are now refused, and so are the edge cases at levels
# where 1 - confidence is a power of a half.
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "confidence, need",
    [(0.5, 3), (0.75, 4), (0.875, 5), (0.9, 5), (0.95, 6), (0.99, 8)],
)
def test_the_paired_minimum_is_the_first_count_whose_floor_is_below_the_level(
    confidence, need
):
    alpha = 1 - Fraction(repr(confidence))
    assert need == next(
        m for m in itertools.count(1) if Fraction(2, 2**m) < alpha
    )
    short = np.arange(1, need, dtype=float) / 10
    with pytest.raises(InsufficientDataError) as refused:
        compare_paired(short, np.zeros(short.size), method="bootstrap",
                       confidence=confidence, n_boot=200, seed=0)
    assert str(refused.value).startswith(
        f"a and b must differ on at least {need} items"
    )
    enough = np.arange(1, need + 1, dtype=float) / 10
    r = compare_paired(enough, np.zeros(need), method="bootstrap",
                       confidence=confidence, n_boot=200, seed=0)
    assert r.n == need


def test_three_items_at_75_percent_are_refused_since_p_cannot_go_below_a_quarter():
    """The exact signed-rank p on three items all one way is 0.25, which is
    1 - 0.75 and does not reject. The summary said so beside an interval
    that cleared zero."""
    a, b = np.array([1.1, 1.2, 1.3]), np.ones(3)
    assert stats.wilcoxon(a - b, method="exact").pvalue == pytest.approx(0.25)
    with pytest.raises(InsufficientDataError) as refused:
        compare_paired(a, b, method="wilcoxon", confidence=0.75)
    message = str(refused.value)
    assert message.startswith("a and b must differ on at least 4 items")
    assert "cannot reach p below 0.25, and rejecting at 75% takes p below 0.25." in message
    r = compare_paired(np.array([1.1, 1.2, 1.3, 1.4]), np.ones(4),
                       method="wilcoxon", confidence=0.75)
    assert r.n == 4


def test_three_and_three_at_90_percent_are_refused():
    """Six items split into groups of 3 in 20 ways, so a permutation test
    reaches p=0.1 at best. That is 1 - 0.9 and does not reject."""
    a, b = [10.0, 11.0, 12.0], [0.0, 1.0, 2.0]

    def gap(x, y, axis):
        return np.mean(x, axis=axis) - np.mean(y, axis=axis)

    best = stats.permutation_test(
        (a, b), gap, permutation_type="independent", n_resamples=np.inf,
        vectorized=True,
    ).pvalue
    assert best == pytest.approx(0.1, abs=1e-12)
    with pytest.raises(InsufficientDataError) as refused:
        compare_independent(a, b, method="bootstrap", confidence=0.9, seed=0)
    message = str(refused.value)
    assert "got 3 and 3." in message
    assert (
        "cannot reach p below 2 / 20 = 0.1, and rejecting at 90% takes p "
        "below 0.1." in message
    )
    assert "4 in each group" in message
    assert "4 beside a group of 3" in message
    # 3 and 4 split 35 ways, and 2 / 35 is below 0.1.
    r = compare_independent(a, [0.0, 1.0, 2.0, 3.0], method="bootstrap",
                            confidence=0.9, seed=0)
    assert r.n == 7


@pytest.mark.parametrize(
    "na, nb, accepted",
    [(4, 4, True), (3, 5, True), (2, 8, True), (3, 4, False), (2, 7, False)],
)
def test_the_independent_minimum_at_95_percent_does_not_move(na, nb, accepted):
    a, b = np.arange(na) + 10.0, np.arange(nb) * 1.0
    ways = math.comb(na + nb, na)
    assert (Fraction(2, ways) < Fraction(1, 20)) == accepted
    if accepted:
        compare_independent(a, b, method="bootstrap", seed=0)
    else:
        with pytest.raises(InsufficientDataError):
            compare_independent(a, b, method="bootstrap", seed=0)


def test_the_independent_refusal_names_no_level_but_the_one_asked_for():
    """At 99% it quoted a study of 95% intervals."""
    with pytest.raises(InsufficientDataError) as refused:
        compare_independent([1, 2, 3], [4, 5, 6, 7], method="bootstrap",
                            confidence=0.99)
    message = str(refused.value)
    assert "99%" in message
    assert "95%" not in message


# The docstrings give the rate at which accepted small samples still clear
# zero with no difference, from examples/small_sample_bootstrap_study.py.
# Each figure quoted must be the one the study recorded, and each row's
# accepts or refuses must still be what evalaudit does at that size.

_STUDY_ROW = re.compile(
    r"^\s*(paired|independent)\s+(\d+)%\s+(\S+)\s+(accepts|refuses)\s+\|"
    r"\s+(\d+)\s+([\d.]+)%",
    re.MULTILINE,
)


def _recorded_study():
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[1] / "examples"
        / "small_sample_bootstrap_study.py"
    )
    rows = {}
    for design, level, sizes, verdict, excluded, rate in _STUDY_ROW.findall(
        path.read_text(encoding="utf-8")
    ):
        assert f"{int(excluded) / 4000:.1%}" == f"{rate}%"
        rows[design, int(level), sizes] = (verdict, f"{rate}%")
    return rows


def test_the_study_rows_still_match_what_evalaudit_accepts():
    rows = _recorded_study()
    assert len(rows) == 27
    rng = np.random.default_rng(0)
    for (design, level, sizes), (verdict, _) in rows.items():
        if design == "paired":
            m = int(sizes)
            call = lambda: compare_paired(  # noqa: E731
                rng.normal(size=m), rng.normal(size=m), method="bootstrap",
                confidence=level / 100, n_boot=50, seed=0,
            )
        else:
            na, nb = (int(s) for s in sizes.split("+"))
            call = lambda: compare_independent(  # noqa: E731
                rng.normal(size=na), rng.normal(size=nb), method="bootstrap",
                confidence=level / 100, n_boot=50, seed=0,
            )
        if verdict == "accepts":
            call()
        else:
            with pytest.raises(InsufficientDataError):
                call()


@pytest.mark.parametrize(
    "function, quoted",
    [
        ("paired", [("paired", 95, "6"), ("paired", 95, "8"),
                    ("paired", 95, "10"), ("paired", 95, "20"),
                    ("paired", 95, "5"), ("paired", 90, "5"),
                    ("paired", 99, "8")]),
        ("independent", [("independent", 95, "2+8"),
                         ("independent", 95, "3+5"),
                         ("independent", 95, "4+4"),
                         ("independent", 95, "5+5"),
                         ("independent", 95, "10+10"),
                         ("independent", 95, "2+7")]),
    ],
)
def test_the_docstrings_quote_the_small_sample_study(function, quoted):
    doc = " ".join(
        (compare_paired if function == "paired" else compare_independent)
        .__doc__.split()
    )
    rows = _recorded_study()
    assert "examples/small_sample_bootstrap_study.py" in doc
    for key in quoted:
        assert rows[key][1] in doc, key
    # The figure for sizes below the minimum is no longer given as if it
    # set the refused sizes apart from the accepted ones.
    assert "up to 31%" not in doc
    assert "up to half" not in doc


# --------------------------------------------------------------------------
# 0.7.0, second review. A bootstrap comparison carries its resample count,
# and its summary says when the tails of the interval hold less than one
# resample, as the agreement, judge and Bradley-Terry summaries do. The
# word for the higher system follows the side of zero the interval sits on.
# --------------------------------------------------------------------------

_LOOSE_A = np.array([.62, .40, .75, .55, .30, .80, .45, .66, .52, .71])
_LOOSE_B = np.array([.60, .48, .70, .58, .35, .72, .50, .60, .55, .69])


def _tail_sentence(n_boot, need, conf="95%"):
    """The shared sentence, written out here from its parts."""
    word = "resample" if n_boot == 1 else "resamples"
    verb = "leaves" if n_boot == 1 else "leave"
    return (
        f" {n_boot} {word} {verb} fewer than one in each tail of a {conf} "
        f"interval, so the bounds sit at or near the most extreme resamples "
        f"drawn and do not estimate a {conf} interval. Use at least {need} "
        f"resamples, and 1000 or more for anything you report."
    )


def _tail_floor(confidence):
    """2 / (1 - confidence) rounded up, in exact decimal arithmetic."""
    from decimal import Decimal as D

    return math.ceil(2 / (1 - D(repr(confidence))))


def test_the_tail_floor_is_40_at_95_and_20_at_90():
    assert (_tail_floor(0.95), _tail_floor(0.9)) == (40, 20)


def test_comparison_results_built_by_position_still_work():
    """n_boot is the last field, so a result built the 0.6.0 way runs."""
    r = ComparisonResult(0.1, 0.05, 0.15, 0.01, 50, "bootstrap", False, True,
                         0.95, None)
    assert r.n_boot is None
    assert "resample" not in r.summary()


@pytest.mark.parametrize("n_boot", [1, 2, 39])
def test_a_thin_paired_bootstrap_says_its_tails_hold_less_than_one_resample(n_boot):
    r = compare_paired(_LOOSE_A, _LOOSE_B, n_boot=n_boot, seed=1)
    assert r.n_boot == n_boot
    text = r.summary()
    tails = text.index(_tail_sentence(n_boot, 40))
    # The sentence follows the interval and comes before the verdict.
    verdict = min(
        i for i in (text.find(" System "), text.find(" The interval includes"))
        if i >= 0
    )
    assert text.index(" n=10).") < tails < verdict


@pytest.mark.parametrize("n_boot", [1, 2, 19])
def test_a_thin_independent_bootstrap_says_so_at_its_own_level(n_boot):
    r = compare_independent(_LOOSE_A, _LOOSE_B, n_boot=n_boot, seed=1,
                            confidence=0.9)
    assert r.n_boot == n_boot
    assert _tail_sentence(n_boot, 20, "90%") in r.summary()


def test_enough_resamples_add_no_tail_sentence():
    paired = compare_paired(_LOOSE_A, _LOOSE_B, n_boot=40, seed=1)
    independent = compare_independent(_LOOSE_A, _LOOSE_B, n_boot=20, seed=1,
                                      confidence=0.9)
    assert (paired.n_boot, independent.n_boot) == (40, 20)
    assert "fewer than one in each tail" not in paired.summary()
    assert "fewer than one in each tail" not in independent.summary()


def test_methods_that_do_not_resample_carry_no_resample_count():
    binary_a = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1]
    binary_b = [0, 0, 1, 0, 0, 1, 0, 1, 0, 0]
    assert compare_paired(binary_a, binary_b, n_boot=2).n_boot is None
    wilcoxon = compare_paired(_LOOSE_A, _LOOSE_B + 0.003, method="wilcoxon",
                              n_boot=2)
    assert wilcoxon.n_boot is None
    assert "resample" not in wilcoxon.summary()
    assert compare_independent(binary_a, binary_b, n_boot=2).n_boot is None
    welch = compare_independent(_LOOSE_A, _LOOSE_B, method="t", n_boot=2)
    assert welch.n_boot is None
    assert "resample" not in welch.summary()


def test_the_direction_word_follows_the_interval_not_the_point_estimate():
    """Two resamples put the interval at 0.001 to 0.006 beside a mean
    difference of -0.001. The summary named B, on the far side of zero
    from the whole interval."""
    r = compare_paired(_LOOSE_A, _LOOSE_B, n_boot=2, seed=1)
    assert r.difference < 0 < r.ci_low
    text = r.summary()
    assert "System A is higher by this measure." in text
    assert "System B" not in text


@pytest.mark.parametrize(
    "difference, low, high, word",
    [(-0.001, 0.001, 0.006, "A"), (0.001, -0.006, -0.001, "B"),
     (0.004, 0.001, 0.006, "A"), (-0.004, -0.006, -0.001, "B")],
)
def test_a_result_built_by_hand_names_the_side_its_interval_is_on(
    difference, low, high, word
):
    r = ComparisonResult(difference, low, high, 0.01, 10, "t", False, False)
    assert f"System {word} is higher by this measure." in r.summary()


def test_no_seed_names_a_system_on_the_far_side_of_its_interval():
    """At n_boot=2 the point estimate fell outside the interval on about a
    quarter of seeds."""
    for seed in range(200):
        r = compare_paired(_LOOSE_A, _LOOSE_B, n_boot=2, seed=seed)
        if r.crosses_zero:
            continue
        word = "A" if r.ci_low > 0 else "B"
        assert f"System {word} is higher" in r.summary(), seed


# --------------------------------------------------------------------------
# 0.7.0, third review. A p-value equal to 1 - confidence does not reject.
# The summary compared the p-value with 1 - confidence worked out in float,
# and 1 - 0.95 is 0.050000000000000044 there. So a bootstrap p-value of
# exactly 0.05 read as rejecting at 95%, and audit missed the borderline
# margin beside it.
# --------------------------------------------------------------------------

from evalaudit import audit  # noqa: E402

_ON_LEVEL_A = [0.47, 0.41, -0.23, 0.41, -1.54, 0.44, -0.6, 1.72, 1.87, -1.35,
               0.74, 0.47]
_ON_LEVEL_B = [-1.05, 0.53, -0.46, -1.77, -0.27, -0.15, 0.11, -1.23, 0.62,
               0.74, -1.15, -0.66]
_CLEAR_ON_LEVEL_A = [-0.28, 1.63, 1.04, -0.35, 0.11, 2.49, 0.78, 0.24, 0.88,
                     0.16, 1.09, 0.99, 0.44, 2.72, 1.48]
_CLEAR_ON_LEVEL_B = [0.89, -0.59, -0.65, 1.3, 1.1, -1.89, -1.68, -0.52, 0.15,
                     1.05, 1.72, 0.34, -0.81, 0.88, 0.36]


def _resample_signs(a, b, n_boot, seed):
    """Resampled mean differences at or below zero, and at or above it.

    Drawn here with one rng.integers call of shape (n_boot, n), the draw
    the package makes, so the counts do not come from the package.
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    return int(np.count_nonzero(means <= 0)), int(np.count_nonzero(means >= 0))


def test_a_bootstrap_p_value_equal_to_the_level_does_not_reject():
    """One of 40 resamples sits at or below zero, so the bootstrap p-value
    is 2 / 40, which is 0.05. At 95% a test rejects only below 0.05, so
    this one agrees with an interval that keeps zero. The summary said the
    test rejected and that the two disagreed."""
    assert _resample_signs(_ON_LEVEL_A, _ON_LEVEL_B, 40, 9) == (1, 39)
    r = compare_paired(_ON_LEVEL_A, _ON_LEVEL_B, n_boot=40, seed=9)
    assert r.p_value == 0.05
    assert r.crosses_zero
    text = r.summary()
    assert "The interval includes zero" in text
    assert "reject" not in text
    assert "disagree" not in text


_ON_LEVEL_SENTENCE = (
    "The bootstrap test on the same resamples gives p=0.0500, which does not "
    "reject a difference of zero at the 5% level. The test and the interval "
    "disagree about zero, so read the direction as borderline until more "
    "items settle it."
)


def test_an_interval_clear_of_zero_beside_p_equal_to_the_level_is_borderline():
    """At the default 10,000 resamples 250 sit at or below zero, so p is
    exactly 0.05 while the interval starts above zero. The summary named
    System A with no word on the test."""
    low, _ = _resample_signs(_CLEAR_ON_LEVEL_A, _CLEAR_ON_LEVEL_B, 10_000, 4844)
    assert low == 250
    r = compare_paired(_CLEAR_ON_LEVEL_A, _CLEAR_ON_LEVEL_B, seed=4844)
    assert r.p_value == 0.05
    assert r.ci_low > 0
    assert r.summary().endswith(
        "System A is higher by this measure. " + _ON_LEVEL_SENTENCE
    )


@pytest.mark.parametrize(
    "claims_direction, severity", [(True, "critical"), (False, "warning")]
)
def test_audit_reads_p_equal_to_the_level_as_a_borderline_margin(
    claims_direction, severity
):
    """audit gave this margin an info finding that said it clears zero."""
    report = audit(
        scores={"A": _CLEAR_ON_LEVEL_A, "B": _CLEAR_ON_LEVEL_B},
        config=dict(seed=4844, paired=True, claims_direction=claims_direction),
    )
    margins = [f for f in report.findings if f.check == "compare"]
    assert [(f.severity, f.title) for f in margins] == [
        (severity, "The headline margin is borderline")
    ]
    assert margins[0].result.p_value == 0.05
    assert _ON_LEVEL_SENTENCE in margins[0].detail


@pytest.mark.parametrize(
    "confidence, level",
    [(0.95, 0.05), (0.9, 0.1), (0.97, 0.03), (0.99, 0.01), (0.75, 0.25),
     (0.999, 0.001), (0.8, 0.2)],
)
def test_a_p_value_on_the_level_does_not_reject_and_one_below_it_does(
    confidence, level
):
    """A p-value equal to the level is stored as the float nearest it.

    In float, 1 - 0.95 sits above that float and 1 - 0.9 below it, so a
    rule in float arithmetic errs both ways. The float nearest 0.03 is a
    hair under 3/100, so a rule against the exact fraction errs at 97%.
    """
    below = float(np.nextafter(level, 0.0))

    def result(p, low):
        return ComparisonResult(0.5, low, 0.9, p, 20, "t", False, False,
                                confidence)

    assert "which does not reject a difference of zero" in (
        result(level, 0.1).summary()
    )
    assert "reject" not in result(level, -0.1).summary()
    assert "reject" not in result(below, 0.1).summary()
    assert "which rejects a difference of zero" in result(below, -0.1).summary()


# --------------------------------------------------------------------------
# 0.7.0. A resampled mean, or a difference of means, that is zero up to
# floating-point rounding is zero. Scores in whole points resample to exact
# zeros. The same scores in tenths resampled to about 1e-17, so the interval
# cleared zero, the p-value missed every tie with zero, and the verdict
# depended on the unit the scores were written in. The whole-point version
# is the reference here, since sums of small whole numbers are exact in
# floating point.
# --------------------------------------------------------------------------

_POINTS_A = np.array([5, 8, 8, 5, 7, 8, 5, 2, 6, 8])
_POINTS_B = np.array([4, 7, 7, 5, 6, 7, 6, 3, 5, 7])

_UNITS = {
    "a tenth": (lambda v: v / 10, 1 / 10),
    "a third": (lambda v: v / 3, 1 / 3),
    "0.07": (lambda v: v * 0.07, 0.07),
    "1e6": (lambda v: v * 1e6, 1e6),
    "1e6 sevenths": (lambda v: v * 1e6 / 7, 1e6 / 7),
    "1e-9": (lambda v: v * 1e-9, 1e-9),
}


def _same_verdict(scaled, whole, factor, largest):
    """The scaled result is the whole-number one times ``factor``.

    The side of zero of both bounds and of the point estimate, the p-value
    and crosses_zero have to match exactly. The size of each bound matches
    up to rounding, which is far below 1e-12 of the largest score.
    """
    assert scaled.p_value == whole.p_value
    assert scaled.crosses_zero == whole.crosses_zero
    for name in ("ci_low", "ci_high", "difference"):
        small, big = getattr(scaled, name), getattr(whole, name)
        assert np.sign(small) == np.sign(big), name
        assert small == pytest.approx(big * factor, rel=1e-9,
                                      abs=1e-12 * largest * factor)


def test_the_paired_bootstrap_reads_a_resample_on_zero_in_tenths_as_zero():
    """The case the review found. In tenths the interval ran from 1.1e-17
    to 0.1 with p=0.0416, and the summary said System A is higher."""
    whole = compare_paired(_POINTS_A, _POINTS_B, seed=0)
    tenths = compare_paired(_POINTS_A / 10, _POINTS_B / 10, seed=0)
    assert whole.ci_low == 0.0 and whole.crosses_zero
    assert tenths.ci_low == 0.0
    assert tenths.crosses_zero
    assert tenths.p_value == whole.p_value
    text = tenths.summary()
    assert text.startswith("Difference 0.050 (95% CI: 0.000 to 0.100, paired, n=10).")
    assert "The interval includes zero" in text


@pytest.mark.parametrize("unit", list(_UNITS))
@pytest.mark.parametrize("n_boot", [21, 500])
def test_the_paired_bootstrap_verdict_does_not_depend_on_the_unit(unit, n_boot):
    """Two systems one point apart at most, on fresh data for each seed.
    With 21 resamples each bound sits midway between two resamples, so the
    bound itself can be zero where neither resample is."""
    scale, factor = _UNITS[unit]
    on_zero = 0
    for seed in range(400):
        rng = np.random.default_rng(seed)
        b = rng.integers(1, 10, 12)
        a = b + rng.choice([-1, 0, 1, 1], 12)
        if np.count_nonzero(a != b) < 6:
            continue
        whole = compare_paired(a, b, method="bootstrap", n_boot=n_boot, seed=seed)
        scaled = compare_paired(scale(a), scale(b), method="bootstrap",
                                n_boot=n_boot, seed=seed)
        _same_verdict(scaled, whole, factor, 10)
        on_zero += 0.0 in (whole.ci_low, whole.ci_high)
    # The fixture reaches the case it tests.
    assert on_zero > 10


@pytest.mark.parametrize("unit", list(_UNITS))
@pytest.mark.parametrize("sizes", [(10, 10), (9, 15), (6, 40)], ids=str)
def test_the_independent_bootstrap_verdict_does_not_depend_on_the_unit(unit, sizes):
    scale, factor = _UNITS[unit]
    tied = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        a = rng.integers(1, 5, sizes[0])
        b = rng.integers(1, 5, sizes[1])
        if np.ptp(a) == 0 and np.ptp(b) == 0:
            continue
        whole = compare_independent(a, b, method="bootstrap", n_boot=500, seed=seed)
        scaled = compare_independent(scale(a), scale(b), method="bootstrap",
                                     n_boot=500, seed=seed)
        _same_verdict(scaled, whole, factor, 5)
        # How often a resampled difference is exactly zero on this data.
        draws = np.random.default_rng(seed)
        sum_a = a[draws.integers(0, a.size, (500, a.size))].sum(axis=1)
        sum_b = b[draws.integers(0, b.size, (500, b.size))].sum(axis=1)
        tied += int(np.sum(sum_a * b.size == sum_b * a.size))
    assert tied > 100


@pytest.mark.parametrize("step", [1e-9, 1e-12])
def test_a_real_tiny_difference_still_clears_zero(step):
    """Scores near 1 that differ by 1e-9, or by 1e-12, are thousands of ulps
    apart and no rounding. Every item favours A, so no resample reaches
    zero and the p-value is its floor."""
    size = np.array([1, 2, 1, 3, 2, 1, 4, 1])
    a, b = 1.0 + step * size, np.ones(8)
    r = compare_paired(a, b, method="bootstrap", n_boot=2000, seed=0)
    assert not r.crosses_zero
    assert 0.9 * step < r.ci_low < r.ci_high < 4.1 * step
    assert r.difference == pytest.approx(step * size.mean(), rel=1e-3)
    assert r.p_value == 1 / 2000
    assert "System A is higher" in r.summary()
    r = compare_independent(a, b - step * size, method="bootstrap",
                            n_boot=2000, seed=0)
    assert not r.crosses_zero
    assert 1.9 * step < r.ci_low < r.ci_high < 8.1 * step
    assert r.p_value == 1 / 2000


def test_a_real_tiny_difference_keeps_the_p_value_of_its_whole_number_version():
    """Mixed signs, so resamples do land on zero. The steps of 2**-30 are
    exact next to 1, and the p-value is the one on whole numbers."""
    step = 2.0 ** -30
    steps = np.array([2, -1, 1, 1, -1, 2, 1, -1, 1, 1])
    whole = compare_paired(steps, np.zeros(10), method="bootstrap",
                           n_boot=4000, seed=1)
    tiny = compare_paired(1.0 + step * steps, np.ones(10), method="bootstrap",
                          n_boot=4000, seed=1)
    assert 1 / 4000 < whole.p_value < 1
    _same_verdict(tiny, whole, step, 1e6)


# The differences cancel in decimal and leave about 1e-17 in floats.
_LEVEL_A = np.array([3, 7, 6, 2, 9, 4, 8, 1])
_LEVEL_B = np.array([1, 8, 3, 6, 8, 7, 1, 6])


@pytest.mark.parametrize("divide_by", [10, 7, 3, 30])
def test_a_point_estimate_that_cancels_is_exactly_zero(divide_by):
    """0.6.0 printed a difference such as 0.000000000000000014, and audit
    read it as the claimed winner being ahead."""
    assert _LEVEL_A.sum() == _LEVEL_B.sum()
    a, b = _LEVEL_A / divide_by, _LEVEL_B / divide_by
    for r in (
        compare_paired(a, b, method="bootstrap", n_boot=200, seed=0),
        compare_independent(a, b, method="bootstrap", n_boot=200, seed=0),
        compare_independent(a, b, method="t"),
    ):
        assert r.difference == 0.0, r.method
        assert r.summary().startswith("Difference 0.000 ("), r.method


def test_welch_on_level_means_is_centred_on_zero():
    a, b = _LEVEL_A / 10, _LEVEL_B / 10
    r = compare_independent(a, b, method="t")
    assert r.p_value == 1.0
    assert r.ci_low == -r.ci_high


def test_the_wilcoxon_estimate_that_cancels_is_exactly_zero():
    """The estimate is the middle of the pairwise averages, the mean of two
    of them when their count is even, so it can cancel in decimal too."""
    found = 0
    for seed in range(400):
        rng = np.random.default_rng(seed)
        b = rng.integers(1, 10, 8)
        a = b + rng.choice([-4, -3, -2, -1, 1, 2, 3, 4], 8)
        whole = compare_paired(a, b, method="wilcoxon")
        for divide_by in (10, 7):
            r = compare_paired(a / divide_by, b / divide_by, method="wilcoxon")
            assert np.sign(r.difference) == np.sign(whole.difference)
            assert np.sign(r.ci_low) == np.sign(whole.ci_low)
            assert np.sign(r.ci_high) == np.sign(whole.ci_high)
            assert r.p_value == pytest.approx(whole.p_value, rel=1e-12)
        found += whole.difference == 0.0
    assert found > 10


def test_the_wilcoxon_refusal_does_not_point_to_a_bootstrap_that_reads_rounding():
    """Two distinct differences, of 8 and 16 ulps. The signed-rank path
    needs three, and the bootstrap reads both as rounding."""
    a = 0.75 + np.spacing(0.5) * np.array([8, 16] * 4)
    b = np.full(8, 0.75)
    with pytest.raises(InsufficientDataError) as refused:
        compare_paired(a, b, method="wilcoxon")
    assert "and got 2." in str(refused.value)
    assert "The bootstrap would refuse these items too" in str(refused.value)
    with pytest.raises(InsufficientDataError):
        compare_paired(a, b, method="bootstrap", seed=0)


@pytest.mark.parametrize("call", [compare_paired, compare_independent])
def test_differences_the_size_of_rounding_are_refused_and_give_no_zero_width(call):
    """Scores near 1 spread over 8 to 48 ulps. Every resampled difference is
    then zero up to rounding, and an interval of 0 to 0 would read as a
    difference known exactly."""
    ulp = np.spacing(0.5)
    a = 0.75 + ulp * np.array([8, 16, 24, 32, 40, 48, 8, 16])
    b = np.full(8, 0.75)
    with pytest.raises(InsufficientDataError) as refused:
        call(a, b, method="bootstrap", n_boot=500, seed=0)
    message = str(refused.value)
    assert "a and b must differ by more than floating-point rounding" in message
    assert "0.75" in message


# --------------------------------------------------------------------------
# 0.7.0. compare.py quotes measured figures from
# examples/compare_docstring_claims_study.py. The study called _wilcoxon,
# which came to refuse some of its samples, and stopped before printing any
# figure. These run it and hold the quoted figures to it.
# --------------------------------------------------------------------------

def _claims_study():
    import importlib.util
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[1] / "examples"
        / "compare_docstring_claims_study.py"
    )
    spec = importlib.util.spec_from_file_location("claims_study", path)
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    return study, path.read_text(encoding="utf-8")


def _recorded_share(text, samples, label):
    """One share recorded in the study's docstring, as printed."""
    block = text.split(f"{samples} samples scored")[1]
    found = re.search(rf"{re.escape(label)}\s+([\d.]+)  \((\d+) of (\d+)\)", block)
    share, count, total = found.groups()
    assert f"{int(count) / int(total):.3f}" == share
    return share


def test_the_signed_rank_claim_runs_and_prints_the_quoted_figures(capsys):
    from evalaudit.compare import _wilcoxon

    study, text = _claims_study()
    study.claim_one(75)
    printed = capsys.readouterr().out
    quoted = {}
    for label in ("contradicts", "zero bound and p<0.05", "of rejections"):
        share = _recorded_share(text, 600, label)
        assert re.search(rf"{re.escape(label)}\s+{re.escape(share)}  ", printed), label
        quoted[label] = f"{float(share):.0%}"
    doc = " ".join(_wilcoxon.__doc__.split())
    assert f"on {quoted['zero bound and p<0.05']} of them" in doc
    assert f"which was {quoted['of rejections']} of the samples" in doc
    overall = f"{float(_recorded_share(text, 8000, 'contradicts')):.0%}"
    assert f"disagreed about zero on {overall} of 8,000 such samples" in doc
    with pytest.raises(InsufficientDataError) as refused:
        compare_paired([1, 0] * 10, [0, 0] * 10, method="wilcoxon")
    assert f"on about {overall} of simulated binary samples" in str(refused.value)


def test_the_study_signed_rank_copy_is_the_one_compare_uses():
    """On samples the minimum accepts, the copy and _wilcoxon agree."""
    from evalaudit.compare import _wilcoxon

    study, _ = _claims_study()
    rng = np.random.default_rng(3)
    for _ in range(40):
        x, y = study.paired_binary(rng, 60, 0.7, 0.5, 0.5)
        r = _wilcoxon(x, y, True, 0.95)
        assert study.signed_rank(x, y) == (r.ci_low, r.ci_high, r.p_value)


def test_the_score_interval_claim_runs_and_prints_the_quoted_figures(
    capsys, monkeypatch
):
    """Two of the eight sweep sizes here, for time. The recorded rows cover
    the rest, and the docstring quotes their totals."""
    from evalaudit.compare import _score_diff_ci

    study, text = _claims_study()
    monkeypatch.setattr(study, "SWEEP_SIZES", [(10, 10), (40, 25)])
    monkeypatch.setattr(study, "EXACT_SETTINGS", [(40, 25, 0.5, 0.5)])
    study.claim_two()
    printed = capsys.readouterr().out
    for row in (r"10/10 +121 +0 +0\n", r"40/25 +1066 +0 +2\n"):
        assert re.search(row, printed), row
        assert re.search(row, text), row
    tables, mee, mn = re.search(r"\n +all +(\d+) +(\d+) +(\d+)\n", text).groups()
    doc = " ".join(_score_diff_ci.__doc__.split())
    assert mee == "0"
    assert f"Over {int(tables):,} tables" in doc
    assert f"the correction produced {mn} disagreements" in doc


def test_the_claims_study_describes_the_text_compare_prints_now():
    """Its docstring used to describe figures compare.py no longer quotes."""
    _, text = _claims_study()
    described = text.split('"""')[1]
    for old in ("41%", "9213", "9,213", "0.0005", "65df0b7"):
        assert old not in described, old


@pytest.mark.parametrize("method", ["bootstrap", "t"])
def test_a_long_sum_is_held_to_the_rounding_of_the_sum(method):
    """The mean of 79 scores of 0.9 comes out 6 ulps from 0.9, more than the
    4 ulps one subtraction can carry. In whole numbers the means are equal."""
    whole_a, whole_b = np.full(79, 18), np.array([17, 19, 18, 18, 17, 19])
    assert 6 * whole_a.sum() == 79 * whole_b.sum()
    a, b = whole_a / 20, whole_b / 20
    assert abs(a.mean() - b.mean()) > 4 * np.spacing(0.95)
    r = compare_independent(a, b, method=method, n_boot=2000, seed=0)
    assert r.difference == 0.0
    whole = compare_independent(whole_a, whole_b, method=method, n_boot=2000,
                                seed=0)
    if method == "bootstrap":
        _same_verdict(r, whole, 1 / 20, 20)
    else:
        assert r.p_value == whole.p_value == 1.0


# --------------------------------------------------------------------------
# 0.7.0. Scores given as float32 or float16 are read as stored, and 0.1 in
# float32 is 0.10000000149. A resample that is zero in decimal then came
# out near 1e-8, far outside the float64 rule, so the verdict depended on
# how the scores were stored. Storing a number in such a type moves it by
# at most half a unit in the last place of the type, and a whole number is
# exact. A mean or a difference of means is zero when its size is at most
# the mean of those amounts over the items in it, read through the same
# draw. The whole-point version is the reference again.
# --------------------------------------------------------------------------

def _tenths_as(dtype):
    return lambda v: np.asarray(np.asarray(v) / 10, dtype=dtype)


_STORED = {
    "float32 array": _tenths_as(np.float32),
    "float32 Series": lambda v: pd.Series(_tenths_as(np.float32)(v)),
    "Float32 Series": lambda v: pd.Series(np.asarray(v) / 10, dtype="Float32"),
    "list of float32": lambda v: list(_tenths_as(np.float32)(v)),
    "masked float32": lambda v: np.ma.MaskedArray(_tenths_as(np.float32)(v)),
    "float16 array": _tenths_as(np.float16),
}

_STORED_PAIRS = {
    **{name: (make, make) for name, make in _STORED.items()},
    "float32 beside float64": (_tenths_as(np.float32), _tenths_as(np.float64)),
    "float64 beside float32": (_tenths_as(np.float64), _tenths_as(np.float32)),
    "float16 beside float64": (_tenths_as(np.float16), _tenths_as(np.float64)),
}

# One unit in the last place of 1.0 in float32, 2**-23, about 1.2e-7.
_ULP32 = float(np.spacing(np.float32(1.0)))


def _stored(values):
    """The scores as the float64 numbers they are stored as."""
    return np.asarray(values).astype(float)


@pytest.mark.parametrize("stored", list(_STORED_PAIRS))
def test_tenths_stored_in_float32_read_a_resample_on_zero_as_zero(stored):
    """The case the review found, with the tenths stored as float32. The
    interval ran from -7.5e-9 to 0.1 with p=0.0776. A float32 beside a
    float64 cleared zero at 2.1e-9 with p=0.0422 and called System A
    higher. The p-value here is counted on the whole-point differences
    with the package's draw, where every sum is exact."""
    make_a, make_b = _STORED_PAIRS[stored]
    at_or_below, at_or_above = _resample_signs(_POINTS_A, _POINTS_B, 10000, 0)
    expected_p = 2 * min(at_or_below / 10000, at_or_above / 10000)
    assert expected_p == pytest.approx(0.094)
    r = compare_paired(make_a(_POINTS_A), make_b(_POINTS_B), seed=0)
    assert r.ci_low == 0.0
    assert r.crosses_zero
    assert r.p_value == expected_p
    text = r.summary()
    assert text.startswith(
        "Difference 0.050 (95% CI: 0.000 to 0.100, paired, n=10)."
    )
    assert "The interval includes zero" in text


def _same_verdict_stored(scaled, whole, factor, largest):
    """``_same_verdict`` for scores stored in float32. Each score carries up
    to half a float32 ulp, so the sizes match to 1e-6 of the largest score
    rather than 1e-12. The sides of zero, the p-value and crosses_zero
    still match exactly."""
    assert scaled.p_value == whole.p_value
    assert scaled.crosses_zero == whole.crosses_zero
    for name in ("ci_low", "ci_high", "difference"):
        small, big = getattr(scaled, name), getattr(whole, name)
        assert np.sign(small) == np.sign(big), name
        assert small == pytest.approx(big * factor, rel=1e-6,
                                      abs=1e-6 * largest * factor)


def _as32(factor):
    return lambda v: np.asarray(np.asarray(v) * factor, dtype=np.float32)


def _as64(factor):
    return lambda v: np.asarray(v) * factor


_FLOAT32_UNITS = {
    "float32 tenths": (_as32(0.1), _as32(0.1), 0.1),
    "float32 fifths": (_as32(0.2), _as32(0.2), 0.2),
    "float32 thirds": (_as32(1 / 3), _as32(1 / 3), 1 / 3),
    "float32 0.07": (_as32(0.07), _as32(0.07), 0.07),
    "Float32 tenths": (lambda v: pd.Series(np.asarray(v) / 10, dtype="Float32"),
                       lambda v: pd.Series(np.asarray(v) / 10, dtype="Float32"),
                       0.1),
    "float32 beside float64": (_as32(0.1), _as64(0.1), 0.1),
    "float64 beside float32": (_as64(0.1), _as32(0.1), 0.1),
}


@pytest.mark.parametrize("unit", list(_FLOAT32_UNITS))
@pytest.mark.parametrize("n_boot", [21, 500])
def test_the_paired_bootstrap_verdict_does_not_depend_on_float32_storage(
    unit, n_boot
):
    """The data of the unit test above, stored as float32."""
    scale_a, scale_b, factor = _FLOAT32_UNITS[unit]
    on_zero = 0
    for seed in range(400):
        rng = np.random.default_rng(seed)
        b = rng.integers(1, 10, 12)
        a = b + rng.choice([-1, 0, 1, 1], 12)
        if np.count_nonzero(a != b) < 6:
            continue
        whole = compare_paired(a, b, method="bootstrap", n_boot=n_boot, seed=seed)
        scaled = compare_paired(scale_a(a), scale_b(b), method="bootstrap",
                                n_boot=n_boot, seed=seed)
        _same_verdict_stored(scaled, whole, factor, 10)
        on_zero += 0.0 in (whole.ci_low, whole.ci_high)
    assert on_zero > 10


@pytest.mark.parametrize("unit", list(_FLOAT32_UNITS))
@pytest.mark.parametrize("sizes", [(10, 10), (9, 15), (6, 40)], ids=str)
def test_the_independent_bootstrap_verdict_does_not_depend_on_float32_storage(
    unit, sizes
):
    scale_a, scale_b, factor = _FLOAT32_UNITS[unit]
    tied = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        a = rng.integers(1, 5, sizes[0])
        b = rng.integers(1, 5, sizes[1])
        if np.ptp(a) == 0 and np.ptp(b) == 0:
            continue
        whole = compare_independent(a, b, method="bootstrap", n_boot=500, seed=seed)
        scaled = compare_independent(scale_a(a), scale_b(b), method="bootstrap",
                                     n_boot=500, seed=seed)
        _same_verdict_stored(scaled, whole, factor, 5)
        draws = np.random.default_rng(seed)
        sum_a = a[draws.integers(0, a.size, (500, a.size))].sum(axis=1)
        sum_b = b[draws.integers(0, b.size, (500, b.size))].sum(axis=1)
        tied += int(np.sum(sum_a * b.size == sum_b * a.size))
    assert tied > 100


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_a_point_estimate_that_cancels_in_float32_is_exactly_zero(dtype):
    """The level means of the test above, stored as float32 or float16."""
    a = np.asarray(_LEVEL_A / 10, dtype=dtype)
    b = np.asarray(_LEVEL_B / 10, dtype=dtype)
    for r in (
        compare_paired(a, b, method="bootstrap", n_boot=200, seed=0),
        compare_independent(a, b, method="bootstrap", n_boot=200, seed=0),
        compare_independent(a, b, method="t"),
    ):
        assert r.difference == 0.0, r.method
        assert r.summary().startswith("Difference 0.000 ("), r.method
    welch = compare_independent(a, b, method="t")
    assert welch.p_value == 1.0
    assert welch.ci_low == -welch.ci_high


def test_the_wilcoxon_result_in_float32_is_the_whole_number_one():
    """Differences whose storage bounds overlap share a size, so ties,
    ranks and the middle of the pairwise averages follow the whole points,
    and the p-value and every side of zero are those of the whole
    numbers."""
    found = 0
    for seed in range(300):
        rng = np.random.default_rng(seed)
        b = rng.integers(1, 10, 8)
        a = b + rng.choice([-4, -3, -2, -1, 0, 1, 2, 3, 4], 8)
        try:
            whole = compare_paired(a, b, method="wilcoxon")
        except InsufficientDataError:
            continue
        for scale_a, scale_b, _ in (
            _FLOAT32_UNITS["float32 tenths"], _FLOAT32_UNITS["float32 fifths"],
            _FLOAT32_UNITS["float32 thirds"],
            _FLOAT32_UNITS["float32 beside float64"],
        ):
            r = compare_paired(scale_a(a), scale_b(b), method="wilcoxon")
            assert r.n == whole.n
            assert r.p_value == pytest.approx(whole.p_value, rel=1e-12)
            for name in ("difference", "ci_low", "ci_high"):
                assert np.sign(getattr(r, name)) == np.sign(getattr(whole, name))
        found += whole.difference == 0.0 or 0.0 in (whole.ci_low, whole.ci_high)
    assert found > 10


def test_float32_thirds_clear_zero_no_more_often_than_whole_points():
    """k / 3 is no short decimal, and float32 holds each third to about
    3e-8. A difference of thirds that is zero in whole points is within
    the storage bounds of its items, and any other is at least a third of
    a point over the number of items. So every call clears zero exactly
    when whole points clear it, with the same p-value, and refuses what
    whole points refuse. Reading the shortest decimal of each third broke
    this, 59 against 40 clears of 808 null samples at n = 10."""
    clears = {"whole": 0, "thirds": 0}
    for seed in range(60):
        rng = np.random.default_rng(seed)
        b = rng.integers(1, 10, 12)
        a = b + rng.choice([-1, 0, 1, 1], 12)
        a32, b32 = _as32(1 / 3)(a), _as32(1 / 3)(b)
        calls = [
            lambda x, y: compare_paired(x, y, method="bootstrap", n_boot=200,
                                        seed=seed),
            lambda x, y: compare_paired(x, y, method="wilcoxon"),
            lambda x, y: compare_independent(x, y, method="bootstrap",
                                             n_boot=200, seed=seed),
            lambda x, y: compare_independent(x, y, method="t"),
        ]
        for call in calls:
            try:
                whole = call(a, b)
            except InsufficientDataError:
                with pytest.raises(InsufficientDataError):
                    call(a32, b32)
                continue
            thirds = call(a32, b32)
            assert thirds.p_value == pytest.approx(whole.p_value, rel=1e-6), seed
            assert thirds.crosses_zero == whole.crosses_zero, seed
            assert thirds.n == whole.n, seed
            for name in ("difference", "ci_low", "ci_high"):
                assert (np.sign(getattr(thirds, name))
                        == np.sign(getattr(whole, name))), (seed, name)
            clears["whole"] += not whole.crosses_zero
            clears["thirds"] += not thirds.crosses_zero
    assert clears["thirds"] == clears["whole"] > 10


_SHIFTED = np.asarray([0.3, 0.5, 0.7, 0.2, 0.9, 0.4, 0.6, 0.8, 0.1, 0.5],
                      dtype=np.float32)


def _storage_bound(values):
    """Each narrow value's storage bound, worked out here from the gap to
    the next value of its type away from zero. Half that gap for a value
    that is not a whole number, and zero for a whole number."""
    values = np.asarray(values)
    kind = values.dtype.type
    out = []
    for value in values:
        if float(value) == math.floor(float(value)):
            out.append(0.0)
            continue
        size = abs(kind(value))
        out.append((float(np.nextafter(size, kind(np.inf))) - float(size)) / 2)
    return np.array(out)


@pytest.mark.parametrize("method", ["bootstrap", "auto"])
def test_a_shift_worked_out_in_float32_is_refused_as_in_float64(method):
    """b is a minus 0.1, worked out in float32. The subtraction rounded, so
    the differences vary by about 3e-8, more than a hundred thousand times
    the float64 rule for rounding. Each one is within its storage
    bounds of the float32 0.1, so storage alone could have made the spread,
    and the differences count as all the same. The bootstrap refuses them,
    as it refuses the same shift worked out in float64."""
    b = _SHIFTED - np.float32(0.1)
    assert b.dtype == np.float32
    d = _stored(_SHIFTED) - _stored(b)
    assert np.ptp(d) > 1e5 * 4 * math.ulp(1.0)
    bounds = _storage_bound(_SHIFTED) + _storage_bound(b)
    assert np.all(np.abs(d - float(np.float32(0.1))) <= bounds)
    with pytest.raises(InsufficientDataError,
                       match="differ only by floating-point rounding"):
        compare_paired(_SHIFTED, b, method=method, seed=0)
    exact = _SHIFTED.astype(float)
    with pytest.raises(InsufficientDataError, match="differ only by floating-point"):
        compare_paired(exact, exact - 0.1, method=method, seed=0)


def test_a_shift_worked_out_in_float32_reads_alike_to_the_signed_rank_test():
    """The signed-rank path reads the ten differences as one size, as it
    reads the shift worked out in float64, and refuses both."""
    b = _SHIFTED - np.float32(0.1)
    shortfall = "needs at least 3 distinct non-zero differences between the two systems and got 1"
    with pytest.raises(InsufficientDataError, match=shortfall):
        compare_paired(_SHIFTED, b, method="wilcoxon")
    exact = _SHIFTED.astype(float)
    with pytest.raises(InsufficientDataError, match=shortfall):
        compare_paired(exact, exact - 0.1, method="wilcoxon")


def test_a_difference_of_a_few_float32_ulps_is_real_in_float64_data():
    """Scores near 1 that differ by 1 to 4 float32 ulps, about 1.2e-7 to
    4.8e-7. In float64 data that is hundreds of millions of ulps, a real
    difference, and every item favours A. Stored as float32 each score of
    a carries a storage bound of half an ulp and b, which is 1, none. Every
    resampled mean difference is at least one ulp, so none is zero, and
    the bootstraps and Welch give what the stored values give as float64
    numbers."""
    size = np.array([1, 2, 1, 3, 2, 1, 4, 1])
    a, b = 1.0 + _ULP32 * size, np.ones(8)
    assert size.tolist() == [1, 2, 1, 3, 2, 1, 4, 1]
    r = compare_paired(a, b, method="bootstrap", n_boot=2000, seed=0)
    assert not r.crosses_zero
    assert 0.9 * _ULP32 < r.ci_low < r.ci_high < 4.1 * _ULP32
    assert r.p_value == 1 / 2000
    assert not compare_paired(a, b, method="wilcoxon").crosses_zero
    for method in ("bootstrap", "t"):
        r = compare_independent(a, b, method=method, n_boot=2000, seed=0)
        assert not r.crosses_zero, method

    a32, b32 = a.astype(np.float32), b.astype(np.float32)
    assert np.array_equal(a32.astype(float), a)
    assert np.array_equal(_storage_bound(a32), np.full(8, _ULP32 / 2))
    r = compare_paired(a32, b32, method="bootstrap", n_boot=2000, seed=0)
    assert r == compare_paired(a, b, method="bootstrap", n_boot=2000, seed=0)
    assert not r.crosses_zero
    assert r.p_value == 1 / 2000
    # The signed-rank path ranks sizes whose bounds meet as one size. 1 and
    # 2 ulps, each half an ulp from the other's bound, meet at 1.5 ulps, and
    # so do 3 and 4. Two sizes are too few for its interval.
    with pytest.raises(InsufficientDataError, match="and got 2"):
        compare_paired(a32, b32, method="wilcoxon")
    for method in ("bootstrap", "t"):
        r = compare_independent(a32, b32, method=method, n_boot=2000, seed=0)
        assert r == compare_independent(a, b, method=method, n_boot=2000,
                                         seed=0), method
        assert not r.crosses_zero, method


def test_float32_differences_of_four_ulps_count_as_five_do():
    """Differences of 4 and 5 float32 ulps from 1 are different stored
    values, so they are real, as they are in float64 data. A rule of 4
    float32 ulps read 4 as rounding. A resample mean is zero when it is
    within the mean storage bound of its items, and the p-value is the
    one counted here on the same draw by that rule."""
    def run(steps, dtype):
        a = np.asarray(1.0 + _ULP32 * np.array(steps), dtype=dtype)
        assert np.array_equal(a.astype(float), 1.0 + _ULP32 * np.array(steps))
        return compare_paired(a, np.ones(6, dtype=dtype), method="bootstrap",
                              n_boot=500, seed=0)

    four, five = [4, -4, 10, 4, -4, 10], [5, -5, 10, 5, -5, 10]
    for steps in (four, five):
        stored = np.asarray(1.0 + _ULP32 * np.array(steps), dtype=np.float32)
        d, bounds = _stored(stored) - 1.0, _storage_bound(stored)
        draw = np.random.default_rng(0).integers(0, 6, (500, 6))
        means = d[draw].mean(axis=1)
        means[np.abs(means) <= bounds[draw].mean(axis=1) + 64 * math.ulp(1.0)] = 0
        tail = min(np.mean(means <= 0), np.mean(means >= 0))
        r = run(steps, np.float32)
        assert r.n == 6
        assert r.p_value == max(min(2 * tail, 1.0), 1 / 500)
    assert run(four, np.float64).n == 6


@pytest.mark.parametrize("ones", [
    np.ones(8, dtype=np.int32), np.ones(8, dtype=np.int64), [1] * 8,
    [True] * 8, [1.0] * 8, np.ones(8), [np.float64(1.0)] * 8,
    pd.Series(np.ones(8)), pd.Series([1] * 8, dtype="Int64"),
    pd.Series([1.0] * 8, dtype="Float64"), [Decimal(1)] * 8,
    np.ones(8, dtype=np.longdouble),
], ids=["int32", "int64", "ints", "bools", "floats", "float64", "np.float64",
        "Series", "Int64", "Float64", "Decimals", "longdouble"])
def test_scores_that_are_not_float32_keep_the_float64_rule(ones):
    """A difference of a few float32 ulps beside scores given as whole
    numbers, plain floats, float64 or wider is real."""
    a = 1.0 + _ULP32 * np.array([1, 2, 1, 3, 2, 1, 4, 1])
    r = compare_paired(a, ones, method="bootstrap", n_boot=2000, seed=0)
    assert not r.crosses_zero
    assert r.p_value == 1 / 2000


@pytest.mark.parametrize("stored", ["float32 array", "Float32 Series",
                                    "float16 array"])
def test_audit_reads_a_float32_margin_as_it_reads_whole_points(stored):
    make = _STORED[stored]
    config = {"seed": 0, "paired": True, "claimed_winner": "new"}

    def margin(scores):
        found = [f for f in audit(scores=scores, config=config).findings
                 if f.check == "compare"]
        assert len(found) == 1
        return found[0]

    whole = margin({"new": _POINTS_A, "old": _POINTS_B})
    for scores in (
        {"new": make(_POINTS_A), "old": make(_POINTS_B)},
        {"new": make(_POINTS_A), "old": _POINTS_B / 10},
    ):
        stored_margin = margin(scores)
        assert whole.title == "The headline margin does not exclude zero"
        assert (stored_margin.title, stored_margin.severity) == (
            whole.title, whole.severity
        )
        assert stored_margin.result.p_value == whole.result.p_value
        assert stored_margin.result.ci_low == 0.0


def test_audit_reads_a_float32_shift_as_compare_paired_does():
    """audit reads the float32 scores as compare_paired does, as stored with
    their storage bounds, so it cannot test the margin, as it cannot for
    the same shift worked out in float64."""
    config = {"seed": 0, "paired": True}

    def margin(new, old):
        found = [f for f in audit(scores={"new": new, "old": old},
                                  config=config).findings
                 if f.check == "compare"]
        return found[0]

    b = _SHIFTED - np.float32(0.1)
    stored = margin(_SHIFTED, b)
    exact = _SHIFTED.astype(float)
    reference = margin(exact, exact - 0.1)
    assert reference.title == "The headline margin cannot be tested on this data"
    assert "differ only by floating-point rounding" in reference.detail
    assert (stored.title, stored.severity) == (reference.title,
                                               reference.severity)
    assert "differ only by floating-point rounding" in stored.detail
    assert "must vary across items" in stored.detail


def test_audit_reads_float32_pass_rates_as_it_reads_whole_numbers():
    """0/1 scores are exact in any float type. The power arithmetic reads
    them as it reads whole numbers, so every finding is the same."""
    new = [1] * 30 + [0] * 6 + [1] * 4 + [0] * 10
    old = [1] * 30 + [0] * 6 + [0] * 4 + [1] * 10
    config = {"seed": 0, "effect_of_interest": 0.1}
    whole = audit(scores={"new": new, "old": old}, config=config)
    for dtype in (np.float32, np.float16):
        stored = audit(scores={"new": np.asarray(new, dtype=dtype),
                               "old": np.asarray(old, dtype=dtype)},
                       config=config)
        assert stored.findings == whole.findings
        assert stored.not_run == whole.not_run


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("method", ["score", "bootstrap"])
def test_pass_rates_stored_as_float32_keep_the_float64_rule(dtype, method):
    """0 and 1 are exact in every float type, so there is no rounding to
    allow for. 1 of 1,500 against 1 of 1,501 differ by 1 / (1500 * 1501),
    about 4.4e-7, below 4 float32 ulps of 1. It is a real difference, and
    the result is the one whole numbers give."""
    a, b = [1] + [0] * 1499, [1] + [0] * 1500
    whole = compare_independent(a, b, method=method, n_boot=500, seed=0)
    stored = compare_independent(np.asarray(a, dtype=dtype),
                                 np.asarray(b, dtype=dtype),
                                 method=method, n_boot=500, seed=0)
    assert whole.difference == pytest.approx(1 / (1500 * 1501), rel=1e-9)
    assert stored == whole


def test_float32_groups_a_few_ulps_apart_keep_their_gap():
    """a sits just above 1 and b just below it, no two scores more than 4
    float32 ulps of 1 apart. They are four different stored values, so
    four scores. Every resampled gap is larger than the storage bounds of
    the scores in it, so none is zero. The gap between the groups is real,
    as it is for the same numbers given as float64, and the result is
    theirs."""
    a = np.asarray([1, 1 + _ULP32, 1, 1 + _ULP32], dtype=np.float32)
    b = np.asarray([1 - _ULP32 / 2, 1 - 3 * _ULP32] * 2, dtype=np.float32)
    assert np.array_equal(b.astype(float),
                          [1 - _ULP32 / 2, 1 - 3 * _ULP32] * 2)
    assert np.array_equal(_storage_bound(b), np.full(4, _ULP32 / 4))
    r = compare_independent(a, b, method="bootstrap", n_boot=500, seed=0)
    assert r == compare_independent(_stored(a), _stored(b), method="bootstrap",
                                    n_boot=500, seed=0)
    assert not r.crosses_zero
    r = compare_independent(a.astype(float), b.astype(float),
                            method="bootstrap", n_boot=500, seed=0)
    assert not r.crosses_zero


def test_a_wilcoxon_estimate_that_cancels_in_float32_is_exactly_zero():
    """The middle two pairwise averages are 0.1 and -0.1 in decimal. In
    float32 tenths one of them is a mean of two different sizes, and the
    estimate came out as 2.2e-8. It is held to the float32 rule."""
    a = np.array([5, 6, 12, 7, 8, 3, 3, 6])
    b = np.array([4, 9, 8, 9, 7, 2, 2, 9])
    whole = compare_paired(a, b, method="wilcoxon")
    assert whole.difference == 0.0
    stored = compare_paired(_tenths_as(np.float32)(a), _tenths_as(np.float32)(b),
                            method="wilcoxon")
    assert stored.difference == 0.0
    assert stored.p_value == pytest.approx(whole.p_value, rel=1e-12)
    # Changed in 0.7.0 when the signed-rank summary began to name its
    # estimate. It printed "Difference 0.000 (".
    assert stored.summary().startswith("Hodges-Lehmann shift 0.000 (")


# --------------------------------------------------------------------------
# 0.7.0. The storage bound covers only rounding the narrow type can carry.
# A whole number such as 1000001 in float32 carries none and keeps the
# float64 rule. The rule used to take 4 float32 ulps of the largest score,
# 0.25 near 1e6, so whole numbers near 1e6 lost every mean difference up to
# a quarter point. Each score's bound is set by its own type and size, so
# float16 scores below 1 beside float64 scores near 1000 are not held to
# float16 rounding at 1000.
# --------------------------------------------------------------------------

_NEAR_A = np.array([10, 5, 3, 8, 9, 4, 5, 1, 9, 8])
_NEAR_B = np.array([9, 4, 2, 7, 8, 3, 4, 1, 9, 9])


def _offset32(offset):
    return lambda v: np.asarray(np.asarray(v) + offset, dtype=np.float32)


def test_whole_points_near_a_million_in_float32_keep_their_paired_difference():
    """The case the review found. Every score is a whole number that float32
    holds exactly. The interval and the p-value are counted here on the
    whole-point differences with the package's draw."""
    a32, b32 = _offset32(1e6)(_NEAR_A), _offset32(1e6)(_NEAR_B)
    assert np.array_equal(a32.astype(float) - b32.astype(float),
                          _NEAR_A - _NEAR_B)
    d = (_NEAR_A - _NEAR_B).astype(float)
    draw = np.random.default_rng(0).integers(0, 10, size=(10000, 10))
    lo, hi = np.percentile(d[draw].mean(axis=1), [2.5, 97.5])
    below, above = _resample_signs(_NEAR_A, _NEAR_B, 10000, 0)
    r = compare_paired(a32, b32, seed=0)
    assert r.difference == float(Fraction(int(d.sum()), 10)) == 0.6
    assert (r.ci_low, r.ci_high) == (lo, hi)
    assert r.ci_low == pytest.approx(0.2)
    assert r.p_value == 2 * min(below, above) / 10000
    assert r.p_value == pytest.approx(0.0176)
    assert "System A is higher" in r.summary()
    assert r == compare_paired(_NEAR_A, _NEAR_B, seed=0)


def _independent_near_a_million():
    rng = np.random.default_rng(0)
    a = (rng.random(200) < 0.6).astype(float)
    b = (rng.random(200) < 0.4).astype(float)
    a[0] = 2.0
    return a, b


def test_whole_points_near_a_million_in_float32_keep_their_independent_difference():
    """The review's second case. It printed a difference of 0.000 with
    p=1.0 for Welch and for the bootstrap. Welch's figures come from scipy
    on the whole points, and the bootstrap's from sums drawn here."""
    a, b = _independent_near_a_million()
    a32, b32 = _offset32(1e6)(a), _offset32(1e6)(b)
    assert np.array_equal(a32.astype(float) - 1e6, a)
    assert np.array_equal(b32.astype(float) - 1e6, b)
    expected = float(Fraction(int(a.sum()), 200) - Fraction(int(b.sum()), 200))
    assert expected == pytest.approx(0.195)
    welch = stats.ttest_ind(a, b, equal_var=False)
    lo, hi = welch.confidence_interval(0.95)
    r = compare_independent(a32, b32, method="t")
    assert r.difference == pytest.approx(expected, abs=1e-9)
    assert r.p_value == pytest.approx(welch.pvalue, rel=1e-6)
    assert r.ci_low == pytest.approx(lo, abs=1e-8)
    assert r.ci_high == pytest.approx(hi, abs=1e-8)
    assert not r.crosses_zero

    draws = np.random.default_rng(0)
    sum_a = a[draws.integers(0, 200, (2000, 200))].sum(axis=1)
    sum_b = b[draws.integers(0, 200, (2000, 200))].sum(axis=1)
    tail = min(np.mean(sum_a <= sum_b), np.mean(sum_a >= sum_b))
    boot_lo, boot_hi = np.percentile((sum_a - sum_b) / 200, [2.5, 97.5])
    boot = compare_independent(a32, b32, method="bootstrap", n_boot=2000, seed=0)
    assert boot.difference == pytest.approx(expected, abs=1e-9)
    assert boot.p_value == max(2 * tail, 1 / 2000)
    assert boot.ci_low == pytest.approx(boot_lo, abs=1e-8)
    assert boot.ci_high == pytest.approx(boot_hi, abs=1e-8)
    assert not boot.crosses_zero


@pytest.mark.parametrize("offset, n", [(1e6, 10), (1e6, 20), (2e5, 40), (1e5, 100)])
def test_an_offset_held_exactly_in_float32_leaves_the_paired_result_alone(offset, n):
    """Whole points moved by an offset float32 holds exactly have the same
    differences as the whole points, so every result is the same. Under
    the old rule a figure within 4 float32 ulps of zero at the size of the
    offset, 0.25 at 1e6, was read as zero. ``near`` counts the samples with
    such a figure, so the fixture reaches them."""
    tolerance = 4 * float(np.spacing(np.float32(offset)))
    near = 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        b = rng.integers(1, 10, n)
        a = b + rng.choice([-1, 0, 1, 1], n)
        if np.count_nonzero(a != b) < 6 or np.ptp(a - b) == 0:
            continue
        whole = compare_paired(a, b, method="bootstrap", n_boot=500, seed=seed)
        stored = compare_paired(_offset32(offset)(a), _offset32(offset)(b),
                                method="bootstrap", n_boot=500, seed=seed)
        assert stored == whole, seed
        near += any(0 < abs(v) <= tolerance
                    for v in (whole.difference, whole.ci_low, whole.ci_high))
    assert near > 3


def test_an_offset_held_exactly_in_float32_leaves_the_independent_verdict_alone():
    """30 against 30 whole points near 1e6. The difference of two means of
    numbers near 1e6 carries float64 rounding of about 1e-10, so sizes
    match to 1e-8, and the sides of zero and the p-value match exactly."""
    near = 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        a = rng.integers(1, 10, 30)
        b = rng.integers(1, 10, 30)
        whole = compare_independent(a, b, method="bootstrap", n_boot=500, seed=seed)
        stored = compare_independent(_offset32(1e6)(a), _offset32(1e6)(b),
                                     method="bootstrap", n_boot=500, seed=seed)
        assert stored.p_value == whole.p_value, seed
        assert stored.crosses_zero == whole.crosses_zero, seed
        for name in ("difference", "ci_low", "ci_high"):
            small, big = getattr(stored, name), getattr(whole, name)
            assert np.sign(small) == np.sign(big), (seed, name)
            assert small == pytest.approx(big, abs=1e-8), (seed, name)
        near += any(0 < abs(v) <= 0.25
                    for v in (whole.difference, whole.ci_low, whole.ci_high))
    assert near > 3


_HALF16 = float(np.spacing(np.float16(0.5)))


def test_float16_scores_beside_float64_scores_near_1000_are_read_at_their_own_size():
    """The review's case. The float16 scores are at most 0.8, where a
    float16 ulp is about 4.9e-4. Read as float16 numbers as large as
    1001.75, whose ulp is 0.5, every difference was within rounding of
    every other and the bootstrap refused. Each float16 score carries the
    bound of its own size, at most 2.4e-4, and every mean difference is
    near -1000, so the result is the one the stored values give as
    float64 numbers."""
    a = np.asarray([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], dtype=np.float16)
    b = 1000.0 + np.array([0, 0.5, 1, 1.5, 0.25, 0.75, 1.25, 1.75])
    assert np.max(_storage_bound(a)) == float(np.spacing(np.float16(0.8))) / 2
    r = compare_paired(a, b, method="bootstrap", seed=0)
    assert r == compare_paired(_stored(a), b, method="bootstrap", seed=0)
    expected = (sum(Fraction(float(v)) for v in a) - sum(map(Fraction, b))) / 8
    assert r.difference == pytest.approx(float(expected), rel=1e-12)
    assert not r.crosses_zero


def test_float16_scores_a_few_ulps_apart_beside_float64_are_three_scores():
    """float16 scores near 0.5 that differ by up to 2 float16 ulps are
    three stored values, so three scores. Each carries a bound of half the
    step between them, so no one number lies within the bound of every
    difference, and the differences vary. Beside float64 zeros or float64
    scores of 1000 the bootstrap gives the interval the stored values give
    as float64 numbers. A rule of 4 float16 ulps read them as rounding and
    refused."""
    steps = np.array([0, 1, 0, 2, 1, 0, 1, 2])
    a = np.asarray(0.5 + _HALF16 * steps, dtype=np.float16)
    assert np.array_equal(a.astype(float), 0.5 + _HALF16 * steps)
    assert np.array_equal(_storage_bound(a), np.full(8, _HALF16 / 2))
    for b in (np.zeros(8), np.full(8, 1000.0)):
        r = compare_paired(a, b, method="bootstrap", seed=0)
        assert r == compare_paired(_stored(a), b, method="bootstrap", seed=0)
        assert r.ci_low < r.ci_high


def test_a_float64_group_that_varies_is_not_read_at_the_float16_rounding_of_the_other():
    """a is float16, two stored values near 0.5. b is float64 and spreads
    by 3e-9, about 13 million float64 ulps. b used to be read as float16
    numbers near 1, where 4 ulps is 0.004, so both groups counted as
    constant and both methods refused. Welch's figures come from scipy on
    the stored values."""
    a = np.asarray([0.5, 0.5 + _HALF16, 0.5, 0.5 + _HALF16], dtype=np.float16)
    b = 1.0 + 1e-9 * np.arange(4)
    welch = stats.ttest_ind(_stored(a), b, equal_var=False)
    lo, hi = welch.confidence_interval(0.95)
    r = compare_independent(a, b, method="t")
    assert r.p_value == pytest.approx(welch.pvalue, rel=1e-9)
    assert r.ci_low == pytest.approx(lo, rel=1e-9)
    assert r.ci_high == pytest.approx(hi, rel=1e-9)
    boot = compare_independent(a, b, method="bootstrap", n_boot=500, seed=0)
    assert boot == compare_independent(_stored(a), b, method="bootstrap",
                                       n_boot=500, seed=0)


def test_one_float16_score_in_a_list_of_floats_is_read_at_its_own_size():
    """The list used to be read as float16 throughout, at the size of its
    largest number, where 4 float16 ulps is about 0.004. Every difference
    of 0.001 to 0.003 was then a tie. The float16 score is read as stored,
    0.0999755859375, with a bound of 3.1e-5, and the plain floats as given.
    No mean is near zero, so the result is the one the stored values give
    as float64 numbers."""
    a = [np.float16(0.1)] + [k / 10 for k in range(2, 13)]
    plain = [0.1] + a[1:]
    stored = [float(a[0])] + a[1:]
    assert stored[0] == 0.0999755859375
    b = [v + 0.001 * (1 + i % 3) for i, v in enumerate(plain)]
    r = compare_paired(a, b, method="bootstrap", seed=0)
    assert r == compare_paired(stored, b, method="bootstrap", seed=0)
    expected = (sum(map(Fraction, stored)) - sum(map(Fraction, b))) / 12
    assert r.difference == pytest.approx(float(expected), rel=1e-12)
    assert not r.crosses_zero
    assert "System B is higher" in r.summary()


# --------------------------------------------------------------------------
# 0.7.0. A float32 or float16 score that is not a whole number is read as
# the shortest decimal that gives it in its own type, and a whole number as
# stored. Then the float64 rule applies. A rule of 4 ulps of the narrow type
# at the largest rounded score zeroed real results. One rounded score among
# whole numbers near 1e6 set it to 0.25, and whole numbers past 2 ** 24 in
# float32 or 2 ** 11 in float16 that print as a shorter decimal set it to
# 4 ulps of their own size.
# --------------------------------------------------------------------------


def _near_a_million_with_a_tenth():
    """40 items near 1e6 in whole points where A is higher on 9 and lower
    on 1, and one more item where both score 1000000.1."""
    rng = np.random.default_rng(1)
    b = 1e6 + rng.integers(1, 10, 40).astype(float)
    a = b.copy()
    a[:9] += 1
    a[9] -= 1
    tenth = float("1000000.1")
    return np.append(a, tenth), np.append(b, tenth)


def test_one_rounded_score_among_whole_numbers_near_a_million_keeps_the_result():
    """float32 holds 1000000.1 as 1000000.125 in both systems, two equal
    stored values, so the extra item is a tie and adds exactly 0 to every
    difference. Every other score is a whole number with no storage bound.
    The result is the one the stored values give as float64 numbers. The
    difference is 8 / 41, and the interval and the p-value are counted
    here on the differences with the package's draw. Read at 4 float32
    ulps of 1000000.125, every difference up to 0.25 was zero, and the
    call gave 0.0 with p = 1."""
    a, b = _near_a_million_with_a_tenth()
    a32, b32 = a.astype(np.float32), b.astype(np.float32)
    assert float(a32[-1]) == float(b32[-1]) == 1000000.125
    assert np.array_equal(_stored(a32)[:-1], a[:-1])
    d = _stored(a32) - _stored(b32)
    assert np.array_equal(d, a - b)
    assert sorted(set(d.tolist())) == [-1.0, 0.0, 1.0]
    draw = np.random.default_rng(0).integers(0, 41, size=(10000, 41))
    lo, hi = np.percentile(d[draw].mean(axis=1), [2.5, 97.5])
    below, above = _resample_signs(a, b, 10000, 0)
    r = compare_paired(a32, b32, method="bootstrap", seed=0)
    assert r == compare_paired(_stored(a32), _stored(b32), method="bootstrap",
                               seed=0)
    assert r == compare_paired(a, b, method="bootstrap", seed=0)
    assert r.difference == pytest.approx(float(Fraction(8, 41)), rel=1e-12)
    assert (r.ci_low, r.ci_high) == (lo, hi)
    assert r.ci_low > 0
    assert r.p_value == 2 * min(below, above) / 10000
    assert "System A is higher" in r.summary()


def test_audit_reads_one_rounded_score_near_a_million_as_stored():
    a, b = _near_a_million_with_a_tenth()
    config = {"seed": 0, "paired": True}

    def margin(new, old):
        found = [f for f in audit(scores={"new": new, "old": old},
                                  config=config).findings
                 if f.check == "compare"]
        assert len(found) == 1
        return found[0]

    stored = margin(a.astype(np.float32), b.astype(np.float32))
    wide = margin(_stored(a.astype(np.float32)), _stored(b.astype(np.float32)))
    assert wide.title == "The headline margin clears zero"
    assert (stored.title, stored.severity, stored.detail) == (
        wide.title, wide.severity, wide.detail
    )


def test_tenths_near_a_million_in_float32_give_the_independent_result_of_the_stored_values():
    """b - 0.2 near 1e6 is no whole number, and float32 cannot hold such
    tenths. It holds 1000000.8 as 1000000.8125. The scores are read as
    stored, and the difference of means, about 0.4, is far past their
    storage bounds, so the two groups give Welch's result on the stored
    values, computed here by scipy."""
    a, b = _near_a_million_with_a_tenth()
    shifted = np.array([float(f"{v - 0.2:.1f}") for v in b])
    a32, shifted32 = a.astype(np.float32), shifted.astype(np.float32)
    assert not np.array_equal(_stored(shifted32), shifted)
    welch = stats.ttest_ind(_stored(a32), _stored(shifted32), equal_var=False)
    lo, hi = welch.confidence_interval(0.95)
    r = compare_independent(a32, shifted32, method="t")
    assert r == compare_independent(_stored(a32), _stored(shifted32), method="t")
    assert r.p_value == pytest.approx(welch.pvalue, rel=1e-6)
    assert r.ci_low == pytest.approx(lo, abs=1e-8)
    assert r.ci_high == pytest.approx(hi, abs=1e-8)


# Whole numbers each type holds exactly past the range where it steps by 1.
# Many of them print as a shorter decimal, such as 67108870 for 67108872 in
# float32. They are read as stored.
_WHOLE_PAST_THE_STEP_OF_ONE = [
    (np.float32, 2.0**26, 8, True), (np.float32, 1e9, 64, True),
    (np.float32, 2.0**24, 2, False), (np.float16, 4096, 4, True),
    (np.float16, 0, 1024, True), (np.float16, 2048, 2, False),
]


def _shortest(value):
    """The shortest decimal the type of ``value`` reads back as it, as a
    float64, found by trying more significant figures."""
    for figures in range(1, 18):
        text = f"{float(value):.{figures}g}"
        if type(value)(text) == value:
            return float(text)
    raise AssertionError(value)


def _same_call(call, narrow, wide):
    """The call on narrow scores gives what it gives on the same values as
    float64 numbers, a result or a refusal with the same message."""
    try:
        expected = call(*wide)
    except ValueError as refused:
        with pytest.raises(type(refused)) as also:
            call(*narrow)
        assert str(also.value) == str(refused)
        return
    assert call(*narrow) == expected


@pytest.mark.parametrize("dtype, offset, step, prints_shorter",
                         _WHOLE_PAST_THE_STEP_OF_ONE,
                         ids=lambda v: getattr(v, "__name__", str(v)))
def test_whole_numbers_past_the_step_of_one_are_read_as_stored(
    dtype, offset, step, prints_shorter
):
    """Every call gives what it gives on the same whole numbers as float64.
    In four of the settings some of the numbers print as a different,
    shorter decimal, such as 67108870 for 67108872 in float32."""
    calls = [
        lambda x, y: compare_paired(x, y, method="bootstrap", n_boot=300, seed=0),
        lambda x, y: compare_paired(x, y, method="wilcoxon"),
        lambda x, y: compare_independent(x, y, method="t"),
        lambda x, y: compare_independent(x, y, method="bootstrap", n_boot=300,
                                         seed=0),
        lambda x, y: score_ci(x, method="bootstrap", n_boot=300, seed=0),
        lambda x, y: score_ci(x, method="t"),
    ]
    shorter = 0
    for seed in range(8):
        rng = np.random.default_rng(seed)
        b = rng.integers(1, 10, 20).astype(float)
        a = b + rng.choice([-1, 0, 1, 1], 20)
        wide_a, wide_b = offset + step * a, offset + step * b
        a_n, b_n = wide_a.astype(dtype), wide_b.astype(dtype)
        assert np.array_equal(a_n.astype(float), wide_a)
        assert np.array_equal(b_n.astype(float), wide_b)
        shorter += any(_shortest(v) != float(v) for v in a_n)
        for call in calls:
            _same_call(call, (a_n, b_n), (wide_a, wide_b))
    assert (shorter > 0) is prints_shorter


# --------------------------------------------------------------------------
# 0.7.0. A float16 or float32 array beside its own float64 copy holds the
# same numbers on both sides. A narrow value and a wider one are the same
# score when the wider one stored in the narrow type gives the narrow one,
# so each item is a tie and nothing separates the two systems. Reading the
# narrow side as the shortest decimal it prints as split every tie, and
# audit named a winner at p = 0.0001.
# --------------------------------------------------------------------------

def _beside_its_copy(dtype):
    x = np.random.default_rng(0).choice([0.1, 0.2, 0.4, 0.9], 40)
    narrow = x.astype(dtype)
    return narrow, narrow.astype(np.float64)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_a_narrow_array_beside_its_float64_copy_is_tied_on_every_item(dtype):
    narrow, copy = _beside_its_copy(dtype)
    assert np.array_equal(narrow.astype(float), copy)
    with pytest.raises(InsufficientDataError) as refused:
        compare_paired(narrow, copy, method="bootstrap", seed=0)
    with pytest.raises(InsufficientDataError) as wide:
        compare_paired(copy, copy, method="bootstrap", seed=0)
    assert str(refused.value) == str(wide.value)
    assert "got 40 differences that are all 0" in str(refused.value)
    tied = compare_paired(narrow, copy, method="wilcoxon")
    both = compare_paired(copy, copy, method="wilcoxon")
    np.testing.assert_equal(
        (tied.difference, tied.ci_low, tied.ci_high, tied.p_value, tied.n),
        (both.difference, both.ci_low, both.ci_high, both.p_value, both.n),
    )
    assert tied.n == 0 and tied.p_value == 1.0


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_a_narrow_array_and_its_float64_copy_are_one_group_of_scores(dtype):
    """Welch reads the same stored numbers on both sides and gives what the
    float64 copy gives beside itself, difference 0 and p = 1. The
    bootstrap gives what the narrow array gives beside itself, since the
    storage bounds of the narrow side go with every resample. Either way
    no system is higher."""
    narrow, copy = _beside_its_copy(dtype)
    assert compare_independent(narrow, copy, method="t") == compare_independent(
        copy, copy, method="t"
    )
    for a, b in ((narrow, copy), (copy, narrow)):
        r = compare_independent(a, b, method="bootstrap", n_boot=2000, seed=0)
        assert r == compare_independent(narrow, narrow, method="bootstrap",
                                         n_boot=2000, seed=0)
        assert r.difference == 0.0
        assert r.crosses_zero
        assert "higher" not in r.summary()


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_audit_names_no_winner_for_a_narrow_array_beside_its_copy(dtype):
    narrow, copy = _beside_its_copy(dtype)
    config = {"seed": 0, "paired": True}
    stored = audit(scores={"new": narrow, "old": copy}, config=config)
    wide = audit(scores={"new": copy, "old": copy}, config=config)
    margin = [f for f in stored.findings if f.check == "compare"][0]
    reference = [f for f in wide.findings if f.check == "compare"][0]
    assert (margin.title, margin.severity, margin.detail) == (
        reference.title, reference.severity, reference.detail
    )
    assert "clears zero" not in margin.title


@pytest.mark.parametrize("given", ["array.array", "memoryview"])
def test_a_buffer_of_float32_scores_compares_as_the_float32_array(given):
    """array.array('f') and a memoryview of a float32 array carry their type,
    so they compare as the float32 array does, a tie with its float64 copy
    on every item."""
    import array

    narrow, copy = _beside_its_copy(np.float32)
    held = (array.array("f", narrow.tolist()) if given == "array.array"
            else memoryview(narrow))
    with pytest.raises(InsufficientDataError, match="that are all 0"):
        compare_paired(held, copy, method="bootstrap", seed=0)
    assert compare_independent(held, copy, method="bootstrap", n_boot=500,
                               seed=0) == compare_independent(
        narrow, copy, method="bootstrap", n_boot=500, seed=0
    )


def test_a_difference_within_the_storage_bound_reads_as_zero():
    """The limit of the rule. Half points near 1e6 are exact in float32,
    which steps by 0.0625 there, but storage cannot say so. Each half point
    carries a bound of 0.03125, so the groups' mean bounds add to 0.0328.
    A difference of means of 0.025 is within that and reads as zero. The
    same stored values given as float64 keep it, which is why such scores
    should be passed in float64."""
    a = np.float32([1e6 + 0.5, 1e6 + 1.0] * 10)
    b = np.float32([1e6 + 1.0] * 9 + [1e6 + 0.5] * 11)
    gap = float(Fraction(int(_stored(a).sum() * 2), 40)
                - Fraction(int(_stored(b).sum() * 2), 40))
    assert gap == 0.025
    allowed = (float(np.mean(_storage_bound(a)))
               + float(np.mean(_storage_bound(b))))
    assert allowed == pytest.approx(0.0328125, abs=1e-12)
    r = compare_independent(a, b, method="t")
    assert r.difference == 0.0 and r.p_value == 1.0
    wide = compare_independent(_stored(a), _stored(b), method="t")
    assert wide.difference == pytest.approx(gap, abs=1e-9)
    assert wide.p_value < 1.0


# --------------------------------------------------------------------------
# 0.7.0 round 6. What the compare docstrings say about the storage bound.
# It zeroes any mean difference within the bounds, the estimate included,
# whatever made it. So tenths give the verdicts of whole points only while
# the bound is under half the smallest step a mean difference can take.
# --------------------------------------------------------------------------

def test_a_paired_mean_of_half_points_near_1e6_reads_as_zero():
    """Ten items where A has the half point, nine where B has it, and one
    tie. The mean difference is 0.025, and each item that differs carries
    a bound of 0.03125, so the mean bound of 0.0297 holds it."""
    a = np.array([1e6 + 0.5] * 10 + [1e6] * 9 + [1e6 + 0.5])
    b = np.array([1e6] * 10 + [1e6 + 0.5] * 9 + [1e6 + 0.5])
    a32, b32 = a.astype(np.float32), b.astype(np.float32)
    assert np.array_equal(_stored(a32), a) and np.array_equal(_stored(b32), b)
    gap = sum(Fraction(x) - Fraction(y) for x, y in zip(a, b)) / 20
    assert gap == Fraction(1, 40)
    item_bounds = [
        0.0 if x == y else bx + by
        for x, y, bx, by in zip(a, b, _storage_bound(a32), _storage_bound(b32))
    ]
    assert np.mean(item_bounds) == pytest.approx(19 * 0.03125 / 20, abs=1e-15)
    r = compare_paired(a32, b32, method="bootstrap", n_boot=500, seed=0)
    assert r.difference == 0.0
    wide = compare_paired(a, b, method="bootstrap", n_boot=500, seed=0)
    assert wide.difference == pytest.approx(float(gap), abs=1e-9)


def test_float16_tenths_on_a_thousand_items_depart_from_whole_points():
    """With the same draw, float32 and float64 tenths give the p-value whole
    points give. A float16 tenth carries up to 2.4e-4, and on 1,000 items
    the mean bound passes the step of 0.0001, so float16 tenths do not."""
    rng = np.random.default_rng(0)
    b = rng.integers(1, 10, 1000)
    a = b + rng.choice([-1, 0, 1], 1000)
    given = {
        "whole": (a.astype(float), b.astype(float)),
        "float64": (a / 10, b / 10),
        "float32": ((a / 10).astype(np.float32), (b / 10).astype(np.float32)),
        "float16": ((a / 10).astype(np.float16), (b / 10).astype(np.float16)),
    }
    p = {
        name: compare_paired(x, y, method="bootstrap", n_boot=1000,
                             seed=0).p_value
        for name, (x, y) in given.items()
    }
    assert p["float32"] == p["float64"] == p["whole"]
    assert p["float16"] != p["whole"]
    x16, y16 = given["float16"]
    bounds = np.where(x16 == y16, 0.0,
                      _storage_bound(x16) + _storage_bound(y16))
    assert np.mean(bounds) > 0.1 / 1000


def test_the_compare_notes_give_the_limits_of_the_storage_bound():
    doc = " ".join(compare_paired.__doc__.split())
    assert "Where the type cannot hold the decimals meant" not in doc
    for phrase in (
        "the estimate included",
        "under half the smallest step a mean difference can take",
        "For float32 tenths below 1 that holds to at least 800,000 items.",
        "float16 tenths depart from whole points from a few hundred items on",
        "Half points near 1e6 are exact in float32",
        "float16 halves near 512",
        "float16 multiples of 2^-20",
    ):
        assert phrase in doc, phrase
    # Half the step on 800,000 items is larger than the largest bound of a
    # difference of two float32 tenths below 1.
    assert 0.1 / 800_000 / 2 > 2 * 2.0**-25
    doc = " ".join(compare_independent.__doc__.split())
    assert "With every method the difference reported is zero" in doc


# --------------------------------------------------------------------------
# 0.7.0 round 7. The notes said that half points near 1e6 that differ by
# 0.025 on average read as no difference. A tie and a whole number carry no
# amount, so that depends on the items. The notes now say "can".
# --------------------------------------------------------------------------

def _half_ulp_near_1e6(value):
    """The amount a float32 score near 1e6 carries, worked out here. float32
    steps by 2 ** (19 - 23) = 0.0625 between 2 ** 19 and 2 ** 20, so a
    score that is not a whole number carries half that. A whole number
    carries nothing."""
    assert 2**19 <= value < 2**20
    return Fraction(0) if float(value).is_integer() else Fraction(1, 32)


def test_paired_half_points_near_1e6_read_as_zero_only_when_few_items_tie():
    """Every score is a half point that is not a whole number. Six of 40
    items differ, so the mean difference is 0.025 and the mean amount is
    6 * 0.0625 / 40 = 0.009375. The difference is kept, as in float64.
    test_a_paired_mean_of_half_points_near_1e6_reads_as_zero has 19 of 20
    items differing, with a mean amount of 0.0297, and reads as zero."""
    big = 1e6
    b = np.array([big + 0.5, big + 1.5] * 20)
    a = b + np.array([2, -1, 1, -1, 1, -1] + [0] * 34)
    a32, b32 = a.astype(np.float32), b.astype(np.float32)
    assert np.array_equal(_stored(a32), a) and np.array_equal(_stored(b32), b)
    assert np.all(a % 1 == 0.5) and np.all(b % 1 == 0.5)
    gap = sum(Fraction(x) - Fraction(y) for x, y in zip(a, b)) / 40
    assert gap == Fraction(1, 40)
    amount = sum(
        _half_ulp_near_1e6(x) + _half_ulp_near_1e6(y)
        for x, y in zip(a, b) if x != y
    ) / 40
    assert amount == Fraction(6, 16 * 40) and amount < gap
    assert np.isclose(float(amount), np.mean(np.where(
        a32 == b32, 0.0, _storage_bound(a32) + _storage_bound(b32)
    )), rtol=0, atol=1e-15)
    r = compare_paired(a32, b32, method="bootstrap", n_boot=1000, seed=0)
    wide = compare_paired(a, b, method="bootstrap", n_boot=1000, seed=0)
    assert r.difference == pytest.approx(float(gap), abs=1e-9)
    assert r.difference == wide.difference
    doc = " ".join(compare_paired.__doc__.split())
    assert ("so items that differ by 0.025 on average there read as no "
            "difference") not in doc
    for phrase in (
        "can read as no difference, depending on how many items tie",
        "how many scores are whole numbers",
        "With 19 of 20 items differing by a half point the mean amount is "
        "0.0297",
        "With 6 of 40 items differing it is at most 0.0094",
    ):
        assert phrase in doc, phrase
    # The two figures, worked out here. An item that differs by a half
    # point has one whole score, so it carries 0.03125. An item with two
    # scores that are not whole carries 0.0625, the most an item can.
    assert round(19 * 0.03125 / 20, 4) == 0.0297
    assert round(6 * 0.0625 / 40, 4) == 0.0094


@pytest.mark.parametrize("not_whole, zeroed", [((7, 8), False),
                                               ((9, 8), True),
                                               ((10, 11), True)])
def test_independent_half_points_near_1e6_read_as_zero_by_how_many_are_whole(
        not_whole, zeroed):
    """Two groups of twenty half points near 1e6 whose means differ by
    0.025. Each score that is not a whole number carries 0.03125, so the
    mean amounts add to 0.03125 * k / 20 for k such scores in all. That
    holds 0.025 when k is 16 or more."""
    big = 1e6
    k_a, k_b = not_whole
    a = np.array([big + 0.5] * k_a + [big + 1.0] * (20 - k_a))
    b = np.array([big + 0.5] * k_b + [big + 1.0] * (20 - k_b))
    gap = sum(map(Fraction, a)) / 20 - sum(map(Fraction, b)) / 20
    assert abs(gap) == Fraction(1, 40)
    amount = (sum(map(_half_ulp_near_1e6, a))
              + sum(map(_half_ulp_near_1e6, b))) / 20
    assert amount == Fraction(k_a + k_b, 32 * 20)
    assert (abs(gap) <= amount) == zeroed == (k_a + k_b >= 16)
    a32, b32 = a.astype(np.float32), b.astype(np.float32)
    r = compare_independent(a32, b32, method="t")
    wide = compare_independent(a, b, method="t")
    assert wide.difference == pytest.approx(float(gap), abs=1e-9)
    if zeroed:
        assert r.difference == 0.0 and r.p_value == 1.0
    else:
        assert r.difference == pytest.approx(float(gap), abs=1e-9)
        assert r.p_value == pytest.approx(wide.p_value, rel=1e-12)
    doc = " ".join(compare_independent.__doc__.split())
    assert "whose means differ by 0.025, give a difference of 0" not in doc
    for phrase in (
        "whose means differ by 0.025, can give a difference of 0",
        "They do when 16 or more of the 40 scores are not whole numbers",
    ):
        assert phrase in doc, phrase


# --------------------------------------------------------------------------
# 0.7.0. A winner the score interval names on 0/1 groups is checked
# against Fisher's exact test
# --------------------------------------------------------------------------

def _zero_one(k, n):
    """k passes followed by n - k fails."""
    return [1] * k + [0] * (n - k)


def _fisher_p(k1, n1, k2, n2):
    """Fisher's exact test on two groups of 0/1 scores, two-sided, by scipy."""
    return float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]]).pvalue)


_LARGE_SAMPLE = "The score interval is a large-sample method."


@pytest.mark.parametrize("k1, n1, k2, n2", [(1, 1, 0, 3), (2, 2, 0, 2),
                                            (3, 4, 0, 4)])
def test_a_score_winner_fisher_cannot_back_reads_as_borderline(k1, n1, k2, n2):
    """0.6.0 printed 'System A is higher by this measure.' and nothing more
    on all three, beside pooled z p-values of 0.0455, 0.0455 and 0.0285.
    Fisher's exact test gives 0.250, 0.333 and 0.143, and neither it nor
    Boschloo's nor Barnard's exact test rejects at 5%."""
    from evalaudit._types import _parts_about_zero

    table = [[k1, k2], [n1 - k1, n2 - k2]]
    fisher = _fisher_p(k1, n1, k2, n2)
    assert fisher >= 0.05
    assert stats.boschloo_exact(table).pvalue >= 0.05
    assert stats.barnard_exact(table).pvalue >= 0.05
    r = compare_independent(_zero_one(k1, n1), _zero_one(k2, n2))
    # The estimand, the interval and the pooled z test are as they were.
    assert r.method == "score"
    assert r.difference == pytest.approx(k1 / n1 - k2 / n2, rel=1e-12)
    assert not r.crosses_zero and r.p_value < 0.05
    assert r.exact_p_value == pytest.approx(fisher, rel=1e-12)
    assert _parts_about_zero(r)
    assert r.summary().endswith(
        f"System A is higher by this measure. {_LARGE_SAMPLE} Fisher's exact "
        f"test gives p={fisher:.4f}, which does not reject a difference of "
        f"zero at the 5% level. " + _DISAGREE
    )


_SMALL_GROUPS = [
    (1, 3), (2, 2), (2, 3), (2, 4), (3, 3), (1, 10), (1, 30), (2, 8), (4, 4),
    (5, 5), (6, 6), (8, 8), (10, 10), (20, 20), (3, 30), (2, 50),
]


@pytest.mark.parametrize("confidence, alpha", [(0.90, 0.10), (0.95, 0.05),
                                               (0.99, 0.01)])
def test_no_score_summary_names_a_winner_fisher_does_not_back(
    confidence, alpha
):
    """Every table at the group sizes the review swept, either order.

    A summary names a winner with no borderline sentence exactly when the
    interval clears zero and Fisher's exact test rejects. On 0.6.0, 132 of
    the 468 winners at 95% had a Fisher p-value of 0.05 or more, and 62 of
    them were backed by none of Fisher's, Boschloo's or Barnard's tests.
    """
    unbacked, needless = [], []
    for small, large in _SMALL_GROUPS:
        for n1, n2 in {(small, large), (large, small)}:
            for k1 in range(n1 + 1):
                for k2 in range(n2 + 1):
                    r = compare_independent(
                        _zero_one(k1, n1), _zero_one(k2, n2),
                        confidence=confidence,
                    )
                    text = r.summary()
                    plain = ("higher by this measure" in text
                             and "disagree about zero" not in text)
                    backed = (not r.crosses_zero
                              and _fisher_p(k1, n1, k2, n2) < alpha)
                    if plain and not backed:
                        unbacked.append((k1, n1, k2, n2))
                    if backed and not plain:
                        needless.append((k1, n1, k2, n2))
                    if r.crosses_zero and "Fisher" in text:
                        needless.append((k1, n1, k2, n2))
    assert unbacked == []
    assert needless == []


from functools import lru_cache  # noqa: E402


@lru_cache(maxsize=None)
def _score_verdicts(n1, n2):
    """For every table of n1 and n2 items at 95%, whether the interval
    clears zero, and whether the summary names a winner with no borderline
    sentence. Rows are passes in a and columns passes in b."""
    clears = np.zeros((n1 + 1, n2 + 1))
    plain = np.zeros((n1 + 1, n2 + 1))
    for k1 in range(n1 + 1):
        for k2 in range(n2 + 1):
            r = compare_independent(_zero_one(k1, n1), _zero_one(k2, n2))
            text = r.summary()
            clears[k1, k2] = not r.crosses_zero
            plain[k1, k2] = ("higher by this measure" in text
                             and "disagree about zero" not in text)
    return clears, plain


def _null_rates(n1, n2):
    """How often the interval clears zero, and how often a summary names a
    winner with no borderline sentence, when both groups share one pass
    rate. Every table is weighted by its exact binomial chance, and the
    worst of 999 common rates is taken."""
    clears, plain = _score_verdicts(n1, n2)
    rates = np.linspace(0.001, 0.999, 999)
    p1 = stats.binom.pmf(np.arange(n1 + 1)[:, None], n1, rates[None, :])
    p2 = stats.binom.pmf(np.arange(n2 + 1)[:, None], n2, rates[None, :])

    def worst(table):
        return float(np.max(np.einsum("ip,jp,ij->p", p1, p2, table)))

    return worst(clears), worst(plain)


@pytest.mark.parametrize("n1, n2, clears, plain", [
    (2, 2, 0.125, 0.0), (4, 4, 0.070, 0.008), (8, 8, 0.077, 0.021),
    (1, 30, 0.107, 0.012), (2, 50, 0.100, 0.024), (50, 50, 0.057, 0.035),
])
def test_a_plain_score_winner_is_rare_with_no_true_difference(
    n1, n2, clears, plain
):
    """The figures compare_independent's docstring gives. 0.6.0 printed a
    winner whenever the interval cleared zero."""
    got_clears, got_plain = _null_rates(n1, n2)
    assert round(got_clears, 3) == clears
    assert round(got_plain, 3) == plain
    assert got_plain <= 0.05


def test_compare_independent_docstring_gives_the_score_small_group_rates():
    """The rates with no true difference, and what the check costs when
    there is one. With 50 items per group at 50% and 75%, every table is
    weighted by its exact binomial chance."""
    clears, plain = _score_verdicts(50, 50)
    assert (int(clears.sum()), int((clears > plain).sum())) == (1834, 94)
    chance = np.outer(stats.binom.pmf(np.arange(51), 50, 0.50),
                      stats.binom.pmf(np.arange(51), 50, 0.75))
    assert round(float(np.sum(chance * clears)), 3) == 0.745
    assert round(float(np.sum(chance * plain)), 3) == 0.675
    doc = " ".join(compare_independent.__doc__.split())
    for phrase in (
        "checked against Fisher's exact test",
        "cleared zero on up to 12.5% of samples with groups of 2 and 2, "
        "7.0% with 4 and 4, 7.7% with 8 and 8, 10.7% with 1 and 30, 10.0% "
        "with 2 and 50 and 5.7% with 50 and 50",
        "0% of samples with 2 and 2, 0.8% with 4 and 4, 2.1% with 8 and 8, "
        "1.2% with 1 and 30, 2.4% with 2 and 50 and 3.5% with 50 and 50",
        "With 50 items in each group and pass rates of 50% and 75%, the "
        "interval clears zero on 74.5% of samples, and a winner is named with "
        "no such sentence on 67.5%",
        "``exact_p_value``",
    ):
        assert phrase in doc, phrase


def test_a_score_winner_fisher_backs_keeps_its_plain_verdict():
    """10 of 10 against 0 of 10. Fisher's p-value is 1.1e-5."""
    r = compare_independent(_zero_one(10, 10), _zero_one(0, 10))
    assert r.exact_p_value == pytest.approx(_fisher_p(10, 10, 0, 10), rel=1e-12)
    assert r.summary().endswith("System A is higher by this measure.")


def test_exact_p_value_is_fishers_for_the_score_method_only():
    a, b = _zero_one(31, 50), _zero_one(22, 50)
    fisher = _fisher_p(31, 50, 22, 50)
    assert compare_independent(a, b).exact_p_value == pytest.approx(
        fisher, rel=1e-12
    )
    assert compare_independent(a, b, method="score").exact_p_value == (
        pytest.approx(fisher, rel=1e-12)
    )
    # Changed in 0.7.0. The bootstrap on 0/1 groups is now checked against
    # Fisher's exact test too, so it carries the same p-value as the score
    # method. That value is scipy's Fisher test, read off the same table.
    assert compare_independent(
        a, b, method="bootstrap", n_boot=200, seed=0
    ).exact_p_value == pytest.approx(fisher, rel=1e-12)
    assert compare_paired(a, b).exact_p_value is None
    x = np.linspace(0.0, 1.0, 12)
    y = x[::-1] ** 2
    assert compare_independent(x, y, method="t").exact_p_value is None
    assert compare_independent(x, y, n_boot=200, seed=0).exact_p_value is None
    assert compare_paired(x, y, n_boot=200, seed=0).exact_p_value is None


def test_a_comparison_result_built_without_an_exact_p_value_reads_as_before():
    r = ComparisonResult(
        difference=0.2, ci_low=0.01, ci_high=0.39, p_value=0.03, n=60,
        method="score", binary=True, paired=False,
    )
    assert r.exact_p_value is None
    assert r.summary() == (
        "Difference 20.0% (95% CI: 1.0% to 39.0%, independent, n=60). "
        "System A is higher by this measure."
    )


@pytest.mark.parametrize("exact, ending", [
    (0.07, f" {_LARGE_SAMPLE} Fisher's exact test gives p=0.0700, which does "
           f"not reject a difference of zero at the 5% level. " + _DISAGREE),
    (float("nan"), f" {_LARGE_SAMPLE} Fisher's exact test gave no p-value, so "
                   f"nothing backs the interval about zero. Read the direction "
                   f"as borderline until more items settle it."),
    (0.03, " System A is higher by this measure."),
])
def test_a_built_score_result_reads_its_exact_p_value(exact, ending):
    from evalaudit._types import _parts_about_zero

    r = ComparisonResult(
        difference=0.2, ci_low=0.01, ci_high=0.39, p_value=0.03, n=60,
        method="score", binary=True, paired=False, exact_p_value=exact,
    )
    assert r.summary().endswith(ending)
    assert _parts_about_zero(r) == (exact != 0.03)


@pytest.mark.parametrize("exact", [0.03, 0.5])
def test_an_exact_p_value_beside_an_interval_that_keeps_zero_adds_nothing(
    exact
):
    """The check guards a winner. With no winner named it has nothing to
    hold back, and the interval already says the data show no direction."""
    from evalaudit._types import _parts_about_zero

    r = ComparisonResult(
        difference=0.2, ci_low=-0.01, ci_high=0.41, p_value=0.07, n=60,
        method="score", binary=True, paired=False, exact_p_value=exact,
    )
    assert not _parts_about_zero(r)
    assert "Fisher" not in r.summary()


def test_audit_reads_a_score_winner_fisher_cannot_back_as_borderline():
    """On two items per group the audit said 'No critical findings' and
    gave an info finding that the margin clears zero with System A higher."""
    from evalaudit import AuditConfig, audit

    fisher = _fisher_p(2, 2, 0, 2)
    report = audit(
        scores={"new": [1, 1], "old": [0, 0]},
        config=AuditConfig(paired=False),
    )
    (margin,) = [f for f in report.findings if f.check == "compare"]
    assert margin.title == "The headline margin is borderline"
    assert margin.severity == "critical"
    assert "its test is Fisher's exact test" in margin.detail
    assert f"Fisher's exact test gives p={fisher:.4f}" in margin.detail
    assert not report.summary().startswith("No critical findings")
    named = audit(
        scores={"new": [1, 1], "old": [0, 0]},
        config=AuditConfig(paired=False, claimed_winner="new"),
    )
    (margin,) = [f for f in named.findings if f.check == "compare"]
    assert margin.title == (
        "The headline margin is borderline and points toward the claimed "
        "winner"
    )
    assert margin.severity == "critical"


# --------------------------------------------------------------------------
# 0.7.0. The signed-rank summary names its estimate and its count
# --------------------------------------------------------------------------

def _hodges_lehmann_data():
    """20 paired items. B is about 1 above A on 11, A is 10 above B on one,
    and 8 tie exactly."""
    a = np.array([10.0] + [0.0] * 11) + np.arange(12) * 0.01
    b = np.array([0.0] + [1.0] * 11) + np.arange(12) * 0.013
    return np.r_[a, [5.0] * 8], np.r_[b, [5.0] * 8]


def test_the_signed_rank_summary_names_the_hodges_lehmann_shift():
    """0.6.0 printed 'Difference -1.016 (95% CI: -1.024 to -1.004, paired,
    n=12).' That reads as a mean difference over every item scored. The
    mean of a - b over the 20 items is -0.060, and 8 of them tie."""
    a, b = _hodges_lehmann_data()
    d = a - b
    kept = d[d != 0]
    i, j = np.triu_indices(kept.size)
    shift = float(np.median((kept[i] + kept[j]) / 2.0))
    assert kept.size == 12 and round(float(np.mean(d)), 3) == -0.060
    r = compare_paired(a, b, method="wilcoxon")
    assert r.n == 12
    assert r.difference == pytest.approx(shift, rel=1e-12)
    text = r.summary()
    assert text.startswith(f"Hodges-Lehmann shift {shift:.3f} (95% CI: ")
    assert ", paired, n=12 items that differ). System B is higher" in text
    assert "Difference" not in text


def test_other_paired_methods_still_print_a_difference():
    a, b = _hodges_lehmann_data()
    text = compare_paired(a, b, method="bootstrap", seed=1).summary()
    assert text.startswith("Difference -0.060 (95% CI: ")
    assert ", paired, n=20)." in text
    assert "Hodges-Lehmann" not in text


@pytest.mark.parametrize("n, count", [(12, "n=12 items that differ"),
                                      (1, "n=1 item that differs")])
def test_a_signed_rank_result_with_no_interval_names_the_shift(n, count):
    r = ComparisonResult(
        difference=-1.0, ci_low=float("nan"), ci_high=float("nan"),
        p_value=0.01, n=n, method="wilcoxon", binary=False, paired=True,
    )
    assert r.summary().startswith(
        f"Hodges-Lehmann shift -1.000 with no interval (paired, {count})."
    )


# --------------------------------------------------------------------------
# 0.7.0. Every method that takes 0/1 scores is checked against an exact
# test, a p-value on the level is read exactly, and an exact p-value is
# read only beside a method that has one
# --------------------------------------------------------------------------

def _fisher_fraction(k1, n1, k2, n2):
    """Fisher's two-sided p-value as an exact fraction.

    Every split of the passes between the groups is weighted by its count
    of tables, C(n1, j) C(n2, passes - j), in integers. The p-value adds
    the weights no larger than the observed split's.
    """
    passes = k1 + k2
    weights = [
        math.comb(n1, j) * math.comb(n2, passes - j)
        for j in range(max(0, passes - n2), min(passes, n1) + 1)
    ]
    seen = math.comb(n1, k1) * math.comb(n2, k2)
    return Fraction(sum(w for w in weights if w <= seen),
                    math.comb(n1 + n2, passes))


def _mcnemar_fraction(won_a, won_b):
    """McNemar's exact two-sided p-value as an exact fraction."""
    m = won_a + won_b
    tail = sum(math.comb(m, i) for i in range(min(won_a, won_b) + 1))
    return min(Fraction(2 * tail, 2 ** m), Fraction(1))


_ON_THE_LEVEL = [
    # scipy gives 0.04999999999999999 for 1/20.
    (2, 4, 0, 12, 0.95, "p=0.0500", "5%"),
    (2, 14, 2, 2, 0.95, "p=0.0500", "5%"),
    # scipy gives 0.024999999999999994 for 1/40.
    (0, 13, 2, 3, 0.975, "p=0.0250", "2.5%"),
    # scipy gives 0.19999999999999998 or 0.19999999999999996 for 1/5.
    (1, 1, 1, 9, 0.8, "p=0.2000", "20%"),
    (1, 2, 0, 8, 0.8, "p=0.2000", "20%"),
    (3, 3, 3, 7, 0.8, "p=0.2000", "20%"),
    (1, 3, 0, 12, 0.8, "p=0.2000", "20%"),
    # scipy gives the level as a float, and these read borderline already.
    (1, 1, 0, 19, 0.95, "p=0.0500", "5%"),
    (1, 1, 0, 9, 0.9, "p=0.1000", "10%"),
]


@pytest.mark.parametrize("k1, n1, k2, n2, confidence, shown, level",
                         _ON_THE_LEVEL)
def test_a_fisher_p_value_exactly_on_the_level_does_not_reject(
    k1, n1, k2, n2, confidence, shown, level
):
    """A test rejects only below the level. Each table has a Fisher
    p-value of exactly 1 - confidence. scipy stores some of them a few
    units in the last place low, where they read as rejecting."""
    exact = _fisher_fraction(k1, n1, k2, n2)
    assert exact == 1 - Fraction(str(confidence))
    r = compare_independent(_zero_one(k1, n1), _zero_one(k2, n2),
                            confidence=confidence)
    assert not r.crosses_zero
    assert r.exact_p_value == float(exact)
    assert r.summary().endswith(
        f"{_LARGE_SAMPLE} Fisher's exact test gives {shown}, which does not "
        f"reject a difference of zero at the {level} level. {_DISAGREE}"
    )


def test_the_exact_level_decides_every_small_table():
    """Every table of up to 8 against up to 8 at 80%, the level with the
    most tables exactly on it. The stored p-value is the exact one to the
    float, and it reads as rejecting exactly when the exact one is below
    1/5."""
    level = Fraction(1, 5)
    on_the_level = 0
    for n1 in range(1, 9):
        for n2 in range(1, 9):
            for k1 in range(n1 + 1):
                for k2 in range(n2 + 1):
                    r = compare_independent(_zero_one(k1, n1),
                                            _zero_one(k2, n2), confidence=0.8)
                    exact = _fisher_fraction(k1, n1, k2, n2)
                    on_the_level += exact == level
                    assert r.exact_p_value == pytest.approx(
                        float(exact), rel=1e-12
                    )
                    assert (r.exact_p_value < 0.2) == (exact < level), (
                        k1, n1, k2, n2
                    )
    assert on_the_level > 10


def _built(method, binary, paired, **extra):
    return ComparisonResult(
        difference=0.2, ci_low=0.01, ci_high=0.39, p_value=0.03, n=60,
        method=method, binary=binary, paired=paired, **extra,
    )


@pytest.mark.parametrize("method, binary, paired", [
    ("t", False, False),
    ("t", True, False),
    ("mcnemar", True, True),
    ("wilcoxon", False, True),
    ("bootstrap", False, False),
    ("bootstrap", False, True),
    ("score", False, False),
])
def test_an_exact_p_value_beside_a_method_without_one_is_ignored(
    method, binary, paired
):
    """A result built by hand with exact_p_value set used to name the
    score interval and Fisher's test beside a Welch or McNemar interval.
    Only 0/1 scores under the score method or the bootstrap carry an exact
    p-value, so a value set anywhere else changes nothing."""
    with_one = _built(method, binary, paired, exact_p_value=0.2)
    assert with_one.summary() == _built(method, binary, paired).summary()
    assert "exact test" not in with_one.summary()
    assert "large-sample" not in with_one.summary()


@pytest.mark.parametrize("method, paired, interval, test", [
    ("score", False, "score", "Fisher's exact test"),
    ("bootstrap", False, "bootstrap", "Fisher's exact test"),
    ("bootstrap", True, "bootstrap", "McNemar's exact test"),
])
def test_an_exact_p_value_names_the_interval_and_its_exact_test(
    method, paired, interval, test
):
    text = _built(method, True, paired, exact_p_value=0.2).summary()
    assert text.endswith(
        f"System A is higher by this measure. The {interval} interval is a "
        f"large-sample method. {test} gives p=0.2000, which does not reject "
        f"a difference of zero at the 5% level. {_DISAGREE}"
    )


def test_the_independent_bootstrap_checks_a_zero_one_winner_against_fisher():
    """4 of 4 against 1 of 4. The bootstrap interval runs from 25% to 100%,
    and 0.6.0 named A the winner. Fisher's p-value is 1/7."""
    r = compare_independent([1, 1, 1, 1], [1, 0, 0, 0], method="bootstrap",
                            seed=0)
    assert _fisher_fraction(4, 4, 1, 4) == Fraction(1, 7)
    assert r.exact_p_value == pytest.approx(1 / 7, rel=1e-12)
    assert not r.crosses_zero
    assert r.summary().endswith(
        "The bootstrap interval is a large-sample method. Fisher's exact test "
        "gives p=0.1429, which does not reject a difference of zero at the 5% "
        f"level. {_DISAGREE}"
    )


def test_no_independent_bootstrap_winner_on_zero_one_groups_without_fisher():
    """Every table of 6 against 6 the bootstrap takes. On 0.6.0, 10 of them
    named a plain winner where Fisher's p-value was at least 0.05."""
    checked = backed = 0
    for k1 in range(7):
        for k2 in range(7):
            try:
                r = compare_independent(_zero_one(k1, 6), _zero_one(k2, 6),
                                        method="bootstrap", seed=0)
            except InsufficientDataError:
                continue
            exact = _fisher_fraction(k1, 6, k2, 6)
            assert r.exact_p_value == pytest.approx(float(exact), rel=1e-12)
            text = r.summary()
            plain = "higher by this measure." in text and \
                "borderline" not in text
            if plain:
                assert exact < Fraction(1, 20), (k1, k2)
            if not r.crosses_zero and exact >= Fraction(1, 20):
                backed += 1
                assert "Fisher's exact test gives" in text, (k1, k2)
            checked += 1
    assert checked > 30
    assert backed == 10


def test_the_paired_bootstrap_checks_a_zero_one_winner_against_mcnemar():
    """6 items won by A and 1 by B. The bootstrap interval clears zero, and
    McNemar's exact p-value is 1/8."""
    a = [1] * 6 + [0]
    b = [0] * 6 + [1]
    r = compare_paired(a, b, method="bootstrap", seed=0)
    assert _mcnemar_fraction(6, 1) == Fraction(1, 8)
    assert r.exact_p_value == 0.125
    assert not r.crosses_zero
    assert r.summary().endswith(
        "The bootstrap interval is a large-sample method. McNemar's exact "
        "test gives p=0.1250, which does not reject a difference of zero at "
        f"the 5% level. {_DISAGREE}"
    )


def test_the_paired_bootstrap_reads_the_exact_binomial_at_any_count():
    """27 items won by A and 13 by B among 60. The exact p-value is 0.0385,
    where the continuity-corrected chi-square compare_paired reports from
    25 discordant pairs gives 0.0398. Both reject, so A is a plain
    winner."""
    a = [1] * 27 + [0] * 13 + [1] * 10 + [0] * 10
    b = [0] * 27 + [1] * 13 + [1] * 10 + [0] * 10
    exact = float(_mcnemar_fraction(27, 13))
    assert abs(exact - compare_paired(a, b).p_value) > 1e-3
    r = compare_paired(a, b, method="bootstrap", seed=0)
    assert r.exact_p_value == pytest.approx(exact, rel=1e-12)
    assert r.summary().endswith("System A is higher by this measure.")


def test_the_paired_bootstrap_carries_no_exact_p_value_off_zero_one_scores():
    a, b = _hodges_lehmann_data()
    assert compare_paired(a, b, method="bootstrap", seed=1).exact_p_value \
        is None


@pytest.mark.parametrize("level", [Fraction(1, 100), Fraction(1, 40),
                                   Fraction(1, 20), Fraction(1, 10),
                                   Fraction(1, 5)])
def test_mcnemars_chi_square_rejects_only_where_the_exact_test_does(level):
    """Why method='mcnemar' carries no exact p-value. From 25 items that
    changed, its p-value is the continuity-corrected chi-square. For every
    count up to 1,000, the fewest wins for the leading system at which the
    chi-square rejects also give an exact binomial p-value below the level.
    The exact p-value falls as the wins rise, so every split the chi-square
    rejects the exact test rejects too."""
    alpha = float(level)
    for changed in range(25, 1001):
        wins = np.arange(changed // 2 + 1, changed + 1)
        chi = stats.chi2.sf((np.abs(2 * wins - changed) - 1.0) ** 2 / changed,
                            1)
        rejecting = wins[chi < alpha]
        if rejecting.size == 0:
            continue
        fewest = int(rejecting[0])
        assert _mcnemar_fraction(fewest, changed - fewest) < level, changed


# --------------------------------------------------------------------------
# 0.7.0. McNemar's exact p-value under 25 items that changed, held against
# the level exactly. scipy stores a few of them one unit in the last place
# low, and at a level equal to one of those the test read as rejecting.
# --------------------------------------------------------------------------

def _won(won_a, won_b):
    """0/1 scores where A alone passes won_a items and B alone won_b."""
    return [1] * won_a + [0] * won_b, [0] * won_a + [1] * won_b


@pytest.mark.parametrize("won_a, won_b, p, confidence, shown, level", [
    # scipy gives 0.11846923828124999, 0.30175781249999994 and
    # 0.6072387695312499.
    (11, 4, "0.11846923828125", 0.88153076171875, "p=0.1185",
     "11.846923828125%"),
    (5, 10, "0.3017578125", 0.6982421875, "p=0.3018", "30.17578125%"),
    (9, 6, "0.60723876953125", 0.39276123046875, "p=0.6072",
     "60.723876953125%"),
])
def test_a_mcnemar_p_value_exactly_on_the_level_does_not_reject(
    won_a, won_b, p, confidence, shown, level
):
    """Each table has an exact p-value equal to 1 - confidence, so the test
    does not reject. The interval excludes zero there, and the summary read
    as a plain winner."""
    assert _mcnemar_fraction(won_a, won_b) == Fraction(p)
    assert Fraction(p) == 1 - Fraction(str(confidence))
    a, b = _won(won_a, won_b)
    r = compare_paired(a, b, confidence=confidence)
    assert r.method == "mcnemar" and not r.crosses_zero
    assert r.p_value == float(p)
    assert r.summary().endswith(
        f" McNemar's test gives {shown}, which does not reject a difference "
        f"of zero at the {level} level. {_DISAGREE}"
    )


def test_the_exact_level_decides_every_mcnemar_table_under_25():
    """Every table of 1 to 24 items that changed, at a level equal to its
    exact p-value and at the levels written one step either side of it. The
    p-value reads as rejecting exactly when the fraction is below the level
    as written. The count at the end says the ties were there to test. Past
    17 items a confidence of 1 - p has more digits than a float shows, so
    those tables give near misses."""
    on_the_level = 0
    for changed in range(1, 25):
        for fewer in range(changed // 2 + 1):
            exact = _mcnemar_fraction(changed - fewer, fewer)
            if exact == 1:
                continue
            a, b = _won(changed - fewer, fewer)
            middle = float(1 - exact)
            for confidence in (middle, math.nextafter(middle, 0),
                               math.nextafter(middle, 1)):
                r = compare_paired(a, b, method="mcnemar",
                                   confidence=confidence)
                level = 1 - Fraction(repr(confidence))
                on_the_level += exact == level
                assert r.p_value == pytest.approx(float(exact), rel=1e-12)
                assert (r.p_value < float(level)) == (exact < level), (
                    changed, fewer, confidence
                )
    assert on_the_level > 50


def test_mcnemars_chi_square_goes_under_the_exact_test_from_31_percent():
    """The other side of the test above. At a level of about 31% and up the
    chi-square can reject alone, and compare_paired then names a winner the
    exact test does not back. The lowest such case is 21 against 14, and the
    docstring gives it."""
    lowest = (1.0, None, None, None)
    for changed in range(25, 1001):
        lost = np.arange((changed + 1) // 2)
        exact = np.minimum(2 * stats.binom.cdf(lost, changed, 0.5), 1.0)
        corrected = stats.chi2.sf(
            (changed - 2 * lost - 1.0) ** 2 / changed, 1)
        alone = np.flatnonzero(corrected < exact * (1 - 1e-9))
        for i in alone:
            lowest = min(lowest, (float(corrected[i]), float(exact[i]),
                                  changed - int(lost[i]), int(lost[i])))
    corrected, exact, won, lost = lowest
    assert (won, lost) == (21, 14)
    assert (f"{exact:.5f}", f"{corrected:.5f}") == ("0.31050", "0.31049")
    r = compare_paired([1] * 21 + [0] * 14, [0] * 21 + [1] * 14,
                       confidence=0.6895)
    assert r.p_value < 0.3105 < exact
    assert "System A is higher by this measure." in r.summary()
    doc = " ".join(compare_paired.__doc__.split())
    assert "at a level of about 31%, a confidence of about 69%" in doc
    assert "21 won against 14, with an exact p-value of 0.31050" in doc
