"""Tests for evalaudit.scores.

Written before the implementation. Make these pass.

The fixtures in test_wilson_known_values are exact Wilson score intervals
computed independently; if your implementation returns these, it is correct.
"""

import math
import re
import warnings

import numpy as np
import pytest
from scipy import stats

from evalaudit.scores import score_ci


# --------------------------------------------------------------------------
# Wilson interval, binary data
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "k, n, expected_low, expected_high",
    [
        (42, 50, 0.714858, 0.916626),
        (9, 10, 0.595850, 0.982124),
        (0, 20, 0.000000, 0.161125),
        (20, 20, 0.838875, 1.000000),
        (58, 100, 0.482065, 0.672016),
    ],
)
def test_wilson_known_values(k, n, expected_low, expected_high):
    scores = [1] * k + [0] * (n - k)
    r = score_ci(scores, method="wilson")
    assert r.ci_low == pytest.approx(expected_low, abs=1e-5)
    assert r.ci_high == pytest.approx(expected_high, abs=1e-5)
    assert r.estimate == pytest.approx(k / n)
    assert r.n == n


def test_wilson_never_leaves_unit_interval():
    """The normal approximation goes below 0 here. Wilson must not."""
    r = score_ci([0] * 30 + [1], method="wilson")
    assert r.ci_low >= 0.0
    assert r.ci_high <= 1.0


# --------------------------------------------------------------------------
# What the Wilson interval refuses
#
# Wilson is an interval on a pass rate. Asked for on scores that are not 0/1
# it used to count passes by truncating the sum of the scores, and print that
# interval beside a mean it had nothing to do with.
# --------------------------------------------------------------------------

W_REFUSES_NOT_BINARY = (
    "the wilson method is an interval on a pass rate, and these scores are "
    "not all 0 or 1"
)


def wilson_by_hand(k, n, confidence=0.95):
    """The Wilson score interval for k passes in n, written out here."""
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return centre - half, centre + half


def test_wilson_refuses_scores_whose_mean_fell_outside_its_own_interval():
    """Ten scores of 0.99, so the mean is 0.990.

    Before the refusal the pass count came from truncating the sum, 9.9, to
    9. The interval for 9 passes in 10 runs from 0.596 to 0.982, and the
    summary printed the mean of 0.990 beside it, outside its own interval.
    That is the one input shape where the defect produced a sentence that
    contradicts itself, so it is pinned by name.
    """
    low, high = wilson_by_hand(9, 10)
    assert not low <= 0.99 <= high, (
        "the fixture no longer shows the mean outside the truncated interval"
    )
    with pytest.raises(ValueError, match=re.escape(W_REFUSES_NOT_BINARY)) as caught:
        score_ci([0.99] * 10, method="wilson")
    assert "method='bootstrap'" in str(caught.value)
    assert "0.99" in str(caught.value)


@pytest.mark.parametrize(
    "scores",
    [[0.5, 0.7], [0.2, 0.4, 0.6, 0.8], [1, 0, 1, 2], [0, 1, 0.5]],
    ids=["two-halves", "a-spread", "a-two-in-a-pass-rate", "one-half-among-passes"],
)
def test_wilson_refuses_scores_that_are_not_zero_or_one(scores):
    """The same refusal where the mean happens to land inside the interval.
    It landed inside by luck, and luck is why the defect went unnoticed."""
    with pytest.raises(ValueError, match=re.escape(W_REFUSES_NOT_BINARY)):
        score_ci(scores, method="wilson")


def test_auto_picks_wilson_for_binary():
    r = score_ci([1, 0, 1, 1, 0, 1, 1, 1, 0, 1])
    assert r.method == "wilson"
    assert r.binary is True


def test_auto_picks_bootstrap_for_continuous():
    r = score_ci([0.2, 0.5, 0.9, 0.4, 0.7, 0.3], seed=0)
    assert r.method == "bootstrap"
    assert r.binary is False


# --------------------------------------------------------------------------
# Bootstrap, continuous data
# --------------------------------------------------------------------------

def test_bootstrap_is_deterministic_with_seed():
    xs = np.random.default_rng(1).normal(3.0, 1.0, 60)
    a = score_ci(xs, method="bootstrap", seed=42, n_boot=2000)
    b = score_ci(xs, method="bootstrap", seed=42, n_boot=2000)
    assert a.ci_low == b.ci_low
    assert a.ci_high == b.ci_high


def test_bootstrap_brackets_the_mean():
    xs = np.random.default_rng(2).normal(4.2, 0.8, 200)
    r = score_ci(xs, method="bootstrap", seed=7)
    assert r.ci_low < r.estimate < r.ci_high
    assert r.estimate == pytest.approx(float(np.mean(xs)))


def test_interval_narrows_with_more_data():
    rng = np.random.default_rng(3)
    small = score_ci(rng.normal(0, 1, 40), seed=1)
    large = score_ci(rng.normal(0, 1, 4000), seed=1)
    assert large.width < small.width


# --------------------------------------------------------------------------
# Coverage. This is the credibility argument for the whole package.
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "true_p, n, low, high",
    [(0.5, 50, 0.920, 0.959), (0.9, 50, 0.951, 0.980), (0.3, 200, 0.922, 0.968)],
)
def test_wilson_coverage(true_p, n, low, high):
    """Across 1000 simulated datasets the 95% interval should cover the
    true rate about 95% of the time.

    Band arithmetic. Wilson's coverage at a fixed n and rate is known
    exactly, because every count can be listed. It is 0.9351, 0.9703 and
    0.9466 at these three settings, which test_coverage.py checks with no
    Monte Carlo error. The swing around 0.95 is Wilson's discreteness. The
    band for each setting is the binomial 0.0005 and 0.9995 quantiles of
    1000 draws at that exact coverage, 0.908 to 0.959, 0.951 to 0.986 and
    0.922 to 0.968, a false-alarm rate of 0.001. Each is then held inside
    the old shared band of 0.92 to 0.98. The old edge is kept where it was
    tighter, at 0.92 for a half and 0.98 for 0.9, so those two edges carry
    a false-alarm rate of about 0.025 each on a fresh seed. On seed 11 the
    rates are 0.953, 0.974 and 0.943. Power against a true coverage moved
    by 3 and 1.5 points down and 1.5 and 3 points up: 0.94, 0.47, 0.08,
    0.83 at a half; 0.92, 0.23, 0.89 and certain at 0.9; 0.71, 0.10, 0.13,
    0.95 at 0.3. The exact test in test_coverage.py is the sharp one.
    """
    rng = np.random.default_rng(11)
    covered = 0
    trials = 1000
    for _ in range(trials):
        sample = rng.binomial(1, true_p, n)
        r = score_ci(sample, method="wilson")
        if r.ci_low <= true_p <= r.ci_high:
            covered += 1
    rate = covered / trials
    assert low <= rate <= high, f"coverage was {rate:.3f}"


def test_bootstrap_coverage():
    """The percentile bootstrap on 80 normal scores, 2,500 datasets.

    Band arithmetic. A correct implementation covers about 0.9435 here.
    That is 37,739 of 40,000 datasets on seed 2501, drawn the way this
    test draws them, standard error 0.0012. bootstrap_test_references in
    examples/coverage_validation_study.py is that run, and it reproduces
    the count. The same script's main run found 0.9433 with a standard
    error of 0.0037 over 4,000 datasets on seed 2401, which agrees. It sits
    under 0.95 because the bootstrap spread divides by n and uses normal
    tails. The band is 0.94347 plus or minus 3.29 times
    sqrt(0.94347 * 0.05653 / 2500 + 0.00115 ** 2) = 0.0157, so 0.9278 to
    0.9591, rounded out to 0.927 and 0.960. The false-alarm rate is 0.001.
    Seed 12 gives 0.9356. Power against a true coverage moved by 3 and 1.5
    points down and 1.5 and 3 up is 0.99, 0.38, 0.34, 1.00. Each dataset
    costs about 0.7 ms, so 2,500 keeps the test near 2 s where 4,000 would
    take about 3 s. Until 0.7.0 this ran 400 datasets, where the band was
    0.91 to 0.984 and a 1.5-point move was caught 7% of the time or less.
    """
    rng = np.random.default_rng(12)
    true_mean = 3.0
    covered = 0
    trials = 2500
    for _ in range(trials):
        sample = rng.normal(true_mean, 1.0, 80)
        r = score_ci(sample, method="bootstrap", n_boot=1000, seed=int(rng.integers(1e6)))
        if r.ci_low <= true_mean <= r.ci_high:
            covered += 1
    rate = covered / trials
    assert 0.927 <= rate <= 0.960, f"coverage was {rate:.4f}"


# --------------------------------------------------------------------------
# Student-t interval, continuous data
#
# The reference is scipy.stats.t.interval. It is handed the mean and scipy's
# own standard error, both computed here from the data, so nothing in the
# check is taken from the result under test.
# --------------------------------------------------------------------------

def scipy_t_interval(scores, confidence):
    x = np.asarray(scores, dtype=float)
    return stats.t.interval(
        confidence, len(x) - 1, loc=x.mean(), scale=stats.sem(x)
    )


@pytest.mark.parametrize("n", [3, 8, 40, 400])
def test_t_interval_matches_scipy(n):
    xs = np.random.default_rng(n).normal(0.6, 0.15, n)
    r = score_ci(xs, method="t")
    lo, hi = scipy_t_interval(xs, 0.95)
    assert r.method == "t"
    assert r.binary is False
    assert r.n == n
    assert r.estimate == pytest.approx(xs.mean(), abs=1e-12)
    assert r.ci_low == pytest.approx(lo, abs=1e-12)
    assert r.ci_high == pytest.approx(hi, abs=1e-12)


@pytest.mark.parametrize("confidence", [0.50, 0.80, 0.90, 0.99])
def test_t_interval_follows_the_confidence_level(confidence):
    """None of these levels is 0.95, so a critical value fixed at the
    default fails every case."""
    xs = np.random.default_rng(12).normal(0.6, 0.15, 25)
    r = score_ci(xs, method="t", confidence=confidence)
    lo, hi = scipy_t_interval(xs, confidence)
    assert r.confidence == confidence
    assert r.ci_low == pytest.approx(lo, abs=1e-12)
    assert r.ci_high == pytest.approx(hi, abs=1e-12)


def test_t_interval_at_two_items():
    """Two items is the smallest sample with a variance.

    One degree of freedom puts the critical value near 12.7, where the normal
    one is 1.96. Counting n degrees of freedom instead of n - 1, or reading z
    for t, moves the bounds furthest here.
    """
    xs = [0.40, 0.70]
    r = score_ci(xs, method="t")
    lo, hi = scipy_t_interval(xs, 0.95)
    assert r.n == 2
    assert r.estimate == pytest.approx(0.55, abs=1e-12)
    assert r.ci_low == pytest.approx(lo, abs=1e-12)
    assert r.ci_high == pytest.approx(hi, abs=1e-12)


# --------------------------------------------------------------------------
# What the t interval refuses
#
# Two inputs used to come back as numbers nobody should print. On a pass rate
# of 49 out of 50 the t interval ran to 102.0%. On a single score it returned
# NaN bounds behind two RuntimeWarnings. Both are refused now, before any
# arithmetic runs, and the helper turns a stray RuntimeWarning into a failure
# so a refusal that arrives after the NaN does not pass.
#
# The three refusals are different findings, so each message has a clause
# that occurs in one branch only, copied out by hand rather than imported.
# --------------------------------------------------------------------------

T_REFUSES_PASS_RATE = "A t interval on a pass rate can run past 0% or 100%"
T_REFUSES_NO_SPREAD = "so the t interval would have a width of zero"
T_REFUSES_ONE_SCORE = (
    "the t method needs at least 2 items to estimate a variance, got 1"
)


def assert_t_refuses(scores, clause):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError, match=re.escape(clause)) as caught:
            score_ci(scores, method="t")
    return str(caught.value)


def test_t_refuses_a_pass_rate():
    """49 of 50. Mean plus the t margin is 1.020 here, a 102.0% pass rate."""
    message = assert_t_refuses([1] * 49 + [0], T_REFUSES_PASS_RATE)
    assert "method='wilson'" in message


@pytest.mark.parametrize(
    "scores", [[1] * 20, [0] * 20], ids=["all-pass", "all-fail"]
)
def test_t_refuses_a_pass_rate_with_no_spread(scores):
    """All passes or all fails is still 0/1 data. ``auto`` already reads it
    that way and picks Wilson, so the t method does too.

    The t interval has width zero here, which claims twenty items fixed the
    rate exactly. Wilson on the same data is a real interval, more than ten
    points wide.
    """
    message = assert_t_refuses(scores, T_REFUSES_NO_SPREAD)
    assert "method='wilson'" in message
    assert T_REFUSES_PASS_RATE not in message
    assert score_ci(scores, method="wilson").width > 0.10


@pytest.mark.parametrize("value", [0.7, 3.5, -2.0])
def test_t_refuses_a_single_score(value):
    """One score has no spread to measure. Before the refusal this came back
    as NaN bounds, printed as nan% in the summary."""
    message = assert_t_refuses([value], T_REFUSES_ONE_SCORE)
    assert T_REFUSES_PASS_RATE not in message
    assert T_REFUSES_NO_SPREAD not in message


def test_a_single_pass_is_refused_as_a_pass_rate():
    """[1.0] is one score and it is 0/1 data. It gets the 0/1 refusal, which
    names Wilson, because Wilson works at one item. The one-score refusal
    names nothing that does."""
    message = assert_t_refuses([1.0], T_REFUSES_NO_SPREAD)
    assert T_REFUSES_ONE_SCORE not in message
    r = score_ci([1.0], method="wilson")
    assert 0.0 < r.ci_low < r.ci_high == 1.0


T_REFUSES_NO_VARIATION = "the t method needs scores that vary"


@pytest.mark.parametrize(
    "scores",
    [[3.0] * 10, [0.5] * 2, [-1.25] * 30],
    ids=["ten-threes", "two-halves", "thirty-negatives"],
)
def test_t_refuses_continuous_scores_with_no_spread(scores):
    """Every score is the same and none is 0 or 1. The t interval came back
    with width zero, which claims the observations fixed the mean exactly."""
    message = assert_t_refuses(scores, T_REFUSES_NO_VARIATION)
    assert T_REFUSES_PASS_RATE not in message
    assert T_REFUSES_NO_SPREAD not in message
    assert T_REFUSES_ONE_SCORE not in message


def test_one_continuous_score_keeps_the_one_score_refusal():
    """[3.0] has no spread and is also a single score. The single-score check
    runs first, so its message is the one that fires. Putting the no-spread
    check ahead of it would tell a caller with one score to look for a
    constant scorer."""
    message = assert_t_refuses([3.0], T_REFUSES_ONE_SCORE)
    assert T_REFUSES_NO_VARIATION not in message


def test_t_still_runs_on_continuous_scores_that_include_zero_and_one():
    """The refusal is for 0/1 data. A continuous scale that happens to touch
    both ends is not that, and the t interval matches scipy on it."""
    xs = [0.0, 1.0, 0.5, 0.25, 0.75, 0.6]
    r = score_ci(xs, method="t")
    lo, hi = scipy_t_interval(xs, 0.95)
    assert r.binary is False
    assert r.ci_low == pytest.approx(lo, abs=1e-12)
    assert r.ci_high == pytest.approx(hi, abs=1e-12)


# --------------------------------------------------------------------------
# The summary is the product
# --------------------------------------------------------------------------

def test_summary_mentions_estimate_and_bounds():
    r = score_ci([1] * 42 + [0] * 8, method="wilson")
    s = r.summary()
    assert "84.0%" in s
    assert "71.5%" in s or "71.4%" in s
    assert "n=50" in s


def test_summary_warns_on_small_n():
    r = score_ci([1, 1, 0, 1, 1])
    assert "5 observations" in r.summary()


# The continuous branch of the summary, asserted as whole sentences. The tail
# "The interval spans ..." is shared with the binary branch, so a fragment of
# it passes on either. "Mean score" occurs once in the package, at the
# continuous head, and only a whole sentence pins the head together with the
# numbers printed in it.
#
# The numbers are what scipy.stats.t.interval gives for this data. None of
# them sits within a ten-thousandth of a rounding boundary at three places,
# so a harmless change to how the mean is summed cannot flip a printed digit.
# Thirty items and twenty-nine sit either side of the small-sample warning.

def continuous_scores(n):
    return [0.35 + 0.02 * ((i * 3) % 13) for i in range(n)]


def test_continuous_summary_is_the_whole_sentence():
    r = score_ci(continuous_scores(30), method="t")
    assert r.summary() == (
        "Mean score 0.466 (95% CI: 0.438 to 0.494, n=30). The interval spans "
        "0.057. To compare this score with another, read the interval on the "
        "difference, which compare_paired and compare_independent report. Two "
        "score intervals that overlap do not show the systems are level."
    )


def test_continuous_summary_below_thirty_items_carries_the_warning():
    r = score_ci(continuous_scores(29), method="t")
    assert r.summary() == (
        "Mean score 0.464 (95% CI: 0.435 to 0.493, n=29). The interval spans "
        "0.058. To compare this score with another, read the interval on the "
        "difference, which compare_paired and compare_independent report. Two "
        "score intervals that overlap do not show the systems are level. With "
        "only 29 observations this estimate is weak regardless of the point "
        "value."
    )


def test_the_summary_does_not_read_a_difference_off_one_interval():
    """A paired comparison resolves differences far smaller than either
    score's own interval, so the width of one interval says nothing about
    which differences are resolved. The old sentence told the reader to
    treat every difference under the width as unresolved."""
    for r in (score_ci([1] * 58 + [0] * 42), score_ci(continuous_scores(30))):
        text = r.summary()
        assert "treat differences smaller" not in text
        assert "unresolved" not in text
        assert "read the interval on the difference" in text


# --------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------

def test_rejects_empty():
    with pytest.raises(ValueError):
        score_ci([])


def test_rejects_unknown_method():
    with pytest.raises(ValueError):
        score_ci([1, 0, 1], method="nonsense")


def test_accepts_numpy_list_and_series():
    import pandas as pd
    base = [1, 0, 1, 1, 0]
    a = score_ci(base, method="wilson")
    b = score_ci(np.array(base), method="wilson")
    c = score_ci(pd.Series(base), method="wilson")
    assert a.ci_low == pytest.approx(b.ci_low) == pytest.approx(c.ci_low)


# --------------------------------------------------------------------------
# Non-default confidence levels
# --------------------------------------------------------------------------

def test_confidence_level_affects_width():
    """A hardcoded z=1.96 would pass every 0.95 test. This catches that."""
    data = [1] * 42 + [0] * 8

    r90 = score_ci(data, method="wilson", confidence=0.90)
    r95 = score_ci(data, method="wilson", confidence=0.95)
    r99 = score_ci(data, method="wilson", confidence=0.99)

    assert r90.width < r95.width < r99.width

    assert "90%" in r90.summary()
    assert "95%" in r95.summary()
    assert "99%" in r99.summary()

    xs = np.random.default_rng(0).normal(5.0, 1.0, 80)
    b90 = score_ci(xs, method="bootstrap", confidence=0.90, seed=1)
    b95 = score_ci(xs, method="bootstrap", confidence=0.95, seed=1)
    b99 = score_ci(xs, method="bootstrap", confidence=0.99, seed=1)

    assert b90.width < b95.width < b99.width


# --------------------------------------------------------------------------
# Counts of one
#
# A figure that prints as 1 takes the singular. Each test builds the
# smallest input that reaches its sentence, asserts what puts it on that
# branch, and compares the whole summary.
# --------------------------------------------------------------------------

def test_one_observation_is_counted_in_the_singular():
    """One score. The small-sample hedge said "1 observations"."""
    r = score_ci([1])
    assert (r.n, r.method) == (1, "wilson")
    assert r.summary() == (
        "100.0% pass rate (95% CI: 20.7% to 100.0%, n=1). The interval spans 79 "
        "points. To compare this score with another, read the interval on the "
        "difference, which compare_paired and compare_independent report. Two "
        "score intervals that overlap do not show the systems are level. With "
        "only 1 observation this estimate is weak regardless of the point "
        "value."
    )


def test_a_width_that_prints_as_one_point_is_singular():
    """253 fails, the fewest items whose interval is under 1.5 points wide,
    so the width prints as 1. It said "spans 1 points". The width is a
    measure rather than a count, and it takes the singular all the same."""
    r = score_ci([0] * 253)
    assert f"{r.width * 100:.0f}" == "1"
    assert r.summary() == (
        "0.0% pass rate (95% CI: 0.0% to 1.5%, n=253). The interval spans 1 "
        "point. To compare this score with another, read the interval on the "
        "difference, which compare_paired and compare_independent report. Two "
        "score intervals that overlap do not show the systems are level."
    )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("method", ["auto", "wilson", "bootstrap", "t"])
def test_rejects_non_finite_scores(bad, method):
    """A missing score has no place in a mean. It used to come back as a NaN
    estimate with NaN bounds."""
    with pytest.raises(ValueError, match="finite"):
        score_ci([0.2, bad, 0.8, 0.5], method=method)


# One non-finite score is counted in the singular and named by its position.
# Two or more are counted in the plural, and the message points at the first.
# It said "got 1 missing or infinite value(s), the first at position 1".

@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_one_non_finite_score_is_counted_in_the_singular(bad):
    with pytest.raises(ValueError) as refused:
        score_ci([0.2, bad, 0.8, 0.5])
    assert str(refused.value) == (
        "scores must be finite numbers, got 1 missing or infinite value, at "
        "position 1. Drop or fill that item before computing an interval"
    )


def test_two_non_finite_scores_are_counted_from_the_first():
    with pytest.raises(ValueError) as refused:
        score_ci([np.nan, 0.2, np.inf, 0.5])
    assert str(refused.value) == (
        "scores must be finite numbers, got 2 missing or infinite values, the "
        "first at position 0. Drop or fill those items before computing an "
        "interval"
    )


# --------------------------------------------------------------------------
# 0.7.0 input and minimum-data rules (EA-006, EA-007, EA-008, EA-014,
# EA-025, EA-026, EA-029)
#
# Each test names the defect it guards. The reference values come from
# scipy, from exhaustive enumeration of a tiny bootstrap, or from the
# definition of the statistic, never from score_ci itself.
# --------------------------------------------------------------------------

from contextlib import contextmanager  # noqa: E402

import pandas as pd  # noqa: E402

from evalaudit import InsufficientDataError  # noqa: E402


@contextmanager
def no_runtime_warnings():
    """Turn a stray RuntimeWarning into a failure, so a refusal that comes
    after a NaN has already been computed does not pass."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


# EA-006. A percentile bootstrap on one score, or on scores that are all the
# same, has a resampling distribution that is a single point. It returned an
# interval of width zero, which reads as a mean known exactly.

@pytest.mark.parametrize("method", ["bootstrap", "auto"])
@pytest.mark.parametrize("value", [0.4, 3.5, -2.0])
def test_bootstrap_refuses_a_single_score(value, method):
    with no_runtime_warnings(), pytest.raises(InsufficientDataError) as refused:
        score_ci([value], method=method, seed=0)
    message = str(refused.value)
    assert message.startswith("scores must hold at least 2 items")
    assert "got 1" in message
    assert "sampling error" in message


@pytest.mark.parametrize("method", ["bootstrap", "auto"])
@pytest.mark.parametrize(
    "scores",
    [[0.4] * 5, [3.0] * 2, [-1.25] * 30],
    ids=["five-point-fours", "two-threes", "thirty-negatives"],
)
def test_bootstrap_refuses_scores_that_are_all_the_same(scores, method):
    with pytest.raises(InsufficientDataError) as refused:
        score_ci(scores, method=method, seed=0)
    message = str(refused.value)
    assert message.startswith("scores must vary for a bootstrap interval")
    assert f"got {len(scores)} scores that are all {scores[0]:g}" in message
    assert "sampling error" in message


@pytest.mark.parametrize("scores", [[1] * 20, [0] * 20, [1]], ids=["all-pass", "all-fail", "one-pass"])
def test_bootstrap_on_constant_pass_rate_points_to_wilson(scores):
    """All passes, all fails, or one pass. The bootstrap has nothing to
    resample. Wilson gives a real interval on the same data, and ``auto``
    already picks it."""
    with pytest.raises(InsufficientDataError) as refused:
        score_ci(scores, method="bootstrap", seed=0)
    assert "method='wilson'" in str(refused.value)
    r = score_ci(scores)
    assert r.method == "wilson"
    assert r.width > 0.10


def test_insufficient_data_is_still_a_value_error():
    """Code that caught ValueError before 0.7.0 keeps catching it."""
    with pytest.raises(ValueError):
        score_ci([0.4], method="bootstrap")


def test_bootstrap_at_two_distinct_scores_matches_enumeration():
    """The smallest sample the bootstrap allows, two scores that differ.

    Two scores give three resample means, 0.2, 0.5 and 0.8, with
    probabilities 1/4, 1/2 and 1/4, found by listing all four resamples.
    Each end carries far more than 2.5%, so with many resamples the 95%
    percentile interval runs from the smaller score to the larger.
    """
    r = score_ci([0.2, 0.8], method="bootstrap", n_boot=20000, seed=3)
    assert r.n == 2
    assert r.ci_low == pytest.approx(0.2, abs=1e-12)
    assert r.ci_high == pytest.approx(0.8, abs=1e-12)


def test_tiny_but_real_spread_still_computes():
    """A spread of 1e-12 is real variation. The bootstrap counts only a
    spread within 4 ulps of the largest score as no spread, and 1e-12 near
    0.5 is about 9000 ulps, so this still computes."""
    xs = [0.5, 0.5 + 1e-12, 0.5, 0.5 + 2e-12, 0.5]
    boot = score_ci(xs, method="bootstrap", seed=0)
    assert boot.ci_low < boot.ci_high
    assert boot.ci_low >= 0.5 and boot.ci_high <= 0.5 + 2e-12
    t = score_ci(xs, method="t")
    lo, hi = scipy_t_interval(xs, 0.95)
    assert t.ci_low == pytest.approx(lo, abs=1e-15)
    assert t.ci_high == pytest.approx(hi, abs=1e-15)


@pytest.mark.parametrize(
    "scores", [[0.7], [3.0] * 10], ids=["one-score", "no-spread"]
)
def test_t_refusals_for_too_little_data_are_insufficient_data(scores):
    """The t method's one-score and no-spread refusals are
    InsufficientDataError, valid data that are too few or too uniform."""
    with pytest.raises(InsufficientDataError):
        score_ci(scores, method="t")


def test_t_refusal_for_a_pass_rate_is_not_insufficient_data():
    """0/1 data is the wrong method, not too little data. It stays a plain
    ValueError so audit does not file it as unanswerable."""
    with pytest.raises(ValueError) as refused:
        score_ci([1] * 49 + [0], method="t")
    assert not isinstance(refused.value, InsufficientDataError)


# Every path at n = 0, 1 and 2, and on constant data. Each row says what the
# call does. "ok" means it returns finite bounds.

SCORE_PATHS = [
    # (case, scores, method, outcome)
    ("empty", [], "auto", ValueError),
    ("empty", [], "wilson", ValueError),
    ("empty", [], "bootstrap", ValueError),
    ("empty", [], "t", ValueError),
    ("one-pass", [1], "auto", "ok"),
    ("one-pass", [1], "wilson", "ok"),
    ("one-pass", [1], "bootstrap", InsufficientDataError),
    ("one-pass", [1], "t", ValueError),
    ("one-score", [0.9], "auto", InsufficientDataError),
    ("one-score", [0.9], "wilson", ValueError),
    ("one-score", [0.9], "bootstrap", InsufficientDataError),
    ("one-score", [0.9], "t", InsufficientDataError),
    ("two-binary", [1, 0], "auto", "ok"),
    ("two-binary", [1, 0], "wilson", "ok"),
    ("two-binary", [1, 0], "bootstrap", "ok"),
    ("two-binary", [1, 0], "t", ValueError),
    ("two-scores", [0.2, 0.8], "auto", "ok"),
    ("two-scores", [0.2, 0.8], "wilson", ValueError),
    ("two-scores", [0.2, 0.8], "bootstrap", "ok"),
    ("two-scores", [0.2, 0.8], "t", "ok"),
    ("all-zero", [0] * 5, "auto", "ok"),
    ("all-zero", [0] * 5, "bootstrap", InsufficientDataError),
    ("all-zero", [0] * 5, "t", ValueError),
    ("all-one", [1] * 5, "auto", "ok"),
    ("all-one", [1] * 5, "bootstrap", InsufficientDataError),
    ("all-one", [1] * 5, "t", ValueError),
    ("constant", [0.5] * 5, "auto", InsufficientDataError),
    ("constant", [0.5] * 5, "wilson", ValueError),
    ("constant", [0.5] * 5, "bootstrap", InsufficientDataError),
    ("constant", [0.5] * 5, "t", InsufficientDataError),
    ("tiny-spread", [0.5, 0.5 + 1e-12, 0.5], "auto", "ok"),
    ("tiny-spread", [0.5, 0.5 + 1e-12, 0.5], "bootstrap", "ok"),
    ("tiny-spread", [0.5, 0.5 + 1e-12, 0.5], "t", "ok"),
]


@pytest.mark.parametrize(
    "case, scores, method, outcome",
    SCORE_PATHS,
    ids=[f"{c}-{m}" for c, _, m, _ in SCORE_PATHS],
)
def test_every_path_at_small_and_constant_samples(case, scores, method, outcome):
    with no_runtime_warnings():
        if outcome == "ok":
            r = score_ci(scores, method=method, seed=0)
            assert math.isfinite(r.ci_low) and math.isfinite(r.ci_high)
            assert r.ci_low <= r.estimate <= r.ci_high
        else:
            with pytest.raises(outcome) as refused:
                score_ci(scores, method=method, seed=0)
            if outcome is ValueError:
                assert not isinstance(refused.value, InsufficientDataError)


# EA-007. Scores are one per item. A 3x2 array of 0/1 used to come back with
# NaN bounds, a 2x2x2 array was read as two items, and a DataFrame as one
# column of numbers.

NOT_ONE_DIMENSIONAL = [
    (np.array([[1, 0], [1, 1], [0, 1]]), "an array of shape (3, 2)"),
    (np.array([[0.2, 0.4], [0.6, 0.8], [0.1, 0.3]]), "an array of shape (3, 2)"),
    (np.array([[0.2], [0.4], [0.6]]), "an array of shape (3, 1)"),
    (np.zeros((2, 2, 2)), "an array of shape (2, 2, 2)"),
    ([[1, 0], [1, 1]], "an array of shape (2, 2)"),
    ([[1, 0], [1]], "a nested sequence at position 0"),
    ([0.5, [0.1, 0.2]], "a nested sequence at position 1"),
    (0.5, "a single value"),
    (np.float64(0.5), "a single value"),
    (np.array(0.5), "a single value"),
    (pd.DataFrame({"x": [1, 0, 1]}), "a DataFrame of shape (3, 1)"),
    (pd.DataFrame({"x": [1, 0], "y": [0, 1]}), "a DataFrame of shape (2, 2)"),
]


@pytest.mark.parametrize(
    "scores, shape_text",
    NOT_ONE_DIMENSIONAL,
    ids=[
        "binary-3x2", "continuous-3x2", "column-3x1", "cube-2x2x2",
        "nested-list-2x2", "ragged", "ragged-second", "python-float",
        "numpy-scalar", "zero-d-array", "frame-one-column", "frame-two-columns",
    ],
)
@pytest.mark.parametrize("method", ["auto", "wilson", "bootstrap", "t"])
def test_refuses_scores_that_are_not_one_dimensional(scores, shape_text, method):
    with no_runtime_warnings(), pytest.raises(ValueError) as refused:
        score_ci(scores, method=method, seed=0)
    message = str(refused.value)
    assert message.startswith("scores must be one-dimensional, one score per item")
    assert shape_text in message
    assert not isinstance(refused.value, InsufficientDataError)


def test_one_dimensional_inputs_all_give_the_same_answer():
    """Lists, tuples, 1-D arrays and Series keep working, and agree."""
    base = [0.2, 0.9, 0.4, 0.7, 0.55, 0.3]
    results = [
        score_ci(v, method="bootstrap", seed=4, n_boot=500)
        for v in (
            base,
            tuple(base),
            np.array(base),
            pd.Series(base),
            pd.Series(base, index=[10, 11, 12, 13, 14, 15]),
        )
    ]
    for r in results[1:]:
        assert (r.estimate, r.ci_low, r.ci_high) == (
            results[0].estimate, results[0].ci_low, results[0].ci_high,
        )


# EA-008 and EA-014. Values that are not numbers.

@pytest.mark.parametrize(
    "bad, position",
    [(None, 1), (pd.NA, 1), (float("nan"), 1)],
    ids=["None", "pd.NA", "nan"],
)
def test_missing_values_get_the_positional_refusal(bad, position):
    """None and pd.NA are missing scores, like NaN. pd.NA used to raise a
    bare TypeError from float()."""
    with pytest.raises(ValueError) as refused:
        score_ci([0.2, bad, 0.8, 0.5])
    assert str(refused.value) == (
        "scores must be finite numbers, got 1 missing or infinite value, at "
        f"position {position}. Drop or fill that item before computing an "
        "interval"
    )


def test_nullable_integer_series_with_a_gap_is_refused_by_position():
    s = pd.Series([1, None, 0, 1], dtype="Int64")
    with pytest.raises(ValueError, match="at position 1"):
        score_ci(s)


@pytest.mark.parametrize(
    "scores, shown",
    [
        ([1, "0", 1], "the string '0' at position 1"),
        (["1", "0", "1"], "the string '1' at position 0"),
        ([0.2, "a", 0.8], "the string 'a' at position 1"),
        ([0.2, "", 0.8], "the string '' at position 1"),
        ([0.2, b"1", 0.8], "the string b'1' at position 1"),
        (np.array(["0", "1", "1"]), "the string '0' at position 0"),
        (pd.Series(["0", "1", "1"]), "the string '0' at position 0"),
    ],
    ids=[
        "numeric-string", "all-numeric-strings", "word", "empty-string",
        "bytes", "numpy-unicode", "string-series",
    ],
)
def test_strings_are_refused_and_never_converted(scores, shown):
    """'0' and '1' used to be read as numbers, so a label column was scored
    as a pass rate. Strings are never converted."""
    with pytest.raises(ValueError) as refused:
        score_ci(scores)
    message = str(refused.value)
    assert message.startswith("scores must be numbers")
    assert shown in message


@pytest.mark.parametrize(
    "bad, type_name",
    [(object(), "object"), (1 + 2j, "complex"), ({"x": 1}, "dict")],
    ids=["object", "complex", "dict"],
)
def test_arbitrary_objects_are_refused_with_a_value_error(bad, type_name):
    """A raw TypeError from inside numpy names neither the argument nor the
    item. The refusal is a ValueError that names both."""
    with pytest.raises(ValueError) as refused:
        score_ci([0.2, bad, 0.8])
    message = str(refused.value)
    assert message.startswith("scores must be numbers")
    assert f"a value of type {type_name} at position 1" in message


def test_complex_array_is_refused():
    with pytest.raises(ValueError, match="scores must be numbers"):
        score_ci(np.array([1 + 0j, 0j, 1 + 0j]))


@pytest.mark.parametrize(
    "scores",
    [
        [True, False, True, True],
        np.array([True, False, True, True]),
        pd.Series([True, False, True, True]),
        pd.Series([True, False, True, True], dtype="boolean"),
    ],
    ids=["list", "numpy", "series", "nullable-boolean"],
)
def test_booleans_count_as_zero_and_one(scores):
    r = score_ci(scores)
    expected = score_ci([1, 0, 1, 1])
    assert r.binary is True
    assert (r.estimate, r.ci_low, r.ci_high) == (
        expected.estimate, expected.ci_low, expected.ci_high,
    )


def test_exact_numeric_types_are_accepted():
    """Fractions and Decimals are numbers, and the old conversion took
    them. They still work."""
    from decimal import Decimal
    from fractions import Fraction

    r = score_ci([Fraction(1, 4), Decimal("0.5"), 0.75, np.float32(1.0)], method="t")
    assert r.estimate == pytest.approx(0.625)


@contextmanager
def recorded_warnings():
    """Collect warnings so a test can check that the only ones raised are
    numpy's own overflow notices, which come before the refusal."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield caught


@pytest.mark.parametrize(
    "scores, method",
    [
        ([1e308, 9e307, 8e307], "bootstrap"),
        ([1e308, 9e307, 8e307], "auto"),
        ([1e308, -1e308, 1e308], "t"),
        ([1e200, -1e200, 3e200], "t"),
    ],
    ids=["mean-overflows", "auto-mean-overflows", "t-overflows", "t-variance-overflows"],
)
def test_extreme_finite_scores_never_give_an_infinite_or_nan_result(scores, method):
    """Each score is finite, but the sum or the variance overflows. The
    estimate came back as inf with NaN bounds, printed as 'Mean score inf'."""
    with recorded_warnings() as caught, pytest.raises(ValueError) as refused:
        score_ci(scores, method=method, seed=0)
    message = str(refused.value)
    assert message.startswith("scores must be small enough")
    assert "overflow" in message
    assert not isinstance(refused.value, InsufficientDataError)
    assert all(issubclass(w.category, RuntimeWarning) for w in caught)


def test_t_refuses_scores_whose_variance_underflows():
    """Three different scores near 1e-170. Their squared deviations fall
    below the smallest float, so the standard deviation came out as exactly
    0 and the t interval had width zero around a mean that varies."""
    xs = [1e-170, 2e-170, 3e-170]
    assert np.std(xs, ddof=1) == 0.0, "the fixture must underflow"
    with pytest.raises(ValueError) as refused:
        score_ci(xs, method="t")
    assert str(refused.value).startswith("scores must vary by enough")
    assert not isinstance(refused.value, InsufficientDataError)
    # The bootstrap never squares, so it still gives a real interval.
    boot = score_ci(xs, method="bootstrap", seed=0)
    assert boot.ci_low < boot.ci_high


def test_large_scores_that_do_not_overflow_still_compute():
    """No size limit is imposed beyond overflow itself."""
    r = score_ci([1e300, 2e300, 3e300, 4e300], method="bootstrap", seed=0)
    assert math.isfinite(r.ci_low) and math.isfinite(r.ci_high)
    assert r.estimate == pytest.approx(2.5e300)


# The summary when a bound is not finite. score_ci never returns one now, but
# a ScoreCI can still be built by hand or by other code.

@pytest.mark.parametrize(
    "low, high",
    [(float("nan"), float("nan")), (float("-inf"), float("inf")), (0.2, float("nan"))],
    ids=["nan", "infinite", "one-bound"],
)
@pytest.mark.parametrize("binary", [True, False])
def test_summary_says_there_is_no_interval_instead_of_printing_nan(low, high, binary):
    from evalaudit import ScoreCI

    r = ScoreCI(
        estimate=0.5, ci_low=low, ci_high=high, n=40, method="bootstrap",
        binary=binary,
    )
    text = r.summary()
    assert "no interval" in text
    assert "nan" not in text.lower()
    assert "inf" not in text.lower()
    assert r.has_interval is False


def test_summary_with_no_estimate_says_so():
    from evalaudit import ScoreCI

    r = ScoreCI(
        estimate=float("nan"), ci_low=float("nan"), ci_high=float("nan"),
        n=3, method="bootstrap", binary=False,
    )
    text = r.summary()
    assert "nan" not in text.lower()
    assert text.startswith("No score could be computed (n=3).")


def test_has_interval_on_an_ordinary_result():
    assert score_ci([1, 0, 1, 1]).has_interval is True


# EA-026. n_boot is checked at the top, whatever the method.

@pytest.mark.parametrize(
    "n_boot, clause",
    [
        (0, "n_boot must be at least 1, got 0"),
        (-1, "n_boot must be at least 1, got -1"),
        (True, "n_boot must be a whole number, got True"),
        (1.5, "n_boot must be a whole number, got 1.5"),
        ("100", "n_boot must be a whole number, got '100'"),
    ],
    ids=["zero", "negative", "bool", "float", "string"],
)
@pytest.mark.parametrize("method", ["bootstrap", "auto", "wilson"])
def test_n_boot_is_validated(n_boot, clause, method):
    """n_boot=0 used to raise a bare IndexError and -1 a numpy 'negative
    dimensions' error. The check runs for every method, so a bad value is
    caught even where it would not be used."""
    scores = [1, 0, 1, 1] if method == "wilson" else [0.2, 0.5, 0.9]
    with pytest.raises(ValueError, match=re.escape(clause)):
        score_ci(scores, method=method, n_boot=n_boot, seed=0)


def test_numpy_integer_n_boot_is_accepted():
    a = score_ci([0.2, 0.5, 0.9], method="bootstrap", n_boot=np.int64(500), seed=0)
    b = score_ci([0.2, 0.5, 0.9], method="bootstrap", n_boot=500, seed=0)
    assert (a.ci_low, a.ci_high) == (b.ci_low, b.ci_high)


# EA-029. The caller's data are never written to.

@pytest.mark.parametrize("method", ["auto", "wilson", "bootstrap", "t"])
def test_does_not_mutate_the_callers_array_or_series(method):
    data = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0] if method == "wilson" else [0.2, 0.9, 0.4, 0.7]
    arr = np.array(data)
    arr.setflags(write=False)  # any write raises
    series = pd.Series(data, index=list(range(10, 10 + len(data))))
    before = series.copy(deep=True)
    score_ci(arr, method=method, seed=0)
    score_ci(series, method=method, seed=0)
    assert np.array_equal(arr, np.array(data))
    pd.testing.assert_series_equal(series, before)


# EA-025. The docstring states the missing-data rule.

def test_docstring_states_the_missing_data_rule():
    doc = " ".join(score_ci.__doc__.split())
    assert "Missing values" in doc
    assert "Nothing is dropped" in doc
    assert "Booleans count as 0 and 1" in doc


# --------------------------------------------------------------------------
# 0.7.0 wave 2. The bootstrap's representation tolerance.
#
# Scores that are equal in decimal can differ in the last bits of their
# binary floats. That difference is rounding, and a bootstrap on it is still
# a point mass in every digit that means anything. The minimum treats a
# spread of at most 4 units in the last place (ulps) of the largest score as
# no spread. The fixtures below count ulps by stepping np.nextafter or check
# decimal equality with the decimal module, never by asking score_ci.
# --------------------------------------------------------------------------

from decimal import Decimal  # noqa: E402


def stepped(base, k):
    """``base`` moved k floats away from zero, one np.nextafter at a time."""
    value = base
    for _ in range(k):
        value = np.nextafter(value, math.copysign(math.inf, base))
    return float(value)


@pytest.mark.parametrize("method", ["bootstrap", "auto"])
def test_bootstrap_refuses_scores_that_differ_only_by_rounding(method):
    """0.3 - 0.2 and 0.2 - 0.1 are both 0.1 in decimal. As floats they land
    on 0.09999999999999998 and 0.1. The exact-equality check passed them, so
    the bootstrap returned 0.100 to 0.100 with bounds a few ulps apart."""
    scores = [0.3 - 0.2, 0.1, 0.2 - 0.1, 0.1, 0.3 - 0.2]
    assert len(set(scores)) == 2, "the fixture must differ as floats"
    assert Decimal("0.3") - Decimal("0.2") == Decimal("0.1")
    assert Decimal("0.2") - Decimal("0.1") == Decimal("0.1")
    with no_runtime_warnings(), pytest.raises(InsufficientDataError) as refused:
        score_ci(scores, method=method, seed=0)
    message = str(refused.value)
    assert message.startswith("scores must vary for a bootstrap interval")
    assert "got 5 scores that differ only by floating-point rounding" in message
    assert "sampling error" in message


@pytest.mark.parametrize("base", [0.75, -0.75, 12.5], ids=["positive", "negative", "larger"])
def test_rounding_tolerance_is_four_ulps_of_the_largest_score(base):
    """The rule is spread <= 4 ulps of the largest |score|. Four ulps is
    refused and five computes. Every stepped value stays in the binade of
    ``base``, so one ulp is the same size across the fixture."""
    four = [base, stepped(base, 4), base, stepped(base, 2)]
    five = [base, stepped(base, 5), base, stepped(base, 2)]
    with pytest.raises(InsufficientDataError) as refused:
        score_ci(four, method="bootstrap", seed=0)
    assert "floating-point rounding" in str(refused.value)
    r = score_ci(five, method="bootstrap", seed=0)
    low, high = sorted([base, stepped(base, 5)])
    assert low <= r.ci_low <= r.ci_high <= high
    assert r.ci_low < r.ci_high


def reference_bootstrap_mean(x, confidence, n_boot, seed):
    """The percentile bootstrap of a mean, one resample at a time, with each
    sum taken by math.fsum so it is correctly rounded."""
    x = np.asarray(x, dtype=float)
    idx = np.random.default_rng(seed).integers(0, x.size, size=(n_boot, x.size))
    means = np.array([math.fsum(x[row]) / x.size for row in idx])
    tail = 100 * (1 - confidence) / 2
    return float(np.percentile(means, tail)), float(np.percentile(means, 100 - tail))


def test_a_real_spread_of_1e_12_near_one_still_computes():
    """1e-12 on values near 1 is about 4500 ulps. That is spread in the data,
    far past rounding, so the tolerance must leave it alone."""
    xs = [1.0, 1.0 + 1e-12, 1.0, 1.0 + 3e-12, 1.0 + 2e-12, 1.0]
    assert (max(xs) - min(xs)) / np.spacing(1.0) > 4000
    r = score_ci(xs, method="bootstrap", n_boot=2000, seed=7)
    assert min(xs) <= r.ci_low < r.ci_high <= max(xs)


def test_a_dyadic_spread_near_one_matches_the_reference_exactly():
    """Steps of 2**-40 (about 9.1e-13, or 4096 ulps of 1) are exact in
    binary, and so is every sum of six of them. Each resample mean is then
    one correctly rounded division in both the package and the reference,
    so the bounds agree to the last bit."""
    step = 2.0 ** -40
    xs = [1.0, 1.0 + step, 1.0, 1.0 + 3 * step, 1.0 + 2 * step, 1.0]
    r = score_ci(xs, method="bootstrap", n_boot=2000, seed=7)
    assert (r.ci_low, r.ci_high) == reference_bootstrap_mean(xs, 0.95, 2000, 7)
    assert r.ci_low < r.ci_high


def test_scores_that_are_exactly_equal_keep_the_old_message():
    """The rounding clause is only for scores that differ as floats. Equal
    scores keep the message tests and callers already match on."""
    with pytest.raises(InsufficientDataError) as refused:
        score_ci([0.1] * 4, method="bootstrap", seed=0)
    message = str(refused.value)
    assert "got 4 scores that are all 0.1." in message
    assert "rounding" not in message


# 0.7.0 wave 2. The shared n_boot check says what to do. The first sentence
# of each message is unchanged, since tests across the suite match on it.

N_BOOT_MESSAGES = [
    (0, False, "n_boot must be at least 1, got 0. Pass a resample count such as 1000"),
    (-3, False, "n_boot must be at least 1, got -3. Pass a resample count such as 1000"),
    (2.5, False, "n_boot must be a whole number, got 2.5. Pass the resample count "
                 "as an int, such as 1000"),
    (True, True, "n_boot must be a whole number, got True. Pass the resample count "
                 "as an int, such as 1000"),
    ("100", False, "n_boot must be a whole number, got '100'. Pass the resample "
                   "count as an int, such as 1000"),
    (-1, True, "n_boot must be 0 for no interval or a positive whole number, got "
               "-1. Pass 0 to skip the interval, or a resample count such as 1000"),
]


@pytest.mark.parametrize("n_boot, allow_zero, message", N_BOOT_MESSAGES)
def test_n_boot_refusals_say_what_to_do(n_boot, allow_zero, message):
    from evalaudit._types import _check_n_boot

    with pytest.raises(ValueError) as refused:
        _check_n_boot(n_boot, allow_zero=allow_zero)
    assert str(refused.value) == message


def test_a_public_call_carries_the_whole_n_boot_message():
    with pytest.raises(ValueError) as refused:
        score_ci([0.2, 0.5, 0.9], n_boot=0)
    assert str(refused.value) == (
        "n_boot must be at least 1, got 0. Pass a resample count such as 1000"
    )


# --------------------------------------------------------------------------
# Wave 3 item 6. The t interval reads rounding the way the bootstrap does.
#
# The bootstrap minimum treats a spread of at most 4 ulps of the largest
# score as no spread. The t refusal tested exact equality, so 0.3 - 0.2 and
# 0.1 gave a t interval a few ulps wide around 0.1.
# --------------------------------------------------------------------------

_DECIMAL_TENTHS = [0.3 - 0.2, 0.1, 0.2 - 0.1, 0.1, 0.3 - 0.2]


def test_t_refuses_scores_that_differ_only_by_rounding():
    assert len(set(_DECIMAL_TENTHS)) == 2
    with no_runtime_warnings(), pytest.raises(InsufficientDataError) as refused:
        score_ci(_DECIMAL_TENTHS, method="t")
    message = str(refused.value)
    assert message.startswith("the t method needs scores that vary")
    assert "got 5 scores that differ only by floating-point rounding" in message
    assert "width zero" in message


@pytest.mark.parametrize("base", [0.75, -0.75, 12.5],
                         ids=["positive", "negative", "larger"])
def test_t_draws_the_rounding_line_where_the_bootstrap_does(base):
    four = [base, stepped(base, 4), base, stepped(base, 2)]
    five = [base, stepped(base, 5), base, stepped(base, 2)]
    for method in ("t", "bootstrap"):
        with pytest.raises(InsufficientDataError):
            score_ci(four, method=method, seed=0)
        r = score_ci(five, method=method, seed=0)
        assert r.ci_low < r.ci_high


def test_t_still_computes_on_a_real_spread_of_1e_12():
    """About 4500 ulps of 1. The interval matches scipy's."""
    xs = [1.0, 1.0 + 1e-12, 1.0, 1.0 + 3e-12, 1.0 + 2e-12, 1.0]
    r = score_ci(xs, method="t")
    lo, hi = scipy_t_interval(xs, 0.95)
    assert r.ci_low < r.ci_high
    assert r.ci_low == pytest.approx(lo, abs=1e-15)
    assert r.ci_high == pytest.approx(hi, abs=1e-15)


def test_t_on_exactly_equal_scores_keeps_its_message():
    """Guard. Exactly equal scores keep the 0.6.0 wording."""
    with pytest.raises(InsufficientDataError) as refused:
        score_ci([3.0] * 10, method="t")
    assert str(refused.value).startswith(
        "the t method needs scores that vary, and all 10 of these are 3."
    )


def test_t_and_bootstrap_agree_on_the_decimal_shift_differences():
    """The differences of a = [0.1, 0.2, 0.3, 0.7, 0.9, 1.3] and
    b = round(a - 0.1, 10) are all 0.1 in decimal. As floats they spread by
    about 8 ulps of 0.1, from rounding in operands as large as 1.3.
    score_ci sees only the differences, so under the one rule both methods
    read that spread the same way. compare_paired sees a and b and refuses
    it (test_compare.py)."""
    a = [0.1, 0.2, 0.3, 0.7, 0.9, 1.3]
    b = [round(x - 0.1, 10) for x in a]
    d = list(np.subtract(a, b))
    assert all(Decimal(repr(x)) - Decimal(repr(y)) == Decimal("0.1")
               for x, y in zip(a, b))
    outcomes = []
    for method in ("t", "bootstrap"):
        try:
            score_ci(d, method=method, seed=0)
            outcomes.append("computed")
        except InsufficientDataError:
            outcomes.append("refused")
    assert outcomes[0] == outcomes[1]


# --------------------------------------------------------------------------
# 0.7.0. Wilson bounds at all passes and all fails are exactly 1 and 0
# (API-4). At p = 1 the upper bound is (1 + z^2/n) / (1 + z^2/n), and at
# p = 0 the lower bound is (z^2/2n - z^2/2n) / (1 + z^2/n). The float
# arithmetic left 0.9999999999999999 and 2.8e-17, which the summary printed
# with every digit.
# --------------------------------------------------------------------------

def _wilson_by_hand(k, n, z):
    p = k / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - margin) / (1 + z * z / n), (centre + margin) / (1 + z * z / n)


@pytest.mark.parametrize("n", list(range(1, 201)))
def test_wilson_bounds_at_all_passes_and_all_fails_are_exact(n):
    z = stats.norm.ppf(0.975)
    all_pass = score_ci([1] * n)
    all_fail = score_ci([0] * n)
    assert all_pass.ci_high == 1.0
    assert all_fail.ci_low == 0.0
    # The other bound is the formula's.
    assert all_pass.ci_low == pytest.approx(_wilson_by_hand(n, n, z)[0], abs=1e-12)
    assert all_fail.ci_high == pytest.approx(_wilson_by_hand(0, n, z)[1], abs=1e-12)


def test_wilson_summaries_at_the_ends_print_the_ends():
    assert score_ci([1] * 10).summary().startswith(
        "100.0% pass rate (95% CI: 72.2% to 100.0%, n=10)."
    )
    assert score_ci([0] * 7).summary().startswith(
        "0.0% pass rate (95% CI: 0.0% to 35.4%, n=7)."
    )


def test_position_bias_consistency_at_the_end_prints_the_end():
    """position_bias takes its consistency interval from the same Wilson
    function."""
    from evalaudit import position_bias

    frame = pd.DataFrame({
        "pair_id": np.repeat(np.arange(10), 2),
        "option_a": ["x", "y"] * 10,
        "option_b": ["y", "x"] * 10,
        "winner": ["x"] * 20,
    })
    text = position_bias(frame).summary()
    assert "(95% CI: 72.2% to 100.0%)" in text
    assert "99.99" not in text


def test_wilson_docstring_no_longer_credits_the_clip():
    from evalaudit.scores import _wilson

    assert "the clip catches the rounding" not in " ".join(_wilson.__doc__.split())


# --------------------------------------------------------------------------
# 0.7.0. Large evals with the default n_boot (INP-09). Below the draw
# budget the bootstrap is the 0.6.0 single draw, bit for bit. Above it the
# rows come in blocks from the same generator, which numpy draws in the
# same order, so the means are the same too.
# --------------------------------------------------------------------------

import evalaudit.scores as scores_module  # noqa: E402


def _single_draw_score(x, n_boot, seed, confidence=0.95):
    """The 0.6.0 score bootstrap, written out here."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    alpha = 1 - confidence
    return (
        float(np.percentile(means, 100 * alpha / 2)),
        float(np.percentile(means, 100 * (1 - alpha / 2))),
    )


@pytest.mark.parametrize("n, n_boot, seed", [(20, 1000, 0), (75, 10000, 4), (300, 333, 9)])
def test_score_bootstrap_is_bit_identical_to_the_single_draw(n, n_boot, seed):
    x = np.random.default_rng(n).normal(0.6, 0.2, n)
    r = score_ci(x, method="bootstrap", n_boot=n_boot, seed=seed)
    assert (r.ci_low, r.ci_high) == _single_draw_score(x, n_boot, seed)


def test_score_bootstrap_in_blocks_matches_the_single_draw(monkeypatch):
    monkeypatch.setattr(scores_module, "_DRAW_BUDGET", 500)
    x = np.random.default_rng(2).normal(0.6, 0.2, 40)
    r = score_ci(x, method="bootstrap", n_boot=2001, seed=6)
    assert (r.ci_low, r.ci_high) == _single_draw_score(x, 2001, 6)


def test_a_large_eval_gets_a_score_interval():
    x = np.random.default_rng(0).random(1_000_000)
    r = score_ci(x, n_boot=40, seed=0)
    assert r.n == 1_000_000 and r.has_interval
    assert r.ci_low < 0.5 < r.ci_high


# --------------------------------------------------------------------------
# 0.7.0. Masked arrays (INP-18). A masked entry is numpy's marker for a
# missing value, and it is refused by position like NaN.
# --------------------------------------------------------------------------

def test_a_masked_score_is_refused_as_missing():
    with pytest.raises(ValueError) as refused:
        score_ci(np.ma.array([1, 0, 1], mask=[False, True, False]))
    assert str(refused.value).startswith(
        "scores must be finite numbers, got 1 missing or infinite value, at "
        "position 1."
    )


def test_masked_entries_are_missing_whatever_they_hold():
    """The values under a mask are never read, a string included."""
    masked = np.ma.array(np.array([0.2, "x", 0.4], dtype=object),
                         mask=[False, True, False])
    with pytest.raises(ValueError, match="at position 1"):
        score_ci(masked)


def test_a_masked_array_with_nothing_masked_reads_as_its_values():
    values = [0.2, 0.5, 0.9, 0.4]
    assert score_ci(np.ma.array(values), seed=0) == score_ci(values, seed=0)
    assert score_ci(np.ma.array(values, mask=False), seed=0) == score_ci(values, seed=0)


def test_masked_scores_are_refused_by_audit_too():
    from evalaudit import audit

    with pytest.raises(ValueError, match="scores for new must be finite"):
        audit(scores={"new": np.ma.array([1, 0, 1], mask=[False, True, False]),
                      "old": [1, 1, 0]})


# --------------------------------------------------------------------------
# 0.7.0. Arguments refused in words (INP-10, INP-19)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("confidence", ["0.95", b"0.95", None, [0.95]])
def test_a_confidence_that_is_not_a_number_is_refused_in_words(confidence):
    with pytest.raises(ValueError) as refused:
        score_ci([1, 0, 1], confidence=confidence)
    message = str(refused.value)
    assert message.startswith(f"confidence must be in (0, 1), got {confidence!r}")
    assert "a number" in message


def test_a_float32_confidence_prints_the_level_it_was_written_as():
    r = score_ci([1, 0, 1, 1], confidence=np.float32(0.95))
    assert r.confidence == 0.95
    assert r.summary().startswith("75.0% pass rate (95% CI:")
    assert score_ci([1, 0, 1, 1], confidence=np.float16(0.9)).confidence == 0.9


@pytest.mark.parametrize("seed", [-1, 1.5, True, "1"])
@pytest.mark.parametrize("method", ["wilson", "bootstrap"])
def test_a_seed_that_is_not_a_whole_number_is_refused_in_words(seed, method):
    scores = [1, 0, 1, 1] if method == "wilson" else [0.2, 0.5, 0.9, 0.4]
    with pytest.raises(ValueError) as refused:
        score_ci(scores, method=method, seed=seed)
    assert str(refused.value).startswith(
        f"seed must be None or a non-negative whole number, got {seed!r}"
    )


def test_an_integer_too_large_for_a_float_is_refused_by_position():
    with pytest.raises(ValueError) as refused:
        score_ci([0, 10**400])
    message = str(refused.value)
    assert message.startswith("scores must be small enough to compute with")
    assert "at position 1" in message
    with pytest.raises(ValueError, match="at position 0"):
        score_ci(np.array([10**400, 0, 1], dtype=object))


# --------------------------------------------------------------------------
# 0.7.0, second review. A bootstrap score interval carries its resample
# count, and its summary says when the tails hold less than one resample,
# as the agreement, judge and Bradley-Terry summaries do. The floor is
# 2 / (1 - confidence) rounded up, 40 at 95% and 20 at 90%.
# --------------------------------------------------------------------------

_SPREAD = np.array([.62, .40, .75, .55, .30, .80, .45, .66, .52, .71])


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


def test_the_resample_floor_is_40_at_95_and_20_at_90():
    tail = {c: (1 - Decimal(repr(c))) / 2 for c in (0.95, 0.9)}
    assert [math.ceil(1 / tail[c]) for c in (0.95, 0.9)] == [40, 20]


@pytest.mark.parametrize("n_boot", [1, 2, 39])
def test_a_thin_score_bootstrap_says_its_tails_hold_less_than_one_resample(n_boot):
    r = score_ci(_SPREAD, n_boot=n_boot, seed=0)
    assert r.n_boot == n_boot
    text = r.summary()
    head = text.split(" n=10).", 1)[0] + " n=10)."
    # The sentence follows the interval, before anything else is said.
    assert text.startswith(head + _tail_sentence(n_boot, 40) + " The interval spans")


def test_a_thin_score_bootstrap_at_90_percent_names_its_own_floor():
    r = score_ci(_SPREAD, n_boot=19, seed=0, confidence=0.9)
    assert _tail_sentence(19, 20, "90%") in r.summary()
    enough = score_ci(_SPREAD, n_boot=20, seed=0, confidence=0.9)
    assert "fewer than one in each tail" not in enough.summary()


def test_enough_resamples_add_no_tail_sentence_to_a_score():
    r = score_ci(_SPREAD, n_boot=40, seed=0)
    assert r.n_boot == 40
    assert "fewer than one in each tail" not in r.summary()


def test_score_methods_that_do_not_resample_carry_no_resample_count():
    assert score_ci([1, 0, 1, 1, 0], n_boot=2).n_boot is None
    t = score_ci(_SPREAD, method="t", n_boot=2)
    assert t.n_boot is None
    assert "resample" not in t.summary()


def test_a_score_built_by_position_still_works():
    """n_boot is the last field, so a ScoreCI built the 0.6.0 way runs."""
    from evalaudit import ScoreCI

    r = ScoreCI(0.5, 0.4, 0.6, 50, "bootstrap", False, 0.95)
    assert r.n_boot is None
    assert "resample" not in r.summary()


def test_a_score_with_no_interval_says_nothing_about_its_tails():
    from evalaudit import ScoreCI

    r = ScoreCI(0.5, float("nan"), 0.6, 50, "bootstrap", False, 0.95, 2)
    assert "fewer than one in each tail" not in r.summary()


# --------------------------------------------------------------------------
# 0.7.0. The refusal for an iterator names its type with the article the
# name takes. It printed "got a enumerate", "got a islice" and "got a
# accumulate".
# --------------------------------------------------------------------------

import itertools  # noqa: E402


@pytest.mark.parametrize("make, named", [
    (lambda: enumerate([1, 0, 1, 1]), "an enumerate"),
    (lambda: itertools.islice([1, 0, 1, 1], 4), "an islice"),
    (lambda: itertools.accumulate([1, 0, 1, 1]), "an accumulate"),
    (lambda: (x for x in [1, 0, 1, 1]), "a generator"),
    (lambda: map(int, "1011"), "a map"),
    (lambda: zip([1, 0, 1, 1]), "a zip"),
    (lambda: iter([1, 0, 1, 1]), "a list_iterator"),
], ids=["enumerate", "islice", "accumulate", "generator", "map", "zip",
        "list_iterator"])
def test_an_iterator_is_named_with_the_article_its_type_takes(make, named):
    from evalaudit import compare_independent, compare_paired

    tail = (
        f"must be a list, tuple, 1-D array or pandas Series, one score per "
        f"item, got {named}. Read it into a list first, for example with "
        f"list()"
    )
    other = [0, 0, 1, 0]
    for call, name in [
        (lambda: score_ci(make()), "scores"),
        (lambda: compare_paired(make(), other), "a"),
        (lambda: compare_independent(other, make()), "b"),
    ]:
        with pytest.raises(ValueError) as refused:
            call()
        assert str(refused.value) == f"{name} {tail}"


# --------------------------------------------------------------------------
# 0.7.0. numpy's n-dimensional names open with "nd", said "en-dee", so they
# take "an". The refusal printed "got a ndenumerate".
# --------------------------------------------------------------------------

@pytest.mark.parametrize("make, named", [
    (lambda: np.ndenumerate(np.array([1, 0, 1, 1])), "an ndenumerate"),
    (lambda: np.ndindex(4), "an ndindex"),
], ids=["ndenumerate", "ndindex"])
def test_numpy_iterators_take_the_article_their_names_are_said_with(
    make, named
):
    with pytest.raises(ValueError) as refused:
        score_ci(make())
    assert str(refused.value) == (
        f"scores must be a list, tuple, 1-D array or pandas Series, one score "
        f"per item, got {named}. Read it into a list first, for example with "
        f"list()"
    )


# --------------------------------------------------------------------------
# 0.7.0. A pandas Index given as scores holds the scores themselves, which
# say nothing about which item sits where, so it pairs by position as a
# list does. Read as an index, the scores 0 and 1 would sit at other
# positions than a default index puts them, and the call would be refused.
# --------------------------------------------------------------------------

def test_scores_given_as_a_pandas_index_pair_by_position_as_a_list_does():
    import pandas as pd

    from evalaudit import compare_paired

    a = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 1]
    b = [0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0]
    by_list = compare_paired(a, b, seed=0).summary()
    assert compare_paired(pd.Index(a), pd.Series(b), seed=0).summary() == by_list
    assert compare_paired(pd.Series(a), pd.Index(b), seed=0).summary() == by_list


# --------------------------------------------------------------------------
# 0.7.0. A score that is itself an array is named with the article its type
# takes. The refusal printed "a nested sequence at position 0, a ndarray of
# length 2".
# --------------------------------------------------------------------------

@pytest.mark.parametrize("inner, named", [
    (np.array([1, 0]), "an ndarray of length 2"),
    (np.ma.array([1, 0, 1]), "a MaskedArray of length 3"),
    ([1, 0], "a list of length 2"),
    ((1, 0), "a tuple of length 2"),
], ids=["ndarray", "MaskedArray", "list", "tuple"])
def test_a_score_that_is_a_sequence_is_named_with_its_article(inner, named):
    from evalaudit import compare_independent, compare_paired

    tail = (
        f"must be one-dimensional, one score per item, got a nested sequence "
        f"at position 0, {named}. Reduce each item to one score before the "
        f"call"
    )
    rest = [0, 1, 1, 0, 1, 1, 0, 1, 1]
    for call, name in [
        (lambda: score_ci([inner] + rest), "scores"),
        (lambda: compare_paired([inner] + rest, rest + [1]), "a"),
        (lambda: compare_independent(rest + [1], [inner] + rest), "b"),
    ]:
        with pytest.raises(ValueError) as refused:
            call()
        assert str(refused.value) == f"{name} {tail}"


# --------------------------------------------------------------------------
# 0.7.0. A score held in a 0-d array is read as the value it holds, as a
# label is. A 0-d object or string array raised "TypeError: len() of
# unsized object". 0.6.0 read np.array(1, dtype=object) as 1 and the string
# array np.array("1") as the number 1. A masked one was read as NaN with
# numpy's "UserWarning: Warning: converting a masked element to nan.".
# --------------------------------------------------------------------------

def _held(value, masked=False):
    """value in a 0-d array of the dtype numpy picks, or object."""
    if masked:
        return np.ma.array(value, mask=True)
    held = np.empty((), dtype=object)
    held[()] = value
    return held


REST = [0, 1, 1, 0, 1, 1, 0, 1, 1]


@pytest.mark.parametrize("held", [
    _held(1), np.array(1), np.array(1.0), np.ma.array(1.0),
    _held(np.float64(1.0)), _held(np.array(1)),
], ids=["object holding 1", "int", "float", "masked, nothing masked",
        "object holding a float64", "object holding a 0-d array"])
def test_a_score_held_in_a_0d_array_reads_as_the_value_it_holds(held):
    from evalaudit import compare_paired

    assert (
        score_ci([held] + REST, seed=0).summary()
        == score_ci([1] + REST, seed=0).summary()
    )
    assert (
        compare_paired([held] + REST, REST + [0], seed=0).summary()
        == compare_paired([1] + REST, REST + [0], seed=0).summary()
    )


@pytest.mark.parametrize("held", [
    _held(None), _held(float("nan")), np.ma.array(1.0, mask=True),
], ids=["object holding None", "object holding nan", "masked"])
def test_a_missing_score_held_in_a_0d_array_is_refused_with_no_warning(held):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError) as refused:
            score_ci(REST + [held], seed=0)
    assert str(refused.value) == (
        "scores must be finite numbers, got 1 missing or infinite value, at "
        "position 9. Drop or fill that item before computing an interval"
    )
    assert [str(w.message) for w in caught] == []


@pytest.mark.parametrize("held", [np.array("1"), _held("1")],
                         ids=["string array", "object holding a string"])
def test_a_string_held_in_a_0d_array_is_refused_as_a_string(held):
    with pytest.raises(ValueError) as refused:
        score_ci(REST + [held], seed=0)
    assert str(refused.value) == (
        "scores must be numbers, got the string '1' at position 9. Strings "
        "are never read as scores, '1' included, so convert the column to "
        "numbers first, for example with pd.to_numeric, and check that each "
        "label meant what you think"
    )


def test_an_object_array_that_holds_itself_is_refused_in_words():
    held = np.empty((), dtype=object)
    held[()] = held
    with pytest.raises(ValueError) as refused:
        score_ci(REST + [held], seed=0)
    assert str(refused.value) == (
        "scores must be numbers, got a value of type ndarray at position 9. "
        "Pass one real number per item"
    )


def test_two_object_arrays_that_hold_each_other_are_refused_in_words():
    first = np.empty((), dtype=object)
    second = np.empty((), dtype=object)
    first[()] = second
    second[()] = first
    with pytest.raises(ValueError) as refused:
        score_ci(REST + [first], seed=0)
    assert str(refused.value) == (
        "scores must be numbers, got a value of type ndarray at position 9. "
        "Pass one real number per item"
    )


@pytest.mark.parametrize("confidence, shown", [(0.8, "an 80%"), (0.9, "a 90%")])
def test_the_thin_tail_sentence_takes_the_right_article(confidence, shown):
    text = score_ci(
        [1, 0, 1, 1, 0, 1, 0, 1, 1, 1] * 3, confidence=confidence, n_boot=4,
        seed=0, method="bootstrap",
    ).summary()
    assert f"each tail of {shown} interval" in text
    assert f"do not estimate {shown} interval" in text


# --------------------------------------------------------------------------
# 0.7.0. A mean, or a resampled mean, that is zero up to rounding is zero.
# Scores that run either side of zero, in tenths, gave a mean such as
# 0.0000000000000000139 and a bound like it.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("divide_by", [10, 7, 3])
@pytest.mark.parametrize("n_boot", [21, 500])
def test_score_ci_puts_zero_where_whole_numbers_put_it(divide_by, n_boot):
    """Sums of small whole numbers are exact, so the whole-number scores say
    which means and bounds are zero."""
    seen = 0
    for seed in range(200):
        whole_scores = np.random.default_rng(seed).integers(-3, 4, 9)
        if np.ptp(whole_scores) == 0 or set(whole_scores) <= {0, 1}:
            continue
        whole = score_ci(whole_scores, method="bootstrap", n_boot=n_boot, seed=seed)
        scaled = score_ci(whole_scores / divide_by, method="bootstrap",
                          n_boot=n_boot, seed=seed)
        for name in ("estimate", "ci_low", "ci_high"):
            small, big = getattr(scaled, name), getattr(whole, name)
            assert np.sign(small) == np.sign(big), (seed, name)
            assert small == pytest.approx(big / divide_by, rel=1e-9, abs=1e-12)
            seen += big == 0
    assert seen > 10


@pytest.mark.parametrize("method", ["bootstrap", "t"])
def test_a_mean_that_cancels_prints_as_zero(method):
    xs = np.array([3, -1, -2, 7, -7, 4, -4, 6, -6]) / 10
    r = score_ci(xs, method=method, n_boot=500, seed=0)
    assert r.estimate == 0.0
    assert r.summary().startswith("Mean score 0.000 (")


def test_a_real_mean_of_1e_12_is_kept():
    """Scores near 1 and -1 whose mean is 1e-12, thousands of ulps of 1."""
    xs = np.array([1.0 + 4e-12, -1.0, 1.0, -1.0])
    r = score_ci(xs, n_boot=500, seed=0)
    assert r.estimate == pytest.approx(1e-12, rel=1e-3)


# --------------------------------------------------------------------------
# 0.7.0. A bootstrap interval on few scores runs too narrow. The summary
# says so below 20 scores, and the docstring gives the measured coverage
# from examples/small_sample_bootstrap_study.py.
# --------------------------------------------------------------------------

import collections  # noqa: E402

from evalaudit import ScoreCI  # noqa: E402

_WEAK = "this estimate is weak regardless of the point value."


def _narrow(conf="95%", what="mean"):
    return (
        f" A bootstrap interval on fewer than 20 scores tends to run too "
        f"narrow, so it misses the true {what} more often than its {conf} "
        f"level says."
    )


@pytest.mark.parametrize("n, says_so", [(2, True), (6, True), (19, True),
                                        (20, False), (29, False), (40, False)])
def test_the_summary_says_a_small_bootstrap_interval_runs_narrow(n, says_so):
    xs = np.random.default_rng(n).normal(3, 1, n)
    text = score_ci(xs, n_boot=500, seed=0).summary()
    assert (_narrow() in text) is says_so
    assert text.count("too narrow") == int(says_so)
    # The caution on the estimate is still there, and comes first.
    assert (f"With only {n} observations {_WEAK}" in text) is (n < 30)
    if says_so:
        assert text.endswith(_WEAK + _narrow())


def test_the_narrow_sentence_names_the_level_and_the_pass_rate():
    xs = [1, 0, 1, 1, 0, 1, 1, 0]
    text = score_ci(xs, method="bootstrap", confidence=0.9, n_boot=500,
                    seed=0).summary()
    assert text.endswith(_narrow("90%", "pass rate"))


def test_only_the_bootstrap_interval_is_called_narrow():
    """Wilson holds its level near enough at these sizes, and the t interval
    holds it exactly on normal scores."""
    assert "narrow" not in score_ci([1, 0, 1, 1, 0]).summary()
    assert "narrow" not in score_ci([3.1, 3.9, 2.0], method="t").summary()
    undefined = ScoreCI(0.5, float("nan"), 0.6, 5, "bootstrap", False)
    assert "narrow" not in undefined.summary()


_COVERAGE_ROW = re.compile(
    r"^\s*(normal|exponential)\s+(\d+)\s+\|\s+(\d+)\s+([\d.]+)%", re.MULTILINE
)


def _recorded_coverage():
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[1] / "examples"
        / "small_sample_bootstrap_study.py"
    )
    rows = {}
    for shape, n, covered, rate in _COVERAGE_ROW.findall(
        path.read_text(encoding="utf-8")
    ):
        assert f"{int(covered) / 4000:.1%}" == f"{rate}%"
        rows[shape, int(n)] = (int(covered), f"{rate}%")
    return rows


def test_the_docstring_gives_the_recorded_coverage_at_small_n():
    rows = _recorded_coverage()
    sizes = (2, 3, 4, 5, 6, 10, 20, 50)
    assert set(rows) == {(s, n) for s in ("normal", "exponential") for n in sizes}
    doc = " ".join(score_ci.__doc__.split())
    assert "examples/small_sample_bootstrap_study.py" in doc
    for key, (_, rate) in rows.items():
        assert rate in doc, key


@pytest.mark.parametrize("shape, n, exact", [
    ("normal", 2, 1 / 2),
    ("normal", 3, 1 - 2 / 8),
    ("exponential", 2, 2 * math.exp(-1) * (1 - math.exp(-1))),
    ("exponential", 3, 1 - (1 - math.exp(-1)) ** 3 - math.exp(-3)),
])
def test_the_recorded_coverage_matches_the_exact_one_at_two_and_three(
    shape, n, exact
):
    """At n of 2 and 3 the chance that a resample is all one score is 1/4
    and 1/27, both above 2.5%. So the bounds are the smallest and largest
    score, and the interval misses the mean only when every score falls on
    one side of it. That chance is arithmetic."""
    covered, _ = _recorded_coverage()[shape, n]
    se = math.sqrt(exact * (1 - exact) / 4000)
    assert abs(covered / 4000 - exact) < 4 * se


@pytest.mark.parametrize("n", [2, 3])
def test_the_interval_on_two_or_three_scores_runs_from_smallest_to_largest(n):
    xs = np.random.default_rng(1).normal(size=n)
    r = score_ci(xs, n_boot=4000, seed=0)
    assert r.ci_low == pytest.approx(xs.min(), abs=1e-12)
    assert r.ci_high == pytest.approx(xs.max(), abs=1e-12)


# --------------------------------------------------------------------------
# 0.7.0. A dict view holds many scores, so it is no "single value". The
# refusal names it and says what list() gives.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("make, kind", [
    (lambda d: d.values(), "dict_values"),
    (lambda d: collections.OrderedDict(d).values(), "odict_values"),
    (lambda d: collections.UserDict(d).values(), "ValuesView"),
], ids=["values", "ordered", "user"])
def test_a_dict_view_is_refused_as_a_dict_view(make, kind):
    from evalaudit import compare_independent, compare_paired

    d = {"q1": 1, "q2": 0, "q3": 1, "q4": 1}
    tail = (
        f"must be a list, tuple, 1-D array or pandas Series, one score per "
        f"item, got a dict view, {kind}. Pass list(...) of it instead. That "
        f"reads it in the dict's own order, so check that this is the item "
        f"order"
    )
    other = [0, 0, 1, 0]
    for call, name in [
        (lambda: score_ci(make(d)), "scores"),
        (lambda: compare_paired(make(d), other), "a"),
        (lambda: compare_independent(other, make(d)), "b"),
    ]:
        with pytest.raises(ValueError) as refused:
            call()
        assert str(refused.value) == f"{name} {tail}"


def test_the_advice_on_a_dict_view_works():
    d = {"q1": 1, "q2": 0, "q3": 1, "q4": 1}
    assert score_ci(list(d.values())) == score_ci([1, 0, 1, 1])


# A keys view holds the dict's keys, and an items view holds (key, score)
# pairs. list(...) of either is no list of scores. Keys that are whole
# numbers were read as scores, and items gave an array of shape (n, 2). The
# refusal points both at the dict's values() instead.
_KEYS_ADVICE = (
    "It holds the dict's keys, such as item ids, and no scores. Pass "
    "list(...) of the dict's values() instead. That reads the scores in the "
    "dict's own order, so check that this is the item order"
)
_ITEMS_ADVICE = (
    "It holds (key, score) pairs, one per item. Pass list(...) of the "
    "dict's values() instead. That reads the scores in the dict's own "
    "order, so check that this is the item order"
)


@pytest.mark.parametrize("make, kind, advice", [
    (lambda d: d.keys(), "dict_keys", _KEYS_ADVICE),
    (lambda d: d.items(), "dict_items", _ITEMS_ADVICE),
    (lambda d: collections.OrderedDict(d).keys(), "odict_keys", _KEYS_ADVICE),
    (lambda d: collections.OrderedDict(d).items(), "odict_items", _ITEMS_ADVICE),
    (lambda d: collections.UserDict(d).keys(), "KeysView", _KEYS_ADVICE),
    (lambda d: collections.UserDict(d).items(), "ItemsView", _ITEMS_ADVICE),
], ids=["keys", "items", "ordered keys", "ordered items", "user keys",
        "user items"])
def test_a_keys_or_items_view_is_pointed_at_the_values(make, kind, advice):
    from evalaudit import audit, compare_independent, compare_paired

    d = {0: 1, 1: 0, 2: 1, 3: 1, 4: 1, 5: 0, 6: 1, 7: 1}
    tail = (
        f"must be a list, tuple, 1-D array or pandas Series, one score per "
        f"item, got a dict view, {kind}. {advice}"
    )
    other = [0, 0, 1, 0, 1, 0, 0, 1]
    for call, name in [
        (lambda: score_ci(make(d)), "scores"),
        (lambda: compare_paired(make(d), other), "a"),
        (lambda: compare_independent(other, make(d)), "b"),
        (lambda: audit(scores={"new": make(d), "old": other}), "scores for new"),
    ]:
        with pytest.raises(ValueError) as refused:
            call()
        assert str(refused.value) == f"{name} {tail}"
    assert score_ci(list(d.values())) == score_ci([1, 0, 1, 1, 1, 0, 1, 1])


# --------------------------------------------------------------------------
# 0.7.0. Scores given as float32 or float16 are read as stored. 0.1 in
# float32 is 0.10000000149 as a float64, so scores that cancel left a mean
# near 1e-9. Storing a number in such a type moves it by at most half a
# unit in the last place of the type, and a whole number is exact. A mean
# is zero when its size is at most the mean of those amounts over the
# scores in it, for the point estimate and for each resample.
# --------------------------------------------------------------------------


def _stored(values):
    """The scores as the float64 numbers they are stored as."""
    return np.asarray(values).astype(float)


def _half_ulps(values):
    """Each narrow score's storage bound, worked out here from the gap to
    the next value of its type away from zero. Half that gap for a score
    that is not a whole number, and zero for a whole number."""
    values = np.asarray(values)
    kind = values.dtype.type
    bounds = []
    for value in values:
        if float(value) == math.floor(float(value)):
            bounds.append(0.0)
            continue
        size = abs(kind(value))
        above = np.nextafter(size, kind(np.inf))
        bounds.append((float(above) - float(size)) / 2)
    return np.array(bounds)


_STORED_AS_FLOAT32 = {
    "float32 array": lambda v: np.asarray(v, dtype=np.float32),
    "float32 Series": lambda v: pd.Series(np.asarray(v, dtype=np.float32)),
    "Float32 Series": lambda v: pd.Series(v, dtype="Float32"),
    "list of float32": lambda v: list(np.asarray(v, dtype=np.float32)),
    "masked float32": lambda v: np.ma.MaskedArray(np.asarray(v, dtype=np.float32)),
}


@pytest.mark.parametrize("store", list(_STORED_AS_FLOAT32))
@pytest.mark.parametrize("divide_by", [10, 5, 4, 7, 3])
@pytest.mark.parametrize("n_boot", [21, 500])
def test_score_ci_in_float32_puts_zero_where_whole_numbers_put_it(
    store, divide_by, n_boot
):
    """The scores of the whole-number test above, stored as float32. A
    resample whose whole points sum to zero sums in float32 to no more
    than the storage bounds of its scores, so it reads as zero. Any other
    resample is at least 1 / 63 from zero, far past them. So zero falls
    where it falls for whole points, for sevenths and thirds as for tenths,
    and the sizes match to 1e-6."""
    seen = 0
    for seed in range(200):
        whole_scores = np.random.default_rng(seed).integers(-3, 4, 9)
        if np.ptp(whole_scores) == 0 or set(whole_scores) <= {0, 1}:
            continue
        whole = score_ci(whole_scores, method="bootstrap", n_boot=n_boot, seed=seed)
        stored = _STORED_AS_FLOAT32[store](whole_scores / divide_by)
        scaled = score_ci(stored, method="bootstrap", n_boot=n_boot, seed=seed)
        for name in ("estimate", "ci_low", "ci_high"):
            small, big = getattr(scaled, name), getattr(whole, name)
            assert np.sign(small) == np.sign(big), (seed, name)
            assert small == pytest.approx(big / divide_by, rel=1e-6, abs=1e-6)
            seen += big == 0
    assert seen > 10


@pytest.mark.parametrize("store", list(_STORED_AS_FLOAT32))
@pytest.mark.parametrize("divide_by", [7, 3])
def test_the_t_interval_on_float32_sevenths_and_thirds_is_zero_where_whole_points_are(
    store, divide_by
):
    """k / 7 and k / 3 are no short decimal, and float32 holds each to
    about 3e-8. The t interval reads the scores as stored. Its centre is
    the mean, which is zero exactly where the whole points' mean is, since
    a mean that is zero in whole points is within the storage bounds. The
    interval is the one scipy gives on the stored values about that
    centre."""
    seen = 0
    for seed in range(200):
        whole_scores = np.random.default_rng(seed).integers(-3, 4, 9)
        if np.ptp(whole_scores) == 0 or set(whole_scores) <= {0, 1}:
            continue
        stored32 = np.asarray(whole_scores / divide_by, dtype=np.float32)
        wide = _stored(stored32)
        centre = 0.0 if whole_scores.sum() == 0 else float(np.mean(wide))
        seen += centre == 0.0
        lo, hi = stats.t.interval(0.95, 8, loc=centre, scale=stats.sem(wide))
        r = score_ci(_STORED_AS_FLOAT32[store](whole_scores / divide_by),
                     method="t")
        assert r.estimate == centre, seed
        assert r.ci_low == pytest.approx(lo, rel=1e-12, abs=1e-15), seed
        assert r.ci_high == pytest.approx(hi, rel=1e-12, abs=1e-15), seed
    assert seen > 5


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("method", ["bootstrap", "t"])
def test_a_mean_that_cancels_in_float32_prints_as_zero(dtype, method):
    xs = np.asarray(np.array([3, -1, -2, 7, -7, 4, -4, 6, -6]) / 10, dtype=dtype)
    assert float(np.sum(xs.astype(float))) != 0.0
    r = score_ci(xs, method=method, n_boot=500, seed=0)
    assert r.estimate == 0.0
    assert r.summary().startswith("Mean score 0.000 (")


# 0.3 - 0.2 and 0.2 - 0.1, worked out in float32, land one float32 ulp apart.
_ONE_TENTH_TWO_WAYS = np.array([
    np.float32(0.3) - np.float32(0.2), np.float32(0.1),
    np.float32(0.2) - np.float32(0.1), np.float32(0.1),
    np.float32(0.3) - np.float32(0.2),
], dtype=np.float32)


@pytest.mark.parametrize("method", ["bootstrap", "auto"])
def test_float32_scores_one_ulp_apart_are_two_scores(method):
    """Two different stored float32 values are two scores, so their spread
    is real. No mean here is near zero, so the result is the one the
    stored values give as float64 numbers."""
    assert len(set(_ONE_TENTH_TWO_WAYS.tolist())) == 2
    assert np.ptp(_ONE_TENTH_TWO_WAYS) == np.spacing(np.float32(0.1))
    r = score_ci(_ONE_TENTH_TWO_WAYS, method=method, n_boot=500, seed=0)
    assert r == score_ci(_stored(_ONE_TENTH_TWO_WAYS), method=method,
                         n_boot=500, seed=0)
    assert r.ci_low < r.ci_high


def test_t_reads_float32_scores_one_ulp_apart_as_two_scores():
    wide = _stored(_ONE_TENTH_TWO_WAYS)
    lo, hi = stats.t.interval(0.95, 4, loc=np.mean(wide), scale=stats.sem(wide))
    r = score_ci(_ONE_TENTH_TWO_WAYS, method="t")
    assert r.estimate == float(
        sum(Fraction(float(v)) for v in _ONE_TENTH_TWO_WAYS) / 5
    )
    assert r.ci_low == pytest.approx(lo, rel=1e-12)
    assert r.ci_high == pytest.approx(hi, rel=1e-12)
    assert r == score_ci(wide, method="t")


def _stepped_in(dtype, base, k):
    """``base`` moved k units in the last place of ``dtype`` away from zero."""
    value = dtype(base)
    for _ in range(k):
        value = np.nextafter(value, dtype(math.copysign(math.inf, base)))
    return value


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("base", [0.75, -0.75, 12.5],
                         ids=["positive", "negative", "larger"])
def test_narrow_scores_a_few_ulps_apart_keep_their_spread(dtype, base):
    """Scores 2, 4 and 5 ulps of their own type apart are different stored
    values, so they are different scores and each spread is real. No mean
    is near zero, so the result is the one the stored values give as
    float64 numbers. Every stepped value stays in the binade of ``base``."""
    for steps in (4, 5):
        stored = np.array([base, _stepped_in(dtype, base, steps), base,
                           _stepped_in(dtype, base, 2)], dtype=dtype)
        assert len(set(stored.tolist())) == 3
        for method in ("bootstrap", "t"):
            r = score_ci(stored, method=method, n_boot=500, seed=0)
            assert r == score_ci(_stored(stored), method=method, n_boot=500,
                                 seed=0), (steps, method)
            assert r.ci_low < r.ci_high, (steps, method)


@pytest.mark.parametrize("steps", [1, 2, 8, 10])
def test_a_float32_mean_larger_than_the_storage_bound_is_kept(steps):
    """1 + k float32 ulps beside -1. The mean is k / 2 ulps. Only 1 + k
    ulps carries a storage bound, half an ulp, so the mean bound is a
    quarter of an ulp and every mean here is larger. The mean is kept, and
    so is every resample mean, so the result is the one the stored values
    give as float64 numbers."""
    u = float(np.spacing(np.float32(1.0)))
    stored = np.array([1.0 + steps * u, -1.0], dtype=np.float32)
    assert float(np.mean(_half_ulps(stored))) == u / 4
    r = score_ci(stored, method="bootstrap", n_boot=200, seed=0)
    assert r.estimate == float(Fraction(steps, 2) * Fraction(u))
    assert r == score_ci(_stored(stored), method="bootstrap", n_boot=200,
                         seed=0)


def test_audit_gives_float32_scores_one_ulp_apart_the_interval_score_ci_gives():
    from evalaudit import audit

    found = [f for f in audit(scores={"new": _ONE_TENTH_TWO_WAYS},
                              config={"seed": 0}).findings
             if f.check == "scores"]
    assert len(found) == 1
    assert found[0].title == "Score interval for new"
    assert found[0].result == score_ci(_stored(_ONE_TENTH_TWO_WAYS), seed=0)
    assert found[0].result == score_ci(_ONE_TENTH_TWO_WAYS, seed=0)


def test_audit_keeps_the_values_of_a_list_that_mixes_float32_and_floats():
    """The float32 score is read as stored, with its storage bound, and the
    plain floats as given, by score_ci and by audit alike. So the score
    interval in the report is the one score_ci gives."""
    from evalaudit import audit

    mixed = [np.float32(0.15), 0.2, 0.35, 0.7, 0.45, 0.9, 0.3, 0.55]
    assert float(np.float32(0.2)) != 0.2
    found = [f for f in audit(scores={"new": mixed}, config={"seed": 0}).findings
             if f.check == "scores"]
    assert found[0].result == score_ci(mixed, seed=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_the_smallest_steps_of_a_narrow_type_are_scores_as_stored(dtype):
    """Below its normal range a narrow type steps by its smallest number,
    2 ** -24 in float16 and 2 ** -149 in float32, however small the score.
    Scores 1 to 3 such steps are three stored values, so three scores.
    Each carries a storage bound of half a step, and every resample mean is
    at least one step, so none is zero. Their spread is real, as it is for
    the same numbers given as float64."""
    step = float(np.finfo(dtype).smallest_subnormal)
    stored = np.asarray(step * np.array([1, 2, 1, 3, 2]), dtype=dtype)
    assert len(set(stored.tolist())) == 3
    assert np.array_equal(_half_ulps(stored), np.full(5, step / 2))
    r = score_ci(stored, method="bootstrap", n_boot=200, seed=0)
    assert r == score_ci(_stored(stored), method="bootstrap", n_boot=200,
                         seed=0)
    assert r.ci_low < r.ci_high
    r = score_ci(step * np.array([1, 2, 1, 3, 2]), method="bootstrap",
                 n_boot=200, seed=0)
    assert r.ci_low < r.ci_high


from fractions import Fraction  # noqa: E402

# --------------------------------------------------------------------------
# 0.7.0. A float32 or float16 score is read as stored. A whole number carries
# no storage bound, so whole numbers near 1e6 keep a real mean of a quarter.
# A rule of 4 float32 ulps of the largest score, 0.25 there, read it as zero.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("dtype, big", [(np.float32, 1e6), (np.float16, 1000)])
def test_float32_whole_numbers_far_from_zero_keep_a_mean_of_a_quarter(dtype, big):
    """4 ulps of the largest score is 0.25 in float32 near 1e6 and 2 in
    float16 near 1000. Every score here is exact in its type."""
    xs = np.array([big + 1, -big, 0, 0])
    stored = np.asarray(xs, dtype=dtype)
    assert np.array_equal(stored.astype(float), xs)
    expected = float(Fraction(1, 4))
    lo, hi = stats.t.interval(0.95, 3, loc=expected, scale=stats.sem(xs))
    r = score_ci(stored, method="t")
    assert r.estimate == expected
    assert r.ci_low == pytest.approx(lo, rel=1e-9)
    assert r.ci_high == pytest.approx(hi, rel=1e-9)
    boot = score_ci(stored, method="bootstrap", n_boot=500, seed=0)
    assert boot.estimate == expected
    assert boot == score_ci(xs, method="bootstrap", n_boot=500, seed=0)


def test_float32_tenths_beside_whole_numbers_still_cancel():
    """1 and -1 are exact in float32, and 0.1, 0.2 and -0.3 are not. The
    mean is zero in decimal and about -1.5e-9 in float32, about 6.7
    million float64 ulps of 1. That is within the mean of the tenths'
    storage bounds, about 2.5e-9, so it still reads as zero. As the stored
    values given as float64 numbers, which carry no bound, it is real."""
    xs = np.asarray([1, -1, 0.1, 0.2, -0.3], dtype=np.float32)
    assert abs(float(np.mean(xs.astype(float)))) > 1e5 * math.ulp(1.0)
    for method in ("bootstrap", "t"):
        assert score_ci(xs, method=method, n_boot=200, seed=0).estimate == 0.0
        assert score_ci(xs.astype(float), method=method, n_boot=200,
                        seed=0).estimate != 0.0


def test_a_float16_score_among_exact_ones_keeps_the_mean():
    """0.1 is the only score here that float16 rounds, to 0.0999755859375,
    and the only one with a storage bound. The mean of the stored values is
    about 0.07, far past a fifth of that bound, so it is kept. Read at 4
    float16 ulps of 1000, which is 2, it was zero."""
    xs = np.asarray([1000, -999.5, 0.1, -0.5, 0.25], dtype=np.float16)
    assert float(xs[2]) == 0.0999755859375
    expected = float(sum(Fraction(float(v)) for v in xs) / 5)
    assert expected == pytest.approx(0.07, abs=1e-5)
    for method in ("bootstrap", "t"):
        r = score_ci(xs, method=method, n_boot=200, seed=0)
        assert r.estimate == expected, method
        assert r == score_ci(_stored(xs), method=method, n_boot=200, seed=0)


def test_float32_whole_numbers_past_two_to_the_24_are_read_as_stored():
    """Past 2 ** 24 float32 steps by more than 1. 67108872 prints as
    67108870 and 67108888 as 67108890, but a whole number is read as
    stored, so the scores keep their spread of 16. The result is the one
    the same numbers give as float64, and the t interval is scipy's."""
    xs = np.asarray([67108872, 67108880, 67108872, 67108888, 67108880],
                    dtype=np.float32)
    assert float(np.spacing(np.float32(67108888))) == 8.0
    wide = xs.astype(float)
    lo, hi = stats.t.interval(0.95, 4, loc=np.mean(wide), scale=stats.sem(wide))
    r = score_ci(xs, method="t")
    assert r.estimate == float(Fraction(int(wide.sum()), 5))
    assert r.ci_low == pytest.approx(lo, rel=1e-12)
    assert r.ci_high == pytest.approx(hi, rel=1e-12)
    for method in ("bootstrap", "t"):
        r = score_ci(xs, method=method, n_boot=200, seed=0)
        assert r == score_ci(wide, method=method, n_boot=200, seed=0), method
        assert r.ci_low < r.ci_high, method


@pytest.mark.parametrize("store", list(_STORED_AS_FLOAT32))
def test_tenths_near_a_million_in_float32_are_read_as_stored(store):
    """float32 cannot hold tenths near 1e6. 1000000.1 is held as
    1000000.125, 1000000.2 as 1000000.1875 and 1000000.3 as 1000000.3125.
    The scores are read as those stored values, three different scores,
    so the spread is real. A rule of 4 float32 ulps of the largest score,
    0.25 here, read it as rounding and refused. The t interval is scipy's
    on the stored values."""
    tenths = [1, 2, 1, 3, 2] * 4
    decimals = np.array([float(f"1000000.{k}") for k in tenths])
    stored32 = decimals.astype(np.float32)
    wide = _stored(stored32)
    assert sorted(set(wide.tolist())) == [1000000.125, 1000000.1875,
                                          1000000.3125]
    lo, hi = stats.t.interval(0.95, 19, loc=np.mean(wide), scale=stats.sem(wide))
    r = score_ci(_STORED_AS_FLOAT32[store](decimals), method="t")
    assert r.estimate == float(sum(map(Fraction, wide.tolist())) / 20)
    assert r.ci_low == pytest.approx(lo, rel=1e-12)
    assert r.ci_high == pytest.approx(hi, rel=1e-12)
    assert r == score_ci(wide, method="t")
    boot = score_ci(_STORED_AS_FLOAT32[store](decimals), method="bootstrap",
                    n_boot=500, seed=0)
    assert boot == score_ci(wide, method="bootstrap", n_boot=500, seed=0)


def test_a_list_of_float32_held_in_0d_arrays_is_read_at_float32():
    """A score held in a 0-d array is read as the value it holds, so its
    type is read too. The mean of these tenths is about -1.5e-9 as float64
    numbers and zero in decimal. A list of 0-d float32 arrays used to keep
    the float64 rule, so the mean was not zero."""
    values = np.asarray([1, -1, 0.1, 0.2, -0.3], dtype=np.float32)
    held = [np.array(v) for v in values]
    assert all(isinstance(v, np.ndarray) and v.ndim == 0 for v in held)
    for method in ("bootstrap", "t"):
        r = score_ci(held, method=method, n_boot=200, seed=0)
        assert r == score_ci(values, method=method, n_boot=200, seed=0)
        assert r.estimate == 0.0


# --------------------------------------------------------------------------
# 0.7.0. The rule for float32 and float16 scores, read as stored, worked
# through the cases that broke the rules before it. An array.array and a
# memoryview carry their type through the buffer protocol, so they are
# read as the float32 arrays they hold.
# --------------------------------------------------------------------------

import array  # noqa: E402

_CANCELS = [1, -1, 0.1, 0.2, -0.3]


@pytest.mark.parametrize("given", ["array.array", "memoryview"])
def test_a_buffer_of_float32_scores_is_read_as_float32(given):
    """The tenths cancel in decimal, and as float32 stored values the mean
    is about -1.5e-9, within the storage bounds. Read one by one, each
    value of an array.array('f') or a memoryview came out as a Python
    float, its type was lost and the mean was not zero."""
    values = np.asarray(_CANCELS, dtype=np.float32)
    held = (array.array("f", values.tolist()) if given == "array.array"
            else memoryview(values))
    for method in ("bootstrap", "t"):
        r = score_ci(held, method=method, n_boot=200, seed=0)
        assert r == score_ci(values, method=method, n_boot=200, seed=0)
        assert r.estimate == 0.0
    # The same stored values in a buffer of doubles carry no bound.
    assert score_ci(array.array("d", values.tolist()), method="t").estimate != 0.0


def test_a_buffer_of_whole_numbers_is_read_as_before():
    """An array.array of ints and a memoryview of int64 hold whole numbers,
    which carry no storage bound, and give what a list of them gives."""
    whole = [3, 1, 4, 1, 5, 9, 2, 6]
    expected = score_ci(whole, seed=0)
    assert score_ci(array.array("i", whole), seed=0) == expected
    assert score_ci(memoryview(np.asarray(whole, dtype=np.int64)),
                    seed=0) == expected


def _zero_rule_reference(x, bounds, n_boot, seed, confidence=0.95):
    """The bootstrap of the mean under the rule for narrow scores, worked
    out here step by step. Each resample's mean is zero when its size is at
    most the mean bound of the scores in it, read through the same draw,
    plus the float64 allowance of 64 ulps of the largest score. The
    p-value is the share of resamples on each side of zero, a resample on
    zero counting for both, doubled and floored at 1 / n_boot."""
    draw = np.random.default_rng(seed).integers(0, x.size, (n_boot, x.size))
    means = x[draw].mean(axis=1)
    allowed = bounds[draw].mean(axis=1) + 64 * math.ulp(float(np.max(np.abs(x))))
    means = np.where(np.abs(means) <= allowed, 0.0, means)
    tail = min(np.mean(means <= 0), np.mean(means >= 0))
    return means, max(min(2 * tail, 1.0), 1 / n_boot)


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_a_resample_is_zero_when_it_is_within_the_bounds_of_its_own_scores(dtype):
    """Tenths and thirds that cancel in some resamples and not in others.
    The resamples the reference reads as zero are the ones whose whole
    points sum to zero, and score_ci puts each interval end on zero
    exactly when the reference's percentile there is zero."""
    whole = np.array([3, -1, -2, 1, -3, 2, 0, -1, 1])
    for divide_by in (10, 3):
        stored = np.asarray(whole / divide_by, dtype=dtype)
        x, bounds = _stored(stored), _half_ulps(stored)
        means, _ = _zero_rule_reference(x, bounds, 400, 0)
        draw = np.random.default_rng(0).integers(0, 9, (400, 9))
        assert np.array_equal(means == 0, whole[draw].sum(axis=1) == 0)
        lo, hi = np.percentile(means, [2.5, 97.5])
        r = score_ci(stored, method="bootstrap", n_boot=400, seed=0)
        assert (r.ci_low == 0.0) == (lo == 0.0)
        assert (r.ci_high == 0.0) == (hi == 0.0)
        assert np.sign(r.ci_low) == np.sign(lo)
        assert np.sign(r.ci_high) == np.sign(hi)
        assert r.estimate == 0.0


# --------------------------------------------------------------------------
# 0.7.0 round 6. What the docstrings say about narrow scores. A float32 or
# float16 score is read as stored, by the walk in _one_score too. The rule
# zeroes any mean within the mean storage bound, the estimate included. So
# tenths match whole points only while that bound is under half the
# smallest step a mean can take, and a mean of values the type holds
# exactly can be zeroed.
# --------------------------------------------------------------------------

def test_the_walk_reads_a_narrow_score_as_stored():
    """A Decimal sends a list through _one_score, one value at a time."""
    from decimal import Decimal

    from evalaudit.scores import _one_score

    doc = " ".join(_one_score.__doc__.split())
    assert "as its decimal" not in doc
    assert "read as stored" in doc
    given = [np.float32(0.1), Decimal("0.2"), np.float32(0.3), Decimal("0.4")]
    stored = [float(np.float32(0.1)), 0.2, float(np.float32(0.3)), 0.4]
    r = score_ci(given, method="t")
    assert r.estimate == pytest.approx(math.fsum(stored) / 4, abs=1e-15)
    assert r.estimate != pytest.approx(0.25, abs=1e-12)


def _one_step(n, top):
    """n whole points from -top to top that sum to exactly 1, so their mean
    in tenths is one step from zero, 0.1 / n."""
    assert n % 2 == 1
    v = np.resize(np.arange(1, top + 1), (n - 1) // 2)
    whole = np.concatenate([v, -v, [1]])
    assert whole.sum() == 1 and np.abs(whole).max() == top
    return whole


@pytest.mark.parametrize("dtype, n, kept", [
    (np.float16, 101, True), (np.float16, 801, False),
    (np.float32, 1_000_001, True),
])
def test_a_one_step_mean_of_tenths_is_kept_while_the_bound_allows(dtype, n,
                                                                  kept):
    """Tenths from -0.9 to 0.9. A float16 tenth carries up to 2.4e-4. At 801
    scores the mean bound is larger than the step of 1.25e-4, so a mean
    whole points keep reads as zero. A float32 tenth carries at most 3e-8,
    so a million scores keep the step of 1e-7."""
    whole = _one_step(n, 9)
    tenths = np.asarray(whole / 10, dtype=dtype)
    bound = float(np.mean(_half_ulps(tenths)))
    step = 0.1 / n
    assert (step > 2 * bound) is kept
    assert (step > bound) is kept
    assert score_ci(whole.astype(float), method="t").estimate == (
        pytest.approx(1 / n, rel=1e-9)
    )
    r = score_ci(tenths, method="t")
    assert (r.estimate != 0.0) is kept
    if kept:
        assert r.estimate == pytest.approx(step, rel=1e-3)


@pytest.mark.parametrize("dtype, base", [(np.float32, 1e6), (np.float16, 512.0)],
                         ids=["float32 near 1e6", "float16 near 512"])
def test_a_mean_of_halves_the_type_holds_exactly_can_read_as_zero(dtype, base):
    """The type holds every score exactly, but storage cannot say so. Each
    half point carries half a unit in the last place, so the mean bound is
    larger than the mean of 0.025 and the mean reads as zero."""
    given = np.array([base + 0.5] * 9 + [base + 1.0] + [-(base + 0.5)] * 10)
    narrow = given.astype(dtype)
    assert np.array_equal(_stored(narrow), given)
    exact = sum(Fraction(v) for v in given) / 20
    assert exact == Fraction(1, 40)
    assert float(np.mean(_half_ulps(narrow))) >= 0.025
    for method in ("t", "bootstrap"):
        assert score_ci(narrow, method=method, n_boot=500, seed=0).estimate == 0.0
        assert score_ci(given, method=method, n_boot=500, seed=0).estimate == (
            pytest.approx(0.025, abs=1e-9)
        )


def test_a_mean_of_float16_multiples_of_2_to_the_minus_20_can_read_as_zero():
    """3, -3 and -2 times 2**-20 are held exactly by float16, each with a
    bound of 2**-25. On 40 scores the mean, 2**-20 / 40, is within it."""
    k = np.array([3] * 20 + [-3] * 19 + [-2])
    given = k * 2.0**-20
    narrow = given.astype(np.float16)
    assert np.array_equal(_stored(narrow), given)
    assert np.all(_half_ulps(narrow) == 2.0**-25)
    assert 2.0**-20 / 40 < 2.0**-25
    for method in ("t", "bootstrap"):
        assert score_ci(narrow, method=method, n_boot=500, seed=0).estimate == 0.0
        assert score_ci(given, method=method, n_boot=500, seed=0).estimate == (
            pytest.approx(2.0**-20 / 40, rel=1e-9)
        )


def test_the_score_ci_notes_give_the_limits_of_the_storage_bound():
    doc = " ".join(score_ci.__doc__.split())
    assert "whole points then put zero in the same places." not in doc
    assert "Where the type cannot hold the decimals meant" not in doc
    for phrase in (
        "That covers the estimate, with every method.",
        "under half the smallest step a mean can take",
        "A float32 tenth below 1 carries at most 3e-8",
        "A float16 tenth below 1 carries up to 2.4e-4",
        "float16 tenths depart from whole points from a few hundred scores on",
        "float32 scores near 1e6 that differ by halves",
        "float16 halves near 512",
        "float16 multiples of 2^-20",
    ):
        assert phrase in doc, phrase
    tenths = np.arange(1, 10) / 10
    assert max(_half_ulps(tenths.astype(np.float32))) == 2.0**-25 < 3e-8
    assert max(_half_ulps(tenths.astype(np.float16))) == 2.0**-12
    assert round(2.0**-12, 5) == 0.00024
