"""Guards on the numeric modules, added by the 0.7.0 mutation campaign.

Each test here fails on a small change to scores.py or _types.py that the
rest of the suite let through. Both changes move a result of compare.py. The
docstring says what the change was. The expected values are worked out here
in exact fractions or with scipy, and none of them come from the code under
test.
"""

import math
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats

from evalaudit import InsufficientDataError, compare_independent, compare_paired


# --------------------------------------------------------------------------
# The level is the decimal the caller wrote
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "confidence, n_a, n_b, can_reject",
    [
        # 1 - confidence is 0.0072463768115942 as written. The floor
        # 2 / 276 is 0.00724637681159420..., a hair above it.
        (0.9927536231884058, 2, 22, False),
        # 2 / 666 is 0.003003003003003003..., above 0.003003003003003.
        (0.996996996996997, 2, 35, False),
        # 2 / 435 is 0.00459770114942528..., a hair below 0.0045977011494253.
        (0.9954022988505747, 2, 28, True),
    ],
)
def test_the_small_group_rule_reads_the_level_as_the_decimal_written(
    confidence, n_a, n_b, can_reject
):
    """A caller who wants the level where two groups can just split apart
    writes 1 - 2 / C(n, k) to 16 digits. That decimal sits a hair to one side
    of the count, and the exact comparison says which. Taken in float
    arithmetic, or from the binary value of the float, 1 - confidence lands
    on the other side in all three cases here.
    """
    floor = Fraction(2, math.comb(n_a + n_b, n_a))
    written = 1 - Fraction(repr(confidence))
    assert (floor < written) is can_reject
    assert (floor < Fraction(1 - confidence)) is not can_reject
    assert (floor < 1 - Fraction(confidence)) is not can_reject

    a, b = np.arange(n_a) + 100.0, np.arange(n_b) * 1.0

    def run():
        return compare_independent(
            a, b, method="bootstrap", confidence=confidence, n_boot=300, seed=0
        )

    if can_reject:
        assert run().n == n_a + n_b
    else:
        with pytest.raises(InsufficientDataError, match=f"got {n_a} and {n_b}"):
            run()


# --------------------------------------------------------------------------
# Rounding ties do not chain
# --------------------------------------------------------------------------

def test_sizes_that_step_past_the_rounding_tolerance_are_not_one_tie():
    """Four differences of 1, 1 + 3u, 1 + 6u and 1 + 9u, where u is one unit
    in the last place. The scores run up to 1.75, so a gap of at most 4u
    reads as rounding. Each size is within 4u of the next, and the last is 9u
    above the first. They are two sizes, the first pair and the second pair.
    A rule that compared each size with the one before it would make all
    four one tie and change the ranks.

    The two pairs point opposite ways, so the ranks decide the p-value. It
    is checked against scipy's signed-rank test on plain whole numbers in
    the same order of size.
    """
    u = math.ulp(1.0)
    d = np.array([
        1.0, 1.0 + 3 * u, -(1.0 + 6 * u), -(1.0 + 9 * u),
        -1.125, 1.25, 1.375, 1.5, 1.75,
    ])
    r = compare_paired(d, np.zeros(d.size), method="wilcoxon")

    def signed_rank(sizes):
        return stats.wilcoxon(np.array(sizes, float), method="approx").pvalue

    two_sizes = signed_rank([1, 1, -2, -2, -3, 4, 5, 6, 7])
    one_tie = signed_rank([1, 1, -1, -1, -3, 4, 5, 6, 7])
    assert abs(two_sizes - one_tie) > 0.05
    assert r.n == d.size
    assert r.p_value == pytest.approx(two_sizes, rel=1e-12)


# --------------------------------------------------------------------------
# Storage bounds of float32 scores
# --------------------------------------------------------------------------

def test_a_float32_score_at_a_power_of_two_takes_the_gap_away_from_zero():
    """Storing a number in float32 rounds it to the nearest value the type
    holds. Above 0.5 the values are 2**-24 apart and below it 2**-25 apart,
    so a stored 0.5 may have come from a number up to 2**-25 above it. The
    storage bound takes half the gap away from zero for that reason.

    Four scores of 0.5 and four just under -0.5 have a stored mean of
    5 * 2**-28. The mean bound with the gap away from zero is 6 * 2**-28, so
    the mean is zero up to rounding. With the gap toward zero it would be
    4 * 2**-28 and the mean would stand. The float64 allowance for scores
    near 0.5 is under 2**-40 and decides nothing here.
    """
    from evalaudit import score_ci

    under = [0.5 - 2**-25] * 3 + [0.5 - 2**-24]
    x = np.array([0.5] * 4 + [-v for v in under], np.float32)
    assert [float(v) for v in x[4:]] == [-v for v in under]

    mean = sum(Fraction(float(v)) for v in x) / x.size
    assert mean == Fraction(5, 2**28)
    away = (4 * Fraction(1, 2**24) / 2 + 4 * Fraction(1, 2**25) / 2) / 8
    toward = (4 * Fraction(1, 2**25) / 2 + 4 * Fraction(1, 2**25) / 2) / 8
    allowance = Fraction(1, 2**40)
    assert mean + allowance <= away
    assert mean > toward + allowance

    for method in ("t", "bootstrap"):
        r = score_ci(x, method=method, n_boot=500, seed=0)
        assert r.estimate == 0.0, method
    t = score_ci(x, method="t")
    assert t.ci_low == -t.ci_high


def test_a_percentile_bound_blends_the_widest_bound_of_each_resample_value():
    """A percentile of the resampled means is held to a storage bound. Equal
    resamples take the largest bound among them, a resample already read as
    zero adds none, and a percentile that falls between two resamples
    blends their bounds by the share np.percentile takes of each.

    Sorted, the resamples are 0, 0, 2, 2 and 5. Their bounds by that rule
    are 0, 0, 0.9, 0.9 and 0.2, and each expected value below blends the two
    either side of the position share * 4.
    """
    from evalaudit.scores import _percentile_bounds

    boot = np.array([2.0, 0.0, 5.0, 2.0, 0.0])
    bounds = np.array([0.9, 0.7, 0.2, 0.3, 0.1])
    shares = (0.25, 0.375, 0.625, 0.875, 1.0)
    expected = (0.0, 0.45, 0.9, 0.55, 0.2)

    assert [np.percentile(boot, 100 * s) for s in shares] == [0, 1, 2, 3.5, 5]
    held = _percentile_bounds(boot, bounds, shares)
    assert held == pytest.approx(expected, abs=1e-15)


def test_a_float32_bootstrap_drawn_in_blocks_bounds_each_resample_by_its_own_items(
    monkeypatch,
):
    """With the draw budget at 1,000 cells, 999 resamples of 31 items come in
    blocks of 32 rows. Each resample's mean is still zero only when it lies
    within the mean storage bound of the items that resample drew.

    Four items move by 1000.1 - 1000 and seven by 1000.1 - 1000.2. Stored in
    float32 the first is 0.0999755859375, the second -0.10003662109375, and
    each 1000.1 or 1000.2 carries a bound of 2**-15. A resample with k of
    each has mean -k * 2**-14 / 31 and bound 3 * k * 2**-15 / 31, so it is
    zero. Any other resample is at least 0.09 / 31 from zero. The p-value
    then counts resamples by which kind of item they drew more of, using
    the same index matrix one draw would give.
    """
    import evalaudit.scores as scores

    a = np.array([1000.1] * 11 + [1000.0] * 20, np.float32)
    b = np.array([1000.0] * 4 + [1000.2] * 7 + [1000.0] * 20, np.float32)
    assert float(a[0]) - float(b[0]) == 0.0999755859375
    assert float(a[4]) - float(b[4]) == -0.10003662109375

    idx = np.random.default_rng(1).integers(0, 31, size=(999, 31))
    up = (idx < 4).sum(axis=1)
    down = ((idx >= 4) & (idx < 11)).sum(axis=1)
    tail = min(np.mean(up <= down), np.mean(up >= down))
    expected = min(max(2 * tail, 1 / 999), 1.0)

    monkeypatch.setattr(scores, "_DRAW_BUDGET", 1000)
    r = compare_paired(a, b, method="bootstrap", n_boot=999, seed=1)
    assert r.p_value == pytest.approx(expected, abs=1e-12)


def test_a_float32_score_resample_within_its_bound_is_zero_before_the_percentiles():
    """Nine scores of 0.1, one of -0.3 and three of 0 in float32. Three
    times 0.1 less 0.3 is zero as written, and stored in float32 it is
    -7.45e-9, inside the storage bound of those four scores. So a resample
    that drew three 0.1 for each -0.3 has mean zero, and every other
    resample is at least 0.09 / 13 from zero.

    At 90% the lower end sits nine tenths of the way from a resample of
    -0.1 / 13 to the next, which is one of those zeros. The end is that
    blend of the zero, worked out here from the counts of each score drawn.
    """
    from evalaudit import score_ci

    x = np.array([0.1] * 9 + [-0.3] + [0.0] * 3, np.float32)
    assert 3 * float(x[0]) + float(x[9]) == pytest.approx(-7.45e-9, rel=1e-3)

    idx = np.random.default_rng(0).integers(0, 13, size=(999, 13))
    tenths = (idx < 9).sum(axis=1)
    minus = (idx == 9).sum(axis=1)
    means = x.astype(np.float64)[idx].mean(axis=1)
    zeroed = np.where(tenths == 3 * minus, 0.0, means)
    low, high = np.percentile(zeroed, [5, 95])
    assert np.sort(zeroed)[50] == 0.0 > np.sort(zeroed)[49]

    r = score_ci(x, method="bootstrap", n_boot=999, seed=0, confidence=0.9)
    assert r.ci_low == pytest.approx(low, abs=1e-14)
    assert r.ci_high == pytest.approx(high, abs=1e-14)


@pytest.mark.parametrize("method", ["bootstrap", "t"])
def test_a_float32_score_and_a_float64_number_it_stores_as_are_one_score(method):
    """0.7 written as a float64 and 0.7 stored as a float32 differ by 1.2e-8
    as stored. Cast to float32 the float64 gives the float32 value, so the
    two are one score. Four scores that are all 0.7 have no spread, and an
    interval from them is refused as it is for four equal floats.
    """
    from evalaudit import score_ci

    scores = [np.float32(0.7), 0.7, np.float32(0.7), 0.7]
    assert float(np.float32(0.7)) != 0.7
    assert np.float64(0.7).astype(np.float32) == np.float32(0.7)
    with pytest.raises(InsufficientDataError, match="0.7"):
        score_ci(scores, method=method, n_boot=200, seed=0)


def test_a_float64_score_resample_that_is_zero_up_to_rounding_is_zero_before_the_percentiles():
    """The same nine 0.1, one -0.3 and three 0 as floats. Three times 0.1
    less 0.3 comes to 5.6e-17 in float64, so a resample that drew three 0.1
    for each -0.3 has a mean of a few 1e-18 where whole points would give 0.
    That is rounding, and the resample is zero before the percentiles are
    taken. The lower end at 90% blends one of those zeros with the resample
    below it, so a mean of 4e-18 left in place moves the end by a few units
    in its last place. The expected ends come from the counts of each score
    drawn and np.percentile at the same positions.
    """
    from evalaudit import score_ci

    x = np.array([0.1] * 9 + [-0.3] + [0.0] * 3)
    assert 0 < 3 * x[0] + x[9] < 1e-16

    idx = np.random.default_rng(0).integers(0, 13, size=(999, 13))
    tenths = (idx < 9).sum(axis=1)
    minus = (idx == 9).sum(axis=1)
    zeroed = np.where(tenths == 3 * minus, 0.0, x[idx].mean(axis=1))
    alpha = 1 - 0.9
    low = np.percentile(zeroed, 100 * alpha / 2)
    high = np.percentile(zeroed, 100 * (1 - alpha / 2))
    assert np.sort(zeroed)[50] == 0.0 > np.sort(zeroed)[49]

    r = score_ci(x, method="bootstrap", n_boot=999, seed=0, confidence=0.9)
    assert (r.ci_low, r.ci_high) == (low, high)


@pytest.mark.parametrize("method", ["bootstrap", "t"])
def test_two_groups_that_each_hold_one_score_in_two_types_are_both_constant(method):
    """Group a holds 0.7 five times and group b holds 0.2 four times, each
    written sometimes as a float32 and sometimes as a float64. Cast to
    float32 each float64 gives the float32 value beside it, so each group is
    one score. Two constant groups give the same difference in every
    resample, and the interval is refused. Read as stored, each group would
    spread over about 1e-8 and give an interval of that width.
    """
    a = [np.float32(0.7), 0.7, np.float32(0.7), 0.7, np.float32(0.7)]
    b = [np.float32(0.2), 0.2, np.float32(0.2), 0.2]
    assert np.float64(0.7).astype(np.float32) == np.float32(0.7)
    assert np.float64(0.2).astype(np.float32) == np.float32(0.2)
    assert float(np.float32(0.7)) != 0.7 and float(np.float32(0.2)) != 0.2
    with pytest.raises(InsufficientDataError, match="must not both be constant"):
        compare_independent(a, b, method=method, n_boot=500, seed=0)


def test_two_float32_groups_one_storage_step_apart_are_refused_as_rounding():
    """Both groups hold 1000.5 and the float32 just above it, 2**-14 higher.
    Each of those is a number that is not whole, so storage could have
    moved it by half a step, 2**-15. The widest gap any resample could show
    is one step, and past the two bounds nothing of it is left. So every
    resampled difference is storage rounding, and the bootstrap interval
    is refused instead of running from zero to zero.
    """
    low = np.float32(1000.5)
    high = np.nextafter(low, np.float32(2000))
    assert float(high) - float(low) == 2**-14
    a = np.array([low, high, low, high, high, low, high], np.float32)
    b = np.array([high, low, low, high, low, low], np.float32)
    with pytest.raises(InsufficientDataError, match="Storing the scores as float32"):
        compare_independent(a, b, method="bootstrap", n_boot=500, seed=0)


def test_two_float32_groups_whose_gap_is_inside_the_bounds_are_refused_as_rounding():
    """Both groups hold 0.5 and the float32 just below it, 2**-25 lower.
    Above 0.5 the float32 step is 2**-24, so a stored 0.5 carries a bound
    of 2**-25, and the value below carries half its own step, 2**-26. The
    gap of 2**-25 is less than the two bounds together, so the gap left
    past them is -2**-26. Every resampled difference is then storage
    rounding, and the interval is refused.
    """
    low = np.float32(0.5 - 2**-25)
    high = np.float32(0.5)
    assert float(high) - float(low) == 2**-25
    reach = (Fraction(float(high)) - Fraction(1, 2**25)) - (
        Fraction(float(low)) + Fraction(1, 2**26)
    )
    assert reach == -Fraction(1, 2**26)

    a = np.array([low, high, low, high, high], np.float32)
    b = np.array([high, low, low, high], np.float32)
    with pytest.raises(InsufficientDataError, match="Storing the scores as float32"):
        compare_independent(a, b, method="bootstrap", n_boot=500, seed=0)


def test_paired_float32_differences_just_past_their_bounds_are_refused_as_rounding():
    """Eight items differ by 2**-45 one way or the other, between 2**-22 and
    the float32 two steps below it, and four items tie at 1.0. The stored
    2**-22 carries a bound of 2**-46, half the step above it, and the value
    below carries 2**-47. So each difference reaches 2**-47 past its bound.
    A resampled mean is zero when it is within 64 float64 steps of the
    largest score, 64 * 2**-52 = 2**-46, beyond its bound. Every resample is
    then zero, and the interval is refused. Added to the bound in place of
    taken from it, the reach would be 7 * 2**-47 and the bootstrap would run
    to an interval from zero to zero.
    """
    top = np.float32(2**-22)
    under = np.float32(2**-22 - 2**-45)
    assert float(under) == 2**-22 - 2**-45
    bound = Fraction(1, 2**46) + Fraction(1, 2**47)
    past = Fraction(1, 2**45) - bound
    assert past == Fraction(1, 2**47)
    assert 0 < past <= 64 * Fraction(math.ulp(1.0)) < Fraction(1, 2**45) + bound

    a = np.array([top, under] * 4 + [1.0] * 4, np.float32)
    b = np.array([under, top] * 4 + [1.0] * 4, np.float32)
    with pytest.raises(InsufficientDataError, match="Storing the scores as float32"):
        compare_paired(a, b, method="bootstrap", n_boot=500, seed=0)


# --------------------------------------------------------------------------
# The signed-rank test at its size limit
# --------------------------------------------------------------------------

def test_fifty_distinct_differences_still_take_the_exact_signed_rank_p_value():
    """scipy runs the exact signed-rank test up to 50 differences with no
    ties and no zeros, and so does compare_paired. Here 50 differences of
    sizes 1 to 50, fifteen of them negative, give an exact p-value of
    0.00253 and a normal approximation of 0.00299.
    """
    d = np.arange(1, 51) * 1.0
    d[np.arange(0, 45, 3)] *= -1
    exact = stats.wilcoxon(d, method="exact").pvalue
    approx = stats.wilcoxon(d, method="approx").pvalue
    assert abs(exact - approx) > 1e-4

    r = compare_paired(d, np.zeros(d.size), method="wilcoxon")
    assert r.n == 50
    assert r.p_value == pytest.approx(exact, rel=1e-12)


@pytest.mark.parametrize(
    "d, confidence",
    [([-1.0, 2.0, 3.0, 4.0], 0.75), ([-1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 0.9375)],
)
def test_the_exact_signed_rank_interval_trims_at_a_tail_equal_to_half_the_level(
    d, confidence
):
    """The exact interval drops c Walsh averages from each end, where c is
    the two-sided critical value of the signed-rank test, the largest count
    with P(V <= c) at most half of 1 - confidence. The interval from the
    (c + 1)th Walsh average to the (N - c)th covers the true shift with
    chance 1 - 2 P(V <= c), which is then at least the level.

    At these levels P(V <= 1) is exactly half of 1 - confidence, so c is 1
    and the coverage is exactly the level. The null distribution of V is
    counted here over every sign pattern in exact fractions.
    """
    n = len(d)
    sums = [0] * (n * (n + 1) // 2 + 1)
    for pattern in range(2**n):
        sums[sum(r + 1 for r in range(n) if pattern >> r & 1)] += 1
    below = [Fraction(sum(sums[: c + 1]), 2**n) for c in range(len(sums))]
    half = (1 - Fraction(repr(confidence))) / 2
    c = max(k for k, p in enumerate(below) if p <= half)
    assert c == 1 and below[c] == half
    assert 1 - 2 * below[c] == Fraction(repr(confidence))

    walsh = sorted((d[i] + d[j]) / 2 for i in range(n) for j in range(i, n))
    r = compare_paired(np.array(d), np.zeros(n), method="wilcoxon",
                       confidence=confidence)
    assert (r.ci_low, r.ci_high) == (walsh[c], walsh[len(walsh) - 1 - c])
