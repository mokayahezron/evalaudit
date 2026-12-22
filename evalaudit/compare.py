"""Comparing two systems.

This module exists to stop one mistake, which is running an unpaired test
on paired data. Most evals score both systems on the same items, and that
pairing removes the item-to-item difficulty that otherwise swamps the
difference.
Ignore it and the interval comes out several times too wide.

Every result carries an interval and a p-value. The verdict in
``summary()`` reads the interval. On paired 0/1 data the p-value is
McNemar's and the interval is Tango's, two related procedures that can
disagree near the boundary. The Notes on :func:`compare_paired` say when.
On independent 0/1 data the score interval is built from the pooled z
statistic the p-value uses, so the two agree about zero. Both are
large-sample methods, so a winner the interval names is also checked
against Fisher's exact test, and summary() calls the direction borderline
when that test does not reject. The bootstrap on 0/1 data gets the same
check, against Fisher's exact test on independent groups and against
McNemar's exact test on pairs. When either check's p-value lands on the
level, it is worked out again in integers, so it does not read as
rejecting.
"""

from __future__ import annotations

import itertools
import math
from fractions import Fraction
from typing import Optional, Sequence

import numpy as np
from scipy import optimize as _optimize
from scipy import stats as _stats

from ._types import (
    ComparisonResult,
    InsufficientDataError,
    _check_confidence,
    _check_n_boot,
    _check_same_order,
    _check_seed,
    _complement,
    _complement_fraction,
    _level,
    _plural,
)
from .scores import (
    _all_the_same,
    _check_finite,
    _differ_only_by_rounding,
    _distinct_up_to_rounding,
    _is_binary,
    _item_bounds,
    _largest,
    _mean_of,
    _one_value_per_score,
    _percentile_bounds,
    _percentile_ci,
    _read_scores,
    _refuse_overflow,
    _refuse_underflow,
    _resample_means,
    _rounding_tolerance,
    _storage_bounds,
    _stored_as,
    _tied_items,
    _ties_up_to_rounding,
    _zero_up_to_rounding,
)

__all__ = ["compare_paired", "compare_independent"]

_PAIRED_METHODS = {"auto", "mcnemar", "bootstrap", "wilcoxon"}
_INDEPENDENT_METHODS = {"auto", "bootstrap", "t", "score"}

# Below this many discordant pairs the chi-square approximation is not
# trustworthy and McNemar falls back to the exact binomial test.
_EXACT_BELOW = 25

# Stands in for an infinite score at the edges of the range, where the
# variance under the hypothesis goes to zero. A finite value keeps the root
# finder happy and the sign is all that matters there.
_EDGE_SCORE = 1e6

# Above this many items the signed-rank test drops the exact distribution
# for the normal approximation. This is scipy's own cutoff, and the interval
# follows the test across it so the two use the same distribution.
_SIGNED_RANK_EXACT_MAX = 50

# The signed-rank interval reports a midpoint of two differences. Below this
# many distinct non-zero differences those midpoints number three or fewer,
# and an interval picked off three values cannot line up with the p-value
# beside it. Binary scores are the common way to get here, though any pair
# of systems that only ever differ by one amount does it too.
_MIN_DISTINCT_SHIFTS = 3


def compare_paired(
    a: Sequence[float],
    b: Sequence[float],
    method: str = "auto",
    confidence: float = 0.95,
    n_boot: int = 10000,
    seed: Optional[int] = None,
) -> ComparisonResult:
    """Compare two systems scored on the same items.

    Parameters
    ----------
    a, b
        Scores for system A and system B, aligned item by item. Same length.
        Each is a list, tuple, 1-D numpy array or pandas Series. Items are
        paired by position. The first score of a goes with the first score
        of b, and so on. A pandas index is ignored when the two are lined
        up. It is only checked. Two Series whose indexes hold the same
        labels in a different order are refused, since pairing them by
        position would match different items. So are two Series that share
        some labels and hold them at different positions, such as one with
        an item dropped or renamed. Sort both the same way first, or
        reindex one on the other, such as ``b.reindex(a.index)``. Labels
        are compared by value, so an Int64 index and an int64 index with
        the same labels in the same order pair as they are, and two missing
        labels count as the same label. Series whose indexes match, or
        share no label, pair by position as arrays do. Booleans count as 0 and 1. Strings,
        numeric strings included, and anything that is not one-dimensional
        are refused. Missing values (None, NaN, pd.NA, or a masked entry of
        a numpy masked array) and infinities are refused with their
        position. Nothing is dropped, so remove an item from both systems
        before the call if either is missing it.
    method
        ``"auto"`` picks McNemar for binary data and the paired bootstrap for
        continuous data.
        ``"mcnemar"`` is the test for paired binary outcomes. It looks only at
        items where the two systems disagree, since items they both pass or
        both fail say nothing about which system is better.
        ``"bootstrap"`` resamples the per-item differences. It needs
        differences that are not all the same, and enough items that
        differ for a test of the difference to reject at the level asked
        for. That is 6 at 95%, 5 at 90% and 8 at 99%, the first count m
        where 2 ** (1 - m) is below 1 - confidence, the rule summary()
        uses for a test that rejects. Items the two tie on, up to
        floating-point rounding, do not count. It raises
        :class:`InsufficientDataError` otherwise and names the minimum.
        The minimum refuses only samples on which no test could reject.
        It does not make a small sample accurate. In a seeded study of
        4,000 samples per size with no difference at all, the 95%
        interval excluded zero on 13.6% of samples at the minimum of 6
        items, 11.6% at 8, 10.3% at 10 and 7.0% at 20. At 5 items, which
        are refused, it was 16.3%. The 90% interval at its minimum of 5
        excluded zero on 21.4%, and the 99% interval at its minimum of 8
        on 5.5%. ``examples/small_sample_bootstrap_study.py`` reproduces
        these figures. On 0/1 scores a winner the interval names is also
        checked against McNemar's exact test, the two-sided binomial test
        on the items that changed, at every count of them. Its p-value is
        in ``exact_p_value``. When the interval clears zero and that test
        does not reject, summary() calls the direction borderline.
        ``"mcnemar"`` gets no such check. Its own p-value is the exact
        test below 25 items that changed and the continuity-corrected
        chi-square from 25. From 25 to 1,000 items that changed, at levels
        of 1%, 2.5%, 5%, 10% and 20%, that chi-square rejected only where
        the exact test did too, as ``tests/test_compare.py`` checks. Past
        1,000 the package does not check it. The gap opens at a level of
        about 31%, a confidence of about 69%. From there up the chi-square
        can reject where the exact test does not. The lowest such case from
        25 to 3,000 items that changed is 21 won against 14, with an exact
        p-value of 0.31050 and a chi-square one of 0.31049.
        ``"wilcoxon"`` is the signed-rank test, reported with the
        Hodges-Lehmann shift and its distribution-free interval. The shift
        is the median of the pairwise averages of the per-item differences,
        and it can sit far from the mean difference. Items the two systems
        tie on carry no sign and are set aside, so ``n`` counts only the
        items that differ. summary() begins with "Hodges-Lehmann shift"
        and gives the count as, for example, "n=8 items that differ". It
        needs the same minimum, and the two systems must differ by at least
        three distinct amounts, since with fewer the interval is stuck on a
        three-value lattice. Binary scores never clear that bar. Use
        McNemar for those. Both refusals raise
        :class:`InsufficientDataError`. Differences within floating-point
        rounding of zero are ties, and differences within rounding of one
        another rank as one size. When every item ties, up to rounding,
        nothing is left to rank, and the result has n=0, a p-value of 1 and
        no interval, the same as for exact ties. On rating scales the test
        can reject while the interval keeps zero as an end point, and
        summary() says so. In a
        seeded study of 2,000 samples per scale, of 20 to 120 items each,
        the two disagreed about zero on 27.0% of 5-point samples, which was
        52.5% of the samples where the test rejected, and on 19.3% of
        7-point samples, 35.8% of rejections. On continuous scores they
        never disagreed. ``examples/wilcoxon_likert_study.py`` reproduces
        these figures.
    confidence
        Nominal coverage, a number strictly between 0 and 1, default 0.95.
    n_boot
        Bootstrap resamples, used by ``"bootstrap"`` only. It must be a
        positive whole number, and it is checked for every method. On a
        large eval the resamples are drawn in blocks, so memory stays
        bounded whatever the number of items.
    seed
        Seeds the bootstrap so results are reproducible. None, a
        non-negative whole number, or a numpy SeedSequence or Generator. It
        is checked for every method.

    Returns
    -------
    ComparisonResult
        With ``paired=True``. With the bootstrap on 0/1 scores
        ``exact_p_value`` is McNemar's exact p-value. Otherwise it is None.

    Raises
    ------
    InsufficientDataError
        The scores are valid but too few or too uniform for the method.
        It is a ValueError.
    ValueError
        The arguments are not valid, the method does not suit the data, or
        the scores are so large that a difference or a bound overflows.

    Notes
    -----
    The verdict in ``summary()`` reads the interval. A system is called
    ahead when the interval clears zero. The ``p_value`` comes from a
    different procedure, and near the boundary the two can disagree. When
    they do, summary() says so for every method, names the test and its
    p-value, and calls the direction borderline.

    For McNemar the interval is Tango's score interval. At a difference of
    zero its statistic is (b - c) / sqrt(b + c), which is McNemar's
    statistic without the continuity correction. The p-value is the exact
    binomial below 25 discordant pairs and the continuity-corrected
    chi-square from 25. Both are more conservative than the uncorrected
    statistic, so the interval can clear zero while the p-value is at or
    above 1 - confidence. Four discordant pairs all one way is the smallest
    case at 95%. The exact p-value is 0.125 and the interval excludes zero
    at any n. Over all 5,150 splits of 1 to 100 discordant pairs the 95%
    interval cleared zero on 3,836, and the p-value was 0.05 or more on 100
    of those. A p-value under 0.05 beside an interval that contains zero
    did not occur. ``tests/test_compare_references.py`` measures both
    against scipy and statsmodels.

    The bootstrap p-value reads the same resamples as the percentile
    interval. It takes the share at or below zero and the share at or above
    zero, doubles the smaller, caps it at 1 and floors it at 1 / n_boot.
    The resamples are not shifted to a null first. It agrees with the
    interval about zero up to how the percentile is interpolated.

    A mean difference within 64 units in the last place of the largest
    score is zero up to floating-point rounding, and it is read as zero in
    the estimate, the resamples and the bounds. For scores near 1 that is
    1.4e-14. So scores in tenths give the verdict and the p-value that the
    same scores give in whole points. When no item differs by more than
    that, the bootstrap raises :class:`InsufficientDataError`.

    A float32 or float16 score is read as stored. float32 stores 0.1 as
    0.10000000149, and storing a number in such a type moves it by at most
    half a unit in the last place of that type. A whole number is taken to
    be exact, so whole numbers in float32 or float16 give the results
    their float64 values give. Each difference carries the amounts of its
    two scores, added, and a tie carries none. So a mean difference, of
    the items or of a resample, is also zero when its size is at most the
    mean of those amounts over the items in it, worked out with the same
    draw. Differences whose amounts all overlap count as all the same, and
    the signed-rank test ranks differences whose amounts overlap as one
    size. Two different stored values of one type are two scores, and
    equal ones are one. A float32 score and a wider number are one score
    when the wider number stored as float32 gives that score, so an item
    scored float32 0.1 by one system and float64 0.1 by the other is a
    tie. float32 tenths and thirds then give the verdicts whole points
    give, beside float64 scores or not, while the mean amount is under
    half the smallest step a mean difference can take, which is 0.1 / n
    for tenths on n items. For float32 tenths below 1 that holds to at
    least 800,000 items. A float16 tenth below 1 carries up to 2.4e-4, so
    float16 tenths depart from whole points from a few hundred items on.
    The rule cannot tell which values the type holds exactly, and it
    zeroes any mean difference within the amounts, the estimate included.
    Half points near 1e6 are exact in float32, and each one that is not a
    whole number carries 0.03125. So items that differ by 0.025 on average
    there can read as no difference, depending on how many items tie and
    how many scores are whole numbers, since a tie and a whole number
    carry no amount. With 19 of 20 items differing by a half point the
    mean amount is 0.0297, and the difference reads as zero. With 6 of 40
    items differing it is at most 0.0094, and the difference is kept.
    Means of float16 halves near 512, or of float16 multiples of 2^-20,
    can be zeroed the same way. Pass such scores in float64.

    Examples
    --------
    Five items changed, all in A's favour. Tango's interval clears zero and
    McNemar's exact p-value is 0.0625, so the summary calls it borderline.

    >>> r = compare_paired([1] * 40 + [0] * 10, [1] * 35 + [0] * 15)
    >>> print(r.summary())
    Difference 10.0% (95% CI: 2.2% to 21.4%, paired, n=50). ... McNemar's test gives p=0.0625, which does not reject a difference of zero at the 5% level. The test and the interval disagree about zero, ...
    """
    n_boot = _check_n_boot(n_boot)
    _check_seed(seed)
    if method not in _PAIRED_METHODS:
        raise ValueError(f"method must be one of {_PAIRED_METHODS}, got {method!r}")
    confidence = _check_confidence(confidence)

    x, x_widths = _read_scores(a, "a")
    y, y_widths = _read_scores(b, "b")
    if x.shape != y.shape:
        raise ValueError(
            f"a and b must be the same length for paired data, "
            f"got {x.size} and {y.size}"
        )
    _check_same_order(a, b)
    if x.size == 0:
        raise ValueError("a and b must not be empty")
    _check_finite(x, "a")
    _check_finite(y, "b")

    n = int(x.size)
    binary = _is_binary(x) and _is_binary(y)

    if method == "auto":
        method = "mcnemar" if binary else "bootstrap"

    if method == "mcnemar":
        if not binary:
            raise ValueError("mcnemar needs binary 0/1 scores")
        return _mcnemar(x, y, n, confidence)
    # Two finite scores can still differ by more than the largest float.
    stored = x - y
    _refuse_overflow("a and b", (x, y), stored)
    # An item where a and b give the same score is a tie, though a float32
    # 0.1 and a float64 0.1 differ by 1.5e-9 as stored. Each other
    # difference carries the storage bounds of its two scores.
    tied = _tied_items(x, x_widths, y, y_widths)
    shifts = stored if tied is None else np.where(tied, 0.0, stored)
    bounds = None if tied is None else _item_bounds(
        x, x_widths, y, y_widths, tied
    )
    narrow = _stored_as(x_widths, y_widths) if bounds is not None else ""
    if method == "bootstrap":
        return _paired_bootstrap(
            x, y, n, binary, confidence, n_boot, seed,
            shifts=shifts, bounds=bounds, narrow=narrow,
        )
    # Differences that differ only by the rounding of a and b count as one,
    # and one within rounding of zero counts as a tie, by the rule the
    # bootstrap minimum uses. Otherwise a decimal shift such as b = a - 0.1
    # lands on three float values and passes as three differences. Data
    # with no difference left after that is tied on every item, and
    # _wilcoxon gives it the same result as exact ties.
    exact = int(np.unique(shifts[shifts != 0]).size)
    n_distinct = _distinct_up_to_rounding(shifts, x, y, bounds=bounds)
    if 0 < n_distinct < _MIN_DISTINCT_SHIFTS:
        rounding = (
            "" if n_distinct == exact else
            " Differences within floating-point rounding of one another "
            "count as one difference, and those within rounding of zero "
            "count as ties."
        )
        raise InsufficientDataError(
            f"wilcoxon needs at least {_MIN_DISTINCT_SHIFTS} distinct "
            f"non-zero differences between the two systems and got "
            f"{n_distinct}.{rounding} The interval is built from midpoints "
            f"of those differences, so this few leaves it on a three-value "
            f"lattice, where it contradicted its own p-value on about 28% of "
            f"simulated binary samples. Binary 0/1 scores always land here, "
            f"and so does any scale the two systems only use two levels of. "
            f"{_few_shifts_fix(shifts, x, y, binary, confidence, bounds)}"
        )
    return _wilcoxon(x, y, binary, confidence, shifts=shifts, bounds=bounds)


def compare_independent(
    a: Sequence[float],
    b: Sequence[float],
    method: str = "auto",
    confidence: float = 0.95,
    n_boot: int = 10000,
    seed: Optional[int] = None,
) -> ComparisonResult:
    """Compare two systems scored on separate samples of items.

    Use this only when the two systems really were run on different items.
    If they were run on the same items, use :func:`compare_paired`. That is
    the same numbers analysed properly, and it gives a much tighter interval.

    Parameters
    ----------
    a, b
        Scores for system A and system B. Lengths may differ. Each is a
        list, tuple, 1-D numpy array or pandas Series. Booleans count as 0
        and 1. Strings, numeric strings included, and anything that is not
        one-dimensional are refused. Missing values (None, NaN, pd.NA) and
        infinities are refused with their position. Nothing is dropped, so
        drop or fill those items before the call.
    method
        ``"auto"`` picks the score method for binary data and the bootstrap
        for continuous data.
        ``"score"`` is the score interval and score test for a difference of
        two independent proportions. The interval is the test inverted, so
        the two never disagree about zero. Both rest on a large-sample
        approximation, and on small groups the interval clears zero more
        often than its level allows. With no true difference, at the worst
        common pass rate, the 95% interval cleared zero on up to 12.5% of
        samples with groups of 2 and 2, 7.0% with 4 and 4, 7.7% with 8 and
        8, 10.7% with 1 and 30, 10.0% with 2 and 50 and 5.7% with 50 and 50.
        So a winner the interval names is checked against Fisher's exact
        test on the same two groups, which holds its level at every size
        and pass rate. Its p-value is in ``exact_p_value``. When the
        interval clears zero and Fisher's test does not reject, summary()
        calls the direction borderline, as it does for McNemar's test
        beside Tango's interval. A winner named with no such sentence then
        came up on 0% of samples with 2 and 2, 0.8% with 4 and 4, 2.1% with
        8 and 8, 1.2% with 1 and 30, 2.4% with 2 and 50 and 3.5% with 50
        and 50, and it cannot come up on more than 5% at any size. Fisher's
        test is conservative, so some real differences read as borderline
        too. With 50 items in each group and pass rates of 50% and 75%, the
        interval clears zero on 74.5% of samples, and a winner is named with
        no such sentence on 67.5%. These rates are sums over every table,
        worked out exactly, and ``tests/test_compare.py`` repeats them.
        A Fisher p-value within a hair of the level is worked out again in
        integers, up to 20,000 items, so one exactly on the level does not
        reject. scipy gives 2 of 4 against 0 of 12 at 95% as
        0.04999999999999999, where the p-value is exactly 1/20.
        ``"bootstrap"`` resamples each group separately. It is a percentile
        bootstrap, and on skewed scores with small groups it covers less
        than it claims. In 5,000 simulated evals per setting, a 95% interval
        on exponential scores covered 92.6% of the time with 25 and 60
        items, 93.0% with 40 and 120, and 94.5% with 100 and 300. On normal
        scores with 30 and 90 items it covered 94.1%. Each figure has a
        Monte Carlo standard error between 0.3 and 0.4 points.
        ``examples/independent_bootstrap_coverage_study.py`` reproduces
        them. It needs at least 2 items in each group, and at least one
        group whose scores are not all the same. A group of one item, or
        two groups that are both constant, resample to a mean that never
        moves. It also needs groups large enough for a permutation test to
        reject at the level asked for, which is 2 / C(n_a + n_b, n_a)
        below 1 - confidence, the rule summary() uses for a test that
        rejects. At 95% that is 4 and 4, 3 and 5, or 2 and 8, and at 90%
        groups of 3 and 3, whose floor is exactly 0.1, are refused. It
        raises :class:`InsufficientDataError` otherwise and names sizes
        that would do. The minimum refuses only samples on which no test
        could reject. It does not make small groups accurate. In a seeded
        study of 4,000 samples per size with no difference at all, the 95%
        interval excluded zero on 23.9% of samples with groups of 2 and 8,
        16.4% with 3 and 5, 14.4% with 4 and 4, 12.8% with 5 and 5 and 8.8%
        with 10 and 10, all of which are accepted. Groups of 2 and 7, which
        are refused, gave 24.4%, about the same as 2 and 8. A group of 2
        is accepted beside 8 and still clears zero on about a quarter of
        samples. ``examples/small_sample_bootstrap_study.py`` reproduces
        these figures. A resampled difference that is zero up to
        floating-point rounding counts as zero, as in
        :func:`compare_paired`, and so does one within the storage bounds
        of float32 or float16 scores, worked out as there. Each group's
        mean bound is read through the draw that made its mean. On 0/1
        scores a winner the interval names is checked against Fisher's
        exact test, as with ``"score"``, and its p-value is in
        ``exact_p_value``. On 4 of 4 against 1 of 4 the interval runs
        from 25% to 100%, and Fisher's p-value is 1/7.
        ``"t"`` is Welch's t interval, which does not assume equal variance.
        It needs at least 2 items per group and at least one group that
        varies, and raises :class:`InsufficientDataError` otherwise. It is
        for continuous scores and refuses 0/1 data, where it can print a
        bound past 100%. Use ``"score"`` for 0/1 data.
        With every method the difference reported is zero when it is zero
        up to floating-point rounding, or when its size is at most the two
        groups' mean storage bounds added. So two groups of twenty float32
        scores near 1e6 in half points, whose means differ by 0.025, can
        give a difference of 0 with ``"t"``, where float64 gives 0.025.
        They do when 16 or more of the 40 scores are not whole numbers,
        since each such score carries 0.03125 and a whole number carries
        none. The notes on :func:`compare_paired` give the limits of that
        rule.
    confidence
        Nominal coverage, a number strictly between 0 and 1, default 0.95.
    n_boot
        Bootstrap resamples, used by ``"bootstrap"`` only. It must be a
        positive whole number, and it is checked for every method.
    seed
        Seeds the bootstrap so results are reproducible. None, a
        non-negative whole number, or a numpy SeedSequence or Generator. It
        is checked for every method.

    Returns
    -------
    ComparisonResult
        With ``paired=False``. ``n`` is the total number of items across both
        groups. With the score method ``p_value`` is the pooled z test's.
        With the score method, and with the bootstrap on 0/1 scores,
        ``exact_p_value`` is Fisher's. Otherwise it is None.

    Raises
    ------
    InsufficientDataError
        The scores are valid but too few or too uniform for the method.
        It is a ValueError.
    ValueError
        The arguments are not valid, the method does not suit the data, or
        the scores are so large that the difference or a bound overflows.
    """
    n_boot = _check_n_boot(n_boot)
    _check_seed(seed)
    if method not in _INDEPENDENT_METHODS:
        raise ValueError(
            f"method must be one of {_INDEPENDENT_METHODS}, got {method!r}"
        )
    confidence = _check_confidence(confidence)

    x, x_widths = _read_scores(a, "a")
    y, y_widths = _read_scores(b, "b")
    if x.size == 0 or y.size == 0:
        raise ValueError("a and b must not be empty")
    _check_finite(x, "a")
    _check_finite(y, "b")

    binary = _is_binary(x) and _is_binary(y)
    if method == "auto":
        method = "score" if binary else "bootstrap"

    n_total = int(x.size + y.size)
    # What float32 or float16 storage could have moved each score, and each
    # group with every two values that are one score made one value.
    x_bounds = _storage_bounds(x, x_widths)
    y_bounds = _storage_bounds(y, y_widths)
    x_same = _one_value_per_score(x, x_widths)
    y_same = _one_value_per_score(y, y_widths)
    difference = _difference_of_means(x, y, x_bounds, y_bounds)

    exact_p_value = None
    if method == "score":
        if not binary:
            raise ValueError("score needs binary 0/1 scores")
        ci_low, ci_high = _score_diff_ci(x, y, confidence)
        p_value = _two_proportion_p(x, y)
        exact_p_value = _fisher_p(x, y, confidence)
    elif method == "bootstrap":
        _refuse_independent_bootstrap(x_same, y_same, binary, x, y)
        # Scores too large to compute with are refused before the minimum,
        # as they were before it existed.
        _refuse_overflow("a and b", (x, y), difference)
        _refuse_small_groups(x.size, y.size, binary, confidence)
        # On Python floats, so a gap too large for a float is inf with no
        # warning.
        highest = float(max(np.max(x), np.max(y)))
        lowest = float(min(np.min(x), np.min(y)))
        reach = None
        if x_bounds is not None or y_bounds is not None:
            # The widest gap any resample could show beyond what storage
            # could have made.
            xb = 0.0 if x_bounds is None else x_bounds
            yb = 0.0 if y_bounds is None else y_bounds
            reach = (
                float(max(np.max(x - xb), np.max(y - yb)))
                - float(min(np.min(x + xb), np.min(y + yb)))
            )
        _refuse_rounding_sized(
            highest - lowest, x, y, reach=reach,
            narrow=_stored_as(x_widths, y_widths),
        )
        rng = np.random.default_rng(seed)
        # Every resample of a is drawn before any of b, as in 0.6.0.
        if reach is None:
            means_a = _resample_means(x, n_boot, rng)
            boot = _zero_up_to_rounding(
                means_a - _resample_means(y, n_boot, rng), x, y
            )
            ci_low, ci_high = _percentile_ci(boot, confidence, x, y)
        else:
            # Each resample's bound is the mean bound of each group, added,
            # read through the index matrices that drew its means.
            spread = 0.0
            if x_bounds is None:
                means_a = _resample_means(x, n_boot, rng)
            else:
                means_a, spread = _resample_means(x, n_boot, rng, x_bounds)
            if y_bounds is None:
                means_b = _resample_means(y, n_boot, rng)
            else:
                means_b, spread_b = _resample_means(y, n_boot, rng, y_bounds)
                spread = spread + spread_b
            boot = _zero_up_to_rounding(means_a - means_b, x, y, bounds=spread)
            ci_low, ci_high = _percentile_ci(
                boot, confidence, x, y, bounds=spread
            )
        p_value = _bootstrap_p(boot)
        if binary:
            exact_p_value = _fisher_p(x, y, confidence)
    else:  # "t"
        ci_low, ci_high, p_value = _welch(
            x, y, binary, confidence, x_same, y_same, x_bounds, y_bounds
        )

    _refuse_overflow("a and b", (x, y), difference, ci_low, ci_high, p_value)

    return ComparisonResult(
        difference=difference,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
        n=n_total,
        method=method,
        binary=binary,
        paired=False,
        confidence=confidence,
        n_boot=n_boot if method == "bootstrap" else None,
        exact_p_value=exact_p_value,
    )


# --------------------------------------------------------------------------
# Paired methods
# --------------------------------------------------------------------------

def _mcnemar(
    x: np.ndarray, y: np.ndarray, n: int, confidence: float
) -> ComparisonResult:
    """McNemar's test on the discordant pairs.

    Exact binomial below 25 discordant pairs, chi-square with the continuity
    correction at 25 and above. The threshold is a convention and the two
    answers sit close together near it, so the choice changes little. It is
    pinned by a test because an off-by-one here is invisible in the output.
    """
    a_hit = x.astype(bool)
    b_hit = y.astype(bool)
    n_a_only = int(np.sum(a_hit & ~b_hit))
    n_b_only = int(np.sum(~a_hit & b_hit))
    n_disc = n_a_only + n_b_only

    if n_disc == 0:
        # Nothing to test. The p-value is 1 by convention, and summary()
        # says plainly that the table was empty.
        p_value = 1.0
    elif n_disc < _EXACT_BELOW:
        p_value = _mcnemar_exact_p(n_a_only, n_b_only, confidence)
    else:
        stat = (abs(n_a_only - n_b_only) - 1.0) ** 2 / n_disc
        p_value = float(_stats.chi2.sf(stat, 1))

    difference = (n_a_only - n_b_only) / n
    ci_low, ci_high = _paired_proportion_ci(n_a_only, n_b_only, n, confidence)

    return ComparisonResult(
        difference=difference,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
        n=n,
        method="mcnemar",
        binary=True,
        paired=True,
        confidence=confidence,
        n_discordant=n_disc,
    )


def _tango_score(n_a_only: int, n_b_only: int, n: int, delta: float) -> float:
    """Tango's score statistic for the hypothesis that the difference is delta.

    The nuisance parameter is the rate of B-only items, and it is replaced by
    its maximum likelihood estimate under the hypothesis, which is the root
    of a quadratic. At delta=0 the whole thing collapses to

        (b - c) / sqrt(b + c)

    which is McNemar's statistic without the continuity correction. That is
    the property that keeps the interval and the test telling the same story.
    """
    b, c = n_a_only, n_b_only
    quad_a = 2.0 * n
    quad_b = -b - c + (2.0 * n - b + c) * delta
    quad_c = -c * delta * (1.0 - delta)
    disc = max(quad_b * quad_b - 4.0 * quad_a * quad_c, 0.0)
    q = (-quad_b + np.sqrt(disc)) / (2.0 * quad_a)

    num = b - c - n * delta
    den = n * (2.0 * q + delta * (1.0 - delta))
    if den <= 0:
        # Only at the edges of the range, where delta is barely possible.
        if num == 0:
            return 0.0
        return _EDGE_SCORE if num > 0 else -_EDGE_SCORE
    return num / np.sqrt(den)


def _paired_proportion_ci(
    n_a_only: int, n_b_only: int, n: int, confidence: float
) -> tuple[float, float]:
    """Tango's score interval on a paired difference in proportions.

    The bounds are the two values of the difference the data would just
    barely reject, found by solving the score statistic for +/- z. Tango
    (1998), "Equivalence test and confidence interval for the difference in
    proportions for the paired-sample design".

    The Wald interval is the obvious alternative and it is worse in two
    ways. It under-covers when the pass rates run near 1, which is where
    eval numbers usually sit. And with no discordant pairs its standard
    error is zero, so it returns a single point and claims two systems are
    identical on the strength of an empty table. The score interval stays
    wide there, which is the honest answer.
    """
    z = _stats.norm.ppf(1 - (1 - confidence) / 2)
    d_hat = (n_a_only - n_b_only) / n
    edge = 1.0 - 1e-9

    if d_hat <= -edge:
        lo = -1.0
    else:
        def below(delta: float) -> float:
            return _tango_score(n_a_only, n_b_only, n, delta) - z

        lo = (
            float(_optimize.brentq(below, -edge, d_hat))
            if below(-edge) > 0
            else -1.0
        )

    if d_hat >= edge:
        hi = 1.0
    else:
        def above(delta: float) -> float:
            return _tango_score(n_a_only, n_b_only, n, delta) + z

        hi = (
            float(_optimize.brentq(above, d_hat, edge))
            if above(edge) < 0
            else 1.0
        )

    return lo, hi


def _paired_bootstrap(
    x: np.ndarray,
    y: np.ndarray,
    n: int,
    binary: bool,
    confidence: float,
    n_boot: int,
    seed: Optional[int],
    shifts: Optional[np.ndarray] = None,
    bounds: Optional[np.ndarray] = None,
    narrow: str = "",
) -> ComparisonResult:
    """Percentile bootstrap of the mean per-item difference.

    Resample items, not systems. Each resample takes the pair (a_i, b_i)
    together, which is what keeps the shared item difficulty out of the
    interval.

    One item, or differences that are all the same, are refused. Every
    resample then has the same mean, and the interval of width
    zero that comes out reads as a difference known exactly. Two systems
    scored on one item each used to clear zero that way. Differences that
    differ only by the rounding of a and b count as all the same, so a
    decimal shift such as b = a - 0.1 is refused like an exact one.

    Fewer items that differ than ``_paired_minimum`` asks for are refused
    too, 6 at 95%. Two items used to give the interval from the smaller
    difference to the larger, which excluded zero on 49% of simulated
    samples with no difference at all. On 0/1 data a handful of discordant
    pairs among many items cleared zero the same way, where McNemar's exact
    p-value said nothing could be shown.

    ``shifts`` are the differences with every item where a and b give the
    same score set to zero, and ``bounds`` the storage bound of each, from
    ``_item_bounds``. They default to a - b with no bounds. With bounds, the differences count as
    all the same when one number lies within each one's bound of it, a
    mean counts as zero when its size is at most the mean bound of the
    items in it, and each resample's bound comes from the index matrix
    that drew its mean. ``narrow`` names the narrow types for messages.
    """
    d = x - y if shifts is None else shifts
    if binary:
        fix = (
            "Use method='mcnemar', which 'auto' already picks for 0/1 data "
            "and which gives a real interval here"
        )
    else:
        fix = (
            "Score more items, and check that one system's scores are not a "
            "shifted copy of the other's"
        )
    if n < 2:
        raise InsufficientDataError(
            f"a and b must hold at least {_paired_minimum(confidence)} paired "
            f"items for a bootstrap interval at {_level(confidence)}, got "
            f"{n}. Every resample of one item is that item, so the interval "
            f"would have width zero and say nothing about sampling error. "
            f"{fix}"
        )
    if _differ_only_by_rounding(d, x, y, bounds=bounds):
        raise InsufficientDataError(
            f"a - b must vary across items for a bootstrap interval, got {n} "
            f"differences {_all_the_same(d, x, y, stored_as=narrow)}. Every "
            f"resample then has the same mean difference, so the interval "
            f"would have width zero and say nothing about sampling error. "
            f"{fix}"
        )
    # Scores too large to compute with are refused before the minimum, as
    # they were before it existed, since that is a problem with the input.
    difference = _zero_up_to_rounding(np.mean(d), x, y, bounds=_mean_of(bounds))
    _refuse_overflow("a and b", (x, y), difference)
    _refuse_few_differences(
        d, x, y, confidence, "bootstrap",
        fix if binary else (
            "Score more items. Every distribution-free paired interval needs "
            "the same minimum"
        ),
    )
    _refuse_rounding_sized(
        float(np.max(np.abs(d))), x, y, reach=_paired_reach(d, bounds),
        narrow=narrow,
    )
    rng = np.random.default_rng(seed)
    if bounds is None:
        boot = _zero_up_to_rounding(_resample_means(d, n_boot, rng), x, y)
        ci_low, ci_high = _percentile_ci(boot, confidence, x, y)
    else:
        means, spread = _resample_means(d, n_boot, rng, bounds=bounds)
        boot = _zero_up_to_rounding(means, x, y, bounds=spread)
        ci_low, ci_high = _percentile_ci(boot, confidence, x, y, bounds=spread)
    p_value = _bootstrap_p(boot)
    _refuse_overflow("a and b", (x, y), difference, ci_low, ci_high, p_value)
    exact_p_value = None
    if binary:
        a_hit = x.astype(bool)
        b_hit = y.astype(bool)
        exact_p_value = _mcnemar_exact_p(
            int(np.sum(a_hit & ~b_hit)), int(np.sum(~a_hit & b_hit)),
            confidence,
        )

    return ComparisonResult(
        difference=difference,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
        n=n,
        method="bootstrap",
        binary=binary,
        paired=True,
        confidence=confidence,
        n_boot=n_boot,
        exact_p_value=exact_p_value,
    )


def _wilcoxon(
    x: np.ndarray, y: np.ndarray, binary: bool, confidence: float,
    shifts: Optional[np.ndarray] = None, bounds: Optional[np.ndarray] = None,
) -> ComparisonResult:
    """Wilcoxon signed-rank test with the Hodges-Lehmann shift.

    The effect size is the median of the Walsh averages of the per-item
    differences, and the interval comes from the signed-rank distribution.
    Building the Walsh averages costs n^2 memory. That is fine for eval sets
    and would not be for millions of rows.

    The test and the interval use the same distribution. Both are exact
    for 50 items or fewer with no zero differences and no two differences
    the same size, and both fall back to the normal approximation
    otherwise, tie correction included. Letting scipy pick the test on its
    own while the interval used the approximation would put a p-value and
    an interval from two different distributions on the same line.

    The same distribution does not make them agree about zero. The
    interval's ends are Walsh averages, and the test reads ranks. With tied
    differences, as on a rating scale, the interval can keep zero as an end
    point while the test rejects. summary() says when that happens.

    Rounding is read as no difference before anything else. Each
    difference within floating-point rounding of zero counts as a tie, and
    differences within rounding of one another share a size, so 0.3 - 0.2
    and 0.2 - 0.1 rank as one size. ``_ties_up_to_rounding`` applies the
    tolerance the bootstrap minimum uses. Before this a decimal tie such as
    0.1 + 0.2 - 0.3 counted as the smallest positive difference, which
    changed the ranks, the exact or approximate choice and the interval.

    For float32 or float16 scores, ``shifts`` and ``bounds`` are as for
    ``_paired_bootstrap``. An item where a and b give the same
    score is a tie. Sizes whose storage bounds overlap share a size, so
    float32 tenths rank as whole points do. The estimate is zero when its
    size is at most the bound of the Walsh averages it is taken from.

    Fewer items that differ than ``_paired_minimum`` asks for are refused,
    6 at 95%. With 5 the exact test cannot reach p below 0.0625, and three
    items used to give an interval clear of zero beside its own p of 0.25.

    Data with every item tied, up to rounding, gets the all-tied result
    below, the same as exact ties. Data whose non-zero differences take one
    or two distinct values never reaches here. compare_paired turns it
    away with InsufficientDataError, and this is why. Two
    distinct differences, say plus and minus one, give Walsh averages of
    only minus one, zero and one, so the interval can land nowhere else.
    On 600 simulated binary samples it put a bound exactly on zero beside a
    rejecting p-value on 27% of them, which was 59% of the samples where
    the p-value rejected. The interval and the p-value disagreed about zero
    on 28% of 8,000 such samples. examples/compare_docstring_claims_study.py
    reproduces these figures, counting the samples the minimum above would
    refuse as well. No choice of variance fixes it, since the limit is the
    resolution of the estimate rather than its spread. Binary scores are the
    common case and McNemar answers the same question on them properly.
    """
    if shifts is None:
        shifts = x - y
    d, widest = _ties_up_to_rounding(
        shifts, x, y, bounds=bounds, with_bounds=True
    )
    if np.all(d == 0):
        # Every item tied, so nothing is left to rank and nothing was
        # analysed. The difference of 0, the p-value of 1 and n=0 are kept
        # from before 0.7.0. The bounds are NaN, since a zero-width interval
        # from no data would read as a difference known to be exactly zero.
        # crosses_zero is True for NaN bounds, and summary() has its own
        # sentence for this case.
        return ComparisonResult(
            difference=0.0,
            ci_low=float("nan"),
            ci_high=float("nan"),
            p_value=1.0,
            n=0,
            method="wilcoxon",
            binary=binary,
            paired=True,
            confidence=confidence,
        )

    _refuse_few_differences(
        shifts, x, y, confidence, "signed-rank",
        "Score more items. Every distribution-free paired interval needs "
        "the same minimum",
    )
    # Items the two systems tied on carry no sign, and the signed-rank test
    # drops them. The estimate and the interval drop them too, so all three
    # describe the same set of items.
    d_signed = d[d != 0]
    exact = _signed_rank_is_exact(d_signed)
    p_value = float(
        _stats.wilcoxon(d_signed, method="exact" if exact else "approx").pvalue
    )
    walsh = _walsh_averages(d_signed)
    difference = float(np.median(walsh))
    # The middle of an even number of averages is the mean of two of them,
    # so it can cancel in decimal and come out near 1e-17 in floats. It is
    # held to the rule for ties that the ranks go by, and to the storage
    # bound of the averages in the middle, blended as the median blends them.
    allowed = _rounding_tolerance(x, y)
    if bounds is not None:
        i, j = np.triu_indices(d_signed.size)
        held = widest[d != 0]
        allowed += _percentile_bounds(
            (d_signed[i] + d_signed[j]) / 2.0, (held[i] + held[j]) / 2.0,
            (0.5,),
        )[0]
    if abs(difference) <= allowed:
        difference = 0.0
    ci_low, ci_high = _signed_rank_ci(
        walsh,
        d_signed.size,
        confidence,
        exact,
        0.0 if exact else _tie_correction(d_signed),
    )
    _refuse_overflow("a and b", (x, y), difference, ci_low, ci_high, p_value)

    return ComparisonResult(
        difference=difference,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
        # The items the two systems tied on are not in any of these numbers,
        # so they are not in the count either.
        n=int(d_signed.size),
        method="wilcoxon",
        binary=binary,
        paired=True,
        confidence=confidence,
    )


def _walsh_averages(d: np.ndarray) -> np.ndarray:
    """Sorted pairwise averages (d_i + d_j) / 2 for i <= j."""
    i, j = np.triu_indices(len(d))
    return np.sort((d[i] + d[j]) / 2.0)


def _signed_rank_is_exact(d_signed: np.ndarray) -> bool:
    """Whether the exact signed-rank distribution applies to these numbers.

    It needs every difference distinct in size, since ties break the ranking
    the distribution is built on. Zeros are already gone by this point. The
    size cap is scipy's own cutoff for the exact test.
    """
    if d_signed.size > _SIGNED_RANK_EXACT_MAX:
        return False
    magnitudes = np.abs(d_signed)
    return bool(np.unique(magnitudes).size == magnitudes.size)


def _signed_rank_counts(n: int) -> np.ndarray:
    """How many sign patterns give each possible rank sum.

    Under the null every one of the 2^n sign patterns is equally likely, so
    counting subsets of {1, ..., n} by their sum gives the whole null
    distribution. Counts stay whole numbers below 2^53 for n up to 50, so
    float64 holds them exactly.
    """
    counts = np.zeros(n * (n + 1) // 2 + 1)
    counts[0] = 1.0
    for rank in range(1, n + 1):
        counts[rank:] += counts[:-rank].copy()
    return counts


def _tie_correction(d_signed: np.ndarray) -> float:
    """The sum of t^3 - t over groups of differences with the same size.

    Tied magnitudes share an average rank, which cuts the spread of the
    signed-rank statistic. This is the quantity scipy subtracts from the
    variance to account for it, and groups of one contribute nothing.
    """
    _, sizes = np.unique(np.abs(d_signed), return_counts=True)
    return float(np.sum(sizes.astype(float) ** 3 - sizes))


def _signed_rank_trim(
    n: int, confidence: float, exact: bool, tie_correction: float = 0.0
) -> int:
    """How many Walsh averages to drop from each end of the sorted list.

    The number trimmed is the test's critical value, so the interval is
    close to the set of shifts the signed-rank test would not reject. Taking
    it from the same distribution as the p-value keeps the two on the same
    footing. They can still part at zero, since the interval's ends are
    Walsh averages and zero can sit on one of them while the test rejects.
    """
    if not exact:
        # Same variance scipy uses, tie correction included. Without the
        # correction the interval would be drawn from a wider distribution
        # than the p-value beside it, which on binary data, where every
        # difference is the same size, is most of the distribution.
        # scipy's approximate p-value carries no continuity correction, so
        # neither does this.
        z = _stats.norm.ppf(1 - (1 - confidence) / 2)
        spread = n * (n + 1) * (2 * n + 1) - tie_correction / 2.0
        sd = np.sqrt(max(spread, 0.0) / 24.0)
        return int(np.floor(n * (n + 1) / 4.0 - z * sd))

    counts = _signed_rank_counts(n)
    cdf = np.cumsum(counts) / counts.sum()
    eligible = np.nonzero(cdf <= (1 - confidence) / 2)[0]
    if eligible.size == 0:
        # The distribution is too coarse for this level to rule anything
        # out. That happens below the paired minimum, which _wilcoxon
        # refuses first, so this is a guard. Trimming nothing gives the
        # widest interval the data offer. R instead warns and reports the
        # level it could reach.
        return 0
    return int(eligible[-1])


def _signed_rank_ci(
    walsh: np.ndarray,
    n: int,
    confidence: float,
    exact: bool,
    tie_correction: float = 0.0,
) -> tuple[float, float]:
    """Distribution-free interval on the Hodges-Lehmann shift."""
    m = len(walsh)
    trim = _signed_rank_trim(n, confidence, exact, tie_correction)
    k = int(np.clip(trim, 0, (m - 1) // 2))
    return float(walsh[k]), float(walsh[m - 1 - k])


# --------------------------------------------------------------------------
# Independent methods
# --------------------------------------------------------------------------

def _constrained_rates(
    p1: float, n1: int, p2: float, n2: int, delta: float
) -> tuple[float, float]:
    """Maximum likelihood pass rates given that the difference is delta.

    The two rates are tied together by the hypothesis, so only one is free,
    and it is the root of a cubic. Farrington and Manning (1990) give the
    closed form used here. At delta=0 the root is the pooled pass rate,
    which is what makes the interval and the z test the same procedure.
    """
    t = n2 / n1
    a = 1.0 + t
    b = -(1.0 + t + p1 + t * p2 + delta * (t + 2.0))
    c = delta * delta + delta * (2.0 * p1 + t + 1.0) + p1 + t * p2
    d = -p1 * delta * (1.0 + delta)

    v = (b / a / 3.0) ** 3 - b * c / (6.0 * a * a) + d / a / 2.0
    s = np.sqrt(max((b / a / 3.0) ** 2 - c / a / 3.0, 0.0))
    if s == 0:
        q1 = -b / (3.0 * a)
    else:
        u = s if v > 0 else -s
        w = (np.pi + np.arccos(np.clip(v / u**3, -1.0, 1.0))) / 3.0
        q1 = 2.0 * u * np.cos(w) - b / a / 3.0
    return q1, q1 - delta


def _score_diff_stat(
    p1: float, n1: int, p2: float, n2: int, delta: float
) -> float:
    """Score statistic for the hypothesis that the difference is delta."""
    num = p1 - p2 - delta
    if num == 0:
        return 0.0
    q1, q2 = _constrained_rates(p1, n1, p2, n2, delta)
    var = q1 * (1.0 - q1) / n1 + q2 * (1.0 - q2) / n2
    if var <= 0:
        return _EDGE_SCORE if num > 0 else -_EDGE_SCORE
    return num / np.sqrt(var)


def _score_diff_ci(
    x: np.ndarray, y: np.ndarray, confidence: float
) -> tuple[float, float]:
    """Score interval for a difference of independent proportions.

    Mee (1984), with the constrained estimates solved as in Farrington and
    Manning (1990). It is built the same way as the paired case. The bounds
    are the two differences the data would just barely reject, so the
    interval and the p-value are one procedure rather than two.

    Miettinen and Nurminen (1985) give the same interval with the variance
    multiplied by N / (N - 1). That factor is left out here on purpose. The
    p-value reported beside this interval is the pooled two-proportion z
    test, whose variance carries no such factor, so adding it would pull the
    bounds slightly wider than the test and break the agreement that is the
    reason for using a score interval at all. Over 22,223 tables at eight
    pairs of group sizes the correction produced 26 disagreements with the
    test, where this version produces none. Exact coverage of the two
    matched to four decimals at four of five settings and differed by 0.002
    at the fifth. Miettinen-Nurminen intervals were 0.3 to 0.7 percent wider
    in expected width. examples/compare_docstring_claims_study.py
    reproduces these figures. Anyone wanting that variant should use the
    factor in both places, not one.

    Newcombe's square-and-add interval is the usual alternative and it is a
    fine interval. It came out of this package because it is built from two
    one-sample Wilson intervals, so nothing ties it to the two-sample test
    reported beside it, and the two can disagree about zero.
    """
    z = _stats.norm.ppf(1 - (1 - confidence) / 2)
    n1, n2 = int(x.size), int(y.size)
    p1, p2 = float(np.mean(x)), float(np.mean(y))
    d_hat = p1 - p2
    edge = 1.0 - 1e-9

    if d_hat <= -edge:
        lo = -1.0
    else:
        def below(delta: float) -> float:
            return _score_diff_stat(p1, n1, p2, n2, delta) - z

        lo = (
            float(_optimize.brentq(below, -edge, d_hat))
            if below(-edge) > 0
            else -1.0
        )

    if d_hat >= edge:
        hi = 1.0
    else:
        def above(delta: float) -> float:
            return _score_diff_stat(p1, n1, p2, n2, delta) + z

        hi = (
            float(_optimize.brentq(above, d_hat, edge))
            if above(edge) < 0
            else 1.0
        )

    return lo, hi


def _two_proportion_p(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sided score test on two independent proportions.

    The pooled variance is the maximum likelihood estimate under the null,
    which makes this the score test at a difference of zero and the same
    test that :func:`_score_diff_ci` inverts. It reads its p-value off the
    normal curve, so it is a large-sample test.
    """
    n1, n2 = int(x.size), int(y.size)
    p1, p2 = float(np.mean(x)), float(np.mean(y))
    pooled = (np.sum(x) + np.sum(y)) / (n1 + n2)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = (p1 - p2) / se
    return float(2 * _stats.norm.sf(abs(z)))


def _fisher_p(x: np.ndarray, y: np.ndarray, confidence: float) -> float:
    """Fisher's exact test on two groups of 0/1 scores, two-sided.

    It holds the total number of passes fixed and counts the ways they
    could fall into the two groups, as the exact McNemar test holds fixed
    the items that changed. So it holds its level at every group size and
    every common pass rate, with no search over that rate. The two-sided
    p-value adds up every split no more likely than the one observed, as
    scipy does. compare_independent sets it beside the score interval as a
    check on a winner the interval names. On groups of 2 and 2 the score
    interval clears zero on 2 passes against 0, where this test gives
    1/3 and no exact test can reject at 5%.

    Boschloo's and Barnard's exact tests reject more often. Each searches
    over the common pass rate. scipy's Barnard test took about 2 seconds on
    500 items per group and 47 seconds on 2,000. A version that sums over the
    total number of passes took 2.8 seconds on 10,000 per group and 48
    seconds on a million. Either would need a size cutoff, above which a
    winner would again go unchecked. scipy's Barnard test also drops tables
    whose statistic ties the observed one up to rounding, so on 1 pass of 1
    against 1 of 3 it gives 0.3125 where the full sum is 0.5.

    A p-value near the level is settled by :func:`_on_the_level`.
    """
    k1 = int(np.count_nonzero(x == 1))
    k2 = int(np.count_nonzero(y == 1))
    return _fisher_counts_p(
        k1, int(x.size), k2, int(y.size),
        _complement(confidence), _complement_fraction(confidence),
    )


def _fisher_counts_p(k1: int, n1: int, k2: int, n2: int, level: float,
                     exact_level: Fraction) -> float:
    """Fisher's two-sided p-value on k1 passes of n1 against k2 of n2.

    scipy's p-value, settled against the level by :func:`_on_the_level`.
    ``level`` is the float a p-value is read against and ``exact_level``
    the fraction it stands for. power.py reads the same rule for every
    table when it works out the chance of a plain winner.
    """
    table = [[k1, n1 - k1], [k2, n2 - k2]]
    p = float(min(_stats.fisher_exact(table).pvalue, 1.0))
    return _on_the_level(
        p, level, exact_level, n1 + n2,
        lambda: _fisher_fraction(k1, n1, k2, n2),
    )


def _fisher_fraction(k1: int, n1: int, k2: int, n2: int) -> Fraction:
    """Fisher's two-sided p-value as an exact fraction.

    Each split of the passes between the groups is weighted by its count
    of tables, C(n1, j) C(n2, passes - j). The weights run by a recurrence
    in integers, and the p-value adds the ones no larger than the observed
    split's. A tie is a tie exactly, where scipy allows a relative 1e-14.
    """
    passes = k1 + k2
    first = max(0, passes - n2)
    last = min(passes, n1)
    weight = math.comb(n1, first) * math.comb(n2, passes - first)
    seen = math.comb(n1, k1) * math.comb(n2, k2)
    total = 0
    for j in range(first, last + 1):
        if weight <= seen:
            total += weight
        if j < last:
            weight = (weight * (n1 - j) * (passes - j)
                      // ((j + 1) * (n2 - passes + j + 1)))
    return Fraction(total, math.comb(n1 + n2, passes))


def _mcnemar_exact_p(won_a: int, won_b: int, confidence: float) -> float:
    """McNemar's exact test, two-sided, on the items each system alone won.

    The binomial test on the items that changed, at every count of them.
    It is the test ``method="mcnemar"`` reports under _EXACT_BELOW of them.
    The paired bootstrap on 0/1 scores sets it beside its interval as a
    check on a winner the interval names.
    """
    return _mcnemar_counts_p(
        won_a, won_b, _complement(confidence),
        _complement_fraction(confidence),
    )


def _mcnemar_counts_p(won_a: int, won_b: int, level: float,
                      exact_level: Fraction) -> float:
    """That p-value, settled against the level by :func:`_on_the_level`.

    scipy gives 0.11846923828124999 for 11 against 4, which is exactly
    3883/32768 and a hair higher. ``level`` and ``exact_level`` are as for
    :func:`_fisher_counts_p`, and power.py reads the same rule when it
    looks for the tables the test rejects on.
    """
    changed = won_a + won_b
    if changed == 0:
        return 1.0
    smaller = min(won_a, won_b)
    p = float(min(2 * _stats.binom.cdf(smaller, changed, 0.5), 1.0))

    def exact() -> Fraction:
        term = tail = 1
        for i in range(smaller):
            term = term * (changed - i) // (i + 1)
            tail += term
        return min(Fraction(2 * tail, 2 ** changed), Fraction(1))

    return _on_the_level(p, level, exact_level, changed, exact)


# An exact p-value this close to the level, relative to it, is worked out
# again in integers. scipy's values sit a few units in the last place off,
# far inside this window.
_NEAR_THE_LEVEL = 1e-7

# The integer sums run up to this many items. At that size they took about
# a tenth of a second. Above it the float decides. Few p-values land this
# close to the level, so the sums rarely run.
_EXACT_ITEMS = 20_000


def _on_the_level(p: float, level: float, exact_level: Fraction,
                  items: int, exact) -> float:
    """An exact test's p-value, settled against the level.

    A test rejects only below the level, and summary() reads a p-value
    against ``level``, the float nearest it. scipy can store a p-value
    exactly on the level a few units in the last place low, where it reads
    as rejecting. 2 of 4 against 0 of 12 has a Fisher p-value of exactly
    1/20, and scipy gives 0.04999999999999999. So a p-value within
    _NEAR_THE_LEVEL of the level is worked out again as a fraction by
    ``exact``, and the float nearest that fraction is returned. Rounding
    to the nearest float never moves a value across the level the wrong
    way, except that one a hair below it can round onto it. That one is
    returned one step below the level, so it still reads as rejecting.
    Above _EXACT_ITEMS items the float decides.
    """
    if items > _EXACT_ITEMS or abs(p - level) > _NEAR_THE_LEVEL * level:
        return p
    value = exact()
    settled = float(value)
    if value < exact_level and not settled < level:
        settled = math.nextafter(level, 0.0)
    return settled


def _refuse_independent_bootstrap(
    x: np.ndarray, y: np.ndarray, binary: bool,
    x_stored: Optional[np.ndarray] = None,
    y_stored: Optional[np.ndarray] = None,
) -> None:
    """Refuse the samples a two-group percentile bootstrap cannot measure.

    A group of one resamples to the same mean every time, so its
    sampling error never enters the interval, which then reads narrower
    than the data support. Two constant groups resample to the same
    difference every time, an interval of width zero. One constant group
    beside one that varies is fine. The interval then carries the varying
    group's sampling error, which is all the data show. A group whose
    scores differ only by the rounding of its own scores counts as
    constant. ``x`` and ``y`` hold one value per score, from
    ``_one_value_per_score``, so a float32 0.1 and a float64 0.1 in one
    group are one score. ``x_stored`` and ``y_stored`` are the scores as
    stored, which set the size of the rounding, and default to ``x`` and
    ``y``.
    """
    x_stored = x if x_stored is None else x_stored
    y_stored = y if y_stored is None else y_stored
    score = (
        "Use method='score', which 'auto' already picks for 0/1 data and "
        "which gives a real interval here"
    )
    n1, n2 = int(x.size), int(y.size)
    if n1 < 2 or n2 < 2:
        fix = score if binary else "Score more items in the smaller group"
        raise InsufficientDataError(
            f"a and b must each hold at least 2 items for a bootstrap "
            f"interval, got {n1} and {n2}. The resampled mean of one item "
            f"never moves, so that group's sampling error would be left out "
            f"of the interval. {fix}"
        )
    if (_differ_only_by_rounding(x, x_stored)
            and _differ_only_by_rounding(y, y_stored)):
        fix = score if binary else (
            "Check that the scorers are not returning constants, or score "
            "more items"
        )
        if np.all(x == x[0]) and np.all(y == y[0]):
            rounding = ""
        else:
            rounding = (
                " up to floating-point rounding. Neither group spreads by "
                "more than rounding error in numbers its size, so neither "
                "carries any spread"
            )
        raise InsufficientDataError(
            f"a and b must not both be constant for a bootstrap interval, got "
            f"all {x[0]:g} in a and all {y[0]:g} in b{rounding}. Every "
            f"resample then has the same difference, so the interval would "
            f"have width zero and say nothing about sampling error. {fix}"
        )


def _refuse_small_groups(
    n1: int, n2: int, binary: bool, confidence: float
) -> None:
    """Refuse groups too small for a test of the difference to reject.

    A permutation test on groups of n1 and n2 cannot reach p below
    2 / C(n1 + n2, n1). While that is not below 1 - confidence, no test of
    the difference can reject, and the groups are refused. At 95% the
    smallest groups that pass are 4 and 4, 3 and 5, or 2 and 8. The message
    names sizes that would do, and names no level but the one asked for.

    Passing is necessary and it is not enough. With no difference at all,
    the 95% interval still excluded zero on 23.9% of samples with groups of
    2 and 8, which pass, and on 24.4% with 2 and 7, which do not. So no
    simulated rate separates the sizes refused here from those accepted,
    and the message quotes none. The compare_independent docstring gives
    the measured rates.
    """
    n1, n2 = int(n1), int(n2)
    if _can_split_apart(n1, n2, confidence):
        return
    conf = _level(confidence)
    alpha = _complement_fraction(confidence)
    ways = math.comb(n1 + n2, n1)
    small = min(n1, n2)
    # Both searches end, since 1 - confidence is above zero and the number
    # of splits grows without bound.
    each = next(m for m in itertools.count(2) if _can_split_apart(m, m, confidence))
    beside = next(
        m for m in itertools.count(small) if _can_split_apart(small, m, confidence)
    )
    sizes = (
        f"such as {each} in each group, or {beside} beside a group of {small}"
    )
    fix = (
        f"Use method='score', which 'auto' already picks for 0/1 data, or "
        f"score more items, {sizes}" if binary else
        f"Score more items, {sizes}"
    )
    raise InsufficientDataError(
        f"a and b must hold enough items for a bootstrap interval at "
        f"{conf} to be able to exclude zero, got {n1} and {n2}. "
        f"Those items fall into the two groups in {ways} ways, so a "
        f"permutation test of the difference cannot reach p below 2 / {ways} "
        f"= {2 / ways:.3g}, and rejecting at {conf} takes p below "
        f"{float(alpha):g}. {fix}"
    )


def _paired_minimum(confidence: float) -> int:
    """The fewest items that differ for a paired interval at ``confidence``.

    With m items that differ, a test that flips the sign of each difference
    sees 2^m equally likely patterns when the systems are level, and the
    two most extreme give its smallest two-sided p-value, 2^(1 - m). The
    minimum is the first m where that is below 1 - confidence, the rule
    summary() uses to say a test rejects. That is 5 at 90%, 6 at 95% and 8
    at 99%. At a level where 1 - confidence is a power of a half, such as
    75%, a floor equal to it does not count, so 3 items at 75% are refused.
    Below the minimum no such test can reject.

    The minimum is necessary and it is not enough. At the smallest accepted
    sizes the interval still clears zero with no difference more often than
    its level says, and the docstring of compare_paired gives the measured
    rates.
    """
    alpha = _complement_fraction(confidence)
    m = 1
    while Fraction(2, 2**m) >= alpha:
        m += 1
    return m


def _can_split_apart(n1: int, n2: int, confidence: float) -> bool:
    """Whether a permutation test on groups of n1 and n2 can reject.

    Its smallest two-sided p-value is 2 / C(n1 + n2, n1), from the two splits
    that put the largest values all in one group. It can reject when that is
    below 1 - confidence, the rule summary() uses, so 3 and 3 at 90%, whose
    floor is 2 / 20, cannot. The count is built one factor at a time and
    stops once it is large enough, so large groups cost almost nothing.
    """
    alpha = _complement_fraction(confidence)
    small, total = min(n1, n2), n1 + n2
    ways = 1
    for k in range(1, small + 1):
        ways = ways * (total - small + k) // k
        if Fraction(2, ways) < alpha:
            return True
    return False


def _few_shifts_fix(
    d: np.ndarray, x: np.ndarray, y: np.ndarray, binary: bool,
    confidence: float, bounds: Optional[np.ndarray] = None,
) -> str:
    """What to use when the signed-rank path refuses too few distinct shifts.

    McNemar for 0/1 data. Otherwise the paired bootstrap, but only when it
    would run on the same items. It refuses differences that are all the
    same up to rounding, fewer items that differ than _paired_minimum asks
    for, and differences that are all the size of rounding. Then the message
    says so and does not send the caller there. ``d`` and ``bounds`` are
    the differences and their storage bounds, as the bootstrap reads them.
    """
    if binary:
        return "Use method='mcnemar', which 'auto' already picks for 0/1 data"
    if _differ_only_by_rounding(d, x, y, bounds=bounds):
        return (
            "The bootstrap would refuse these items too, since every item "
            "differs by the same amount. Check that one system's scores are "
            "not a shifted copy of the other's"
        )
    need = _paired_minimum(confidence)
    differ = int(np.count_nonzero(np.abs(d) > _rounding_tolerance(x, y)))
    if differ < need:
        return (
            f"The bootstrap would refuse these items too, since they differ "
            f"on {differ} {_plural('item', differ)} and a paired interval at "
            f"{_level(confidence)} needs {need}. Score more items"
        )
    reach = _paired_reach(d, bounds)
    if _within_rounding(float(np.max(np.abs(d))) if reach is None else reach,
                        x, y):
        return (
            "The bootstrap would refuse these items too, since they differ by "
            "no more than floating-point rounding. Check that the two "
            "systems' scores are not the same numbers worked out two ways"
        )
    return (
        "Use method='bootstrap', which resamples the differences and does "
        "not need three distinct amounts"
    )


def _refuse_few_differences(
    d: np.ndarray, x: np.ndarray, y: np.ndarray, confidence: float, kind: str,
    fix: str,
) -> None:
    """Refuse paired differences with too few items that differ.

    Items on which the two systems tie, up to floating-point rounding, carry
    no sign, so they do not count toward the minimum.
    """
    need = _paired_minimum(confidence)
    differ = int(np.count_nonzero(np.abs(d) > _rounding_tolerance(x, y)))
    if differ >= need:
        return
    rounding = (
        "" if differ == np.count_nonzero(d) else
        " Differences within floating-point rounding of zero count as ties."
    )
    conf = _level(confidence)
    raise InsufficientDataError(
        f"a and b must differ on at least {need} items for a {kind} interval "
        f"at {conf}, got {differ}. Items on which the two tie "
        f"carry no sign.{rounding} With {differ} that differ, a test that "
        f"flips the sign of each difference sees {2 ** differ} equally likely "
        f"patterns when the systems are level, so it cannot reach p below "
        f"{2.0 ** (1 - differ):g}, and rejecting at {conf} takes p below "
        f"{float(_complement_fraction(confidence)):g}. {fix}"
    )


def _welch(
    x: np.ndarray, y: np.ndarray, binary: bool, confidence: float,
    x_same: Optional[np.ndarray] = None, y_same: Optional[np.ndarray] = None,
    x_bounds: Optional[np.ndarray] = None,
    y_bounds: Optional[np.ndarray] = None,
) -> tuple[float, float, float]:
    """Welch's t interval and p-value for two independent means.

    Three inputs are refused before any arithmetic. 0/1 data in both groups
    is the wrong method, since a t interval on pass rates can run past 100%
    (19 of 20 against 0 of 20 gave 84.5% to 105.5%). A group of one has no
    variance. Two constant groups have no standard error, which used to
    end in a bare ZeroDivisionError. A group whose scores differ only by
    floating-point rounding counts as constant. One constant group is fine,
    and the degrees of freedom fall to the other group's n - 1.

    The p-value is computed here from the same t statistic and degrees of
    freedom as the interval. scipy's ttest_ind gives the same number but
    warns about precision loss whenever a group is constant, which is a
    valid input here.

    The arithmetic reads the scores as stored. The test for constant groups
    reads ``x_same`` and ``y_same``, one value per score, and the
    difference of means is zero when it is within the storage bounds
    ``x_bounds`` and ``y_bounds``. See ``_difference_of_means``.
    """
    x_same = x if x_same is None else x_same
    y_same = y if y_same is None else y_same
    n1, n2 = int(x.size), int(y.size)
    if binary:
        raise ValueError(
            "a and b must be continuous scores for the t method, got 0/1 "
            "data in both. A t interval on a difference of pass rates can "
            "run past -100% or 100%, which is the error the score interval "
            "exists to avoid. Use method='score', which 'auto' already picks "
            "for 0/1 data"
        )
    if n1 < 2 or n2 < 2:
        raise InsufficientDataError(
            f"a and b must hold at least 2 items per group for the t method, "
            f"got {n1} and {n2}. One item has no variance to estimate. Score "
            f"more items in the smaller group"
        )
    # A group whose scores differ only by rounding has no spread, by the
    # rule the bootstrap minimums use. With both groups like that the
    # standard error is rounding error, and the interval would be a few
    # ulps wide.
    if (_differ_only_by_rounding(x_same, x)
            and _differ_only_by_rounding(y_same, y)):
        exact = np.all(x_same == x_same[0]) and np.all(y_same == y_same[0])
        rounding = "" if exact else ", up to floating-point rounding"
        raise InsufficientDataError(
            f"a and b must not both be constant for the t method, got all "
            f"{x_same[0]:g} in a and all {y_same[0]:g} in b{rounding}. Welch's interval "
            f"is built from the spread in each group, and with none in either "
            f"there is no standard error. Check that the scorers are not "
            f"returning constants, or score more items"
        )
    v1 = float(np.var(x, ddof=1)) / n1
    v2 = float(np.var(y, ddof=1)) / n2
    if v1 + v2 == 0:
        # At least one group varies, so a zero here is underflow in the
        # squared deviations.
        _refuse_underflow("a and b", "groups")
    se = np.sqrt(v1 + v2)
    # The Welch-Satterthwaite degrees of freedom, written with each group's
    # share of the variance. That is algebraically the textbook form, and it
    # never squares a variance, which overflows for scores past about 1e77.
    share_a = v1 / (v1 + v2)
    share_b = v2 / (v1 + v2)
    df = 1.0 / (share_a**2 / (n1 - 1) + share_b**2 / (n2 - 1))
    t_crit = _stats.t.ppf(1 - (1 - confidence) / 2, df=df)
    diff = _difference_of_means(x, y, x_bounds, y_bounds)
    p_value = float(2 * _stats.t.sf(abs(diff / se), df=df))
    return diff - t_crit * se, diff + t_crit * se, p_value


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------

def _difference_of_means(
    x: np.ndarray, y: np.ndarray, x_bounds=None, y_bounds=None
) -> float:
    """The mean of x minus the mean of y, zero when it is zero up to rounding.

    With storage bounds for either group, it is also zero when its size is
    at most the mean bound of x plus the mean bound of y, since storage
    could have moved each mean by that much.
    """
    bounds = None
    if x_bounds is not None or y_bounds is not None:
        bounds = (_mean_of(x_bounds) or 0.0) + (_mean_of(y_bounds) or 0.0)
    return _zero_up_to_rounding(np.mean(x) - np.mean(y), x, y, bounds=bounds)


def _paired_reach(d: np.ndarray, bounds) -> Optional[float]:
    """How far past its storage bound the largest difference reaches.

    None when there are no bounds. A resample's mean difference can be no
    further from zero than its mean bound plus this, so when this is
    within rounding every resample is zero.
    """
    if bounds is None:
        return None
    return float(np.max(np.abs(d) - bounds))


def _within_rounding(reach: Optional[float], x: np.ndarray, y: np.ndarray) -> bool:
    """True when ``reach`` is no further from zero than float64 rounding.

    A reach at or below zero counts, since every difference then sits
    inside its own storage bound.
    """
    return reach <= 0 or _zero_up_to_rounding(reach, x, y) == 0


def _refuse_rounding_sized(
    gap: float, x: np.ndarray, y: np.ndarray, reach: Optional[float] = None,
    narrow: str = "",
) -> None:
    """Refuse data on which every resampled difference is rounding error.

    ``gap`` is the largest difference any resample could reach. When that
    counts as zero under ``_zero_up_to_rounding``, so does every resample,
    and the interval would run from zero to zero. The minimums before this
    read a difference of up to 4 ulps as rounding, since it carries the
    rounding of one subtraction. A resampled mean carries its sum's too.

    For float32 or float16 scores ``reach`` is how far the widest gap goes
    past the storage bounds, and it decides in place of ``gap``. Every
    resample is zero when it is within rounding. ``narrow`` names the
    types for the message.
    """
    if not _within_rounding(gap if reach is None else reach, x, y):
        return
    if reach is not None and not _within_rounding(gap, x, y):
        cause = (
            f"Storing the scores as {narrow or 'a narrow float type'} can "
            f"move a mean by about as much"
        )
    else:
        cause = "A mean of numbers that size is off by about as much"
    raise InsufficientDataError(
        f"a and b must differ by more than floating-point rounding for a "
        f"bootstrap interval, got differences no larger than {gap:.3g} on "
        f"scores as large as {_largest(x, y):g}. {cause}, so the interval "
        f"would have width zero and say nothing about sampling error. Check "
        f"that the two systems' scores are not the same numbers worked out "
        f"two ways"
    )


def _bootstrap_p(boot: np.ndarray) -> float:
    """Two-sided bootstrap p-value.

    The share of resamples falling on the far side of zero, doubled. It
    cannot resolve past 1 / n_boot, so it is floored there rather than
    reported as zero. A resample on zero counts for both sides, so ``boot``
    comes here after ``_zero_up_to_rounding``.
    """
    n_boot = len(boot)
    tail = min(float(np.mean(boot <= 0)), float(np.mean(boot >= 0)))
    return float(min(max(2 * tail, 1.0 / n_boot), 1.0))
