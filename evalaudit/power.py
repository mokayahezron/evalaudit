"""What an eval could have found, and how big the next one has to be.

The question this module exists to answer comes after the result, not
before it. Someone hands you a finished eval, two systems, a difference
that did not reach significance, and asks whether that means the systems
are the same. Usually it does not. It means the eval was never large enough
to tell, and that was fixed before the first item was graded.

For paired binary data the size that matters is not the number of items.
McNemar reads only the pairs where the two systems disagree, and the rest
carry no information about which one is better. So the calculation runs on
the discordance rate. An eval with 500 items and 12 discordant pairs is a
12-item study, and 488 of those items did nothing but cost money.

That rate is a property of the two systems and the item set, so it cannot
be guessed from the pass rates. When it is not supplied these functions
stand in 0.3 and say so in the output. They never assume it quietly. Most
evals run below it, so the output calls it a conservative stand-in, except
where the difference at issue is at or above it or the output gives the
shipped test's power at the rate or at the effect. A lower rate can give
that test less power.

The baseline pass rate has no part in any of this, which is why
:func:`min_sample_size` takes the difference first and every other argument
by keyword only. A paired call reads ``min_sample_size(0.05)`` and passes
nothing it does not use. ``detectable_effect(500, 0.3)`` used to mean a
baseline of 0.3, which a paired design ignores. It is now a TypeError.

Every figure here is power for a named test. On paired data that is
McNemar's test, and on independent data the pooled two-proportion z test.
The verdict compare_paired and audit print reads a score interval instead.
On independent 0/1 data compare_independent also checks a winner against
Fisher's exact test, so a plain winner comes up less often than the
interval clears zero. On an even total, up to 10,000 items per group, the
summary gives the chance of a plain winner too, summed over every table. See
the Notes on :func:`detectable_effect` for how these relate.
"""

from __future__ import annotations

import functools
import math
import numbers
from decimal import Decimal
from fractions import Fraction
from typing import Optional

import numpy as np
from scipy import optimize as _optimize
from scipy import stats as _stats

from ._types import PowerResult, _independent_way
from .compare import _EXACT_BELOW, _NEAR_THE_LEVEL
from .compare import _fisher_counts_p, _mcnemar_counts_p

__all__ = ["detectable_effect", "min_sample_size"]

# Stands in when no discordance rate is supplied. Conservative in both
# directions, since a higher rate means a larger detectable difference and a
# larger required sample. Real evals usually run well under it, so the
# answers come out pessimistic rather than flattering. That is the safe way
# to be wrong when the question is what an eval could have found.
_DEFAULT_DISCORDANCE = 0.3

# The difference the summary prices out, so the reader has a familiar
# anchor beside the answer. Five points is the size people mean when they
# say a system improved.
_REFERENCE_DIFFERENCE = 0.05

# Room left at the top of the bracket when solving for an independent
# difference. The largest difference a baseline allows is 1 - baseline, and
# brentq needs the bracket to be a genuine interval.
_BRACKET_FLOOR = 1e-12

# brentq's tolerance on the difference. The sample size it feeds back into
# moves about 2n / difference per unit, so at eval sizes this leaves the
# roundtrip accurate to about 1e-8 of an item.
_SOLVER_XTOL = 1e-14

# Below this an independent difference is solved on a log scale, where the
# tolerance is relative. At _SOLVER_XTOL a root of 2e-12 was off by 0.01%,
# and every size past about 8e24 items returned _BRACKET_FLOOR itself. On a
# 50% baseline a difference this small takes about 7.8e12 items, and on a
# baseline of 0 about 1.6e7. Above it the search runs as it did before, and
# gives the same answers.
_SMALL_ROOT = 1e-6

# The step the log-scale search takes down from _SMALL_ROOT to bracket the
# root, and its tolerance on the log of the difference, which is a relative
# tolerance on the difference.
_SMALL_STEP = 1000.0
_LOG_XTOL = 1e-13


def detectable_effect(
    n: int,
    *,
    baseline: float = 0.5,
    power: float = 0.8,
    alpha: float = 0.05,
    paired: bool = True,
    discordance_rate: Optional[float] = None,
) -> PowerResult:
    """The smallest difference an eval of this size could have found.

    The audit direction. You are handed a completed evaluation and you want
    to know what it could ever have shown, whatever it happened to show.

    Parameters
    ----------
    n
        Items the eval ran. Paired comparisons when ``paired`` is True, and
        the total across both groups when it is False, which is the same
        convention :func:`evalaudit.compare_independent` uses for its ``n``.
        The only positional argument. Everything after it is keyword-only.
    baseline
        Pass rate of the system being compared against. Used only when
        ``paired`` is False. A paired binary calculation does not depend on
        it, so it is carried into the result and otherwise ignored. See
        Notes.
    power
        The chance of finding a difference that is really there. 0.8 is the
        convention.
    alpha
        Two-sided significance level. One so small that 1 - alpha / 2
        rounds to 1 in floating point, such as 1e-17, is refused, since the
        test's critical value is then infinite.
    paired
        True when both systems were run on the same items, which is how
        most evals are built. It must be True or False. None is refused,
        since there is no data here to infer the design from.
    discordance_rate
        Share of items the two systems disagree on. Paired designs only.
        When it is not supplied, 0.3 stands in and ``discordance_assumed``
        comes back True. See Notes.

    Returns
    -------
    PowerResult
        With ``solved_for="difference"``. Check ``attainable`` before
        reading ``difference``. A paired eval with too few pairs for the
        shipped McNemar test to reject, fewer than 6 at a 5% level, has no
        difference in reach. Nor does an eval at a discordance rate of 1
        whose number of pairs is a count that test cannot reject on. See
        Notes. On an independent design ``direction`` says
        whether the difference is a rise or a drop from the baseline, and
        ``rise`` and ``drop`` carry the smallest of each.

    Notes
    -----
    Paired binary power runs on the discordance rate, not on the number of
    items and not on the baseline. McNemar's test looks only at the pairs
    where one system passed and the other failed. Items both systems passed
    and items both failed drop out of the statistic entirely, so an eval
    with 500 items and 12 discordant pairs carries the information of a
    12-item study.

    The direction surprises people. A higher discordance rate makes the
    detectable difference larger, not smaller. Disagreement between the two
    systems is noise in the per-item comparison, so systems that agree on
    most items are the ones McNemar can separate sharply.

    The arithmetic is Connor's normal approximation, which is the standard
    published formula. evalaudit's own McNemar runs the continuity-corrected
    chi-square from 25 discordant pairs and the exact binomial below that,
    and both are a little conservative. Take the difference this formula
    reports for 80% power at a 5% level and a 30% discordance rate. The
    shipped test has a power of 0.757 there at 100 pairs, 0.770 at 220,
    0.779 at 500, 0.784 at 1,000 and 0.789 at 2,000. These are exact,
    summed over every table the eval could produce, and
    examples/mcnemar_power_study.py reproduces them. Across those sizes the
    shortfall falls as the eval grows, though not at every size between
    them. The power is 0.7705 at 200 pairs and 0.7696 at 220. Below 100
    pairs the shortfall has no steady trend. The power is 0.760 at 24
    pairs, the fewest at which this rate puts the difference in reach,
    0.772 at 30, 0.765 at 50 and 0.763 at 70. The test rejects on whole
    counts of discordant pairs, and below 25 of them it is the exact
    binomial, whose p-values move in coarse steps. So its power does not
    change smoothly with the size of the eval. No smaller difference
    reaches the requested power on this arithmetic.

    The same study sweeps 12 to 2,000 pairs and rates from 2% to 90%, all
    at 80% power and a 5% level. The shipped test fell short at each of the
    3,929 settings, with a power from 0.706 to 0.795. So the difference
    reported there is a floor, and the shipped test needs a little more to
    reach the power. At a rate of 100%, where every pair is discordant, it
    went over 0.800 at a few sizes, such as 0.812 at 17 pairs. At other
    powers and levels the formula can be off either way. Of the ten such
    settings the study looks at, the shipped test falls short at six and
    goes over at four. For example, 50 pairs at 90% power, a 5% level and a
    20% rate report 19.7 points, and the shipped test has a power of 0.936
    there. The summary calls the difference a floor only at 80% power and a
    5% level, from 12 to 2,000 pairs and at rates from 2% to 90%, which are
    the settings the study measured. Elsewhere it says the shipped test can
    land on either side.

    Below about a dozen pairs the approximation can be far off either way.
    At 8 pairs, a rate of 100%, 80% power and a 1% level, the shipped test
    has 0.907 at the difference the formula reports. At 6 pairs, a 90% rate
    and a 90-point difference the formula gives more than 80% power, and
    the shipped test has 0.531. On fewer pairs still, the shipped test
    cannot reject at all. With m discordant pairs all one way its exact
    p-value is 2 ** (1 - m), which is first below 0.05 at 6 pairs and below
    0.01 at 8. An eval with fewer pairs than that has nothing in reach at
    any discordance rate, whatever the formula says.

    A paired figure above the discordance rate is out of reach on the
    formula, since no difference can exceed the rate. The shipped test has
    its most power at a difference equal to the rate, where every
    discordant pair falls one way, and there it can reach the power the
    formula misses. On 220 pairs at a 5% rate and a 1% level the formula
    wants 5.1 points, and the shipped test has 0.863 at 5 points. The
    summary says so where that happens. Where the shipped test falls short
    there too, it says no difference of any size reaches the power.

    From 25 discordant pairs the test is the chi-square. Its smallest
    p-value at 25 pairs, about 1.6e-6, is larger than the exact test's at
    24, about 1.2e-7. Below a level of about 1.2e-7 the chi-square sets the
    fewest pairs. Between that and about 1.6e-6 the test can reject on a
    few counts under 25, and then on none until the chi-square catches up a
    few counts past 25. At 1e-6 it can reject on 21 to 24 pairs and from
    26, and not on 25. So 21 pairs are not too few there. At a rate of 100%
    every pair is discordant, and 25 pairs have nothing in reach. The
    normal approximation itself puts nothing in reach at 80% power on 23
    pairs or fewer at 1e-6, whatever the rate. On 21 to 23 pairs there the
    summary says that limit is the approximation's.

    The power is for a named test. On paired data it is McNemar's test,
    through Connor's normal approximation. On independent data it is the
    pooled two-proportion z test, through its normal approximation. The
    verdict that compare_paired and audit print reads an interval instead.

    For paired data that is Tango's score interval. At a difference of zero
    its statistic is McNemar's without the continuity correction, so it is
    a related procedure and a different one from the exact and corrected
    McNemar p-value the package reports. Near the boundary the two can
    disagree. With 4 discordant pairs all one way the interval clears zero
    while the exact p-value is 0.125. Power for McNemar is a guide to how
    often the interval clears zero. It is not a promise about it.

    For independent 0/1 data the score interval in compare_independent is
    built from the pooled z statistic, so at a confidence of 1 - alpha it
    clears zero exactly when that test rejects. The power figure is still a
    normal approximation to that test, so it is the interval's figure, and
    the interval can clear zero more or less often than it says.
    compare_independent names a plain winner only when Fisher's exact test
    rejects as well, and that happens less often. With 58 items in each
    group, pass rates of 50% and 75% and a 5% level, the interval clears
    zero on 79.9% of samples and a plain winner comes up on 74.3%. So
    ``plain_winner_power`` gives the chance of a plain winner at the
    smallest difference, summed over every table the two groups could
    produce. It is None on an odd total, which does not split into equal
    groups, and above 10,000 items per group, where the sum takes too
    long. The summary then says that the figures are the interval's and
    that the chance of a plain winner is not worked out. The chance can sit
    on either side of the power asked for. With 10,001 items in each group
    against a 0% baseline and 90% power, a plain winner comes up 95.0% of
    the time at the smallest difference.

    On an independent design ``n`` is the total, and the power is computed
    at n / 2 items per group, the even split. An odd total cannot split
    evenly, so 101 items run as 50.5 per group in the arithmetic, and the
    summary reports them as 50 in one group and 51 in the other. The figure
    assumes the even split. Groups of unequal size can have noticeably less
    power.

    The test is two-sided, so on an independent design both ways are
    searched. A rise can go up to 1 - baseline and a drop down to the
    baseline. Pass rates nearer 50% vary more, so on the approximation a
    change away from 50% has more power than the same change toward it. The
    figure reported is the smaller of the two, with its way in
    ``direction``. Against a 96%
    baseline 200 items cannot reach 80% power with a rise, since only 4
    points are left, and they reach it with a drop of about 11.75 points.
    Only when neither way reaches the power is nothing attainable.

    That verdict is the normal approximation's too, and on small groups the
    approximation can fall short where the test does not. With 10 items in
    each group and the defaults, nothing is attainable. Summed over every
    table, the interval clears zero on 82.8% of samples at 50 points and a
    plain winner comes up on 62.3%. A plain winner can reach the power as
    well. With 16 in each group and 95% power nothing is attainable, and a
    plain winner comes up on 96.2% of samples at 50 points. So the summary
    says the limit is the approximation's, there and where only one way is
    out of reach. On an even total up to 10,000 items per group it also says
    so where a plain winner reaches the power at the largest change. On an
    odd total it says that chance is not worked out. With 27 items and 90%
    power nothing is attainable, and a plain winner comes up at least 91.0%
    of the time at 50 points.

    Examples
    --------
    >>> detectable_effect(220, discordance_rate=0.3).difference
    0.10290...
    """
    n = _check_n(n)
    paired = _check_paired(paired)
    power, alpha = _check_power_and_alpha(power, alpha)
    baseline = _check_baseline(baseline)
    rate = _resolve_discordance(paired, discordance_rate)
    direction = rise = drop = None

    if paired:
        difference = _paired_difference(n, rate, alpha, power)
        if _too_few_pairs(n, alpha) or (
            rate == 1.0 and not _rejects_on(n, alpha)
        ):
            # The shipped test rejects on no table this eval could give.
            # With fewer pairs than the fewest it can reject on, that holds
            # at every rate. At a rate of 1 every pair is discordant, so the
            # count is n, and in the gap _fewest_pairs describes the test
            # rejects on no table of n discordant pairs.
            difference = float("nan")
        # <= rather than <, matching min_sample_size and _reference_size. A
        # difference equal to the discordance rate is the table where every
        # discordant pair fell the same way, c is zero and b is the whole
        # rate. That is a real point in the parameter space and the
        # arithmetic goes through it, so all three places treat it as
        # reachable.
        #
        # The two comparisons cannot be told apart by a test that goes
        # through this function. Landing on the tie needs the solved
        # difference to equal the rate in float, and a scan of eight rates
        # against every size from 2 to 4000 found no such n. The convention
        # is pinned where it is observable instead, on the min_sample_size
        # and _reference_size side, by
        # test_the_boundary_convention_is_the_same_in_all_three_places.
        attainable = bool(np.isfinite(difference) and difference <= rate)
        n_discordant = int(round(n * rate))
        n_per_group = None
    else:
        n_per_group = n / 2.0
        rise = _independent_difference(n_per_group, baseline, alpha, power)
        # A drop from the baseline is a rise from 1 - baseline, since the
        # pooled test treats pass and fail alike. Solving it that way keeps
        # the two ends of the scale exact mirrors of each other.
        drop = _independent_difference(
            n_per_group, 1.0 - baseline, alpha, power
        )
        difference, direction = _smaller_way(rise, drop)
        attainable = bool(np.isfinite(difference))
        n_discordant = None
    plain = None if paired else _plain_figure(
        n, baseline, difference, direction, alpha
    )

    return PowerResult(
        difference=float(difference),
        n=n,
        baseline=baseline,
        power=power,
        alpha=alpha,
        paired=paired,
        solved_for="difference",
        attainable=attainable,
        discordance_rate=rate,
        discordance_assumed=paired and discordance_rate is None,
        n_discordant=n_discordant,
        n_per_group=n_per_group,
        reference_difference=_REFERENCE_DIFFERENCE,
        n_for_reference=_reference_size(baseline, power, alpha, paired, rate),
        direction=direction,
        rise=rise,
        drop=drop,
        plain_winner_power=plain,
    )


def min_sample_size(
    mde: float,
    *,
    baseline: float = 0.5,
    power: float = 0.8,
    alpha: float = 0.05,
    paired: bool = True,
    discordance_rate: Optional[float] = None,
) -> PowerResult:
    """How many items it takes to find a difference of a given size.

    The design direction, for a team planning a run. It is the same
    relation :func:`detectable_effect` solves, turned around. Feed it a
    difference in reach that detectable_effect reports for n items, and it
    gives back n or slightly more, at any power and level, on any eval up
    to a billion items. Sizes round up to whole items, and the exact size
    can land a hair above a whole number. On a paired design the answer is
    n or n + 1. On an independent design, in the same direction, each group
    comes back as n / 2 rounded up or one item more. So an odd total comes
    back one higher, and an even total comes back as it was or two higher.
    Past a billion items, rounding in the search for an independent
    difference can move the answer a few items either way, and more on
    larger evals. A paired answer keeps to n or n + 1 up to about 10**15
    pairs, except at a level between about 1.2e-7 and 1.6e-6, where a
    count just under the gap described in the Notes comes back as the
    first count past it. At 1e-6 and a rate of 1, 24 pairs come back as 26.
    detectable_effect can report a drop, and this sizes a rise when one
    fits, so pass 1 - baseline to size a drop. A paired size is never below
    the fewest pairs at which the shipped McNemar test can reject, 6 at a
    5% level.

    Parameters
    ----------
    mde
        Minimum difference worth detecting, on the 0 to 1 scale. 0.05 is
        five points of pass rate. First because it is the only argument a
        paired design needs, and a paired design is the default. The only
        positional argument. Everything after it is keyword-only.
    baseline
        Pass rate of the system being compared against. Used only when
        ``paired`` is False, for the same reason given there. A paired call
        should leave it alone rather than pass a number that does nothing.
    power
        The chance of finding that difference when it is really there.
    alpha
        Two-sided significance level. One so small that 1 - alpha / 2
        rounds to 1 in floating point is refused. See Raises.
    paired
        True when both systems will be run on the same items. Nearly always
        worth doing, and it cuts the number of items sharply. It must be
        True or False. None is refused, since there is no data here to
        infer the design from.
    discordance_rate
        Share of items the two systems will disagree on. Paired designs
        only. When it is not supplied, 0.3 stands in and the result says so.

    Returns
    -------
    PowerResult
        With ``solved_for="n"``. ``n`` is paired comparisons for a paired
        design and the total across both groups for an independent one,
        with ``n_per_group`` carrying the split. On an independent design
        ``direction`` says whether the size is for a rise or a drop.

    Raises
    ------
    ValueError
        When the difference asked for cannot occur. A paired difference
        cannot exceed the discordance rate, since both come from the same
        discordant pairs. A difference equal to the rate is allowed, since
        that is the table where every discordant pair fell the same way.
        An independent difference is refused only when a rise would push
        the second pass rate past 1 and a drop would push it below 0. A
        difference so small that the items it needs are too many for a
        float, such as 1e-160, is refused too. So is an alpha so small that
        1 - alpha / 2 rounds to 1 in floating point, such as 1e-17, since
        the test's critical value is then infinite. detectable_effect
        refuses that alpha the same way.

    Notes
    -----
    Everything in the Notes on :func:`detectable_effect` applies here. On
    the paired side the size comes from a normal approximation. At 80%
    power and a 5% level, from 12 to 2,000 pairs and at rates from 2% to
    90%, the shipped McNemar test fell short of the power at every setting
    the study there looked at, so it can need a few more pairs than this.
    At other powers and levels the size can be too low or too high. A
    difference of 0.197 at 90% power, a 5% level and a 20% rate is sized at
    50 pairs, and 46 pairs already give the shipped test 90%. A 5-point
    difference at the defaults is sized at 940 pairs, and the shipped test
    has a power of 0.784 there. The summary asks for room above the size.

    A paired size is never below the fewest discordant pairs on which the
    shipped test can reject, 6 at a 5% level and 8 at 1%. At a level
    between about 1.2e-7 and 1.6e-6 the test rejects on a few counts under
    25, on none from 25 for a few counts, and on every count after that. A
    size there is never below the first count past that gap, 26 at 1e-6,
    so it is never a count the test cannot reject on. Below about a dozen
    pairs the approximation can still be far off either way.
    A 90-point difference at a 90% rate is sized at 6 pairs, and the
    shipped test has a power of 0.531 there. A 99.9-point difference at a
    rate of 100% is sized at 6 pairs too, and there it has 0.997. Plan for
    more pairs than the number returned when it is that small.

    The size is for a named test. Paired, it is McNemar's test through
    Connor's normal approximation. Independent, it is the pooled
    two-proportion z test through its normal approximation. The verdict in
    compare_paired and audit reads Tango's score interval on paired data,
    a related procedure that can disagree with McNemar near the boundary,
    so a size that gives McNemar this power is not a promise about the
    interval. On independent 0/1 data the score interval is built from the
    pooled z statistic and clears zero exactly when that test rejects at a
    confidence of 1 - alpha. So the size is the interval's.
    compare_independent names a plain winner only when Fisher's exact test
    rejects as well, so a plain winner comes up less often than the interval
    clears zero. Up to 10,000 items per group ``plain_winner_power`` gives its
    chance at the size and difference, summed over every table, and the
    summary prints it. A 25-point rise from 50% at 80% power is sized at
    58 per group, where a plain winner comes up 74.3% of the time.

    The size is rounded up to whole items. On an independent design each
    group is rounded up, so ``n`` is always twice ``n_per_group``.

    On an independent design the size is for a rise above the baseline
    when one fits, which is how the published two-proportion tables state
    it, and for a drop when only a drop fits. The summary names which. A
    drop from a baseline has the same power as a rise from 1 - baseline,
    so to size a drop when a rise would also fit, pass 1 - baseline. On
    a 30% baseline, sizing a 5-point drop is sizing a 5-point rise from
    70%.

    Examples
    --------
    >>> min_sample_size(0.05, discordance_rate=0.3).n
    940
    """
    mde = _check_mde(mde)
    paired = _check_paired(paired)
    power, alpha = _check_power_and_alpha(power, alpha)
    baseline = _check_baseline(baseline)
    rate = _resolve_discordance(paired, discordance_rate)
    direction = None

    if paired:
        if mde > rate:
            cause = (
                f"No discordance_rate was passed, so {rate} was assumed. A "
                f"difference of {mde} needs a rate of at least {mde}, so "
                f"pass the rate you expect if it is that high, or lower the "
                f"difference"
                if discordance_rate is None else
                "Either the rate is higher than the one given or the "
                "difference is not one these two systems can produce"
            )
            raise ValueError(
                f"a difference of {mde} cannot occur at a discordance rate "
                f"of {rate}. Both come from the same discordant pairs, so "
                f"the difference is at most the discordance rate. {cause}"
            )
        exact = _paired_size(rate, mde, alpha, power)
        if not math.isfinite(exact):
            raise _too_small_to_size(mde)
        n = max(int(np.ceil(exact)), _steady_pairs(alpha))
        n_discordant = int(round(n * rate))
        n_per_group = None
    else:
        direction = _independent_way(baseline, mde)
        if direction is None:
            raise ValueError(
                f"a difference of {mde} on a baseline of {baseline} puts the "
                f"second pass rate above 1 as a rise and below 0 as a drop. "
                f"Lower the difference to at most {max(baseline, 1 - baseline)}"
            )
        start = 1.0 - baseline if direction == "drop" else baseline
        per_group = float(np.ceil(_independent_size(start, mde, alpha, power)))
        # Each group can fit in a float while the two together do not.
        if not math.isfinite(2.0 * per_group):
            raise _too_small_to_size(mde)
        n = int(2 * per_group)
        n_discordant = None
        n_per_group = per_group
    plain = None if paired else _plain_figure(
        n, baseline, mde, direction, alpha
    )

    return PowerResult(
        difference=mde,
        n=n,
        baseline=baseline,
        power=power,
        alpha=alpha,
        paired=paired,
        solved_for="n",
        attainable=True,
        discordance_rate=rate,
        discordance_assumed=paired and discordance_rate is None,
        n_discordant=n_discordant,
        n_per_group=n_per_group,
        direction=direction,
        plain_winner_power=plain,
    )


# --------------------------------------------------------------------------
# Paired binary, McNemar
# --------------------------------------------------------------------------

def _rejects_on(count: int, alpha: float) -> bool:
    """Whether the shipped test rejects on any table of this many pairs.

    compare_paired runs the exact binomial below _EXACT_BELOW discordant
    pairs and the continuity-corrected chi-square from there. Each gives
    its smallest p-value when every pair falls one way. For the exact test
    that is 2 ** (1 - count), and for the chi-square it is the tail beyond
    (count - 1) ** 2 / count. The test rejects when that is below alpha. A
    p-value equal to alpha does not reject, the rule the paired interval
    minimum in compare follows.
    """
    if count < _EXACT_BELOW:
        return 2.0 ** (1 - count) < alpha
    return bool(_stats.chi2.sf((count - 1.0) ** 2 / count, 1) < alpha)


def _fewest_pairs(alpha: float) -> int:
    """The fewest discordant pairs on which the shipped test can reject.

    That is 5 at 10%, 6 at 5% and 8 at 1%. An eval of fewer pairs gives no
    table the test rejects on, at any discordance rate, so it has no power
    at any difference, whatever the normal approximation gives.

    Within each test the smallest p-value falls as the count grows. At
    _EXACT_BELOW the chi-square takes over, and its smallest p-value there
    is far larger than the exact test's at one pair fewer. So at a level
    between about 1.2e-7 and 1.6e-6 the test can reject on a few counts
    under _EXACT_BELOW, then on none from _EXACT_BELOW until the chi-square
    catches up. At 1e-6 it rejects on 21 to 24 pairs and from 26. This
    returns the first of those counts, 21 there. _steady_pairs gives the
    count from which every larger one rejects, 26 there.
    """
    count = 1
    while not _rejects_on(count, alpha):
        count += 1
    return count


def _too_few_pairs(n: int, alpha: float) -> bool:
    """Whether n is below _fewest_pairs(alpha), worked out in two steps.

    The exact test's smallest p-value falls as the count grows, and so does
    the chi-square's. So some count from 1 to n rejects exactly when the
    largest exact count in that range does, or n itself does. This never
    loops, so a summary can call it on a result built by hand.
    """
    exact = min(int(n), _EXACT_BELOW - 1)
    return not (_rejects_on(exact, alpha) or _rejects_on(int(n), alpha))


def _steady_pairs(alpha: float) -> int:
    """The fewest discordant pairs from which every larger count rejects.

    A paired size is never below it, so min_sample_size never returns a
    count the shipped test cannot reject on. It equals _fewest_pairs except
    at a level in the gap _fewest_pairs describes, where it is the first
    count past the gap, 26 at 1e-6.
    """
    fewest = _fewest_pairs(alpha)
    if fewest >= _EXACT_BELOW:
        return fewest
    first = _EXACT_BELOW
    while not _rejects_on(first, alpha):
        first += 1
    return fewest if first == _EXACT_BELOW else first


def _one_way_power(n: int, rate: float, alpha: float) -> float:
    """Exact power of the shipped test when every discordant pair falls one
    way.

    That is a difference equal to the discordance rate, the largest the rate
    allows. On any count of discordant pairs the two-sided test rejects more
    often the further the split moves from even, so this is the most power
    the test has at any difference at this rate. The count of discordant
    pairs is binomial in n and the rate, and m pairs all one way reject when
    _rejects_on(m) holds. Below _EXACT_BELOW the counts that reject run up
    from the first one, and from _EXACT_BELOW on they do too. So the power
    is the chance of a rejecting count under _EXACT_BELOW plus one upper
    tail. The tail starts at the first rejecting count, found by halving, so
    a result built by hand with a level of 0 or NaN gives 0 and does not
    loop.
    """
    n = int(n)
    exact = [
        count for count in range(1, min(n, _EXACT_BELOW - 1) + 1)
        if _rejects_on(count, alpha)
    ]
    total = float(_stats.binom.pmf(exact, n, rate).sum()) if exact else 0.0
    if n >= _EXACT_BELOW and _rejects_on(n, alpha):
        low, high = _EXACT_BELOW, n
        while low < high:
            middle = (low + high) // 2
            if _rejects_on(middle, alpha):
                high = middle
            else:
                low = middle + 1
        total += float(_stats.binom.sf(low - 1, n, rate))
    return total


# Up to this many pairs _shipped_power sums over every count of discordant
# pairs. Above it, it sums over the counts that carry all but _LEFT_OUT of
# the chance at each end.
_WHOLE_RANGE = 2_000
_LEFT_OUT = 1e-20


def _mcnemar_p(b, c) -> np.ndarray:
    """compare_paired's McNemar p-value, for arrays of tables.

    b pairs were won by one system alone and c by the other. This is the
    rule in compare_paired written for arrays. It is the exact two-sided
    binomial below _EXACT_BELOW discordant pairs, the continuity-corrected
    chi-square from there, and 1 when no pair is discordant. A test checks
    it against compare_paired table by table. compare_paired also settles
    an exact p-value near its level, which :func:`_first_rejecting` does
    for these.
    """
    b, c = np.broadcast_arrays(np.asarray(b, dtype=np.int64),
                               np.asarray(c, dtype=np.int64))
    m = b + c
    p = np.ones(m.shape)
    exact = (m > 0) & (m < _EXACT_BELOW)
    if exact.any():
        p[exact] = np.minimum(
            2 * _stats.binom.cdf(np.minimum(b, c)[exact], m[exact], 0.5), 1.0
        )
    large = m >= _EXACT_BELOW
    if large.any():
        p[large] = _stats.chi2.sf(
            (np.abs(b - c)[large] - 1.0) ** 2 / m[large], 1
        )
    return p


def _first_rejecting(counts: np.ndarray, alpha: float) -> np.ndarray:
    """For each count of discordant pairs, the fewest won by the leading
    system at which the shipped test rejects.

    The leading system wins more than half of them. From there each extra
    win lowers the p-value, under the exact test and under the chi-square,
    so the wins that reject run from this number up to the count. It is the
    count plus one where no split rejects. Every count is searched by
    halving at once. An exact p-value within _NEAR_THE_LEVEL of alpha is
    settled against it in integers, as compare_paired settles it.
    """
    m = np.asarray(counts, dtype=np.int64)
    exact_level = _as_written(alpha)
    low = m // 2 + 1
    high = m + 1
    while True:
        open_ = np.flatnonzero(low < high)
        if open_.size == 0:
            return low
        middle = (low[open_] + high[open_]) // 2
        losses = m[open_] - middle
        p = _mcnemar_p(middle, losses)
        rejects = p < alpha
        near = (m[open_] < _EXACT_BELOW) & (
            np.abs(p - alpha) <= _NEAR_THE_LEVEL * alpha
        )
        for i in np.flatnonzero(near):
            rejects[i] = _mcnemar_counts_p(
                int(middle[i]), int(losses[i]), alpha, exact_level
            ) < alpha
        high[open_] = np.where(rejects, middle, high[open_])
        low[open_] = np.where(rejects, low[open_], middle + 1)


def _shipped_power(n: int, rate: float, difference: float,
                   alpha: float) -> float:
    """Power of the shipped McNemar test at a paired difference, in the
    difference's direction.

    That is the chance compare_paired's McNemar test rejects with the
    system the difference favours ahead, summed over the tables of n pairs.
    The count of discordant pairs is binomial in n and the rate. Given that
    count, the leading system wins each discordant pair with chance
    (rate + difference) / (2 rate). Rejecting with the other system ahead
    is not counted, so this is never above the power to reject at all.

    At a difference equal to the rate every discordant pair goes one way,
    and this is :func:`_one_way_power`, the figure the summary gives.

    Up to _WHOLE_RANGE pairs the sum runs over every count of discordant
    pairs. Above that it runs over the counts between the two ends that
    each leave out less than 1e-20 of the chance. Leaving those terms out
    can only lower the figure, by at most about 2e-20. Rounding in floating
    point can move it either way. Against the exact power, worked out in
    rational arithmetic by :func:`_exact_shipped_power`, it came out within
    5e-15 on 3,360 settings up to 3,000 pairs and within 2e-15 on 30 from
    4,000 to 20,000 pairs. At 2,001, 30,000, 400,000 and 1,000,000 pairs it
    is within 1e-12 of the sum over every count, which the tests work out
    by another route. So this figure alone does not settle a power within
    a hair of the target. :func:`_shipped_reaches` does. It takes under a
    fifth of a second at a million pairs and about a third of a second at
    ten million.
    """
    n = int(n)
    if difference >= rate:
        return _one_way_power(n, rate, alpha)
    lead = min(max((rate + difference) / (2.0 * rate), 0.5), 1.0)
    if rate >= 1.0:
        counts = np.array([n])
        weights = np.ones(1)
    else:
        low, high = 0, n
        if n > _WHOLE_RANGE:
            low = int(_stats.binom.ppf(_LEFT_OUT, n, rate))
            high = n - int(_stats.binom.ppf(_LEFT_OUT, n, 1.0 - rate))
        counts = np.arange(max(low, 0), min(high, n) + 1)
        weights = _stats.binom.pmf(counts, n, rate)
    first = _first_rejecting(counts, alpha)
    return float(np.sum(weights * _stats.binom.sf(first - 1, counts, lead)))


# A shipped power this close to the target is worked out again in exact
# arithmetic before it is read against the target. The float sum came
# within 5e-15 of the exact power on every setting checked, far inside this
# window, so a float sum and an exact power on two sides of the target
# fall inside it.
_NEAR_THE_TARGET = 1e-9

# The exact power is worked out only up to this many pairs, and only while
# the pairs times the bits in the denominator of a table's chance stay
# under the second figure. At those limits it took up to a second and a
# half on the settings timed. It runs only on a power within
# _NEAR_THE_TARGET of the target, which is rare.
_EXACT_PAIRS = 3_000
_EXACT_BITS = 450_000


def _as_written(x: float) -> Fraction:
    """A float as the shortest decimal that gives it, as a fraction.

    That is the figure a user writes. A power of 0.8 is 4/5 and a rate of
    0.3 is 3/10, where the floats themselves sit a hair off both.
    """
    return Fraction(repr(float(x)))


def _exact_fits(n: int, rate: float, difference: float) -> bool:
    """Whether :func:`_exact_shipped_power` runs within the limits above."""
    if not (0 <= n <= _EXACT_PAIRS and math.isfinite(rate)
            and math.isfinite(difference) and 0.0 <= rate <= 1.0):
        return False
    share = _as_written(min(max(difference, 0.0), rate))
    den = math.lcm(_as_written(rate).denominator, share.denominator)
    return n * (2 * den).bit_length() <= _EXACT_BITS


@functools.lru_cache(maxsize=64)
def _exact_shipped_power(n: int, rate: float, difference: float,
                         alpha: float) -> Fraction:
    """:func:`_shipped_power` as an exact fraction.

    The rate and the difference are read as the decimals they were written
    as, by :func:`_as_written`. Whether every discordant pair goes one way
    is decided on the floats, as in the float sum. The tables that reject
    are the ones _rejects_on and _first_rejecting pick, as there too, and
    only the chances are exact. Each discordant pair goes to the leading
    system with chance
    (rate + difference) / 2, to the other with (rate - difference) / 2,
    and no pair is discordant with chance 1 - rate. Over a common
    denominator those are whole numbers. The sum over the counts of
    discordant pairs runs in whole numbers by Horner's rule. For each count
    m it needs the sum of the binomial terms in m from the first rejecting
    win up. That sum and its first term are carried from one count to the
    next, so every step costs a few products. A test checks the result
    against a sum over every table in fractions.
    """
    n = int(n)
    one_way = difference >= rate
    rate = _as_written(rate)
    if one_way:
        den = rate.denominator
        a = rate.numerator
        rest = den - a
        exact = {count for count in range(1, min(n, _EXACT_BELOW - 1) + 1)
                 if _rejects_on(count, alpha)}
        low = n + 1
        if n >= _EXACT_BELOW and _rejects_on(n, alpha):
            low, high = _EXACT_BELOW, n
            while low < high:
                middle = (low + high) // 2
                if _rejects_on(middle, alpha):
                    high = middle
                else:
                    low = middle + 1
        total = 0
        term = 1
        for m in range(n + 1):
            total = total * rest + (term if (m in exact or m >= low) else 0)
            term = term * a * (n - m) // (m + 1)
        return Fraction(total, den ** n)
    share = max(_as_written(difference), Fraction(0))
    den = math.lcm(rate.denominator, share.denominator)
    a = rate.numerator * (den // rate.denominator)
    e = share.numerator * (den // share.denominator)
    lead, lag, tie = a + e, a - e, 2 * (den - a)
    first = _first_rejecting(np.arange(n + 1), alpha).tolist()
    # At m discordant pairs, g is one under the first rejecting win, t is
    # the term at g wins and s the sum of the terms above g. Each term is
    # lead ** wins times lag ** losses times the multinomial coefficient of
    # n pairs split into wins, losses and the rest.
    g = first[0] - 1
    t = 1
    s = 0
    total = 0
    m = 0
    while True:
        total = total * tie + s
        if m == n:
            break
        s = (n - m) * ((lead + lag) * s + lead * t) // (m + 1)
        t = t * lag * (n - m) // (m + 1 - g)
        m += 1
        goal = first[m] - 1
        while g < goal:
            t = t * lead * (m - g) // ((g + 1) * lag)
            g += 1
            s -= t
        while g > goal:
            s += t
            t = t * g * lag // ((m - g + 1) * lead)
            g -= 1
    return Fraction(total, (2 * den) ** n)


def _shipped_reaches(n: int, rate: float, difference: float, alpha: float,
                     target: float, power: float) -> bool:
    """Whether the shipped test's power reaches the target.

    power is :func:`_shipped_power` at these settings, or
    :func:`_one_way_power` at a difference equal to the rate, which is the
    same figure. Where it is within _NEAR_THE_TARGET of the target it is
    worked out again in exact arithmetic, and a tie reaches the target. A
    power of exactly a half at 29 pairs, a 50% rate and a level of 1e-4
    reaches a target of a half, and a power 5e-10 under it does not. The
    target is read as the decimal it was written as, like the rate and the
    difference, so a target of 0.8 is 4/5. On 17 pairs at a 60% rate, a
    25% level and an effect of about 39.83 points the exact power is
    2.2e-17 above 4/5 and 2.2e-17 under the float 0.8, and it reaches 80%.
    Past the
    limits of :func:`_exact_fits` the float figure decides as it stands,
    and a NaN does not reach anything.
    """
    if not abs(power - target) <= _NEAR_THE_TARGET:
        return bool(power >= target)
    if not _exact_fits(int(n), float(rate), float(difference)):
        return bool(power >= target)
    exact = _exact_shipped_power(int(n), float(rate), float(difference),
                                 float(alpha))
    return exact >= _as_written(target)


def _power_paired(
    n: int, discordance_rate: float, difference: float, alpha: float
) -> float:
    """Power of McNemar's test, normal approximation.

    Under the hypothesis of no difference the count b - c has variance
    n * pi, and under the alternative it has n * (pi - delta^2). Writing the
    rejection rule in the first and the distribution in the second gives

        power = Phi((sqrt(n) delta - z sqrt(pi)) / sqrt(pi - delta^2))

    The chance of rejecting on the wrong side is dropped. It runs under
    1e-5 at any size a real eval reaches, and dropping it lets both entry
    points solve the same equation in closed form. Where detectable_effect
    finds a difference in reach, the two invert each other up to
    floating-point rounding and the rounding up to whole items.
    """
    z = _stats.norm.ppf(1 - alpha / 2)
    spread = discordance_rate - difference**2
    reach = np.sqrt(float(n)) * difference - z * np.sqrt(discordance_rate)
    if spread <= 0:
        # Every discordant pair falls the same way, so b - c is n * delta
        # for certain. The test rejects exactly when that clears the
        # critical value, as in _power_independent with both rates pinned.
        return 1.0 if reach > 0 else 0.0
    return float(_stats.norm.cdf(reach / np.sqrt(spread)))


def _paired_size(
    discordance_rate: float, difference: float, alpha: float, power: float
) -> float:
    """Pairs needed, Connor (1987).

        n = [z sqrt(pi) + z_beta sqrt(pi - delta^2)]^2 / delta^2

    Connor writes this with the discordant odds ratio in place of the
    difference. The two are the same formula after substituting
    delta = pi (psi - 1) / (psi + 1), and the test suite checks both routes
    land on the same integer.
    """
    z, z_beta = _critical_values(alpha, power)
    numerator = z * np.sqrt(discordance_rate) + z_beta * np.sqrt(
        discordance_rate - difference**2
    )
    # A difference near 1e-160 squares to nothing a float can divide by,
    # and the size comes out infinite. min_sample_size refuses it in words,
    # so numpy's warnings stay out of the way.
    with np.errstate(over="ignore", divide="ignore", under="ignore"):
        return float(np.float64(numerator) ** 2 / np.float64(difference) ** 2)


def _paired_difference(
    n: int, discordance_rate: float, alpha: float, power: float
) -> float:
    """Smallest difference reaching the requested power, in closed form.

    The power reaches the target where

        sqrt(n) delta - z sqrt(pi) = z_beta sqrt(pi - delta^2)

    Squaring that once gives a quadratic,

        (n + z_beta^2) delta^2 - 2 sqrt(n) z sqrt(pi) delta
            + pi (z^2 - z_beta^2) = 0

    and the root taken here is the one with z_beta's own sign in front of
    the square root, the expression below. The discriminant is
    pi z_beta^2 (n - z^2 + z_beta^2), so it goes negative on samples too
    small to separate the two critical values at all. There is no
    detectable difference there and the answer is NaN rather than a number.

    Squaring also lets in the roots of the same equation with -z_beta, the
    differences where the power is 1 - power. At the root taken here,
    sqrt(n) delta - z sqrt(pi) works out to

        sqrt(pi) z_beta (sqrt(n (n - z^2 + z_beta^2)) - z z_beta)
            / (n + z_beta^2)

    and that has z_beta's sign, as the equation needs, unless z_beta is
    positive and n is at most z^2. Below a power of a half z_beta is
    negative, the sign always holds, and this root is the smaller of the
    two, where the power first reaches the target. The power can fall back
    under the target at larger differences there, which does not change the
    smallest one. At a power of a half or more, an eval of at most z^2
    pairs is out of reach. A difference is at most pi, which is at most
    sqrt(pi), so sqrt(n) delta never clears z sqrt(pi) there, and the power
    stays under a half at every difference. The answer is NaN there too.
    Neither condition involves pi, so no discordance rate changes it.

    n is read as a float first. numpy keeps an int past 2**64 as a Python
    object, and np.sqrt has no loop for one.
    """
    n = float(n)
    z, z_beta = _critical_values(alpha, power)
    if z_beta >= 0 and n <= z**2:
        return float("nan")
    inner = n - z**2 + z_beta**2
    if inner < 0:
        return float("nan")
    reach = z * np.sqrt(n) + z_beta * np.sqrt(inner)
    return float(np.sqrt(discordance_rate) * reach / (n + z_beta**2))


# --------------------------------------------------------------------------
# Independent binary, two proportions
# --------------------------------------------------------------------------

def _power_independent(
    n_per_group: float, baseline: float, difference: float, alpha: float
) -> float:
    """Power of the two-proportion score test, equal groups.

    The null variance is pooled, which is the maximum likelihood estimate
    when the two rates are equal and the variance the test in
    :func:`evalaudit.compare_independent` actually uses. The alternative
    variance is not pooled, since under the alternative the rates differ.
    Same convention as the far tail in :func:`_power_paired`, dropped for
    the same reason.
    """
    z = _stats.norm.ppf(1 - alpha / 2)
    second = baseline + difference
    pooled = (baseline + second) / 2
    null_var = 2 * pooled * (1 - pooled)
    alt_var = baseline * (1 - baseline) + second * (1 - second)
    reach = abs(difference) - z * np.sqrt(null_var / n_per_group)
    if alt_var <= 0:
        # Both rates pinned at an edge, so the estimate cannot vary.
        return 1.0 if reach > 0 else 0.0
    return float(_stats.norm.cdf(reach / np.sqrt(alt_var / n_per_group)))


def _independent_size(
    baseline: float, difference: float, alpha: float, power: float
) -> float:
    """Items per group needed, the pooled normal approximation.

        n = [z sqrt(2 p q) + z_beta sqrt(p1 q1 + p2 q2)]^2 / delta^2

    The formula behind every published two-proportion sample size table,
    and the one statsmodels solves in
    ``samplesize_proportions_2indep_onetail``.
    """
    z, z_beta = _critical_values(alpha, power)
    second = baseline + difference
    pooled = (baseline + second) / 2
    numerator = z * np.sqrt(2 * pooled * (1 - pooled)) + z_beta * np.sqrt(
        baseline * (1 - baseline) + second * (1 - second)
    )
    # As in _paired_size, a size too large for a float comes back infinite
    # with no warning, and min_sample_size refuses it.
    with np.errstate(over="ignore", divide="ignore", under="ignore"):
        return float(np.float64(numerator) ** 2 / np.float64(difference) ** 2)


def _independent_difference(
    n_per_group: float, baseline: float, alpha: float, power: float
) -> float:
    """Smallest rise above the baseline reaching the requested power.

    Both variances move with the difference, so there is no closed form and
    this is a root of :func:`_power_independent`.

    The ceiling is 1 - baseline, since a pass rate cannot pass 1. A drop
    is this same calculation from 1 - baseline, and detectable_effect runs
    both. A root below _SMALL_ROOT is found by _small_independent_root.

    The power reaches the target where _independent_excess is at least
    zero. For the smallest rises d that excess is about
    -(z + z_beta) sqrt(2 p (1 - p)) on a baseline p, or about
    -(z + z_beta) sqrt(d) on a baseline of 0, and z + z_beta is positive
    whenever the power exceeds alpha. At a power of a half or more the
    excess is convex in the rise, so the rises that reach the target run
    from the root up to the ceiling. When even the ceiling falls short the
    answer is NaN. Below a power of a half the rises that reach it can stop
    short of the ceiling, so a ceiling that falls short sends the search to
    _independent_peak, and the answer is NaN only when the peak falls short
    too. The rises that reach the target form one run in both cases, so
    the bracket holds one root, the smallest rise.
    """
    ceiling = 1.0 - baseline
    if ceiling <= _BRACKET_FLOOR:
        return float("nan")

    def shortfall(difference: float) -> float:
        return _power_independent(n_per_group, baseline, difference, alpha) - power

    upper = ceiling
    if shortfall(ceiling) < 0:
        upper = _independent_peak(n_per_group, baseline, alpha, power)
        if upper is None or shortfall(upper) < 0:
            return float("nan")

    top = min(_SMALL_ROOT, upper)
    if shortfall(top) >= 0:
        return _small_independent_root(n_per_group, baseline, alpha, power, top)
    return float(
        _optimize.brentq(shortfall, _BRACKET_FLOOR, upper, xtol=_SOLVER_XTOL)
    )


def _independent_excess(
    difference: float, root_m: float, baseline: float, z: float, z_beta: float
) -> float:
    """How far a rise clears the power condition, for sqrt(m) = root_m.

        d sqrt(m) - z sqrt(null variance) - z_beta sqrt(alternative variance)

    The power reaches the target where this is at least zero. It is the
    condition of :func:`_power_independent` with both sides
    multiplied by sqrt(m), so no variance is divided down to nothing. A
    variance a hair below zero from rounding at the ceiling reads as zero.
    """
    second = baseline + difference
    pooled = (baseline + second) / 2
    null_var = max(2 * pooled * (1 - pooled), 0.0)
    alt_var = max(baseline * (1 - baseline) + second * (1 - second), 0.0)
    return (
        difference * root_m
        - z * math.sqrt(null_var)
        - z_beta * math.sqrt(alt_var)
    )


def _independent_peak(
    n_per_group: float, baseline: float, alpha: float, power: float
) -> Optional[float]:
    """The rise where _independent_excess peaks, below a power of a half.

    None at a power of a half or more, where the excess is convex and peaks
    at an end. Below a half z_beta is negative. Write p for the baseline
    and q for 1 - p. Both variances are quadratics in the rise d,

        null 2 p q + (q - p) d - d^2 / 2
        alt  2 p q + (q - p) d - d^2

    so the second derivative of the excess is

        z / (4 null^1.5) + z_beta (1 + 4 p q) / (4 alt^1.5)

    which is at least zero exactly while alt / null is at least
    k = ((-z_beta / z) (1 + 4 p q)) ** (2 / 3). alt / null is
    1 - d^2 / (2 null), and it falls as d grows, so the excess is convex up
    to the rise where alt / null is k and concave after it. Any peak short
    of the ceiling lies in the concave part, where a bounded search finds
    it. None when the concave part is empty.
    """
    if power >= 0.5:
        return None
    z, z_beta = _critical_values(alpha, power)
    ceiling = 1.0 - baseline
    p, q = baseline, ceiling
    k = ((-z_beta / z) * (1 + 4 * p * q)) ** (2.0 / 3.0)
    bend = 0.0
    if k < 1:
        # alt = k null is (1 - k / 2) d^2 - (1 - k)(q - p) d - 2 (1 - k) p q = 0.
        a = 1 - k / 2
        b = (1 - k) * (q - p)
        c = 2 * (1 - k) * p * q
        bend = (b + math.sqrt(b * b + 4 * a * c)) / (2 * a)
    if bend >= ceiling:
        return None
    root_m = math.sqrt(n_per_group)
    found = _optimize.minimize_scalar(
        lambda d: -_independent_excess(d, root_m, baseline, z, z_beta),
        bounds=(max(bend, _BRACKET_FLOOR), ceiling),
        method="bounded",
        options={"xatol": _SOLVER_XTOL},
    )
    return float(found.x)


def _small_independent_root(
    n_per_group: float, baseline: float, alpha: float, power: float, top: float
) -> float:
    """The smallest rise reaching the power, when it is at most ``top``.

    On a baseline near a half only an eval of trillions of items gets here,
    and on a baseline of 0 or 1 one of tens of millions. The power
    condition of :func:`_power_independent` is solved with both sides
    multiplied by sqrt(m), for m items a group,

        d sqrt(m) = z sqrt(null variance) + z_beta sqrt(alternative variance)

    which is the same root. Divided by m, a variance near zero underflowed
    at 10**300 items. The search runs on the log of d, so its tolerance is
    relative. It steps down from ``top`` by _SMALL_STEP until the condition
    fails, which brackets the root. Near a difference of zero the right side
    is the larger, since z + z_beta > 0 whenever the power exceeds alpha, so
    the steps end before d reaches zero.
    """
    z, z_beta = _critical_values(alpha, power)
    root_m = math.sqrt(n_per_group)

    def excess(difference: float) -> float:
        return _independent_excess(difference, root_m, baseline, z, z_beta)

    high, low = top, top / _SMALL_STEP
    while excess(low) >= 0:
        high, low = low, low / _SMALL_STEP
        if low == 0.0:
            # Every float above zero reaches the power. Nothing smaller
            # than the last one tried can be written down.
            return high
    found = _optimize.brentq(
        lambda u: excess(math.exp(u)), math.log(low), math.log(high),
        xtol=_LOG_XTOL,
    )
    return math.exp(found)


def _smaller_way(rise: float, drop: float) -> tuple[float, Optional[str]]:
    """The smaller of the two roots and the way it runs.

    NaN on a side means no change that way reaches the power. The two are
    equal only on a baseline of exactly a half, where both come from one
    calculation, and that reads as "either".
    """
    if np.isnan(rise) and np.isnan(drop):
        return float("nan"), None
    if np.isnan(drop) or rise < drop:
        return rise, "rise"
    if np.isnan(rise) or drop < rise:
        return drop, "drop"
    return rise, "either"


# --------------------------------------------------------------------------
# Independent binary, the chance of a plain winner
# --------------------------------------------------------------------------

# Up to this many items per group the chance of a plain winner is summed
# over the tables two equal groups could produce. At this size the sum took
# about a quarter of a second, and at twice it about half a second.
_PLAIN_GROUPS = 10_000

# The tables are summed in blocks of this many counts for the leading
# group, so memory stays bounded at the largest groups.
_PLAIN_ROWS = 512

# The chance is worked out in exact arithmetic only up to this many items
# per group. At this size it took up to a second and a half on the settings
# timed. It runs only on a chance within _NEAR_THE_TARGET of the target,
# which is rare.
_EXACT_PLAIN_GROUPS = 750


def _plain_figure(n: int, baseline: float, difference: float,
                  direction: Optional[str], alpha: float) -> Optional[float]:
    """The chance of a plain winner at an independent figure, or None.

    ``direction`` says whether ``difference`` runs up or down from
    ``baseline``. None where there is no difference to sum at, on an odd
    total, which does not split into equal groups, and above
    _PLAIN_GROUPS items per group.
    """
    if (direction is None or not math.isfinite(difference)
            or difference <= 0.0 or n % 2 or n // 2 > _PLAIN_GROUPS):
        return None
    if direction == "drop":
        low, high = baseline - difference, baseline
    else:
        low, high = baseline, baseline + difference
    if low < 0.0 or high > 1.0:
        return None
    return _plain_winner_power(n // 2, float(low), float(high), float(alpha))


@functools.lru_cache(maxsize=256)
def _plain_winner_power(m: int, low: float, high: float,
                        alpha: float) -> float:
    """Chance that compare_independent names a plain winner, two groups of m.

    One group passes each item with chance ``high`` and the other with
    chance ``low``. At a confidence of 1 - alpha, compare_independent names
    the first a plain winner when the score interval clears zero and
    Fisher's exact test rejects as well. The interval clears zero exactly
    when the pooled z test rejects, so the rule here is the pooled z
    p-value, worked out as compare_independent works it out, and Fisher's
    p-value, both below alpha. A test checks this rule against
    compare_independent table by table. The other group named the winner
    is not counted, so this is never above the power of the z test itself.

    The sum runs over the counts of passes in each group, leaving out the
    counts at each end that carry under 1e-20 of the chance. That can only
    lower the figure, by at most about 4e-20. Rounding in floating point
    can move it either way, so :func:`_plain_reaches` settles a figure near
    a target.
    """
    high_first, high_last = _kept_counts(m, high)
    low_first, low_last = _kept_counts(m, low)
    highs = np.arange(high_first, high_last + 1)
    lows = np.arange(low_first, low_last + 1)
    high_weights = _stats.binom.pmf(highs, m, high)
    low_weights = _stats.binom.pmf(lows, m, low)
    total = 0.0
    for start, plain in _plain_tables(m, highs, lows, alpha):
        total += float(np.sum(
            high_weights[start:start + _PLAIN_ROWS, None]
            * low_weights[None, :] * plain
        ))
    return total


def _plain_tables(m: int, highs: np.ndarray, lows: np.ndarray, alpha: float):
    """Which tables of two groups of m name a plain winner, in blocks.

    ``highs`` are the counts of passes in the leading group and ``lows``
    those in the other, each running up by one. Each block is the row it
    starts at and a table of True and False, one row for each count in the
    leading group. For each total of passes, Fisher's test rejects from
    some count in the leading group upward, which :func:`_fisher_firsts`
    finds for every total at once.
    """
    least = int(highs[0] + lows[0])
    firsts = _fisher_firsts(
        m, np.arange(least, int(highs[-1] + lows[-1]) + 1), alpha
    )
    for start in range(0, highs.size, _PLAIN_ROWS):
        h = highs[start:start + _PLAIN_ROWS, None].astype(float)
        k = lows[None, :].astype(float)
        p1 = h / m
        p2 = k / m
        pooled = (h + k) / (2 * m)
        se = np.sqrt(pooled * (1 - pooled) * (1 / m + 1 / m))
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (p1 - p2) / se
            p = np.where(se == 0, 1.0, 2 * _stats.norm.sf(np.abs(z)))
        sums = (highs[start:start + _PLAIN_ROWS, None] + lows[None, :])
        yield start, (h > k) & (p < alpha) & (
            highs[start:start + _PLAIN_ROWS, None] >= firsts[sums - least]
        )


@functools.lru_cache(maxsize=64)
def _exact_plain_winner_power(m: int, baseline: float, difference: float,
                              direction: str, alpha: float) -> Fraction:
    """:func:`_plain_winner_power` as an exact fraction.

    The baseline and the difference are read as the decimals they were
    written as, by :func:`_as_written`, and the other rate is their exact
    sum or difference. The largest rise a baseline leaves room for is worked
    out in floats as 1.0 - baseline, which is 0.19999999999999996 on a
    baseline of 0.8. So a rise at or above that float puts the other rate at
    exactly 1, as it does in the float sum. The tables are the ones
    :func:`_plain_tables` picks, as in the float sum, and only the chances
    are exact. Over a common denominator each count's chance is a whole
    number. A test checks the result against a sum over every table in
    fractions.
    """
    base, step = _as_written(baseline), _as_written(difference)
    if direction == "drop":
        low, high = max(base - step, Fraction(0)), base
    elif difference >= 1.0 - baseline:
        low, high = base, Fraction(1)
    else:
        low, high = base, min(base + step, Fraction(1))
    den = math.lcm(low.denominator, high.denominator)
    high_weights, low_weights = (
        _whole_weights(m, int(rate * den), den) for rate in (high, low)
    )
    # The chance of k or fewer passes in the lower group, as whole numbers.
    below = [0]
    for weight in low_weights:
        below.append(below[-1] + weight)
    counts = np.arange(m + 1)
    total = 0
    for start, plain in _plain_tables(m, counts, counts, alpha):
        # Each row's tables are read as runs of counts next to each other.
        edge = np.zeros((plain.shape[0], 1), dtype=np.int8)
        turns = np.diff(np.hstack([edge, plain.astype(np.int8), edge]))
        first, last = np.argwhere(turns == 1), np.argwhere(turns == -1)
        for (row, begin), (_, end) in zip(first.tolist(), last.tolist()):
            total += high_weights[start + row] * (below[end] - below[begin])
    return Fraction(total, den ** (2 * m))


def _whole_weights(m: int, passes: int, den: int) -> list:
    """The binomial chance of each count out of m at a rate of passes / den,
    times den ** m, which is a whole number."""
    fails = den - passes
    powers = [1]
    for _ in range(m):
        powers.append(powers[-1] * fails)
    weights, term = [], 1
    for k in range(m + 1):
        weights.append(term * powers[m - k])
        term = term * passes * (m - k) // (k + 1)
    return weights


def _plain_reaches(m: int, baseline: float, difference: float,
                   direction: str, alpha: float, target: float,
                   power: float) -> bool:
    """Whether the chance of a plain winner reaches the target.

    power is :func:`_plain_figure` at these settings. It is settled the way
    :func:`_shipped_reaches` settles the paired power. Within
    _NEAR_THE_TARGET of the target it is worked out again exactly, and a
    tie reaches the target as it was written. On 4 items per group against
    a baseline of 0% the chance at 95 points is 0.95 ** 4, which is exactly
    0.81450625, and the float sum came out a hair under that. Above
    _EXACT_PLAIN_GROUPS items per group the float figure decides.
    """
    if (m > _EXACT_PLAIN_GROUPS
            or not abs(power - target) <= _NEAR_THE_TARGET):
        return bool(power >= target)
    exact = _exact_plain_winner_power(
        m, float(baseline), float(difference), direction, float(alpha)
    )
    return exact >= _as_written(target)


def _plain_at_the_limit(n: int, baseline: float, way: str, alpha: float,
                        target: float) -> tuple[Optional[float], bool]:
    """The chance of a plain winner at the largest rise or drop a baseline
    leaves room for, and whether it reaches the target.

    A pass more for the leading group, or one fewer for the other, never
    takes a plain winner away. So a plain winner comes up more often the
    further apart the two rates are, and no smaller change that way gives
    more than this. The summary reads it where the normal approximation puts
    every change that way out of reach.

    (None, False) where the chance is not worked out. That is where
    :func:`_plain_figure` gives none, and on a result built by hand whose
    level, baseline or power is not one the sum can use.
    """
    if not (0.0 < alpha < 1.0 and 0.0 <= baseline <= 1.0
            and math.isfinite(target) and n >= 2):
        return None, False
    room = baseline if way == "drop" else 1.0 - baseline
    chance = _plain_figure(n, baseline, room, way, alpha)
    if chance is None:
        return None, False
    return chance, _plain_reaches(
        n // 2, baseline, room, way, alpha, target, chance
    )


def _kept_counts(m: int, rate: float) -> tuple[int, int]:
    """The counts of passes out of m that carry all but _LEFT_OUT of the
    chance at each end."""
    if rate <= 0.0:
        return 0, 0
    if rate >= 1.0:
        return m, m
    first = int(_stats.binom.ppf(_LEFT_OUT, m, rate))
    last = m - int(_stats.binom.ppf(_LEFT_OUT, m, 1.0 - rate))
    return max(first, 0), min(last, m)


def _fisher_firsts(m: int, totals: np.ndarray, alpha: float) -> np.ndarray:
    """For each total of passes, the fewest in the leading group at which
    Fisher's exact test rejects, on two groups of m. m + 1 where none does.

    With equal groups the split of a total K is symmetric about K / 2, and
    its weights fall away from the middle. So the two-sided p-value at j
    passes past the middle is twice the chance of j or more, and it falls
    as j rises. The weights come from their ratios in log space, a block of
    totals at a time, out to well past where the p-value drops under alpha.
    A p-value within _NEAR_THE_LEVEL of alpha is read by compare's own rule
    instead, scipy's p-value settled against the level in integers, so a
    table on the level reads as it does in compare_independent.
    """
    firsts = np.empty(totals.size, dtype=np.int64)
    exact_level = _as_written(alpha)
    reach = float(_stats.norm.isf(alpha / 4.0)) + 8.0
    for start in range(0, totals.size, _PLAIN_ROWS):
        part = totals[start:start + _PLAIN_ROWS].astype(np.int64)
        middle = (part + 1) // 2
        top = np.minimum(part, m)
        spread = np.sqrt(
            np.maximum(part * (2 * m - part), 1) / (4.0 * max(2 * m - 1, 1))
        )
        width = int(min(int(np.max(top - middle)) + 1,
                        math.ceil(reach * float(np.max(spread))) + 3))
        j = middle[:, None] + np.arange(width)[None, :]
        inside = j <= top[:, None]
        jj = j[:, :-1].astype(float)
        kk = part[:, None].astype(float)
        up = (m - jj) * (kk - jj)
        down = (jj + 1) * (m - kk + jj + 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            steps = np.log1p((up - down) / down)
        steps = np.where(inside[:, 1:], steps, -np.inf)
        weights = np.exp(np.concatenate(
            [np.zeros((part.size, 1)), np.cumsum(steps, axis=1)], axis=1
        ))
        weights[~inside] = 0.0
        tails = np.cumsum(weights[:, ::-1], axis=1)[:, ::-1]
        whole = np.where(part % 2 == 0, 2 * tails[:, 0] - 1.0, 2 * tails[:, 0])
        p = np.minimum(2 * tails / whole[:, None], 1.0)
        p[:, 0] = 1.0
        rejects = (p < alpha) & inside
        near = inside & (np.abs(p - alpha) <= _NEAR_THE_LEVEL * alpha)
        for row, col in zip(*np.nonzero(near)):
            passes = int(j[row, col])
            rest = int(part[row]) - passes
            rejects[row, col] = _fisher_counts_p(
                passes, m, rest, m, alpha, exact_level
            ) < alpha
        found = rejects.any(axis=1)
        firsts[start:start + part.size] = np.where(
            found, middle + np.argmax(rejects, axis=1), m + 1
        )
    return firsts


# --------------------------------------------------------------------------
# Whether a design reaches a given difference
# --------------------------------------------------------------------------

def _smallest_that_way(result: PowerResult, difference: float) -> float:
    """The smallest difference reaching the power, on the side a difference
    is judged on.

    Paired, that is the difference detectable_effect reported when it is in
    reach, and NaN otherwise. Independent, it is the smallest rise when a
    rise this size fits and the smallest drop otherwise, which is how
    min_sample_size sizes a difference. NaN when that way has none or
    neither way fits.
    """
    if result.paired:
        return result.difference if result.attainable else float("nan")
    way = _independent_way(result.baseline, difference)
    if way is None:
        return float("nan")
    smallest = result.drop if way == "drop" else result.rise
    return float("nan") if smallest is None else float(smallest)


def _reaches(result: PowerResult, difference: float) -> bool:
    """Whether the design behind a detectable_effect result reaches its
    power at a given difference.

    The power at the difference is set against the target, with the formula
    this module sizes with. Paired, that is Connor's formula at the
    discordance rate the result ran on, and a difference above that rate is
    not reached. Independent, it is the pooled test on the way
    :func:`_smallest_that_way` picks.

    The power reaches the target exactly where the excess is at least zero.
    Paired, the excess is sqrt(n) delta - z sqrt(pi) - z_beta
    sqrt(pi - delta^2). Independent, it is :func:`_independent_excess`.
    The excess is below zero just above a difference of zero. At a power of
    a half or more it is convex, so the differences that reach the target
    run from the smallest one to the cap. Below a half the paired excess is
    concave, and the independent one is convex and then concave. So the
    excess can peak and fall back under zero before the cap, and the run
    can end early. Up to the peak of the excess, every difference at or
    above the smallest one reaches the target, and the smallest one
    decides there. The power formula can round to either side of the
    target at that root, and the smallest difference a summary quotes has
    to read as reached. Past the peak the power at the difference decides.

    Paired, the excess peaks at delta^2 = pi n / (n + z_beta^2).
    Independent, :func:`_independent_peak` finds its peak.
    """
    if result.paired and not difference <= result.discordance_rate:
        return False
    smallest = _smallest_that_way(result, difference)
    if not (math.isfinite(smallest) and smallest <= difference):
        return False
    if result.power >= 0.5:
        return True
    if result.paired:
        rate = result.discordance_rate
        _, z_beta = _critical_values(result.alpha, result.power)
        n = float(result.n)
        if difference <= math.sqrt(rate * n / (n + z_beta**2)):
            return True
        return _power_paired(n, rate, difference, result.alpha) >= result.power
    start = result.baseline
    if _independent_way(result.baseline, difference) == "drop":
        start = 1.0 - result.baseline
    m = result.n_per_group
    peak = _independent_peak(m, start, result.alpha, result.power)
    if peak is None or difference <= peak:
        return True
    return _power_independent(m, start, difference, result.alpha) >= result.power


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------

def _critical_values(alpha: float, power: float) -> tuple[float, float]:
    return _stats.norm.ppf(1 - alpha / 2), _stats.norm.ppf(power)


def _reference_size(
    baseline: float,
    power: float,
    alpha: float,
    paired: bool,
    discordance_rate: Optional[float],
) -> Optional[int]:
    """Items needed for the reference difference, for the summary to quote.

    None when that difference is not one the design could produce, drawn at
    exactly the bar :func:`min_sample_size` refuses at. The summary must
    never quote a size that function would decline to return. On an
    independent design it is priced the way that function prices it, as a
    rise when one fits and as a drop otherwise.
    """
    if paired:
        if discordance_rate is None or _REFERENCE_DIFFERENCE > discordance_rate:
            return None
        size = _paired_size(discordance_rate, _REFERENCE_DIFFERENCE, alpha, power)
        return max(int(np.ceil(size)), _steady_pairs(alpha))
    way = _independent_way(baseline, _REFERENCE_DIFFERENCE)
    if way is None:
        return None
    start = 1.0 - baseline if way == "drop" else baseline
    per_group = np.ceil(
        _independent_size(start, _REFERENCE_DIFFERENCE, alpha, power)
    )
    return int(2 * per_group)


def _check_paired(paired) -> bool:
    """paired as a bool, or a ValueError that says why.

    Any truthy value used to mean paired, so paired="no" gave the paired
    design and paired=None the independent one. audit reads None as "infer
    the design from the data", and these functions have no data to infer
    from. So only True and False are taken, numpy's included.
    """
    if not isinstance(paired, (bool, np.bool_)):
        raise ValueError(
            f"paired must be True or False, got {paired!r}. Pass True when "
            f"both systems ran on the same items and False when each ran on "
            f"its own. There is no data here to infer the design from."
        )
    return bool(paired)


def _resolve_discordance(
    paired: bool, discordance_rate: Optional[float]
) -> Optional[float]:
    if not paired:
        if discordance_rate is not None:
            raise ValueError(
                "discordance_rate applies to paired designs only. An "
                "independent comparison has no discordant pairs, since the "
                "two systems were never run on the same items. Drop the "
                "argument or set paired=True"
            )
        return None
    if discordance_rate is None:
        return _DEFAULT_DISCORDANCE
    discordance_rate = _check_number(discordance_rate, "discordance_rate")
    if not 0 < discordance_rate <= 1:
        raise ValueError(
            f"discordance_rate must be above 0 and at most 1, got "
            f"{discordance_rate}. It is the share of items the two systems "
            f"disagree on, and at 0 there is nothing for McNemar to read"
        )
    return discordance_rate


def _is_number(value) -> bool:
    """A real number or a Decimal, and not a bool.

    A bool counts as an int in Python, but True for a rate or a count is far
    more likely a slip than a request for 1. A Decimal is read as the float
    it holds, as the confidence level of every module function is.
    """
    return isinstance(value, (numbers.Real, Decimal)) and not isinstance(
        value, (bool, np.bool_)
    )


def _as_float(value) -> float:
    """float(value), with a Decimal NaN read as NaN.

    float() raises on a signalling Decimal NaN, so the caller would get
    Python's message about it in place of the one that says what to pass.
    """
    if isinstance(value, Decimal) and value.is_nan():
        return float("nan")
    return float(value)


def _check_number(value, name: str) -> float:
    """The value as a finite float, or a ValueError that names it.

    Every range check after this one compares floats. Without it a string
    raised a TypeError from the comparison and a NaN slipped through to a
    message about the range.
    """
    if not _is_number(value):
        raise ValueError(
            f"{name} must be a number, got {value!r}. Pass it as an int or "
            f"a float."
        )
    value = _as_float(value)
    if not math.isfinite(value):
        raise ValueError(
            f"{name} must be a finite number, got {value}. Check how it was "
            f"computed before passing it in."
        )
    return value


def _check_power_and_alpha(power: float, alpha: float) -> tuple[float, float]:
    alpha = _check_number(alpha, "alpha")
    power = _check_number(power, "power")
    if not 0 < alpha < 1:
        raise ValueError(
            f"alpha must be between 0 and 1, got {alpha}. It is the two-sided "
            f"significance level, and 0.05 is the convention."
        )
    if not 0 < power < 1:
        raise ValueError(
            f"power must be between 0 and 1, got {power}. It is the chance "
            f"of finding a real difference, and 0.8 is the convention."
        )
    if power <= alpha:
        raise ValueError(
            f"power must exceed alpha, got power={power} and alpha={alpha}. "
            f"A two-sided test rejects at the alpha rate when there is "
            f"nothing to find, so no sample size delivers less than that"
        )
    # Below about 1.1e-16, 1 - alpha / 2 rounds to 1 and the critical value
    # is infinite. Every size is then infinite and no difference is in
    # reach, whatever mde or n is, so alpha is named as the cause here.
    if not math.isfinite(_critical_values(alpha, power)[0]):
        raise ValueError(
            f"alpha must be large enough to compute with in floating point, "
            f"got {alpha}. At a level that small, 1 - alpha / 2 rounds to 1, "
            f"so the test's critical value is infinite and no size or "
            f"difference can be worked out. No eval tests at a level that "
            f"small, so check how alpha was computed"
        )
    return power, alpha


def _check_baseline(baseline: float) -> float:
    baseline = _check_number(baseline, "baseline")
    if not 0 <= baseline <= 1:
        raise ValueError(
            f"baseline must be a pass rate between 0 and 1, got {baseline}. "
            f"Pass the share of items the comparison system passes."
        )
    # Adding 0.0 turns -0.0 into 0.0, which the summary printed as -0%.
    return baseline + 0.0


def _check_mde(mde: float) -> float:
    mde = _check_number(mde, "mde")
    if not 0 < mde < 1:
        raise ValueError(
            f"mde must be a difference above 0 and below 1, got {mde}. It is "
            f"points of pass rate on the 0 to 1 scale, so five points is 0.05"
        )
    return mde


def _too_small_to_size(mde: float) -> ValueError:
    """The refusal for a difference whose size is too large for a float.

    Worded like the refusal of a count too large for a float in
    detectable_effect. It raised a bare OverflowError from int().
    """
    return ValueError(
        f"mde must be large enough to compute with in floating point, got "
        f"{mde}. Finding a difference that small would take more items than "
        f"a float can hold. No eval runs that many items, so check how mde "
        f"was computed"
    )


def _is_finite(value) -> bool:
    """Whether a number is finite, read without turning it into a float.

    A Decimal or a Fraction past the largest float is still a finite
    number. math.isfinite reads it as a float first, which turns the
    Decimal 1E+400 into inf and raises OverflowError for the Fraction.
    """
    if isinstance(value, Decimal):
        return value.is_finite()
    if isinstance(value, numbers.Rational):
        return True
    return math.isfinite(value)


def _check_n(n) -> int:
    """n as an int, or a ValueError that says what to pass.

    A whole number too large for a float gets the same message whatever
    type it came as, an int, a Decimal or a Fraction. A negative count is
    too few items at any size, so the check for at least 2 runs first. One
    past float range is described in words, as the positive one is.
    """
    if not _is_number(n):
        raise ValueError(
            f"n must be a whole number of items, got {n!r}. Pass the item "
            f"count as an int."
        )
    if isinstance(n, Decimal) and n.is_nan():
        n = float("nan")
    if not _is_finite(n):
        raise ValueError(
            f"n must be a finite whole number of items, got {n}. Pass the "
            f"item count as an int."
        )
    if n != int(n):
        raise ValueError(
            f"n must be a whole number of items, got {n}. Pass the item "
            f"count as an int."
        )
    n = int(n)
    # Printing a count past float range would take one digit per order of
    # magnitude, so neither message does.
    past_float = not _fits_a_float(n)
    if n < 2:
        shown = (
            "a negative whole number too large for a float" if past_float
            else str(n)
        )
        raise ValueError(
            f"n must be at least 2 items, got {shown}. One item leaves "
            f"nothing to compare."
        )
    if past_float:
        raise ValueError(
            "n must be small enough to compute with in floating point, got a "
            "whole number too large for a float. No eval runs that many "
            "items, so check how n was computed"
        )
    return n


def _fits_a_float(n: int) -> bool:
    try:
        float(n)
    except OverflowError:
        return False
    return True
