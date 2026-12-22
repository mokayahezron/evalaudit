"""One call over whatever data the client actually has.

This is the function the consulting work runs and the reason the other five
modules exist. You are handed a finished evaluation, some mixture of scores,
grader ratings, judge labels and pairwise judgements, and a conclusion
somebody has already written into a slide. The job is to say which parts of
that conclusion the data supports.

Seven checks run, each one on the data that supports it and never on data
that does not. A check with nothing behind it is reported as a check that
could not run, with the reason, because silence about a check reads as a
pass.

Two things here matter more than the arithmetic, which lives in the modules
and is tested there.

The ranking. A report that lists seven statistics in the order the modules
happen to run is worth nothing. Findings sort by severity first, so the
report opens with the thing that changes the decision, and by CHECK_ORDER
inside a severity.

The prose. Every finding carries the underlying result's own ``summary()``
word for word, framed by a line on what it means for the claim and a line on
what to do about it. The audit never restates a number in its own words,
because a second set of sentences about the same numbers drifts from the
first one the moment either changes. The one change it makes is to a margin
whose systems have names such as "System B" and "System A", in that order.
The summary's own letters would contradict those names, so the names are
printed in their place.
"""

from __future__ import annotations

import math
import numbers
import re
import unicodedata
from collections.abc import Iterator
from dataclasses import fields as _fields
from dataclasses import replace as _replace
from decimal import Decimal
from decimal import ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from typing import Mapping, Optional

import numpy as np
import pandas as pd
from scipy import stats as _stats

from ._types import (
    _ALPHA_FLOOR,
    _ALPHA_RELIABLE,
    _BORDERLINE_AWAY,
    _BORDERLINE_TOWARD,
    _CONTRADICTS_CLAIMED_WINNER,
    _DIRECTION_NOT_CHECKED,
    _FIT_FITTED,
    _FIT_NO_OUTCOME_VARIATION,
    _FIT_NO_PREDICTOR_VARIATION,
    _FIT_NOT_CONVERGED,
    _FIT_SEPARATED,
    _FIT_TOO_FEW_PAIRS,
    _MARGIN_BORDERLINE,
    _MARGIN_UNTESTABLE,
    _SEVERITIES,
    _SUPPORTS_CLAIMED_WINNER,
    AuditConfig,
    AuditReport,
    Finding,
    InsufficientDataError,
    SkippedCheck,
    _a,
    _agree,
    _check_n_boot,
    _complement,
    _independent_way,
    _level,
    _line_as_given,
    _min_tail_resamples,
    _no_change,
    _p_value,
    _parting_exact_test,
    _parts_about_zero,
    _pct,
    _plural,
    _points as _point_figure,
    _rate,
    _thin_slice_title,
)
from ._types import _as_labels, _check_same_order
from ._types import _RATE_CONTEXT, _trimmed
from ._types import _check_confidence, _check_seed
from .agreement import _LEVELS, rater_agreement
from .agreement import _Units, _clean
from .compare import compare_independent, compare_paired
from .judge import judge_validation, length_bias, position_bias
from .judge import _long_frame, _present
from .power import detectable_effect, min_sample_size
from .power import _reaches, _smallest_that_way, _too_few_pairs
from .power import _exact_shipped_power, _shipped_power, _shipped_reaches
from .power import _exact_plain_winner_power, _plain_figure, _plain_reaches
from .scores import _check_finite, _is_binary, _scores_copy, score_ci
from .scores import _ROUNDING_ULPS

__all__ = ["audit"]

SEVERITY_ORDER = _SEVERITIES

# How findings sort inside one severity, and it is not module order.
#
# The margin comes first because the margin is the number on the slide. If
# its interval includes zero, nothing further down changes what the
# client has to be told. Power sits behind it because it says what size of
# difference the design could find. Then the two checks on whether the
# labels underneath mean anything, then the two judge biases, then the
# score intervals, which are context by construction.
#
# agreement and judge sitting below compare is deliberate and is not a
# statement about their importance. They are what makes this package worth
# building. But severity does the real work in this ordering. A critical
# agreement finding already outranks a compare warning, and this tuple only
# breaks ties inside one severity. Reordering it on the instinct that the
# best module should be first makes the report worse, because it moves the
# slide deck number down the page for reasons the reader does not share.
CHECK_ORDER = (
    "compare",
    "power",
    "agreement",
    "judge",
    "position",
    "length",
    "scores",
)

# What each check is called when it could not run. Findings carry their own
# titles, which say what was found rather than what was looked at.
CHECK_TITLES = {
    "compare": "Headline margin",
    "power": "What this eval could have detected",
    "agreement": "Rater agreement",
    "judge": "Judge against humans",
    "position": "Position bias",
    "length": "Length bias",
    "scores": "Score intervals",
}

_JUDGE_KEYS = (
    "human",
    "judge",
    "slices",
    "preferences",
    "lengths",
    "human_preferences",
)

# What the margin and power findings say when the pairing was read off equal
# length. Equal length still implies paired when paired is None, as
# AuditConfig has documented since 0.1. The default stays as it was, so the
# report says what it assumed and how to change it.
_PAIRING_INFERRED = (
    "The pairing was inferred from equal length. Both systems scored the "
    "same number of items, so item i of one was read as item i of the "
    "other. Equal length does not show that the items match. Set "
    "paired=False in the config if item i of one system is not item i of "
    "the other, or paired=True to confirm the pairing."
)

# The interval and the test each method reports, named for the borderline
# finding, which is given when the two disagree about zero. Keyed on
# (paired, method). When the two agree and the exact test on the same 0/1
# scores is the one that disagrees, the finding names that test instead.
_PROCEDURES = {
    (True, "mcnemar"): ("Tango's score interval", "McNemar's test"),
    (True, "bootstrap"): (
        "the percentile bootstrap interval",
        "the bootstrap p-value read from the same resamples",
    ),
    (True, "wilcoxon"): ("the Hodges-Lehmann interval", "the signed-rank test"),
    # The score interval is the pooled z test inverted, so the two never
    # part on scores compare_independent reads.
    (False, "score"): (
        "the score interval", "the pooled two-proportion z test"
    ),
    (False, "bootstrap"): (
        "the percentile bootstrap interval",
        "the bootstrap p-value read from the same resamples",
    ),
    (False, "t"): ("the Welch interval", "Welch's t test"),
}

# Why a length fit could not be made, worded to follow "because".
_FIT_REASONS = {
    _FIT_TOO_FEW_PAIRS: "there were fewer than three pairs to fit",
    _FIT_NO_PREDICTOR_VARIATION: "every pair had the same length difference",
    _FIT_NOT_CONVERGED: "the fit did not converge",
}

# The columns of the frame bradley_terry takes, which audit does not read.
_LEADERBOARD_COLUMNS = ("model_a", "model_b")
_POSITION_COLUMNS = ("pair_id", "option_a", "option_b", "winner")


def audit(
    scores=None,
    comparisons=None,
    ratings=None,
    judge=None,
    config=None,
) -> AuditReport:
    """Run every check the supplied data supports and rank what comes back.

    Parameters
    ----------
    scores
        Per-item scores, either a mapping of system name to scores or a bare
        sequence for a single system. Binary 0/1 or continuous. Two systems
        get a comparison and a power check on top of their intervals. Three
        or more get intervals only, since which pair to compare is not the
        audit's guess to make.
    comparisons
        A frame with ``pair_id``, ``option_a``, ``option_b`` and ``winner``,
        as :func:`evalaudit.position_bias` takes it. One row per pairwise
        judgement.
    ratings
        A long frame with ``item_id``, ``rater_id`` and ``rating``, as
        :func:`evalaudit.rater_agreement` takes it. One row per rating given.
    judge
        A mapping. ``human`` and ``judge`` are aligned label sequences and
        run the validation check, and ``slices`` alongside them is the
        argument worth supplying, since a judge that fails on the close
        calls posts a fine headline number. ``preferences`` and ``lengths``
        run the length check, with ``human_preferences`` sharpening it.
        When the judge or the length check gets a key without its partner,
        its reason in ``not_run`` names the key given and the key missing.
        That covers ``slices`` given without ``human`` and ``judge``, and
        ``human_preferences`` given without ``preferences`` and
        ``lengths``. Any of these keys set to None reads as not given, the
        same as leaving it out.
    config
        An :class:`evalaudit.AuditConfig` or a mapping of its fields. The
        ones worth setting are ``claim``, ``claimed_winner``,
        ``effect_of_interest`` and ``claims_direction``. ``claimed_winner``
        names the score system the claim says is better, with higher scores
        treated as better. Any ``claim`` text with ``claims_direction=True``
        and no ``claimed_winner`` gets a warning that its direction was not
        checked when the margin excludes zero. The text is displayed and
        never parsed, so the warning fires whatever the text says.

    Returns
    -------
    AuditReport

    Raises
    ------
    ValueError
        The config or the data is not valid. Every config field is checked
        before any check runs, whatever the data, so a bad seed is refused
        even when nothing resamples. An n_boot that leaves less than one
        resample in each tail of the interval is refused, and 0 means no
        interval. Scores are refused by system name when they are not
        one-dimensional, not numbers, strings included, missing or infinite.
        Booleans count as 0 and 1. System names that read the same as text,
        such as 1 and "1", are refused. So are names that are empty or only
        whitespace, and names that match once leading and trailing
        whitespace is removed, since the report would print them as nothing
        or alike. When the comparison would be paired, two pandas Series
        whose indexes hold a shared label at different positions are
        refused, and the judge inputs that pair by position are checked the
        same way. A comparisons frame in the form bradley_terry takes is
        refused with a pointer to it. A refusal from the comparison names
        the two systems.

    Notes
    -----
    Nothing here is inferred from data that was not supplied. Every check
    either produces a finding or lands in ``not_run`` with the reason, so an
    audit of scores alone says out loud that it never looked at the graders.

    A check that had data and could not give an answer is never reported as
    a pass and never as a check that lacked data. When the data is too thin
    for an interval, a statistic comes out undefined, or a length fit could
    not be made, the finding is a warning or worse with ``answered`` False.
    When the data is there and the check does not apply to it, such as power
    on scores that are not 0/1, the check sits in ``not_run`` with
    ``had_data`` True. Either way the report summary says how many checks
    could not give an answer and never opens with "No critical findings and
    no warnings".

    The paired versus independent question is read off the data when
    ``config.paired`` is None. Two systems with the same number of items are
    taken as paired, which is how most evals are built. The margin and power
    findings say the pairing was inferred from equal length, that equal
    length does not show the items match, and to set paired=False if item i
    of one system is not item i of the other, or paired=True to confirm it.
    ``AuditReport.pairing_inferred`` records the same thing, and the report
    summary says so in one sentence.

    A paired comparison pairs items by position. Item i of one system is
    read against item i of the other, and two pandas Series are never
    aligned on their index. Two Series indexed by item id in different row
    orders would be compared item against the wrong item, so the index is
    read for one check. When the comparison would be paired and the two
    indexes hold a shared label at different positions, audit refuses them
    and names both systems. Indexes that share no label, such as a default
    RangeIndex beside item ids, pair by position. The judge inputs that pair
    by position get the same check, human with judge and with slices, and
    preferences with human_preferences and with lengths. Reindex one Series
    on the other's index first, or set paired=False if the systems did not
    run on the same items.

    The margin finding reads the interval on the difference, and the
    method's own test beside it. The interval excludes zero when it sits
    wholly on one side, so an interval ending exactly at zero does not. When
    the interval and the test disagree about zero the margin is borderline,
    and the finding names both procedures. Like an interval that includes
    zero, a borderline margin is critical when a direction is claimed and a
    warning when ``claims_direction`` is False. With
    ``claimed_winner`` set the finding lands in one of four states. The
    headline margin supports the claimed winner (info), contradicts the
    claimed winner (critical), is insufficient because its interval includes
    zero or it is borderline (both critical), or cannot be tested on this
    data because there is no interval at all (critical). A borderline margin
    never supports or contradicts a claim, and its title says whether it
    points toward or away from the claimed winner. When the interval
    includes zero, the finding says which side of zero the point estimate
    puts the claimed winner on.

    When no effect_of_interest is stated, the power check reports the
    design's reach, the smallest difference the eval could find at the
    configured power, and makes no claim about the margin it measured. Power
    computed on an observed margin is a function of the p-value, so it would
    only repeat the comparison. The finding is a warning, because without a
    stated effect the audit does not know what size of difference matters.

    With a stated effect, the check answers a different question depending
    on what the comparison found. When the margin's interval includes zero,
    the margin is borderline, or there is no comparison to read, it asks
    whether the eval could have found the effect at issue at all. That is
    the question the power module was built for, and an eval that could not
    is a critical finding. A borderline margin is read as a null one here,
    since its direction is still open. When the interval clears zero and the
    test agrees, the effect has been observed, and a figure computed
    before the first item was graded cannot overturn it. The finding is then
    context on what a tighter estimate would cost, and it is info, with one
    exception. When the interval lies wholly below the stated effect, the
    margin is real and smaller than the effect at issue, and the finding is
    a warning that says so. When the interval includes the
    effect, the finding says the interval cannot tell whether the margin
    reaches it. A null margin whose interval stops short of the stated
    effect in both directions is info, since the data has already answered
    the question power asks. An eval with enough power for the effect is
    info too. Power says what an eval could be expected to find, and it does
    not say what one null result excludes. On a null margin the finding
    calls the effect ruled out only when the interval stops short of it in
    both directions, however much power the eval had. Otherwise it says the
    effect is still open and asks for more items or an unresolved result.

    Whether the eval has enough power is read first from the normal
    approximation, as the sizes are. One paired case differs. Where the
    approximation puts every difference out of reach, the power summary can
    give the shipped McNemar test's power at a difference equal to the
    discordance rate. An effect equal to the rate is then judged by that
    power, as the summary judges it. An assumed rate gets the warning
    described below. A smaller effect keeps the
    approximation's verdict, and the finding says the verdict is the
    approximation's.

    On a paired design no finding calls an eval large enough unless the
    shipped McNemar test reaches the power at the effect, at the rate the
    finding reads. Where the approximation or the summary says the eval
    reaches it, the test's own power is worked out, summed over the tables
    the eval could produce. Where that power is within 1e-9 of the target
    it is worked out again in exact arithmetic, with the target, the rate
    and the effect read as the decimals they were written as. So a tie
    reaches the target and a shortfall of any size does not. A shortfall
    the float sum hides is printed from the exact power, to the place
    where it reads below the target. On 160 pairs at a 20% rate the
    test is 5e-10 short of 80% at an effect of about 10.25 points, and the
    eval is not large enough. The exact sum runs up to 3,000 pairs with
    the rate and the effect at least 1e-28. Past that the float sum decides
    as it stands. It came within 5e-15 of the exact power on every setting
    checked, up to 20,000 pairs. The approximation can run ahead of the
    test's power. On 160
    pairs at a supplied 20% rate it reaches 80% at 10 points, and the test
    has 77.7%. Such a finding is critical, gives both figures, and asks
    for room above the size the summary quotes. With no rate supplied, 30%
    is assumed, and no verdict of large enough rests on it. Where the test
    reaches the power at 30%, the finding is a warning that gives that
    power, says the rate was assumed, and asks for the rate. Where it falls
    short there, the finding is critical. An effect of 30 points needs a
    true rate of at least 30%, so 30% is the lowest rate it allows, and on
    24 items the test has 77.1% at exactly 30%.

    On an independent design the finding reads the chance that
    compare_independent names a plain winner at the effect, summed over the
    tables the eval could produce and settled near the target the same way,
    up to 750 items in each group. The eval is large enough exactly where
    that chance reaches the power. The normal approximation the sizes come
    from can be off either way. With 58 items in each group and 25 points
    from 50% it reaches 80%, and a plain winner comes up 74.3% of the time,
    so the finding is critical. With 25 in each group, a 1% level and 35
    points from 0% it falls short of 80%, and a plain winner comes up 82.7%
    of the time, so the eval is large enough. Above 10,000 items in each
    group the chance is not worked out. The approximation decides there, and
    the finding says so.

    An effect within float64 rounding of the rate, such as 0.1 + 0.2 beside
    0.3, is read as equal to it. So is an independent effect within
    rounding of the largest rise or drop the baseline leaves room for. Where
    an effect above one of these prints as it at one decimal place, the
    finding prints both to the place where they part, so an effect of 0.0499
    above a rate of 0.0496 reads as 4.99 points against 4.96%. The effect
    and the smallest difference in the summary part the same way. On 94
    pairs at a 10% rate an effect of 9 points reads against a smallest
    difference of 9.02 points.

    With a stated effect, a finding on an eval short of power quotes the
    number of items that effect needs, from min_sample_size on the same
    design, discordance rate, alpha and power. That size is the normal
    approximation's, and this check can find an eval of that size short, so
    the finding asks for room above it. An effect larger than a
    supplied or assumed discordance rate cannot occur and is reported as out
    of reach. A rate measured from the scores is an estimate, so an effect
    above it is not out of reach. The finding says the true rate may be
    higher, gives its exact upper bound, and an underpowered null stays
    critical. On an independent design an effect is out of reach only when
    neither a rise nor a drop that large fits between 0 and 1, and an
    effect that fits only as a drop is sized as one. The baseline is the
    pass rate the last system measured, used as it is at 0% and at 100%. One
    system with
    paired=False is sized against a second group of the same size. The
    5-point reference price in the power summary is kept only when no
    effect is stated.

    Rater agreement and judge agreement are held to their thresholds by the
    interval on alpha, the way the margin is held to zero. An interval wholly
    above the line passes, and one wholly below it is a warning. One running
    both sides of it is a warning that the data cannot show the grades clear
    the line. Touching the line is not clearing it, so an interval with an
    end exactly on the threshold is a warning that the data cannot show it
    clears. Some data give alpha no spread at all. Either the interval has
    no width, or every item carries the same ratings and the module draws
    no interval. Alpha like that sits where it sits, so one below the
    threshold reads as below it, and the finding gives the exact
    Clopper-Pearson upper bound on the share of items that agree. Below the
    conventional floor of 0.667 the module summary says so too. An interval
    with no width at or above the threshold, such as 1.000 to 1.000 on a
    few items that all agree, measures no sampling error.

    At the nominal level, a record with no disagreement on any item, and
    an interval asked for, is read on an exact bound in place of the
    interval. That holds whether the interval came out as 1.000 to 1.000
    or too many resamples were undefined for one. The one-sided
    Clopper-Pearson upper bound at the report's confidence on the share of
    items that disagree is q = 1 - (1 - confidence) ** (1 / n). Alpha is
    1 - D_o / D_e. An item of m ratings adds at most m to the sum behind
    D_o. It reaches m when every rating on it is a different label, whether
    or not those labels appear anywhere else in the data. So if that share
    of items disagreed, D_o would be at most q * W, where W is the most
    ratings on any item over the fewest, and alpha is at least
    1 - q * W / D_e. D_e comes from the ratings given.

    The bound assumes the items with a disagreement carry no more ratings
    than the most any item in the data carries. A design that sends only the
    contested items to extra raters breaks it, since a perfect record
    never shows those items. With two ratings on every agreed item and a
    third rater giving a third label on each contested item, a perfect
    record passed a population whose alpha sits 0.001 below the line on up
    to 6.4% of samples at 95% and a line of 0.667, and on up to 10.3% at a
    line of 0.9. A rater agreement pass on the bound says in its detail
    what it assumes.

    Two raters on 100 items, half of them 1, give 1 - 0.0295 / 0.5025 =
    0.941, a pass at 0.667 and at 0.800. A bound above the threshold
    passes, and ``Finding.lower_bound`` holds it. Five agreeing items give
    a bound of 0.155, so they stay a warning that could not give an answer.
    Where the interval came out as 1.000 to 1.000, that warning gives the
    exact two-sided upper bound on the share of items with any
    disagreement. Where too many resamples were undefined for an interval,
    it is the warning that the data cannot show agreement clears the line,
    which gives no such bound. With ``n_boot=0`` no bound is read, as no
    interval is.

    At the ordinal and interval levels no bound is read. A perfect record
    there is one of the same two warnings, and neither passes. A
    disagreement at these levels adds the squared distance between the two
    values. The values a perfect record shows need not span the scale, and
    the audit does not know the scale's range, so nothing limits how far
    apart a disagreement could be.

    In four known cases the reading of a record is not monotone in the
    evidence. At the ordinal and interval levels a perfect record could
    not give an answer, while the same items with one mild disagreement,
    such as a 1 against a 2, can pass on their interval.

    W reads the most ratings on any item, so one extra rating on a single
    item, even one that agrees, can weaken the bound. On 40 alternating
    items graded by two raters the bound is 0.857. A third rater who
    agrees on one item takes it to 0.786, so a line of 0.8 that the record
    passed becomes the warning that could not give an answer.

    With three or more ratings per item, one disagreement can pass where
    the perfect record does not. That is the cost of counting every rating
    on a disagreeing item as a different label. A split that uses fewer
    labels than ratings, such as two against one, adds less than the bound
    allows for. It shows at the default settings with three or four
    raters. On 15 items graded by three raters, 7 of them 1, the perfect
    record's bound is 0.644, short of 0.667, while the same items with one
    item split two against one pass on an interval from 0.707 with
    ``seed=0``.

    With two ratings per item, one disagreement can read stronger than
    none, because the bootstrap at one disagreement can be tighter than the
    exact bound. Counted in items, the bound allows for about -ln(1 - c)
    disagreeing items. The bootstrap's lower end turns on the resamples
    drawn, through how many copies of the one disagreeing item they hold
    and their mix of labels, so it changes with the seed, and more so with
    fewer resamples. A disagreement on a label no agreeing item uses also
    raises D_e, which lifts alpha. This is more likely at a high
    confidence such as 99% than at 95%, with fewer resamples, and when the
    disagreement uses a label no agreeing item uses. On 18 items graded by
    two raters, the first 6 of them 1, the perfect record's bound is
    0.665, short of 0.667. With ``n_boot=40`` and ``seed=3``, the same
    items with the last one split pass on an interval from 0.751.

    Any other missing interval is a warning that the data cannot show the
    grades clear the line, and it could not give an answer. The report
    summary says agreement sits wholly below the conventional floor only
    when a finite interval sits below it, or when no resample can move the
    value. An estimate with no interval never reads that way.
    The two thresholds are set apart in the config. The module summaries
    keep the conventional 0.667 and 0.800 lines, and a finding held to a
    different threshold names it and says where it sits against them. At
    the default threshold a pass whose interval does not sit wholly above
    0.800 is titled as clearing the floor for tentative conclusions.

    With ``slices`` in the judge data, every slice that
    ``JudgeValidation.slice_is_distinguishable`` counts is read against the
    judge threshold as well. Those are the slices of 30 items or more that
    sit wholly below the overall interval, and ``worst_slice`` names the
    lowest of them. A slice with a higher figure on fewer items has a wider
    interval, so it can cross the line while the named slice clears it.
    Any counted slice whose own interval does not sit wholly above the
    line makes the finding critical. A slice read as fixed has no interval,
    so it is critical whenever it is counted. The finding names those
    slices lowest figure first, up to three, and counts the rest. Its title
    says how many fell short. The module summary describes the slice
    ``worst_slice`` names. The lead gives the interval of that slice, and
    the figure and interval of each other slice it names, or the reason it
    has none. When the slice ``worst_slice`` names clears the line, the
    lead gives the start of its interval. The critical finding says where
    the whole eval sits against the line, as the finding without slices
    would read it. When the whole eval does not clear the line either, the
    action says that labelling or excluding the slices does not show the
    rest of the data clears it, and asks for the audit to be run again
    without them. Counted slices whose own intervals all sit wholly above
    the line trail the rest without falling short of it. The finding is
    then the pass the whole eval gives, and its detail gives the lowest
    start among those intervals. That pass is read on the lowest of the
    lower ends, the whole eval's and each counted slice's, for its title
    and for the report summary.

    A slice of fewer than 30 items wholly below the overall interval is
    never critical on its own. It turns the pass into a warning that calls
    it provisional, whether or not a larger slice is counted. Every other
    judge finding on such data names it too, and asks for more labels from
    it in the same words. Up to three are named, lowest figure first, and
    the rest are counted. A slice whose figure sits below the overall
    interval and that has no interval of its own is named too, whatever the
    other slices do. Nothing places it, so it changes no title or severity.
    The action asks for more labels from it, and a pass beside one does not
    say there is nothing to do. The slices the module summary only counts
    are named in the lead as well, up to three of each kind.

    The position check reads an exact two-sided test of a half. When too
    few judgements picked a side for any outcome to reject at the report's
    confidence, 6 at 95%, the finding says the check could not be made,
    with ``answered`` False. In a study that ran every pair in both orders
    the count is the pairs scored both ways. There an exact upper bound
    below a half on the share of pairs called the same way both times is a
    warning that the order sets the verdict on most pairs. Which way the
    flips lean is the test of position bias in that design, and it reads
    the flips alone, as ``position_bias`` does. With 1 to 5 flips at 95%
    no outcome could show a lean, however many pairs ran, so the finding
    says the direction could not be tested, with ``answered`` False. No
    flips at all, on enough pairs, is the info finding.

    The length check reads the disagreement fit when human preferences were
    given and that fit has a slope or is separated, and the preference fit
    otherwise. ``Finding.decided_by`` says which, and it is None when no fit
    decided the finding. Both fits measure association, and the titles say
    so. A separated fit splits the pairs with none out of order. It counts
    only when a judge that ignores length would split them that cleanly
    with exact probability at most 1 - confidence. That probability is
    2 / C(n, k) for n pairs with k of one outcome, when the length
    differences are distinct. A split more likely than that reads as a fit
    that was not made, and a disagreement fit read that way hands the
    verdict to the preference fit, with a sentence saying why. A flagged
    preference fit names longer or shorter answers only when the share of
    longer picks points the same way. A fit that could not
    be made reads as a check that could not be made, and a missing
    disagreement fit is named in the finding, since the preference fit
    answers a different question. A judge that matched the humans on every
    pair gives the judge's own length association nothing to be read from,
    so that check could not be made. A judge that breaks with the humans on
    more than half the pairs gets a sentence asking whether its A and B are
    swapped.

    Examples
    --------
    >>> report = audit(scores={"new": new, "old": old})  # doctest: +SKIP
    >>> print(report.summary())  # doctest: +SKIP
    >>> print(report.to_markdown())  # doctest: +SKIP
    """
    cfg = _config(config)
    # The names come first, since the order check below prints them.
    _check_system_names(scores)
    # A paired comparison pairs by position, and _systems drops the index
    # when it converts the scores, so the order check runs first, with the
    # check compare_paired runs and the system names in its message.
    if (
        isinstance(scores, Mapping) and len(scores) == 2
        and (cfg.paired is None or cfg.paired)
    ):
        (first, a), (second, b) = scores.items()
        _check_same_order(
            a, b, str(first), str(second),
            opening=(
                f"scores for {first} and {second} must be in the same item "
                f"order for a paired comparison"
            ),
            fix=(
                "Reindex one Series on the other's index before passing "
                "them, keeping only the items both hold, or set paired=False "
                "if the two did not run on the same items"
            ),
        )
    systems = _systems(scores)
    if cfg.claimed_winner is not None:
        if not cfg.claims_direction:
            raise ValueError("claimed_winner requires claims_direction=True")
        if len(systems) != 2:
            raise ValueError(
                "claimed_winner needs exactly two score systems, got "
                f"{len(systems)}"
            )
        # _systems names every system with str(), so the claimed winner is
        # matched the same way. The config keeps what the caller passed.
        if str(cfg.claimed_winner) not in systems:
            first, second = systems
            raise ValueError(
                "claimed_winner must name one of the two score systems, "
                f"{first!r} or {second!r}, got {cfg.claimed_winner!r}"
            )
    _check_pairing(systems, cfg)
    judge_data = _judge_data(judge, cfg)
    _check_comparisons(comparisons)

    if not systems and comparisons is None and ratings is None and not judge:
        raise ValueError(
            "audit needs at least one of scores, comparisons, ratings or judge"
        )

    findings: list = []
    skipped: list = []

    def record(check, outcome):
        """Every check returns a Finding, a list of them, or a reason.

        A bare reason is a check with no data behind it. A SkippedCheck
        comes back already built when the check had data it could not use.
        """
        if isinstance(outcome, SkippedCheck):
            skipped.append(outcome)
        elif isinstance(outcome, str):
            skipped.append(SkippedCheck(check, CHECK_TITLES[check], outcome))
        elif isinstance(outcome, list):
            findings.extend(outcome)
        else:
            findings.append(outcome)

    record("scores", _score_findings(systems, cfg))
    comparison, refusal = _comparison(systems, cfg)
    record("compare", _compare_finding(comparison, systems, cfg, refusal))
    record("power", _power_finding(comparison, systems, cfg))
    record("agreement", _agreement_finding(ratings, cfg))
    record("judge", _judge_finding(judge_data, cfg))
    record("position", _position_finding(comparisons, cfg))
    record("length", _length_finding(judge_data, cfg))

    skipped.sort(key=lambda s: CHECK_ORDER.index(s.check))
    return AuditReport(
        findings=_ranked(findings),
        not_run=tuple(skipped),
        config=cfg,
        pairing_inferred=_pairing_inferred(systems, cfg),
    )


# --------------------------------------------------------------------------
# Ranking
# --------------------------------------------------------------------------

def _ranked(findings) -> tuple:
    """Sort by severity, then by CHECK_ORDER, keeping ties as they came.

    The sort is stable, so two findings from one check stay in the order the
    check produced them. That is what keeps the score intervals in the order
    the systems were supplied in.
    """
    return tuple(
        sorted(
            findings,
            key=lambda f: (
                SEVERITY_ORDER.index(f.severity),
                CHECK_ORDER.index(f.check),
            ),
        )
    )


# --------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------

def _config(config) -> AuditConfig:
    if config is None:
        return _validated(AuditConfig())
    if isinstance(config, AuditConfig):
        return _validated(config)
    if not isinstance(config, Mapping):
        raise ValueError(
            "config must be an AuditConfig or a mapping of its fields, got "
            f"{type(config).__name__}"
        )
    valid = [f.name for f in _fields(AuditConfig)]
    unknown = _unknown_keys(config, valid)
    if unknown:
        raise ValueError(
            f"unknown config keys {unknown}. Valid keys are {valid}"
        )
    return _validated(AuditConfig(**config))


def _unknown_keys(given, valid) -> list:
    """The keys in ``given`` that are not in ``valid``, in a fixed order.

    Sorted by how they print, since a mapping can hold keys of mixed types
    and Python does not order 1 against "foo".
    """
    return sorted(
        set(given) - set(valid), key=lambda key: (str(key), repr(key))
    )


def _validated(cfg: AuditConfig) -> AuditConfig:
    """Check every field before any check runs.

    A setting that only one check reads used to be checked only when that
    check ran, so power at or below alpha stopped a pass-rate audit and
    passed silently through a continuous one. The seed is checked here too,
    so a bad one is refused whether or not anything resamples.
    """
    if cfg.claim is not None and not isinstance(cfg.claim, str):
        raise ValueError(
            f"claim must be None or a string, got {cfg.claim!r}. Pass the "
            f"sentence being audited as text, or leave it as None"
        )
    if not isinstance(cfg.claims_direction, (bool, np.bool_)):
        raise ValueError(
            f"claims_direction must be True or False, got "
            f"{cfg.claims_direction!r}. Set it to False when nothing claims "
            f"that one system beat the other"
        )
    _check_report_seed(cfg.seed)
    confidence = _check_confidence(cfg.confidence)
    power = _unit_interval(cfg.power, "power", "0.8")
    alpha = _unit_interval(cfg.alpha, "alpha", "0.05")
    if not power > alpha:
        raise ValueError(
            f"power must exceed alpha, got power={cfg.power} and "
            f"alpha={cfg.alpha}. A test rejects at the alpha rate when there "
            f"is nothing to find, so no eval has less power than that. Raise "
            f"power or lower alpha"
        )
    _check_level(cfg.level, "level")
    if cfg.judge_level is not None:
        _check_level(cfg.judge_level, "judge_level")
    numbers_read = {"confidence": confidence, "power": power, "alpha": alpha}
    for name in ("agreement_threshold", "judge_threshold"):
        value = getattr(cfg, name)
        number = _plain_number(value)
        if number is None:
            raise ValueError(
                f"{name} must be a finite number no greater than 1, got "
                f"{value!r}. Its type is {type(value).__name__}. Pass the "
                f"line as a number, such as 0.667"
            )
        if not math.isfinite(number) and not number > 1:
            # NaN, or minus infinity, which a negative number too large for
            # a float also becomes. Neither is above 1, so the reason below
            # about alpha would be the wrong one.
            what = (
                "NaN is not a number" if math.isnan(number)
                else "As a float it is minus infinity"
            )
            raise ValueError(
                f"{name} must be a finite number no greater than 1, got "
                f"{value!r}. {what}, so it sets no line to hold alpha to. "
                f"Pass the line as a number, such as 0.667"
            )
        if not (math.isfinite(number) and number <= 1):
            raise ValueError(
                f"{name} must be a finite number no greater than 1, got "
                f"{value!r}. Alpha cannot exceed 1, so a line above it can "
                f"never be cleared. Pass the alpha the decision needs, such "
                f"as 0.667"
            )
        numbers_read[name] = number
    for name, meaning in (
        ("effect_of_interest", "It is the difference in pass rate the "
         "decision turns on, on the 0 to 1 scale, so five points is 0.05"),
        ("discordance_rate", "It is the share of items the two systems "
         "disagree on"),
    ):
        value = getattr(cfg, name)
        if value is None:
            continue
        number = _plain_number(value)
        if number is None or not 0 < number <= 1:
            kind = (
                f"Its type is {type(value).__name__}, so pass it as a "
                f"number. " if number is None else ""
            )
            raise ValueError(
                f"{name} must be a finite number above 0 and at most 1, got "
                f"{value!r}. {kind}{meaning}"
            )
        numbers_read[name] = number
    if cfg.paired is not None and not isinstance(cfg.paired, (bool, np.bool_)):
        raise ValueError(
            f"paired must be None, True or False, got {cfg.paired!r}. Leave "
            f"it as None to read the design from the data"
        )
    if (
        cfg.paired is not None
        and not cfg.paired
        and cfg.discordance_rate is not None
    ):
        raise ValueError(
            f"discordance_rate applies to paired designs only, got "
            f"discordance_rate={cfg.discordance_rate} with paired=False. An "
            f"independent comparison has no discordant pairs. Drop "
            f"discordance_rate or set paired=True"
        )
    _check_n_boot(cfg.n_boot, allow_zero=True)
    _check_tail_resamples(cfg.n_boot, confidence)
    # Every check reads these as plain floats, the way the modules read a
    # level. A Decimal, a Fraction or a float64 is the nearest float, and a
    # float32 or float16 is the decimal its own type prints, so each gives
    # the same report as the plain float.
    changed = {
        name: value for name, value in numbers_read.items()
        if type(getattr(cfg, name)) is not float
    }
    return _replace(cfg, **changed) if changed else cfg


def _check_tail_resamples(n_boot: int, confidence: float) -> None:
    """Refuse a resample count that leaves a tail of the interval empty.

    A percentile interval cuts (1 - confidence) / 2 of the resamples off
    each end. Below 2 / (1 - confidence) that is less than one resample, so
    each bound is the most extreme resample drawn, and a handful of them can
    turn a warning into a pass on most seeds. The modules still accept such
    a count and say so in their summaries. The audit reads those bounds
    against its lines, so it refuses the count before anything is drawn.
    Zero still means no interval.
    """
    need = _min_tail_resamples(confidence)
    if 0 < n_boot < need:
        raise ValueError(
            f"n_boot must be 0 for no interval or at least {need} at "
            f"{_level(confidence)} confidence, got {n_boot}. Fewer leave less "
            f"than one resample in each tail, so each bound is the most "
            f"extreme resample drawn. Use {max(need, 1000)} or more for "
            f"anything you report"
        )


def _check_report_seed(seed) -> None:
    """The seed check every module runs, plus one rule of the audit's own.

    The modules take a numpy Generator, BitGenerator or SeedSequence. The
    audit refuses all three, before the shared check. It keeps its seed in
    the config it returns, and a whole number there is one a reader can
    pass back in to run the same report again. A Generator or a
    BitGenerator would also carry its state from one check into the next,
    so each check's draws would depend on which checks ran before it.
    Everything else goes to the shared check, so a refusal reads as it does
    in the modules and a numpy integer prints as the number it holds.
    """
    numpy_seeds = (
        np.random.Generator, np.random.BitGenerator, np.random.SeedSequence,
    )
    if isinstance(seed, numpy_seeds):
        raise ValueError(
            f"seed must be None or a non-negative whole number, got a numpy "
            f"{type(seed).__name__}. The audit keeps its seed in the config "
            f"so the report can be run again from it, and a numpy seed "
            f"object cannot be passed back in that way. Pass an int such as "
            f"0 for a report that reproduces, or None for fresh resamples on "
            f"every run"
        )
    _check_seed(seed)


def _is_real(value) -> bool:
    """A real number that is not a bool."""
    return isinstance(value, numbers.Real) and not isinstance(
        value, (bool, np.bool_)
    )


def _plain_number(value) -> Optional[float]:
    """The float a setting is read as, or None when it is not a number.

    The reading :func:`evalaudit._types._check_confidence` gives a level,
    without its range. A float32 or float16 is the decimal its own type
    prints, so np.float32(0.667) is 0.667 and not 0.66699999. A Decimal, a
    Fraction, an int or a float of another width is the nearest float. One
    too large for a float is infinite, and a Decimal NaN is NaN.
    """
    if not (_is_real(value) or isinstance(value, Decimal)):
        return None
    if isinstance(value, (np.float16, np.float32)):
        return float(str(value))
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf
    except ValueError:
        # A signalling NaN Decimal has no float.
        return math.nan


def _unit_interval(value, name: str, usual: str) -> float:
    # A value that is not a number, such as the string "0.95", is told it
    # must be one. Printed bare it would read as the usual choice itself. A
    # Decimal is a number here, as it is for confidence.
    if not (_is_real(value) or isinstance(value, Decimal)):
        raise ValueError(
            f"{name} must be a number in (0, 1), got {value!r} "
            f"({type(value).__name__}). Pass it as a number, such as {usual}"
        )
    # The number is read the way every module reads a level, so a float32
    # or float16 is the decimal its own type prints and np.float32(0.05) is
    # 0.05. The range is checked on that float, which every check uses. The
    # opening matches the refusal every module gives for confidence.
    try:
        return _check_confidence(value)
    except ValueError:
        raise ValueError(
            f"{name} must be in (0, 1), got {value}. {usual} is the usual "
            f"choice"
        ) from None


def _check_level(level, name: str) -> None:
    if not isinstance(level, str) or level not in _LEVELS:
        prefix = "None or " if name == "judge_level" else ""
        fix = (
            "Leave it as None to read the judge labels at level"
            if name == "judge_level"
            else "Use 'nominal' for labels with no order"
        )
        raise ValueError(
            f"{name} must be {prefix}one of {sorted(_LEVELS)}, got "
            f"{level!r}. {fix}"
        )


def _systems(scores) -> dict:
    """Score arrays by system name, in the order they were supplied.

    Each system goes through the same refusals the modules apply, with the
    system named in the message. Booleans count as 0 and 1. Each array is a
    copy, so nothing downstream can write to the caller's data.
    """
    if scores is None:
        return {}
    if isinstance(scores, pd.DataFrame):
        raise ValueError(
            "scores must be a sequence or a mapping of system name to "
            "scores. For a frame, pass a mapping of the columns you want "
            "compared, such as {name: frame[name] for name in (...)}"
        )
    if isinstance(scores, Mapping):
        named = list(scores.items())
    else:
        named = [("system", scores)]
    systems: dict = {}
    # _check_system_names has already refused names that collide.
    for key, values in named:
        name = str(key)
        label = f"scores for {name}"
        # float32 or float16 scores keep the type they were stored in, so
        # score_ci and the compare functions read them as a direct call does.
        x = _scores_copy(values, label)
        if x.size == 0:
            raise ValueError(
                f"{label} must not be empty, got 0 items. Pass one score per "
                f"item, or leave the system out"
            )
        _check_finite(x, label)
        systems[name] = x
    return systems


def _check_system_names(scores) -> None:
    """Refuse system names the report would print ambiguously.

    Names are read as text, so 1 and "1" are one name. A name that is empty
    or only whitespace prints as nothing, as in "Score interval for". Two
    names that differ only in leading or trailing whitespace print alike,
    and Markdown shows them the same. Each is refused before anything else
    prints a name.
    """
    if not isinstance(scores, Mapping):
        return
    as_text: dict = {}
    trimmed: dict = {}
    for key in scores:
        name = str(key)
        if not name.strip():
            raise ValueError(
                f"system names must not be empty or only whitespace, got "
                f"{key!r}. Name each system with the text the report should "
                f"print for it"
            )
        if name in as_text:
            raise ValueError(
                f"system names must stay distinct when read as text, got "
                f"{as_text[name]!r} and {key!r}, which both read as "
                f"{name!r}. Rename one of them"
            )
        if name.strip() in trimmed:
            raise ValueError(
                f"system names must stay distinct once leading and trailing "
                f"whitespace is removed, got {trimmed[name.strip()]!r} and "
                f"{key!r}, which both read as {name.strip()!r}. Rename one of "
                f"them"
            )
        as_text[name] = key
        trimmed[name.strip()] = key


def _check_pairing(systems: dict, cfg: AuditConfig) -> None:
    """Refuse paired=True on two systems of different lengths."""
    if len(systems) != 2 or cfg.paired is None or not cfg.paired:
        return
    a, b = systems.values()
    if a.size != b.size:
        raise ValueError(
            f"a paired comparison needs the same number of items from both "
            f"systems, got {a.size} and {b.size}. Set paired=False in the "
            f"config if the two were run on different items"
        )


def _is_paired(systems: dict, cfg: AuditConfig) -> bool:
    """The design of a two-system comparison, given or read off length."""
    a, b = systems.values()
    return (a.size == b.size) if cfg.paired is None else cfg.paired


def _pairing_inferred(systems: dict, cfg: AuditConfig) -> bool:
    """True when equal length alone made the comparison paired."""
    if len(systems) != 2 or cfg.paired is not None:
        return False
    a, b = systems.values()
    return a.size == b.size


def _judge_data(judge, cfg: AuditConfig) -> dict:
    if judge is None:
        return {}
    if not isinstance(judge, Mapping):
        raise ValueError(
            f"judge must be a mapping with keys from {list(_JUDGE_KEYS)}, "
            f"got {type(judge).__name__}"
        )
    unknown = _unknown_keys(judge, _JUDGE_KEYS)
    if unknown:
        raise ValueError(
            f"unknown judge keys {unknown}. Valid keys are {list(_JUDGE_KEYS)}"
        )
    # An iterator or generator is read here, once, into a list. The label
    # check below and the module would otherwise each read it, and the
    # second read would find it empty. A Series or array stays as it is, so
    # its index is still there for the checks that read one. A key set to
    # None is left out, so it reads as not given in every check below.
    data = {
        key: list(value) if isinstance(value, Iterator) else value
        for key, value in judge.items() if value is not None
    }
    # A frame, a mapping, a set or a single value is refused first, with
    # the message the modules give, at every level. Iterated as it is, a
    # frame gives its column names and a dict its keys, and the label check
    # below would report those as word labels.
    for key in ("human", "judge", "slices", "preferences", "human_preferences"):
        if key in data:
            _as_labels(data[key], key)
    # Each pair below is read item by item, by position. The judge modules
    # run the same check, and running it here refuses misaligned inputs
    # before any check reports. Every pair is compared, so a list among
    # the inputs does not stop the check between the other two.
    for first, second in (
        ("human", "judge"), ("human", "slices"), ("judge", "slices"),
        ("preferences", "human_preferences"), ("preferences", "lengths"),
        ("lengths", "human_preferences"),
    ):
        if first in data and second in data:
            _check_same_order(data[first], data[second], first, second)
    _check_judge_labels(data, cfg)
    return data


def _judge_level(cfg: AuditConfig) -> str:
    return cfg.level if cfg.judge_level is None else cfg.judge_level


def _check_judge_labels(data: dict, cfg: AuditConfig) -> None:
    """Refuse text labels at a level that reads labels as numbers.

    The module would refuse them too, in words about ratings. This names
    the judge mapping and the setting that fixes it. A string that reads as
    a number, such as "3", is left alone, since judge_validation converts
    it at these levels and scores it. Only text that does not read as a
    number is refused here. The labels are read the way the module reads
    them, so a 0-d array is the value it holds and a masked entry is
    missing.
    """
    level = _judge_level(cfg)
    if level == "nominal":
        return
    setting = "level" if cfg.judge_level is None else "judge_level"
    for side in ("human", "judge"):
        values = data.get(side)
        if values is None:
            continue
        for value in _as_labels(values, side):
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, (str, bytes)) and not _reads_as_number(value):
                raise ValueError(
                    f"{side} labels must be numbers at {setting}={level!r}, "
                    f"got the string {value!r}. Set judge_level='nominal' "
                    f"for labels that are words, or map the labels to "
                    f"numbers first"
                )


def _reads_as_number(text) -> bool:
    """True when float() reads the text, as the module's conversion does."""
    try:
        float(text)
    except (TypeError, ValueError):
        return False
    return True


def _check_comparisons(comparisons) -> None:
    """Point a leaderboard frame at bradley_terry.

    audit reads comparisons for position bias only. The frame bradley_terry
    takes looks similar and means something else, since its model columns
    name systems rather than the order the answers were shown in.
    """
    if not isinstance(comparisons, pd.DataFrame):
        return
    columns = list(comparisons.columns)
    if all(c in columns for c in _POSITION_COLUMNS):
        return
    if not all(c in columns for c in _LEADERBOARD_COLUMNS):
        return
    shown = [str(c) for c in columns]
    listed = (
        ", ".join(shown[:-1]) + " and " + shown[-1] if len(shown) > 1
        else shown[0]
    )
    raise ValueError(
        f"comparisons must be the position-bias frame, with pair_id, "
        f"option_a, option_b and winner columns, got columns {listed}. That "
        f"is the frame bradley_terry takes. audit reads comparisons only for "
        f"position bias, where option_a is the answer shown first. For a "
        f"leaderboard from these judgements, call bradley_terry on the frame "
        f"directly"
    )


# --------------------------------------------------------------------------
# Score intervals. Context, and the foundation the margin sits on.
# --------------------------------------------------------------------------

def _score_findings(systems: dict, cfg: AuditConfig):
    if not systems:
        return (
            "No scores supplied. Pass scores as a sequence, or as a mapping "
            "of system name to scores."
        )
    return [_score_finding(name, values, cfg) for name, values in systems.items()]


def _score_finding(name: str, values, cfg: AuditConfig) -> Finding:
    """One system's interval, or a warning that the data gives it none."""
    try:
        result = score_ci(values, confidence=cfg.confidence, seed=cfg.seed)
    except InsufficientDataError as refused:
        return Finding(
            check="scores",
            severity="warning",
            title=f"The score for {name} has no interval",
            detail=(
                f"The headline number for {name} has no interval on this "
                f"data. {_as_sentence(refused)} Do not quote a score for "
                f"{name} until it has an interval."
            ),
            answered=False,
        )
    return Finding(
        check="scores",
        severity="info",
        title=f"Score interval for {name}",
        detail=_detail(
            f"The headline number for {name}, with the interval around it.",
            result,
            "Quote the interval wherever the number appears. A point "
            "estimate on its own invites a reader to compare it with "
            "something it cannot be compared with.",
        ),
        result=result,
    )


# --------------------------------------------------------------------------
# Check 2. The headline margin
# --------------------------------------------------------------------------

def _comparison(systems: dict, cfg: AuditConfig):
    """The comparison and None, or None and the module's refusal.

    Both are None when there is not exactly one comparison to make. Only
    InsufficientDataError is caught, since it marks valid data too thin for
    the method, which the report turns into a finding that cannot read as a
    pass. Anything else is an input the caller has to fix, and it
    propagates. Either way the message names
    the two systems where the compare functions name their parameters a and
    b, and a ValueError is raised again with only that changed.
    """
    if len(systems) != 2:
        return None, None
    (first, a), (second, b) = systems.items()
    try:
        if _is_paired(systems, cfg):
            result = compare_paired(
                a, b, confidence=cfg.confidence, seed=cfg.seed
            )
        else:
            result = compare_independent(
                a, b, confidence=cfg.confidence, seed=cfg.seed
            )
    except InsufficientDataError as refused:
        return None, InsufficientDataError(
            _named(str(refused), first, second)
        )
    except ValueError as refused:
        raise ValueError(_named(str(refused), first, second)) from refused
    return result, None


# The ways the compare functions name their two parameters in a refusal.
_CONSTANT_GROUPS = re.compile(r"\ball (\S+) in a and all (\S+) in b\b")
_SHIFT = re.compile(r"\ba - b\b")
_BOTH = re.compile(r"\ba and b\b")


def _named(message: str, first: str, second: str) -> str:
    """A compare refusal with a and b replaced by the system names.

    Only the three phrasings the compare functions use are replaced, so the
    rest of the message stays word for word.
    """
    message = _CONSTANT_GROUPS.sub(
        lambda m: f"all {m[1]} in {first} and all {m[2]} in {second}", message
    )
    message = _SHIFT.sub(lambda m: f"{first} - {second}", message)
    return _BOTH.sub(lambda m: f"{first} and {second}", message)


def _borderline(comparison) -> bool:
    """Whether the interval and the method's own test disagree about zero.

    The rule lives beside ComparisonResult, whose summary ends with a
    sentence on exactly these margins. The interval excludes zero when
    crosses_zero is False, and the test rejects when the p-value is below
    1 - confidence. A NaN p-value does not reject.
    """
    return _parts_about_zero(comparison)


def _winner_ahead(comparison, names, winner: str) -> bool:
    """Whether an interval that excludes zero puts the claimed winner ahead."""
    return (comparison.ci_low > 0) == (winner == names[0])


def _point_side(comparison, names, winner: str) -> Optional[str]:
    """"ahead" or "behind" for the claimed winner by the point estimate.

    None when the estimate is zero or not a number, so it puts the winner
    on neither side.
    """
    difference = comparison.difference
    if not (math.isfinite(difference) and difference != 0):
        return None
    return "ahead" if (difference > 0) == (winner == names[0]) else "behind"


def _point_sentence(comparison, names, winner: str) -> str:
    """Where the point estimate puts the claimed winner."""
    side = _point_side(comparison, names, winner)
    if side is None:
        return (
            f" The point estimate is zero, so it puts {winner}, the claimed "
            f"winner, on neither side."
        )
    return f" The point estimate puts {winner}, the claimed winner, {side}."


# The letter A or B as a word of its own, with no letter on either side, as
# in "System B", "B v2", "model-a" or "arm B, long prompt". A digit or a
# mark may touch it, so "B2" and "System B." hold it.
_LETTER_WORD = {
    letter: re.compile(rf"(?<![^\W\d_]){letter}(?![^\W\d_])", re.IGNORECASE)
    for letter in "ab"
}
# The summary's own labels in any case. After a gap, such as a space, a
# hyphen or an underscore, anything may follow the letter, as in
# "System Bravo", "system_b v2" or "SYSTEM-ALPHA". With no gap the letter
# must not run into a word, so "SystemB" and "SystemA2" hold a label and
# "systematic" does not. A capital letter right after a lower-case
# "system" starts a new word, so "SystemBravo" holds one too.
_SYSTEM_LABEL = re.compile(
    r"system(?:[\W_]+[ab]|[ab](?![^\W\d_]))|(?-i:[Ss]ystem[AB])",
    re.IGNORECASE,
)


def _holds_letter(name, letter: str) -> bool:
    """Whether a reader could take ``name`` for the system with that letter."""
    return _LETTER_WORD[letter].search(str(name)) is not None


def _readings(name) -> tuple:
    """A name as given, after NFKC normalisation, and after case folding
    on top of that.

    NFKC reads a fullwidth B, a circled B or a bold mathematical B as the
    plain letter, so "System B" in fullwidth letters reads as "System B".
    The name as given is read too, so nothing that counted before stops
    counting.
    """
    text = str(name)
    normal = unicodedata.normalize("NFKC", text)
    return text, normal, unicodedata.normalize("NFKC", normal.casefold())


def _letters_misread(first, second) -> bool:
    """Whether a key from the letters to these names could be misread.

    The summary calls the first system System A and the second System B. A
    first name that holds B, or a second that holds A, puts each letter on
    the other system, as with "System B v2" before "System A v1". A name
    that holds System A or System B in any case, with anything after it,
    makes the key read as "System A is System A v1" or "System A is System
    Bravo", which a reader has to stop and untangle. Either way the names
    are printed where the letters were. Each name is checked in each of
    its readings from :func:`_readings`, so a name in fullwidth or other
    compatibility letters counts as its plain letters would.
    """
    first, second = _readings(first), _readings(second)
    return (
        any(_holds_letter(text, "b") for text in first)
        or any(_holds_letter(text, "a") for text in second)
        or any(_SYSTEM_LABEL.search(text) for text in first + second)
    )


def _compare_detail(lead: str, comparison, names, action: str) -> str:
    """The detail of a margin finding, with the systems told apart.

    The summary of a margin that excludes zero names the higher system as
    "System A" or "System B", the compare functions' parameter order. The
    audit knows the names, so the lead says once which is which.

    A system can itself be named "System B" and come first. The summary's
    System A is then the client's System B, and one paragraph said that
    System A is higher and not to report System A as better. The key did
    not help when a name only held the letter, as "System B v2" before
    "System A v1" does. So when the letters could be misread, as
    _letters_misread decides, the summary is printed with the client's
    names where the letters were, and needs no key. Names that are exactly
    "System A" and "System B", in that order, print as the summary does.
    """
    first, second = names
    if _letters_misread(first, second):
        return f"{lead} {comparison._summary(first, second)} {action}"
    text = comparison.summary()
    if "System A" in text or "System B" in text:
        lead += (
            f" In the summary that follows, System A is {first} and System B "
            f"is {_ended(second)}"
        )
    return _detail(lead, comparison, action)


def _ended(name) -> str:
    """A name at the end of a sentence, with one closing mark.

    A name such as "v2." or "old!" already ends a sentence, so it keeps its
    own mark, as a claim does in the report's summary.
    """
    name = str(name)
    return name if name.endswith((".", "?", "!")) else name + "."


def _compare_finding(comparison, systems: dict, cfg: AuditConfig,
                     refusal=None):
    names = list(systems)
    if comparison is None:
        if refusal is None:
            return _no_comparison_reason(systems)
        return _untestable_finding(
            names, cfg, _as_sentence(refusal), None,
            inferred=_pairing_inferred(systems, cfg),
        )
    if not comparison.has_interval:
        return _untestable_finding(
            names, cfg, comparison.summary(), comparison,
            inferred=cfg.paired is None and comparison.paired,
        )
    if _borderline(comparison):
        return _with_pairing(_borderline_finding(comparison, names, cfg), cfg)

    winner = None if cfg.claimed_winner is None else str(cfg.claimed_winner)
    title = (
        "The headline margin does not exclude zero"
        if comparison.crosses_zero else "The headline margin clears zero"
    )
    if comparison.crosses_zero:
        severity = "critical" if cfg.claims_direction else "warning"
        lead = (
            f"This is the margin between {names[0]} and {names[1]}, which is "
            f"the number the claim rests on."
        )
        if winner is not None:
            lead += _point_sentence(comparison, names, winner)
        action = (
            "Do not report a direction from this data. Either run enough "
            "more items to close the interval, or state the result as "
            "unresolved."
        )
        if not cfg.claims_direction:
            action += (
                " Nothing is claiming a direction here, so this weakens the "
                "result rather than undoing it."
            )
    elif winner is not None and not _winner_ahead(comparison, names, winner):
        loser = winner
        ahead = names[1] if loser == names[0] else names[0]
        severity = "critical"
        title = _CONTRADICTS_CLAIMED_WINNER
        lead = (
            f"The claim names {loser} as the winner, but the interval "
            f"supports {ahead} over {_ended(loser)}"
        )
        action = (
            f"Do not report {loser} as better than {ahead} from this "
            "data. Report the opposite direction with its interval, "
            "or revisit the claim and the evaluation design."
        )
    elif winner is not None:
        severity = "info"
        title = _SUPPORTS_CLAIMED_WINNER
        lead = (
            f"The claim names {winner} as the winner, and the interval on "
            f"the margin between {names[0]} and {names[1]} puts {winner} "
            f"ahead."
        )
        action = (
            "Report the interval alongside the difference. The end of the "
            "interval nearer zero is the smallest margin this data supports."
        )
    elif cfg.claim and cfg.claim.strip() and cfg.claims_direction:
        severity = "warning"
        title = _DIRECTION_NOT_CHECKED
        lead = (
            "The margin excludes zero, but the free-text claim does not "
            "specify a winner the audit can check."
        )
        action = (
            "Set claimed_winner to the system the claim says is better. "
            "The claim text is displayed as supplied and is not interpreted."
        )
    else:
        severity = "info"
        lead = (
            f"This is the margin between {names[0]} and {names[1]}, and its "
            f"interval excludes zero."
        )
        action = (
            "Report the interval alongside the difference. The end of the "
            "interval nearer zero is the smallest margin this data supports."
        )

    return _with_pairing(
        Finding(
            check="compare",
            severity=severity,
            title=title,
            detail=_compare_detail(lead, comparison, names, action),
            result=comparison,
        ),
        cfg,
    )


def _with_pairing(finding: Finding, cfg: AuditConfig) -> Finding:
    """Append the pairing disclosure when equal length decided the design."""
    result = finding.result
    if cfg.paired is None and getattr(result, "paired", False):
        return _replace(finding, detail=f"{finding.detail} {_PAIRING_INFERRED}")
    return finding


def _borderline_finding(comparison, names, cfg: AuditConfig) -> Finding:
    """The interval and the method's own test disagree about zero.

    Critical when a direction is claimed, as with an interval that includes
    zero, and a warning when it is not. A claimed winner implies a direction
    claim, so it is critical with one whichever way the margin points. It
    used to be a warning whatever the claim, so 23 discordant pairs against
    39 read milder than 24, which crossed zero.

    A borderline margin never earns a clean supported winner or a
    contradicted one, since the two procedures the package reports do not
    agree on which side of zero the data sits. With a claimed winner the
    title says which way it points. The interval gives the side when it
    excludes zero. When the test rejects and the interval includes zero,
    the point estimate the test reads gives it.

    The comparison summary carried in the detail ends by giving the test's
    result beside the interval and calling the direction borderline. The
    lead names the two procedures and points to that ending instead of
    saying the same thing first. The test it names is the one the ending
    gives, which is the exact test when that is the one that disagreed.
    """
    first, second = names
    interval, test = _PROCEDURES.get(
        (comparison.paired, comparison.method),
        (f"the {comparison.method} interval", f"the {comparison.method} test"),
    )
    test = _parting_exact_test(comparison) or test
    lead = (
        f"This is the margin between {first} and {second}. Its interval is "
        f"{interval} and its test is {test}, two procedures that can disagree "
        f"near zero. The summary that follows ends with the test's result and "
        f"what it means for the direction."
    )
    winner = None if cfg.claimed_winner is None else str(cfg.claimed_winner)
    title = _MARGIN_BORDERLINE
    if winner is not None:
        if comparison.crosses_zero:
            ahead = _point_side(comparison, names, winner)
            source = "point estimate"
        else:
            ahead = (
                "ahead" if _winner_ahead(comparison, names, winner)
                else "behind"
            )
            source = "interval"
        if ahead is not None:
            side = "toward" if ahead == "ahead" else "away from"
            title = _BORDERLINE_TOWARD if ahead == "ahead" else _BORDERLINE_AWAY
            lead += f" The {source} points {side} {winner}, the claimed winner."
    return Finding(
        check="compare",
        severity="critical" if cfg.claims_direction else "warning",
        title=title,
        detail=_compare_detail(
            lead,
            comparison,
            names,
            "Do not report the direction as settled. Score more items until "
            "the interval and the test agree, and quote both until then.",
        ),
        result=comparison,
    )


def _untestable_finding(names, cfg: AuditConfig, reason: str,
                        result, inferred: bool) -> Finding:
    """A margin the data gives no interval.

    The compare function either refused the data with InsufficientDataError
    or returned a result with no interval. Either way the finding cannot
    read as a pass.

    Critical when a direction is claimed and a warning otherwise, the same
    split as a margin whose interval includes zero. It never reads as
    clearing zero, and a claimed winner on it cannot be checked.

    A refusal from the compare functions ends with its own fix, so the
    action then points back at it instead of repeating "Score more items".
    A result with no interval carries no fix, so the action gives
    one.
    """
    first, second = names
    lead = (
        f"This is the margin between {first} and {second}, and this data "
        f"gives it no interval."
    )
    if cfg.claimed_winner is not None:
        lead += (
            f" The claim names {cfg.claimed_winner} as the winner, and that "
            f"claim cannot be checked here."
        )
    if result is None:
        fix = (
            "Make the change the message above asks for and run the audit "
            "again."
        )
    else:
        fix = (
            "Score more items, or items whose scores vary, and run the audit "
            "again."
        )
    detail = (
        f"{lead} {reason} Do not report a margin or a direction from this "
        f"data. {fix}"
    )
    if inferred:
        detail += f" {_PAIRING_INFERRED}"
    return Finding(
        check="compare",
        severity="critical" if cfg.claims_direction else "warning",
        title=_MARGIN_UNTESTABLE,
        detail=detail,
        result=result,
        answered=False,
    )


def _no_comparison_reason(systems: dict):
    if not systems:
        return (
            "No scores supplied, so there is no margin to test. Pass scores "
            "for the two systems being compared."
        )
    if len(systems) == 1:
        return (
            "Only one system was scored, so there is no margin to test. Pass "
            "scores for two systems."
        )
    return SkippedCheck(
        "compare",
        CHECK_TITLES["compare"],
        f"Scores for {len(systems)} systems were supplied and this check "
        f"compares two. Pass the two the claim is about.",
        had_data=True,
    )


# --------------------------------------------------------------------------
# Check 3. What the eval could have detected
# --------------------------------------------------------------------------

def _power_finding(comparison, systems: dict, cfg: AuditConfig):
    effect = cfg.effect_of_interest
    if effect is None and len(systems) != 2:
        reason = (
            "No effect of interest was stated and there is no comparison "
            "whose reach could be reported. Pass effect_of_interest in the "
            "config, or scores for two systems."
        )
        if len(systems) > 2:
            return _power_skip(reason)
        return reason

    design = _power_design(systems, cfg)
    if not isinstance(design, tuple):
        return design
    n, paired = design

    discordance = _discordance(systems, paired, cfg)
    if discordance == 0:
        return _power_skip(
            "The two systems never disagree on an item, so there are no "
            "discordant pairs and paired power has nothing to run on. The "
            "eval cannot say which system is better from these items."
        )

    result = detectable_effect(
        n,
        baseline=_baseline(systems),
        power=cfg.power,
        alpha=cfg.alpha,
        paired=paired,
        discordance_rate=discordance,
    )

    tail = (
        _level_note(systems, cfg)
        + _pairing_note(systems, cfg)
        + _one_system_note(systems, paired)
    )
    if effect is None:
        return _reach_finding(result, tail)

    effect = _on_a_limit(effect, result)
    needed, note, out_of_reach = _size_for_effect(effect, result, systems, cfg)
    result = _replace(
        result, reference_difference=effect, n_for_reference=needed
    )
    shown = _effect_points(effect, _lead_places(effect, result))
    lead = f"The effect at issue is {shown}, as supplied in the config."
    if note:
        lead += " " + note
    if _established(comparison):
        return _established_power_finding(
            lead, result, tail, _contradicted(comparison, systems, cfg),
            _effect_reach(comparison, effect),
        )
    if out_of_reach:
        return Finding(
            check="power",
            severity="warning",
            title="The effect at issue is out of reach for this design",
            detail=_detail(
                lead,
                result,
                _out_of_reach_action(effect, result) + tail,
            ),
            result=result,
        )

    tested = _on_the_test(effect, result)
    on_the_formula = _reached(effect, result)
    plain = None if result.paired else _plain_on_the_effect(effect, result)
    if plain is not None:
        reached = _meets_plainly(plain, effect, result)
    elif tested is not None:
        reached = (_meets(tested, effect, result)
                   and not result.discordance_assumed)
    else:
        reached = on_the_formula
    if reached:
        return Finding(
            check="power",
            severity="info",
            title="This eval was large enough for the effect at issue",
            detail=_detail(
                lead,
                result,
                _shipped_at_the_effect(effect, result)
                + ("" if on_the_formula
                   else _plain_past_the_formula(plain, result))
                + _plain_not_worked_out(effect, result)
                + _powered_reading(comparison, systems, effect) + tail,
            ),
            result=result,
        )
    if comparison is not None and _rules_out(comparison, effect):
        return _ruled_out_power_finding(lead, result, tail)
    if plain is not None and on_the_formula:
        return _short_of_a_plain_winner_finding(
            lead, result, effect, plain, comparison, systems, tail
        )
    if tested is not None and _meets(tested, effect, result):
        return _assumed_rate_finding(lead, result, effect, tested, tail)
    if tested is not None:
        return _short_on_the_test_finding(
            lead, result, effect, tested, comparison, systems, tail
        )
    bound = _shipped_bound(effect, result) or _formula_alone(plain, result)
    return Finding(
        check="power",
        severity="critical",
        title=(
            f"{'On the normal approximation this' if bound else 'This'} "
            f"eval had under {_rate(cfg.power)} power for the effect at issue"
        ),
        detail=_detail(
            lead,
            result,
            _null_reading(comparison, systems, effect)
            + _plain_chance(plain, effect, result)
            + bound
            + _past_the_run(effect, result)
            + _fall_of_the_formula(effect, result)
            + _next_run(effect, result)
            + tail,
        ),
        result=result,
    )


def _beyond_the_run(effect: float, result) -> bool:
    """Whether the effect is past the end of the differences that reach
    the power.

    Below a power of a half those differences can end before the cap. An
    effect past that end is larger than the smallest difference the summary
    quotes, and its power is under the target. A paired effect above the
    rate falls short for another reason, which :func:`_next_run` gives.
    """
    if result.paired and effect > result.discordance_rate:
        return False
    smallest = _smallest_that_way(result, effect)
    return bool(
        np.isfinite(smallest)
        and smallest <= effect
        and not _reaches(result, effect)
    )


def _past_the_run(effect: float, result) -> str:
    """Why an effect above the smallest difference still falls short."""
    if not _beyond_the_run(effect, result):
        return ""
    what = "difference"
    if not result.paired:
        what = _independent_way(result.baseline, effect)
        what = what if what in ("rise", "drop") else "difference"
    target = _rate(result.power)
    return (
        f" The effect at issue is larger than the smallest {what} this eval "
        f"could have found, and the eval still has under {target} power for "
        f"it. When the power asked for is under a half, power can rise with "
        f"the difference and then fall again. On this eval it falls back "
        f"under {target} before the effect at issue."
    )


def _next_run(effect: float, result) -> str:
    """How to size the next run, after an underpowered null.

    A measured discordance rate below the effect leaves no size to quote,
    since at that rate no number of items finds the effect. The effect is
    still possible, because the true rate may be higher, so the finding
    stays critical and says what the next run has to be sized on.

    An effect of 1 gets no size either, since min_sample_size takes
    differences below 1, so the advice does not point at a figure.

    A size is the normal approximation's, and this check would find an eval
    sized off it short at most settings. 940 pairs are quoted for 5 points
    at a 30% rate, and the shipped McNemar test has 78.4% power on them.
    340 items are quoted for 15 points from a 50% baseline on an independent
    design, and a plain winner comes up 77.8% of the time on them. So the
    advice asks for room above the size, whether it is quoted or is
    min_sample_size's at another rate.
    """
    if result.paired and effect > result.discordance_rate:
        return (
            " No size is quoted, since no number of items finds an effect "
            "this size at the measured rate. A real effect this size would "
            "mean a true rate at least as large. Size the next run with room "
            "above the size min_sample_size gives at the rate you expect "
            "before grading anything."
        )
    if result.n_for_reference is None:
        return (
            " No size is quoted, since min_sample_size takes differences "
            "below 1. Restate the effect below 1 and size the next run off "
            "it before grading anything."
        )
    needed = _needed_sentence(effect, result)
    size = "That size" if needed else (
        "The size the summary quotes for the effect"
    )
    why = (
        "comes from the normal approximation. The test evalaudit runs can "
        "need more pairs" if result.paired else
        "is the normal approximation's. A plain winner can need more items"
    )
    return needed + (
        f" {size} {why}, so size the next run with room above it before "
        f"grading anything."
    )


def _reached(effect: float, result) -> bool:
    """Whether the design reaches the effect at the requested power, on the
    figures the summary gives.

    A paired finding does not stop here. Where this says the effect is
    reached, :func:`_power_finding` also works out the shipped test's
    power at the effect, by :func:`_on_the_test`, and calls the eval large
    enough only when that reaches the power too and the rate was not
    assumed. An independent finding reads the chance of a plain winner at
    the effect in place of this, by :func:`_plain_on_the_effect`, and falls
    back on this only where that chance is not worked out.

    The power at the effect is set against the target, with the formula
    the power module sizes with. Being at or above the smallest difference
    the design reaches is not enough. Below a power of a half the
    differences that reach the target can end before the cap, and an
    effect past that end falls short. At a power of a half or more the
    verdict is the one the smallest difference gives. See
    :func:`evalaudit.power._reaches`.

    Paired, the effect also has to fit under the discordance rate the
    figure ran on. Above a measured rate the effect is still possible,
    since the true rate may be higher, and its power is unknown, so it is
    not reached.

    Independent, the effect is judged the way it is sized, a rise when one
    fits and a drop otherwise, which is the rule min_sample_size follows.
    The smaller difference the summary reports may run the other way.

    One paired case is read on the shipped test instead. Where the formula
    puts every difference out of reach and the shipped test reaches the
    power at a difference equal to the rate, the summary gives that power.
    An effect equal to a supplied or measured rate is then reached, as the
    summary says, and the finding does not ask for more pairs than the eval
    ran. An assumed rate is not read that way, as
    :func:`_reached_at_the_rate` says.

    The effect is compared exactly here. :func:`_power_finding` first sets
    an effect within float64 rounding of the rate onto it, by
    :func:`_on_a_limit`.
    """
    return _reaches(result, effect) or _reached_at_the_rate(effect, result)


def _reached_at_the_rate(effect: float, result) -> bool:
    """Whether the effect equals the rate where the summary says the
    shipped test reaches the power there.

    Not with an assumed rate. The summary's figure is the power at a rate
    of exactly the one assumed. A real effect that size needs a true rate
    at least as large, and at a higher one some discordant pairs go the
    other way. On 19 pairs at 95% power and a 30% level the figure is
    95.4% at a 30-point effect, and at a rate of 31% the test has 93.4%
    there. So a verdict of large enough would rest on the assumption alone.
    The finding is the warning :func:`_assumed_rate_finding` gives.
    """
    return bool(
        result.paired
        and not result.discordance_assumed
        and effect == result.discordance_rate
        and result._shipped_at_the_rate() is not None
    )


def _shipped_at_the_effect(effect: float, result) -> str:
    """Why an effect equal to the rate is reached when the formula says it
    is not. Empty for every other effect that is reached."""
    if not _reached_at_the_rate(effect, result):
        return ""
    return (
        f"The effect at issue equals the discordance rate. There every "
        f"discordant pair goes one way, and the test evalaudit runs has the "
        f"{_rate(result._shipped_at_the_rate())} power the summary gives. "
    )


def _shipped_bound(effect: float, result) -> str:
    """Whose verdict an effect below the rate gets, beside the shipped
    test's power at the rate.

    The summary gives the shipped test's power at a difference equal to the
    rate where that reaches the target and the formula does not. Below the
    rate the shipped test has less power, so that figure bounds its power
    at the effect from above. Whether its power there reaches the target
    is not worked out, so the verdict stays the formula's and says so.
    Empty where the summary gives no such figure.

    An effect equal to the rate never gets here with such a figure. The
    shipped test reaches the power there, so the finding is info, or the
    warning on an assumed rate.
    """
    if not (result.paired and effect < result.discordance_rate):
        return ""
    most = result._shipped_at_the_rate()
    if most is None:
        return ""
    power = _rate(result.power)
    return (
        f" The verdict that this eval had under {power} power is the normal "
        f"approximation's. The test evalaudit runs has less power at the "
        f"effect at issue than the {_rate(most)} the summary gives at the "
        f"rate, and this check does not work out whether it reaches {power} "
        f"there."
    )


def _on_the_test(effect: float, result) -> Optional[float]:
    """The shipped test's power at a paired effect, where the summary's
    figures say the eval reaches the power there.

    Those figures are the normal approximation's, and at a difference equal
    to the rate the shipped test's power with every discordant pair one
    way. The approximation can run ahead of the test. On 160 pairs at a 20%
    rate and a 5% level it reaches 80% at 10 points, and the test has
    77.7%. So before the finding calls an eval large enough it works out
    the test's own power at the effect, at the rate the finding reads, by
    :func:`evalaudit.power._shipped_power`. That sums over the tables the
    eval could produce, and it never comes out above the true power by
    more than floating point. None where the figures say the effect is not
    reached, and on an independent design, whose test is not McNemar's.
    """
    if not result.paired:
        return None
    at_the_rate = (
        effect == result.discordance_rate
        and result._shipped_at_the_rate() is not None
    )
    if not (at_the_rate or _reaches(result, effect)):
        return None
    return _shipped_power(
        result.n, result.discordance_rate, effect, result.alpha
    )


def _meets(power: float, effect: float, result) -> bool:
    """Whether the shipped test's power at the effect reaches the target.

    power is :func:`_on_the_test` at the effect. A power exactly at the
    target can come out a hair low in floating point. So the summary's rule
    decides, :func:`evalaudit.power._shipped_reaches`, which works out a
    power that close in exact arithmetic. A tie reaches the target and a
    shortfall of any size does not. On 160 pairs at a 20% rate the power is
    5e-10 under 80% at an effect of about 10.25 points, and the eval is not
    large enough.
    """
    return _shipped_reaches(
        result.n, result.discordance_rate, effect, result.alpha,
        result.power, power,
    )


def _power_apart(power: float, target: float) -> tuple:
    """A power that falls short and the target, printed so the first reads
    below the second.

    Both print as the summary prints a rate. Where the power then reads
    as the target or above it, both print to the fewest places at which it
    reads below. So 0.79996 beside 80% prints as 79.996% and 80%.

    The power can be a Fraction. :func:`_short_on_the_test_finding` passes
    the exact power where the float sum reads at or above the target and
    the exact power falls short. On 12 pairs at a 30% rate, a 25% level and
    an effect of about 29.74 points the float sum is 0.5000000000000001
    and the exact power is 1.6e-16 under a half. The figures are worked out
    with enough digits for _MOST_EFFECT_PLACES places.
    """
    shown, goal = _rate(float(power)), _rate(target)
    places = 1
    while (Decimal(shown[:-1]) >= Decimal(goal[:-1])
           and places < _MOST_EFFECT_PLACES):
        places += 1
        shown = _power_on_the_scale(power, places) + "%"
        goal = _power_on_the_scale(target, places) + "%"
    return shown, goal


def _power_on_the_scale(x, places: int) -> str:
    """A power, a float or a Fraction, as :func:`_on_the_scale` prints it.

    A float is read as the shortest decimal that gives it, as there. The
    context holds 60 digits, so a figure at _MOST_EFFECT_PLACES places
    fits, where _RATE_CONTEXT holds 28.
    """
    context = _RATE_CONTEXT.copy()
    context.prec = 60
    with localcontext(context):
        if isinstance(x, Fraction):
            value = Decimal(x.numerator) / Decimal(x.denominator)
        else:
            value = Decimal(repr(float(x)))
        value = value.scaleb(2).quantize(
            Decimal(1).scaleb(-places), rounding=ROUND_HALF_EVEN
        )
    return _trimmed(format(value, "f"))


def _assumed_rate_finding(lead: str, result, effect: float, tested: float,
                          tail: str = "") -> Finding:
    """An eval the shipped test finds large enough at an assumed rate.

    With no rate supplied, 30% stands in. The test's power at the effect
    is worked out at that rate, and nothing measured it. So the finding
    gives that power, says the rate was assumed, and does not call the eval
    large enough. It is a warning, since the answer waits on the rate. An
    effect equal to the rate needs a true rate at least that large, and at
    a higher one some discordant pairs go the other way. On 19 pairs at
    95% power and a 30% level the test has 95.4% at 30 points at a rate of
    exactly 30%, and 93.4% at 31%.

    The result carries that power as ``shipped_power``, so the summary
    says once that the rate is not a measurement and does not call it
    conservative beside this figure.
    """
    result = _replace(result, shipped_power=tested)
    rate = _rate(result.discordance_rate)
    at_the_rate = effect == result.discordance_rate
    one_way = ", where every discordant pair goes one way" if at_the_rate \
        else ""
    action = (
        f"Summed over the tables this eval could produce, the test evalaudit "
        f"runs has {_rate(tested)} power at the effect at issue at a "
        f"discordance rate of exactly {rate}{one_way}. The power at the "
        f"effect depends on the rate, so this check does not call the eval "
        f"large enough on an assumed rate."
    )
    if at_the_rate:
        action += (
            f" A real effect this size needs a true rate of at least {rate}. "
            f"At a higher rate some discordant pairs go the other way, and "
            f"the figure no longer applies."
        )
    action += (
        " Pass the discordance rate you expect as discordance_rate in the "
        "config to get a verdict."
    )
    return Finding(
        check="power",
        severity="warning",
        title=(
            "The power figure for the effect at issue rests on an assumed "
            "discordance rate"
        ),
        detail=_detail(lead, result, action + tail),
        result=result,
    )


def _short_on_the_test_finding(lead: str, result, effect: float,
                               tested: float, comparison, systems: dict,
                               tail: str = "") -> Finding:
    """An eval the summary's figures find large enough and the shipped test
    does not.

    The test's power at the effect falls short of the target at the rate
    the finding reads, so the eval had under that power for the test
    evalaudit runs, and the finding is critical. The summary's size for the
    effect comes from the approximation too, so the advice asks for room
    above it. On an assumed rate the finding says the rate was assumed. An
    effect equal to it needs a true rate at least that large, so 30% is
    the lowest rate the effect allows. The result carries the test's power
    as ``shipped_power``, so the summary says once that the rate is not a
    measurement and does not call it conservative beside this figure.

    Where the float sum reads at or above the target, the exact power
    decided that the test falls short. The finding then prints the exact
    power, so the figure reads below the target as the verdict says.
    """
    result = _replace(result, shipped_power=tested)
    figure = tested
    if tested >= result.power:
        figure = _exact_shipped_power(
            result.n, result.discordance_rate, effect, result.alpha
        )
    shown, target = _power_apart(figure, result.power)
    rate = _rate(result.discordance_rate)
    if result.discordance_assumed:
        where = f"a rate of exactly {rate}"
    elif _measured(systems, result.paired):
        where = f"the measured rate of {rate}"
    else:
        where = f"the supplied rate of {rate}"
    action = (
        _null_reading(comparison, systems, effect)
        + f" On the normal approximation this eval reaches {target} power at "
        f"the effect at issue, and the figures above are that "
        f"approximation's. Summed over the tables this eval could produce, "
        f"the test evalaudit runs has {shown} power there at {where}, so it "
        f"falls short of {target}."
    )
    if result.discordance_assumed:
        action += " That rate was assumed."
        if effect == result.discordance_rate:
            action += (
                f" A real effect this size needs a true rate of at least "
                f"{rate}, so the assumed rate is the lowest the effect allows."
            )
    if result.n_for_reference is None:
        action += _next_run(effect, result)
    else:
        action += (
            f" The size the summary quotes for the effect is the "
            f"approximation's as well, and the test evalaudit runs fell short "
            f"at the {result.n:,} pairs this eval ran. Size the next run with "
            f"room above that figure before grading anything."
        )
    return Finding(
        check="power",
        severity="critical",
        title=(
            f"This eval had under {_rate(result.power)} power for the effect "
            f"at issue"
        ),
        detail=_detail(lead, result, action + tail),
        result=result,
    )


def _plain_on_the_effect(effect: float, result) -> Optional[float]:
    """The chance of a plain winner at an independent effect, or None.

    The summary's figures are the pooled z test's, which is the score
    interval's own test. compare_independent names a plain winner only when
    Fisher's exact test rejects as well, which happens less often. With 58
    items per group against a 50% baseline the formula reaches 80% power at
    25 points, and a plain winner comes up 74.3% of the time there. The
    formula can also fall short where a plain winner does not, as
    :func:`_plain_past_the_formula` shows. So the finding works out that
    chance at the effect, judged the way it is sized, by
    :func:`evalaudit.power._plain_figure`, and it decides the verdict on an
    independent eval whatever the formula says. None above 10,000 items per
    group. The formula decides there, and :func:`_plain_not_worked_out` or
    :func:`_formula_alone` says so.
    """
    way = _independent_way(result.baseline, effect)
    return _plain_figure(result.n, result.baseline, effect, way,
                         result.alpha)


def _meets_plainly(plain: float, effect: float, result) -> bool:
    """Whether the chance of a plain winner at the effect reaches the
    target.

    plain is :func:`_plain_on_the_effect` at the effect. As in
    :func:`_meets`, one that close to the target is worked out in exact
    arithmetic, a tie reaches the target, and a shortfall of any size does
    not.
    """
    return _plain_reaches(
        result.n // 2, result.baseline, effect,
        _independent_way(result.baseline, effect), result.alpha,
        result.power, plain,
    )


def _plain_not_worked_out(effect: float, result) -> str:
    """Whose verdict an independent eval too large to sum gets.

    Above 10,000 items per group the chance of a plain winner is not worked
    out, so the verdict stays the approximation's and says so. The chance can
    sit on either side of it. On 10,001 items in each group against a 0%
    baseline, a plain winner comes up 95.0% of the time at the smallest
    difference for 90% power. Empty for every other finding that is reached.
    """
    if result.paired or _plain_on_the_effect(effect, result) is not None:
        return ""
    return (
        "The verdict that this eval was large enough is the normal "
        "approximation's, and at this size this check does not work out the "
        "chance of a plain winner. "
    )


def _plain_past_the_formula(plain: float, result) -> str:
    """Why an independent eval is large enough when the approximation says
    it is not.

    The normal approximation can fall short where the exact chance does not.
    With 25 items in each group, a 1% level and an effect of 35 points from
    0%, it puts the interval's power under 80%, and a plain winner comes up
    82.7% of the time. The size the summary quotes for the effect is the
    approximation's too, and it can be more than the eval ran, so this says
    whose it is.
    """
    target = _rate(result.power)
    text = (
        f"On the normal approximation the score interval falls short of "
        f"{target} power at the effect at issue. Summed over the tables this "
        f"eval could produce, a plain winner at the effect comes up "
        f"{_rate(plain)} of the time, so this eval reaches {target}. "
    )
    if result.attainable and result.n_for_reference is not None:
        text += (
            "The size the summary quotes for the effect is that "
            "approximation's, and the items this eval ran were enough. "
        )
    return text


def _plain_chance(plain: Optional[float], effect: float, result) -> str:
    """The chance of a plain winner at an effect that falls short, printed
    below the target. Empty where it was not worked out."""
    if plain is None:
        return ""
    shown, target = _power_apart(
        _plain_shown_short(plain, effect, result), result.power
    )
    return (
        f" Summed over the tables this eval could produce, a plain winner at "
        f"the effect comes up {shown} of the time, under the {target} asked "
        f"for."
    )


def _plain_shown_short(plain: float, effect: float, result):
    """The chance to print for an effect that falls short.

    Where the float sum reads at or above the target, the exact chance
    decided that it falls short, so the exact one is printed.
    """
    if plain < result.power:
        return plain
    return _exact_plain_winner_power(
        result.n // 2, result.baseline, effect,
        _independent_way(result.baseline, effect), result.alpha,
    )


def _formula_alone(plain: Optional[float], result) -> str:
    """Whose shortfall it is on an independent eval too large to sum.

    Above 10,000 items per group the chance of a plain winner is not worked
    out, and the approximation can still fall short of it. On 10,001 items
    in each group against a 0% baseline, at an effect of 10 items in 10,001,
    it gives 88.6%, and a plain winner comes up 93.3% of the time. Empty for
    a paired design and where the chance was worked out.
    """
    if result.paired or plain is not None:
        return ""
    return (
        f" The verdict that this eval had under {_rate(result.power)} power "
        f"is the normal approximation's, and at this size this check does "
        f"not work out the chance of a plain winner."
    )


def _fall_of_the_formula(effect: float, result) -> str:
    """After :func:`_past_the_run` on an independent design, whose fall it
    is. The chance of a plain winner only grows with the difference."""
    if result.paired or not _beyond_the_run(effect, result):
        return ""
    return (
        " That fall is the normal approximation's. A plain winner never "
        "comes up less often at a larger difference."
    )


def _short_of_a_plain_winner_finding(lead: str, result, effect: float,
                                     plain: float, comparison,
                                     systems: dict,
                                     tail: str = "") -> Finding:
    """An independent eval the summary's figures find large enough, where a
    plain winner comes up less often than the target.

    The figures are the score interval's. compare_independent also needs
    Fisher's exact test to reject before it names a plain winner, and the
    chance of that at the effect falls short of the target. So the eval had
    under that power for a plain winner, and the finding is critical. The
    summary's size for the effect is the interval's too, so the advice asks
    for room above it.

    Where the float sum reads at or above the target, the exact chance
    decided that it falls short. The finding then prints the exact chance,
    so the figure reads below the target as the verdict says.
    """
    shown, target = _power_apart(
        _plain_shown_short(plain, effect, result), result.power
    )
    action = (
        _null_reading(comparison, systems, effect)
        + f" On the normal approximation the score interval reaches {target} "
        f"power at the effect at issue, and the figures above are that "
        f"approximation's. Summed over the tables this eval could produce, a "
        f"plain winner at the effect comes up {shown} of the time, so this "
        f"eval falls short of {target}."
    )
    if result.n_for_reference is None:
        action += _next_run(effect, result)
    else:
        action += (
            " The size the summary quotes for the effect is the interval's as "
            "well. Size the next run with room above that figure before "
            "grading anything."
        )
    return Finding(
        check="power",
        severity="critical",
        title=(
            f"This eval had under {_rate(result.power)} power for the effect "
            f"at issue"
        ),
        detail=_detail(lead, result, action + tail),
        result=result,
    )


def _one_system_note(systems: dict, paired: bool) -> str:
    """Say what an independent figure for one system is sized on.

    One system scored on n items supplies one group. The figure is for a
    comparison with a second system scored on n items of its own, so it
    runs on 2n items in all. It used to split the n items into two groups
    of n / 2.
    """
    if paired or len(systems) != 1:
        return ""
    n = int(next(iter(systems.values())).size)
    items = f"{n:,} {_plural('item', n)}"
    return (
        f" Only one system was scored, on {items}. The figures above are for "
        f"comparing it with a second system scored on {items} of its own, "
        f"{2 * n:,} items in all."
    )


def _power_skip(reason: str) -> SkippedCheck:
    """Power had data and no figure applies to it."""
    return SkippedCheck(
        "power", CHECK_TITLES["power"], reason, had_data=True
    )


def _out_of_reach_action(effect: float, result) -> str:
    """What to do about an effect the design cannot produce.

    A paired effect is out of reach only against a rate that was supplied
    or assumed, so this asks for the rate the eval produced. A
    measured rate never puts an effect out of reach, since it is an
    estimate and the true rate may be higher. An independent effect is out
    of reach only when neither a rise nor a drop that large fits between 0
    and 1, and it has no discordance rate at all.

    When no difference reaches the power at this many pairs, the summary
    says no rate changes that, so this does not ask for the rate. At the
    rate in the summary no number of pairs finds the effect. So the effect
    has to be restated, or the next eval sized at a rate that allows it.
    min_sample_size takes differences below 1, so an effect of 1 has to be
    restated in either case. With fewer pairs than the shipped test can
    reject on, the pairs are too few. Otherwise the limit is the normal
    approximation's, as on 22 pairs at a level of 1e-6, and this says so.
    """
    restate = (
        "Check that the effect of interest is on the 0 to 1 scale, and "
        "restate it if the decision turns on a smaller difference."
    )
    if not result.paired:
        return restate
    if not result.has_difference:
        power = _rate(result.power)
        cause = (
            f"this eval has too few pairs for any difference to reach "
            f"{power} power"
            if _too_few_pairs(result.n, result.alpha) else
            f"the normal approximation puts no difference in reach of "
            f"{power} power on this many pairs"
        )
        too_few = (
            f"Check the effect of interest against the discordance rate in "
            f"the summary above. Even at a rate that allows an effect this "
            f"size, {cause}. "
        )
        if effect >= 1:
            return too_few + (
                "Restate the effect below 1, since min_sample_size takes "
                "differences below 1, and size a larger eval at a "
                "discordance rate at least as large as the effect."
            )
        return too_few + (
            "Restate the effect, or, if you expect a rate at least that "
            "large, size a larger eval with room above the size "
            "min_sample_size gives at that rate."
        )
    return (
        "Check the effect of interest against the discordance rate in the "
        "summary above. A rate supplied or assumed too low is the usual "
        "cause. Supply the rate the eval produced, or restate the effect."
    )


def _effect_reach(comparison, effect: float) -> str:
    """Where an established margin's interval sits against the effect.

    The interval is read by size, on whichever side of zero it sits.
    "below" when it lies wholly under the effect, "above" when wholly over
    it, and "contains" otherwise. An end exactly on the effect is contained,
    since touching a line is not falling short of it. Only an interval
    wholly below the effect gets the warning that the margin is real and
    smaller than the effect at issue.
    """
    if comparison.ci_low > 0:
        low, high = comparison.ci_low, comparison.ci_high
    else:
        low, high = -comparison.ci_high, -comparison.ci_low
    if high < effect:
        return "below"
    if low > effect:
        return "above"
    return "contains"


def _established(comparison) -> bool:
    """Whether the margin is settled, so power is context on precision.

    The interval excludes zero and the method's own test agrees. A
    borderline margin is read as a null one, since the question power asks
    is still open there.
    """
    return bool(
        comparison is not None
        and comparison.has_interval
        and not comparison.crosses_zero
        and not _borderline(comparison)
    )


def _contradicted(comparison, systems: dict, cfg: AuditConfig) -> bool:
    """Whether a settled margin puts the claimed winner behind."""
    if cfg.claimed_winner is None:
        return False
    return not _winner_ahead(comparison, list(systems), str(cfg.claimed_winner))


def _within_rounding(x: float, y: float) -> bool:
    """Whether two numbers differ by no more than float64 rounding.

    That is at most _ROUNDING_ULPS ulps of the larger in size, the rule
    scores uses for a tie. So 0.1 + 0.2 is 0.3 here. float(np.float32(0.05))
    is 7.5e-10 above 0.05, far more than that, and it is not.
    """
    return abs(x - y) <= _ROUNDING_ULPS * math.ulp(max(abs(x), abs(y)))


def _on_a_limit(effect: float, result) -> float:
    """The effect, set onto a limit it differs from only by rounding.

    A paired effect is read against the discordance rate, which no paired
    difference can exceed. An independent effect is read against the
    largest rise and the largest drop the baseline leaves room for. An
    effect within float64 rounding of one of these, such as 0.1 + 0.2
    beside a rate of 0.3, prints as the limit. Compared exactly it can land
    on the other side, and the finding then says the effect passes a figure
    it prints as. So it is read as on the limit, and every check after this
    one sees that value.

    The largest rise is 1 - baseline in floats. Added to the baseline it
    gives exactly 1, so it passes the test the sizing rule uses, the
    baseline plus the rise at or under 1. Above a half the subtraction is
    exact. Below it, it is off by at most a quarter ulp of 1, and the sum
    rounds back to 1. A rise is within rounding of it when the baseline
    plus the rise is within rounding of 1. The largest drop is the baseline
    itself.
    """
    if result.paired:
        rate = result.discordance_rate
        return rate if _within_rounding(effect, rate) else effect
    baseline = result.baseline
    if baseline < 1.0 and _within_rounding(math.fsum((baseline, effect)), 1.0):
        return 1.0 - baseline
    if baseline > 0.0 and _within_rounding(effect, baseline):
        return baseline
    return effect


# The most decimal places on the points scale an effect is printed to, to
# show it apart from a limit it passes. Two floats more than rounding apart
# part well before this.
_MOST_EFFECT_PLACES = 40


def _effect_places(effect: float, result) -> int:
    """The decimal places, on the points scale, that the effect and the
    limit it passes print to.

    Paired, the limit is the discordance rate. Independent, it is the
    largest rise the baseline leaves room for, or the larger of that and
    the largest drop when neither fits. An effect at or under its limit
    passes nothing. The report prints points and rates to one place. Where
    the effect and the limit it passes print as one figure there, both get
    the fewest places at which they part. So 0.0499 beside a rate of 0.0496
    prints as 4.99 points and 4.96%, where both used to print as 5.
    """
    if result.paired:
        limit = result.discordance_rate
    else:
        way = _independent_way(result.baseline, effect)
        if way in ("rise", "either"):
            return 1
        limit = 1.0 - result.baseline
        if way is None:
            limit = max(limit, result.baseline)
    if not effect > limit or _point_figure(effect) != _rate(limit)[:-1]:
        return 1
    places = 2
    while (places < _MOST_EFFECT_PLACES
           and _on_the_scale(effect, places) == _on_the_scale(limit, places)):
        places += 1
    return places


def _lead_places(effect: float, result) -> int:
    """The decimal places the power finding prints the effect to.

    result carries the effect as its reference difference. The effect
    parts from the limit it passes, by :func:`_effect_places`, and from the
    smallest difference the summary prints beside it, by the summary's own
    rule. On 94 pairs at a 10% rate the smallest difference is 9.02
    points, and an effect of 9 points used to print beside it as 9 points.
    """
    return max(_effect_places(effect, result), result._reference_places())


def _on_the_scale(x: float, places: int) -> str:
    """x times 100 at a number of decimal places, with trailing zeros
    trimmed.

    The decimal is the shortest one that gives x, rounded half to even in
    _RATE_CONTEXT, so the caller's decimal context plays no part.
    """
    with localcontext(_RATE_CONTEXT):
        value = Decimal(repr(float(x))).scaleb(2).quantize(
            Decimal(1).scaleb(-places), rounding=ROUND_HALF_EVEN
        )
    return _trimmed(format(value, "f"))


def _effect_points(effect: float, places: int) -> str:
    """The effect in points, as :func:`_points` prints it at one place."""
    if places == 1:
        return _points(effect)
    figure = _on_the_scale(effect, places)
    return f"{figure} {_plural('point', float(figure))}"


def _rate_at(x: float, places: int) -> str:
    """A rate, as :func:`_rate` prints it at one place."""
    return _rate(x) if places == 1 else _on_the_scale(x, places) + "%"


def _size_for_effect(effect: float, result, systems: dict, cfg: AuditConfig):
    """Items the stated effect needs, a note for the lead, and whether the
    effect is out of reach.

    min_sample_size runs on the design detectable_effect just ran on, with
    the same discordance rate, measured or assumed, and the same alpha and
    power. A paired effect above a supplied or assumed rate is out of
    reach. A paired effect above a measured rate is not, since the measured
    rate is an estimate and the true rate may be higher. It gets no size
    and a note that says so, and an underpowered null stays critical. An
    independent effect is out of reach only when neither a rise nor a drop
    that large fits between 0 and 1. When only a drop fits, it is sized as
    a drop and the note says why.

    Each note prints the effect and the figure it passes to the place where
    they part, by :func:`_effect_places`, so the note never says an effect
    passes a figure it prints as.
    """
    note = ""
    places = _effect_places(effect, result)
    shown = _effect_points(effect, places)
    if result.paired:
        rate = result.discordance_rate
        if effect > rate:
            if _measured(systems, result.paired):
                return None, _measured_rate_note(effect, result, cfg), False
            return None, (
                f"An effect of {shown} is out of reach for this design. A "
                f"paired difference cannot exceed the discordance rate, which "
                f"here is {_rate_at(rate, places)}, so no number of items "
                f"finds it."
            ), True
    else:
        baseline = _a(_rate_at(result.baseline, places))
        way = _independent_way(result.baseline, effect)
        if way is None:
            return None, (
                f"An effect of {shown} is out of reach for this design. On "
                f"{baseline} baseline a rise that large would put the other "
                f"pass rate above 100%, and a drop that large would put it "
                f"below 0%."
            ), True
        if way == "drop":
            note = (
                f"On {baseline} baseline a rise of {shown} would put the "
                f"other pass rate above 100%, so the effect is sized as a "
                f"drop."
            )
    if effect >= 1:
        # min_sample_size takes differences below 1. A difference of 1 is
        # every item passing on one side and failing on the other.
        return None, note, False
    needed = min_sample_size(
        effect,
        baseline=result.baseline,
        power=result.power,
        alpha=result.alpha,
        paired=result.paired,
        discordance_rate=(
            None if result.discordance_assumed else result.discordance_rate
        ),
    )
    return needed.n, note, False


def _measured_rate_note(effect: float, result, cfg: AuditConfig) -> str:
    """A measured discordance rate below the effect, read as an estimate.

    The rate is k discordant pairs out of n, and the exact two-sided
    Clopper-Pearson bound at the report's confidence says how high the
    true rate could be. Here 0 < k < n, since no discordant pair skips the
    check and a rate of 1 sits above every effect. The rate prints to the
    place where it parts from the effect in the lead, so 62 pairs out of
    1,250 is 4.96% beside an effect of 5 points.
    """
    n = result.n
    k = int(round(result.discordance_rate * n))
    tail = (1 - cfg.confidence) / 2
    upper = float(_stats.beta.ppf(1 - tail, k + 1, n - k))
    rate = _rate_at(result.discordance_rate, _effect_places(effect, result))
    return (
        f"The discordance rate was measured from these scores. It is "
        f"{rate}, {k:,} discordant "
        f"{_plural('pair', k)} out of {n:,}, and a paired difference cannot "
        f"exceed it. That rate is an estimate, and the true rate may be "
        f"higher. Its exact upper bound at {_rate(cfg.confidence)} confidence "
        f"is {_rate(upper)}."
    )


def _needed_sentence(effect: float, result) -> str:
    """The size the effect needs, when the summary does not already say it.

    The power summary quotes it in its reference sentence only when some
    difference reaches the requested power at this size. After the
    sentences on an effect past the end of those differences it is said
    again, so the advice that follows has its figure beside it.
    """
    if result.n_for_reference is None:
        return ""
    if result.attainable and not _beyond_the_run(effect, result):
        return ""
    unit = "paired comparisons" if result.paired else "items"
    shown = _effect_points(effect, _lead_places(effect, result))
    what = f"an effect of {shown}"
    if not result.paired:
        way = _independent_way(result.baseline, effect)
        if way in ("rise", "drop"):
            what = f"a {way} of {shown}"
    return (
        f" Finding {what} at {_rate(result.power)} power would take roughly "
        f"{result.n_for_reference:,} {unit}."
    )


def _level_note(systems: dict, cfg: AuditConfig) -> str:
    """Say so when the margin's interval and the power figure differ.

    The interval is at cfg.confidence and the power is for a test at
    cfg.alpha. They are on one level when alpha and 1 minus confidence
    differ by no more than an ulp of each, by :func:`_one_level`. Where
    the two print as figures that add to 100, both print to the place
    where they part, by :func:`_levels_apart`.
    """
    if len(systems) != 2:
        return ""
    if _one_level(cfg.confidence, cfg.alpha):
        return ""
    confidence, alpha = _levels_apart(cfg.confidence, cfg.alpha)
    return (
        f" The interval on the margin and the power figure are at different "
        f"levels. The interval is at {confidence} confidence and "
        f"the power is for a test at {_a(alpha)} significance "
        f"level, so the figure does not say how often that interval would "
        f"clear zero. Set alpha to 1 minus confidence to line them up."
    )


def _one_level(confidence: float, alpha: float) -> bool:
    """Whether alpha and 1 minus confidence differ only by their own
    rounding.

    The gap is worked out exactly, and they are one level when it is at
    most an ulp of confidence plus an ulp of alpha. A confidence and an
    alpha typed as decimals that add to 1 are each within half an ulp of
    the decimal, and a level worked out in floats as 1 minus the other is
    within half an ulp of it, so neither gets the note. Neither does a
    confidence worked out as 0.9 + 0.05 beside an alpha of 0.05. An alpha
    of 2.2e-16 beside a confidence of 0.9999999999999996 is half of 1
    minus that confidence, so it does. A sum of the two read against 1 to
    four ulps of 1, about 8.9e-16, would pass that alpha as on the same
    level.
    """
    gap = abs(Fraction(alpha) - (1 - Fraction(confidence)))
    return gap <= Fraction(math.ulp(confidence)) + Fraction(math.ulp(alpha))


def _levels_apart(confidence: float, alpha: float) -> tuple:
    """Confidence and alpha as percentages that do not add to 100.

    Each prints as :func:`_rate` prints it. Two levels that differ by more
    than their rounding can still print as figures that add to 100, such
    as 95% and 5% for 0.9500000000000002 and 0.05000000000000001. Then both
    print to the fewest places at which they do not, here
    95.00000000000002% and 5%.
    """
    shown = (_rate(confidence), _rate(alpha))
    places = 1
    while (Decimal(shown[0][:-1]) + Decimal(shown[1][:-1]) == 100
           and places < _MOST_EFFECT_PLACES):
        places += 1
        shown = (_on_the_scale(confidence, places) + "%",
                 _on_the_scale(alpha, places) + "%")
    return shown


def _pairing_note(systems: dict, cfg: AuditConfig) -> str:
    return f" {_PAIRING_INFERRED}" if _pairing_inferred(systems, cfg) else ""


def _rules_out(comparison, effect: float) -> bool:
    """True when the margin's interval stops short of the effect both ways."""
    return -effect < comparison.ci_low and comparison.ci_high < effect


def _null_reading(comparison, systems: dict, effect: float) -> str:
    """What the margin's interval says about an effect this size.

    Read one side at a time. A margin whose interval includes zero can still
    rule an effect out in one direction, and a sentence saying nothing can
    be concluded either way would throw that away.
    """
    if comparison is None:
        return (
            "No margin was measured here, so there is no interval to read "
            "against an effect this size."
        )
    first, second = list(systems)
    if comparison.ci_high < effect:
        return (
            f"The interval on the margin rules out {first} ahead by this "
            f"much, and it cannot rule out {second} ahead by this much."
        )
    if comparison.ci_low > -effect:
        return (
            f"The interval on the margin rules out {second} ahead by this "
            f"much, and it cannot rule out {first} ahead by this much."
        )
    return (
        "The interval on the margin runs past an effect this size in both "
        "directions, so the data cannot show an effect this size and cannot "
        "rule one out."
    )


def _powered_reading(comparison, systems: dict, effect: float) -> str:
    """What an unsettled margin says when the design reaches the effect.

    Power is worked out before a run. It does not say what one null result
    excludes, and the interval does. So the effect is called ruled out only
    when the interval stops short of it on both sides. Otherwise the advice
    is the margin finding's own, more items or an unresolved result.
    """
    planned = (
        " Power says what an eval this size could be expected to find before "
        "it ran."
    )
    if comparison is None:
        return _null_reading(comparison, systems, effect) + planned + (
            " Once there is a margin, read its interval against the effect "
            "before calling a null result informative."
        )
    if _rules_out(comparison, effect):
        return (
            "The interval on the margin also stops short of the effect in "
            "both directions, so this data rules out a difference this "
            "large. A smaller difference is still open, and the margin "
            "finding covers it."
        )
    return _null_reading(comparison, systems, effect) + planned + (
        " It does not settle what this one found, so do not read this result "
        "as showing the effect is absent. Run enough more items to narrow "
        "the interval, or report the effect as unresolved."
    )


def _ruled_out_power_finding(lead: str, result, tail: str = "") -> Finding:
    """Power beside a null margin whose interval rules the effect out.

    The mirror of :func:`_established_power_finding`. A design figure says
    what the eval could be expected to find before it ran. Once the interval
    on the margin stops short of the effect in both directions, the data has
    answered the question power asks, so the finding is info. Only a stated
    effect can land here, since an interval always contains the margin it
    was built around.
    """
    return Finding(
        check="power",
        severity="info",
        title="The interval on the margin rules out the effect at issue",
        detail=_detail(
            lead + " The interval on the margin stops short of it in both "
            "directions, so the figures that follow bear on the design "
            "alone.",
            result,
            "Power is a design figure, and it has no bearing on a question "
            "the interval already answers. The data rules out a difference "
            "this large in either direction, whatever the design promised."
            + tail,
        ),
        result=result,
    )


def _established_power_finding(lead: str, result, tail: str = "",
                               contradicted: bool = False,
                               reach: Optional[str] = None) -> Finding:
    """Power beside a margin whose interval already clears zero.

    The smallest difference an eval reaches at a given power is a design
    figure. It says what the eval could be expected to find before the first
    item was graded. Once a margin has been found and its interval clears
    zero, it has nothing left to say about whether the margin is there. What
    it still bears on is precision, so this finding is info whatever the
    figure is, and it is written as the cost of a tighter estimate.

    The branch reads the interval and never the point estimate. A five-point
    margin whose interval includes zero is the null case. A five-point
    margin below the design's reach whose interval clears zero is this one.

    When the margin contradicts the claimed winner, the finding defers to
    the compare finding. Saying nothing here weakens the result
    would sit badly beside a critical finding that the result runs against
    the claim.

    ``reach`` is where the interval sits against the stated effect, from
    :func:`_effect_reach`. When it lies wholly below the effect, the margin
    is real and smaller than the effect at issue, and the finding is a
    warning that says so. "Nothing here weakens the
    result" would sit beside an interval that rules the effect out.
    """
    if reach == "below" and not contradicted:
        return Finding(
            check="power",
            severity="warning",
            title="The margin is real and smaller than the effect at issue",
            detail=_detail(
                lead + " The interval on the margin clears zero and stops "
                "short of the effect at issue, so the margin is real and "
                "smaller than the effect the decision turns on.",
                result,
                "Do not report the margin as large enough for the decision. "
                "At this confidence the interval rules out a margin as large "
                "as the effect at issue, whatever the design promised. Report "
                "the margin with its interval, and say that it falls short of "
                "the effect." + tail,
            ),
            result=result,
        )
    where = {
        "contains": (
            " The interval on the margin includes the effect at issue, so it "
            "cannot tell whether the margin reaches it."
        ),
        "above": (
            " The whole interval on the margin sits above the effect at "
            "issue, so the margin reaches it."
        ),
    }.get(reach, "")
    if contradicted:
        return Finding(
            check="power",
            severity="info",
            title=(
                "Power has no bearing on a margin that contradicts the "
                "claimed winner"
            ),
            detail=_detail(
                lead + " The comparison already excludes zero, on the side "
                "against the claimed winner, so the figures that follow bear "
                "on how precisely that margin is measured.",
                result,
                "Read the compare finding first. It decides this report, and "
                "power cannot overturn it. Power is a design figure, and it "
                "has no bearing on a margin whose interval already excludes "
                "zero." + tail,
            ),
            result=result,
        )
    return Finding(
        check="power",
        severity="info",
        title=(
            "The margin is established, and a tighter estimate would take "
            "more items"
        ),
        detail=_detail(
            lead + where + " The comparison already clears zero, so the "
            "figures that follow bear on how precisely that margin is "
            "measured.",
            result,
            "Nothing here weakens the result. Power is a design figure, and "
            "it has no bearing on a margin whose interval already clears "
            "zero. What more items would buy is a narrower interval on that "
            "margin. The width shrinks with the square root of the item "
            "count, so halving it takes about four times the items." + tail,
        ),
        result=result,
    )


def _reach_finding(result, tail: str = "") -> Finding:
    """Power with no stated effect. The design's reach, and nothing else.

    The audit used to make the observed margin the effect at issue when none
    was stated. Power computed on an observed effect is a monotone function
    of the p-value, so on a margin whose interval includes zero it came out
    short almost every time and repeated the comparison, and on one that
    clears zero it had nothing to add. So this reports the smallest
    difference the design could find at the configured power and says
    nothing about the margin. It is a warning because the question power
    exists to answer, whether the eval could find the size of difference
    that matters, has not been asked.
    """
    return Finding(
        check="power",
        severity="warning",
        title=(
            "No effect of interest was stated, so this reports the eval's "
            "reach"
        ),
        detail=_detail(
            "Without a stated effect the audit does not know what size of "
            "difference matters. This reports what the design could find and "
            "makes no claim about the margin it measured.",
            result,
            "Set effect_of_interest in the config to the difference the "
            "decision turns on, and this check will say whether the eval "
            "could find it." + tail,
        ),
        result=result,
    )


def _power_design(systems: dict, cfg: AuditConfig):
    """Items and pairing, or why no power figure applies.

    Read off the scores, so it holds when the comparison itself was refused.
    Scores that are not 0/1 get no power check whatever the group sizes.
    Group sizes matter only after that. A reason that comes back as a
    SkippedCheck had data it could not use. A bare reason had no data.
    """
    if not systems:
        return (
            "No scores supplied, so there is no sample size to check. Pass "
            "scores for the system or systems the eval ran."
        )
    if len(systems) > 2:
        return _power_skip(
            f"Scores for {len(systems)} systems were supplied, so which "
            f"comparison to size is ambiguous. Pass the two the claim is "
            f"about."
        )
    if not all(_is_binary(values) for values in systems.values()):
        return _power_skip(
            "The power arithmetic here is for pass rates and these scores "
            "are not 0/1. Nothing to report rather than a figure that does "
            "not apply."
        )
    sizes = [int(values.size) for values in systems.values()]
    if len(systems) == 1:
        paired = True if cfg.paired is None else bool(cfg.paired)
    else:
        paired = bool(_is_paired(systems, cfg))
    if not paired and len(systems) == 2 and sizes[0] != sizes[1]:
        return _power_skip(
            f"The two groups have {sizes[0]:,} and {sizes[1]:,} items. The "
            f"power arithmetic here assumes equal groups, and splitting the "
            f"total evenly would overstate what the smaller group can find. "
            f"Nothing to report rather than a figure that does not apply."
        )
    if paired:
        n = sizes[0]
    elif len(systems) == 1:
        # One system is one group. The figure is for a second group of the
        # same size, so the total is twice it, never the one group split
        # in half.
        n = 2 * sizes[0]
    else:
        n = sum(sizes)
    if n < 2:
        unit = "paired item" if paired else "item"
        return _power_skip(
            f"The eval scored {n} {unit}, and the power arithmetic needs at "
            f"least 2. Nothing to report rather than a figure that does not "
            f"apply."
        )
    return n, paired


def _discordance(systems: dict, paired: bool, cfg: AuditConfig):
    """The measured rate when the data carries one, else whatever was set.

    Paired binary power runs on the share of items the two systems disagree
    on, and that share is sitting in the data. Measuring it beats both a
    supplied figure and the 30% default the power module stands in.
    An independent design has no discordance rate at all.
    """
    if not paired:
        return None
    if not _measured(systems, paired):
        return cfg.discordance_rate
    a, b = list(systems.values())
    return float(np.mean(a != b))


def _measured(systems: dict, paired: bool) -> bool:
    """Whether the discordance rate comes from the data rather than the
    config. It does for two paired 0/1 systems of equal length."""
    if not paired or len(systems) != 2:
        return False
    a, b = list(systems.values())
    return bool(a.size == b.size and _is_binary(a) and _is_binary(b))


def _baseline(systems: dict) -> float:
    """The rate being compared against, for the independent arithmetic.

    The pass rate of the last system, as measured. A rate of 0% or 100% is
    used as it is, since the arithmetic takes both. Only a rise fits on the
    first and only a drop on the second. Paired binary power does not use
    the baseline at all.
    """
    # In float64, since a float16 mean comes back in float16.
    return float(np.mean(list(systems.values())[-1], dtype=np.float64))


# --------------------------------------------------------------------------
# Check 1. Rater agreement
# --------------------------------------------------------------------------

def _agreement_finding(ratings, cfg: AuditConfig):
    if ratings is None:
        return (
            "No ratings supplied. Pass ratings as a long frame with "
            "item_id, rater_id and rating columns, one row per rating given."
        )

    try:
        result = rater_agreement(
            ratings,
            level=cfg.level,
            confidence=cfg.confidence,
            bootstrap_ci=cfg.n_boot > 0,
            n_boot=cfg.n_boot,
            seed=cfg.seed,
        )
    except InsufficientDataError as refused:
        return _refused_finding(
            "agreement", "Rater agreement could not be measured on this data",
            "Every conclusion in the eval rests on these grades, and this "
            "data is too thin to say whether the people giving them agreed.",
            refused,
            "Grade a larger sample twice and run this again.",
        )

    if result.n_overlapping_items == 0:
        return Finding(
            check="agreement",
            severity="critical",
            title="Agreement was never measurable",
            detail=_detail(
                "Every conclusion in the eval rests on these grades, and "
                "this asks whether the people giving them agreed.",
                result,
                "Nothing in the eval can be defended as reproducible until "
                "some items are graded twice. Take a sample, have a second "
                "person grade it blind, and run this again before anything "
                "else in the report is acted on.",
            ),
            result=result,
            answered=False,
        )

    alpha = result.alpha
    if alpha != alpha:  # NaN
        return Finding(
            check="agreement",
            severity="warning",
            title="Rater agreement is undefined on this data",
            detail=_detail(
                f"The report holds the grades to "
                f"{_line(cfg.agreement_threshold)}, and this data gives no "
                f"alpha to hold against it.",
                result,
                "Until there is an alpha, the eval has not shown that its "
                "grades reproduce. Grade a larger sample twice and run this "
                "again. If every compared rating came out the same, check "
                "that the rubric leaves graders room to differ.",
            ),
            result=result,
            answered=False,
        )

    n_graded = result.n_overlapping_items
    if _fixed_below(result, alpha, cfg.agreement_threshold):
        return _fixed_below_finding(
            "agreement", result, cfg.agreement_threshold, n_graded,
            n_graded - _disagreeing_items(result),
        )
    # A record with no disagreement gives resamples that measure nothing,
    # so at the nominal level an exact bound stands in for the interval.
    bound = None
    most = None
    if cfg.n_boot > 0 and _disagreeing_items(result) == 0:
        units = _Units.build(_clean(ratings), cfg.level)
        bound = _perfect_record_bound(units, cfg.confidence)
        most = int(units.sizes.max()) if units.n_units else None
    if bound is not None and bound > cfg.agreement_threshold and (
        _no_width(result) or not result.has_interval
    ):
        return _bound_pass_finding("agreement", result, cfg, bound, most)
    if _no_width(result):
        return _no_width_finding(
            "agreement", result, n_graded, _disagreeing_items(result), bound,
        )

    # The interval decides, the way it does for the margin. Wholly below the
    # line is the warning, wholly above is the pass, and an interval that
    # touches or crosses it, or none at all, has not shown which.
    threshold = cfg.agreement_threshold
    note = _threshold_note(result, threshold)
    ends = _ends_on_the_line(result, threshold)
    if result.has_interval and result.ci_high < threshold:
        return Finding(
            check="agreement",
            severity="warning",
            title="Rater agreement is below the working threshold",
            detail=_detail(
                f"The grades under this eval reproduce less well than the "
                f"{_line(threshold)} the report is holding them to."
                + note + ends,
                result,
                _rater_action(result),
            ),
            result=result,
        )

    if not (result.has_interval and result.ci_low > threshold):
        return Finding(
            check="agreement",
            severity="warning",
            title=(
                "The data cannot show that rater agreement clears the "
                "working threshold"
            ),
            detail=_detail(
                f"The report holds the grades to {_line(threshold)}, and "
                + _against_the_line(result, threshold, "the interval on alpha",
                                    "alpha")
                + note + ends,
                result,
                "The eval has not shown that its grades reproduce at the "
                "level this report holds them to."
                + _short_of_it(result, "they fall")
                + " "
                + (_label_action(result)
                   or "Grading more items twice narrows the interval."),
            ),
            result=result,
            answered=result.has_interval,
            lower_bound=bound,
        )

    if note:
        title = "Rater agreement clears the working threshold"
    elif result.ci_low > _ALPHA_RELIABLE:
        title = "Rater agreement holds up"
    else:
        title = "Rater agreement clears the floor for tentative conclusions"
    return Finding(
        check="agreement",
        severity="info",
        title=title,
        detail=_detail(
            f"The interval on alpha sits wholly above the "
            f"{_line(threshold)} the report is holding the grades to."
            + note + ends,
            result,
            _pass_action(
                result, threshold,
                "Keep the double-graded sample in the next round so this "
                "stays measurable.",
            ),
        ),
        result=result,
    )


def _label_action(result) -> str:
    """What to do when no two raters used a label in common, or nothing.

    The module summary in the same detail names the cause. Until the labels
    are sorted out, the item table cannot show an unclear rubric, so this
    is the only advice the finding gives.
    """
    if not result._no_shared_labels:
        return ""
    if result.text_labels is False:
        return (
            "Check the labels first. Ask each rater what the numbers they "
            "used stand for, settle one meaning for each in the rubric, and "
            "grade the items again."
        )
    return (
        "Check the labels first. Write each grade the same way for every "
        "rater and run this again. Until then the item table cannot tell an "
        "unclear rubric from one grade written two ways."
    )


def _rater_action(result) -> str:
    """What to do about rater agreement below the line."""
    return _label_action(result) or (
        "The eval is measuring the rubric as much as the systems. Read the "
        "item table for the cases the graders split on, since ambiguous "
        "wording is the usual cause and it is cheaper to fix than more "
        "grading."
    )


def _threshold_note(result, threshold: float, ending: str = "",
                    reads: str = "") -> str:
    """Where a configured threshold sits against the conventional lines.

    Empty at the default. The module summary carried in the finding reads
    its interval against 0.667 and 0.800 whatever the config says. Only
    audit titles, severities and actions follow the configured line, so a
    finding held to another line has to say which line decided its title
    and severity. ``ending`` is that last sentence for a finding whose
    title and severity rest on something other than the overall interval,
    and ``reads`` is what the summary reads when that is not the interval.
    Without an interval neither the summary nor the finding reads one, so
    the note does not say that they do.
    """
    if threshold == _ALPHA_FLOOR:
        return ""
    floor = _line(_ALPHA_FLOOR)
    line = _line(_ALPHA_RELIABLE)
    if threshold < _ALPHA_FLOOR:
        where = f"below the conventional floor of {floor}"
    elif threshold < _ALPHA_RELIABLE:
        where = (
            f"between the conventional floor of {floor} and the conventional "
            f"line of {line}"
        )
    elif threshold == _ALPHA_RELIABLE:
        where = f"at the conventional line of {line}"
    else:
        where = f"above the conventional line of {line}"
    if reads:
        reads = f"reads {reads}"
    elif result.has_interval:
        reads = "reads the interval"
    else:
        reads = "has no interval to read"
        ending = ending or (
            "The title and severity here follow the line this report set."
        )
    ending = ending or (
        "The title and severity here read it against the line this report set."
    )
    return (
        f" This report sets the line at {_line(threshold)}, {where}. The "
        f"summary that follows {reads} against the conventional lines. "
        f"{ending}"
    )


# The lines the module summaries print alpha against. A threshold set in
# the config is printed against them too, so one a hair off 0.667 never
# prints as 0.667 beside a sentence placing it below 0.667.
_CONVENTIONAL_LINES = (_ALPHA_FLOOR, _ALPHA_RELIABLE)


def _line(threshold: float) -> str:
    """A threshold as the report prints it.

    With the digits it was given, at three places or more and up to six, so
    0.7 prints as 0.700 and 0.7125 as 0.7125. See
    :func:`evalaudit._types._line_as_given`.
    """
    return _line_as_given(threshold)


def _on_its_side(figure: str, value: float, threshold: float) -> bool:
    """Whether a printed figure sits against the printed line the way the
    value sits against the line."""
    shown, line = Decimal(figure), Decimal(_line(threshold))
    return (shown < line, shown > line) == (
        value < threshold, value > threshold
    )


def _ends_on_the_line(result, threshold: float,
                      interval: str = "the interval") -> str:
    """Name an interval end that the summary prints as the threshold.

    The module summary prints its bounds at three places against the
    conventional lines only, since it does not know the threshold set here.
    An end that sits within rounding of that threshold then prints as the
    threshold itself while lying on one side of it. This says which side,
    with the end printed against the threshold. An end nearer the threshold
    than the digits the report prints it with gets the threshold beside it,
    to the place where the two part. At 0.667 and 0.800 the summary already
    prints against the line, so nothing is added there. ``interval`` is what
    the sentence calls the overall interval.
    """
    if not result.has_interval:
        return ""
    shown = _agree(threshold, _CONVENTIONAL_LINES)
    text = ""
    for end, bound in (("lower", result.ci_low), ("upper", result.ci_high)):
        if bound == threshold or _agree(bound, _CONVENTIONAL_LINES) != shown:
            continue
        side = "below" if bound < threshold else "above"
        figure = _agree(bound, (threshold,))
        at = "" if _on_its_side(figure, bound, threshold) else (
            f" at {_agree(threshold, (bound,))}"
        )
        text += (
            f" The {end} end of {interval} is {figure}, just {side} the "
            f"line{at}. The summary that follows prints it as {shown}."
        )
    return text


def _against_the_line(result, threshold: float, interval: str,
                      estimate: str) -> str:
    """How an interval that did not clear the line sits against it."""
    if not result.has_interval:
        return (
            f"without an interval on {estimate} nothing places the estimate "
            f"against it."
        )
    if result.ci_low == threshold or result.ci_high == threshold:
        return f"{interval} ends exactly on it."
    return f"{interval} runs both sides of it."


_FALLS_SHORT = re.compile(r"That does not mean (?:it falls|they fall) short")


def _short_of_it(result, who: str) -> str:
    """The sentence that the grades may yet clear the line, said once.

    The module summary in the same detail says it already when its interval
    crosses a conventional line or when it has no interval, so the action
    adds it only where the summary does not. ``who`` is "they fall" for the
    grades and "it falls" for the judge.
    """
    if _FALLS_SHORT.search(result.summary()):
        return ""
    return f" That does not mean {who} short of it."


def _pass_action(result, threshold: float, keep: str,
                 more: str = "") -> str:
    """The action on a pass, which never says there is nothing to do when
    the summary beside it reads the interval as short of the convention.

    An interval with no width never reaches a pass, since it measures no
    sampling error. So every pass here measured some. ``more`` is what the
    finding asks for all the same, and it takes the place of saying there is
    nothing to do.
    """
    if threshold >= _ALPHA_FLOOR or result.ci_low > _ALPHA_FLOOR:
        return f"{more or 'Nothing to do here.'} {keep}"
    keep = f"{more} {keep}" if more else keep
    return (
        f"This clears the {_line(threshold)} line this report set and "
        f"not the conventional {_line(_ALPHA_FLOOR)} floor the summary reads "
        f"it against. Say in the report which line it uses and why, so a "
        f"reader who knows the convention does not take the summary above "
        f"as the verdict. {keep}"
    )


def _no_width(result) -> bool:
    """An interval on alpha whose two ends are the same finite number."""
    return bool(
        result.has_interval
        and math.isfinite(result.ci_low)
        and result.ci_low == result.ci_high
    )


def _disagreeing_items(result) -> int:
    """How many items graded more than once carry any disagreement."""
    table = result.item_disagreement
    if table.empty:
        return 0
    return int((table["disagreement"] > 0).sum())


def _disagreement_bound(k: int, n: int, confidence: float) -> float:
    """The exact Clopper-Pearson upper bound on a share, k events in n.

    Two-sided at ``confidence``, so (1 - confidence) / 2 sits in each tail.
    With no events it has the closed form 1 - ((1 - c) / 2) ** (1 / n),
    which is what a record with no disagreement gives.
    """
    tail = (1 - confidence) / 2
    if k == 0:
        return 1 - tail ** (1 / n)
    if k >= n:
        return 1.0
    return float(_stats.beta.ppf(1 - tail, k + 1, n - k))


def _judge_units(judge_data: dict, level: str):
    """The judge and human labels as the module reads them for alpha.

    Read the way judge_validation reads them, which keeps the items that
    carry a label on both sides. The audit passes no tie rule, so no item
    is dropped as a tie.
    """
    human = _as_labels(judge_data["human"], "human")
    judge = _as_labels(judge_data["judge"], "judge")
    keep = _present(human) & _present(judge)
    return _Units.build(_long_frame(human[keep], judge[keep]), level)


def _perfect_record_bound(units, confidence: float) -> Optional[float]:
    """A lower bound on alpha for items that show no disagreement.

    None unless the level is nominal, every item graded more than once
    carries one value and at least two values are in use. Alpha is
    1 - D_o / D_e. D_o is the summed disagreement of the items over the
    number of ratings, and an item with no disagreement adds nothing to it.
    With none of n items disagreeing, the exact one-sided Clopper-Pearson
    upper bound on the share that could is q = 1 - (1 - confidence) **
    (1 / n). An item of m ratings adds the count of its ordered pairs whose
    labels differ, divided by m - 1, which is at most m, reached when every
    rating is a different label. Labels never seen here count, so the
    bound does not need to know the label set. Every item carries at least
    the fewest ratings any item here carries. If that share of items
    disagreed, each with no more than the most ratings any item here
    carries, all different, D_o would be at most q * W, with W the most
    ratings over the fewest. D_e is the chance disagreement of these
    ratings, the denominator alpha itself uses here, and is taken as
    given. So alpha is at least 1 - q * W / D_e. A design that sends
    contested items to extra raters gives them more ratings than any item
    a perfect record shows, and the bound does not cover it.

    At the ordinal and interval levels a disagreement adds the squared
    distance between the values it uses. The values a perfect record shows
    need not span the scale, and a disagreement such as 1 against 5 on items
    all rated 2 to 4 would add more than anything seen. The audit does not
    know the scale's range, so no bound is read there.
    """
    if units.level != "nominal":
        return None
    if units.n_units < 2 or units.n_distinct < 2:
        return None
    # A cell is one value an item uses, so an item that uses one value has
    # one cell. Read from the cells, a table of items by values is never
    # built, and with decimal labels that table grows with the square of
    # the number of items.
    if np.any(np.bincount(units.cell_unit, minlength=units.n_units) != 1):
        return None
    sizes = units.sizes
    fewest, most = int(sizes.min()), int(sizes.max())
    marginals = units.marginals
    total = marginals.sum()
    chance = units.expected(marginals) / (total * (total - 1))
    share = 1 - _complement(confidence) ** (1 / units.n_units)
    return float(1 - share * most / (fewest * chance))


def _bound_pass_finding(check: str, result, cfg: AuditConfig,
                        bound: float, most: Optional[int] = None) -> Finding:
    """A record with no disagreement whose bound clears the line.

    The interval on such a record is 1.000 to 1.000, or there is none, so
    it measures nothing. The pass rests on the bound from
    ``_perfect_record_bound`` and the finding quotes it. Titles follow the
    interval passes, read on the bound. ``most`` is the most ratings any
    item carries, which the bound takes as the most a disagreeing item
    carries, and the rater finding says so. The judge check pairs one
    human label with one judge label on every item, so it passes None.
    """
    n = result.n_overlapping_items if check == "agreement" else result.n_items
    items = f"{n} {_plural('item', n)}"
    level = _level(cfg.confidence)
    share = _pct(1 - _complement(cfg.confidence) ** (1 / n))
    threshold = (
        cfg.agreement_threshold if check == "agreement"
        else cfg.judge_threshold
    )
    shown = _agree(bound, (threshold, *_CONVENTIONAL_LINES))
    if check == "agreement":
        record = (
            f"No item among the {items} graded more than once shows any "
            f"disagreement"
        )
        which = "with any disagreement"
        reach = (
            f"If that share of items disagreed, with every rating on each "
            f"such item a different label, alpha would still be {shown}, "
            f"above the {_line(threshold)} the report is holding the grades "
            f"to."
        )
        if most is not None:
            reach += (
                f" The bound assumes an item where the raters disagree "
                f"carries at most {most} ratings, the most any item here "
                f"carries, which does not hold if contested items were sent "
                f"to extra raters."
            )
        names = (
            "Rater agreement clears the working threshold",
            "Rater agreement holds up",
            "Rater agreement clears the floor for tentative conclusions",
        )
        keep = (
            "Keep the double-graded sample in the next round so this stays "
            "measurable."
        )
    else:
        record = f"The judge gave the human label on every one of the {items}"
        which = "where the judge departs from the humans"
        reach = (
            f"If the judge departed from the humans on that share of items, "
            f"its agreement with them would still be alpha {shown}, above "
            f"the {_line(threshold)} this report is holding it to."
        )
        names = (
            "The judge clears the working threshold",
            "The judge tracks the humans",
            "Judge-human agreement clears the floor for tentative "
            "conclusions",
        )
        keep = (
            "Keep labelling a slice of items by hand each round, since a "
            "judge that drifts shows up nowhere else."
        )
    note = _threshold_note(
        result, threshold,
        "The title and severity here read the exact bound against the line "
        "this report set.",
        # The summary places the estimate of a perfect record, since an
        # interval of 1.000 to 1.000 measures no sampling error.
        "the point estimate" if result.has_interval else "",
    )
    if note:
        title = names[0]
    elif bound > _ALPHA_RELIABLE:
        title = names[1]
    else:
        title = names[2]
    lead = (
        f"{record}, so resampling these items gives no interval that "
        f"measures sampling error, and the audit reads an exact bound in its "
        f"place. The one-sided {level} Clopper-Pearson upper bound on the "
        f"share of items {which} is {share}. {reach}" + note
    )
    if threshold >= _ALPHA_FLOOR or bound > _ALPHA_FLOOR:
        action = f"Nothing to do here. {keep}"
    else:
        action = (
            f"The bound clears the {_line(threshold)} line this report set "
            f"and not the conventional {_line(_ALPHA_FLOOR)} floor. Say in "
            f"the report which line it uses and why, so a reader who knows "
            f"the convention does not take this as a pass against it. {keep}"
        )
    return Finding(
        check=check,
        severity="info",
        title=title,
        detail=_detail(lead, result, action),
        result=result,
        lower_bound=bound,
    )


def _no_width_finding(check: str, result, n: int, k: int,
                      lower: Optional[float] = None,
                      slices: str = "") -> Finding:
    """An interval on alpha with no width is no pass on its own.

    Every resample of items that all agree gives alpha 1.000, so the
    percentile interval collapses onto it and measures no sampling error.
    Five agreeing items cannot show agreement above 0.800, and 1.000 to
    1.000 used to clear every line below 1. The finding is a warning that
    could not give an answer. It gives the exact Clopper-Pearson upper bound
    on the share of items with any disagreement, which is the figure a
    perfect record on N items can support. A perfect record at the nominal
    level whose lower bound on alpha clears the line passes before it
    reaches here, so ``lower`` is that lower bound when it fell short, and
    None when it was not read. It is not read at the ordinal and interval
    levels or when no interval was asked for. ``slices`` is what the judge
    finding adds on slices the module summary only counts.
    """
    subject = "Rater agreement" if check == "agreement" else (
        "Judge-human agreement"
    )
    perfect = result.ci_low == 1.0 and k == 0
    items = f"{n} {_plural('item', n)}"
    if perfect:
        title = f"{subject} is perfect on {items}, and its interval has no width"
        if check == "agreement":
            record = (
                f"No item among the {items} graded more than once shows any "
                f"disagreement"
            )
        else:
            record = (
                f"The judge gave the human label on every one of the {items}"
            )
    else:
        title = (
            f"{subject} is constant across resamples of {items}, and its "
            f"interval has no width"
        )
        graded = " graded more than once" if check == "agreement" else ""
        record = (
            f"{k} of the {items}{graded} show some disagreement, and the "
            f"resamples at both ends of the interval gave the same value"
        )
    bound = _disagreement_bound(k, n, result.confidence)
    who = "the raters" if check == "agreement" else "the judge and the humans"
    lead = (
        f"{record}, so the interval has no width and measures no sampling "
        f"error. The exact {_level(result.confidence)} Clopper-Pearson upper "
        f"bound on the share of items with any disagreement is "
        f"{_pct(bound)}, so on items like these {who} could still disagree "
        f"on up to that share." + slices
    )
    if check == "agreement":
        action = (
            "The eval has not shown that its grades reproduce at the level "
            "this report holds them to."
            + _short_of_it(result, "they fall")
            + " Grading more items twice narrows the bound."
        )
    else:
        action = (
            "The eval has not shown that the judge tracks the humans at the "
            "level this report holds it to."
            + _short_of_it(result, "it falls")
            + " Labelling more items by hand narrows the bound."
        )
    return Finding(
        check=check,
        severity="warning",
        title=title,
        detail=_detail(lead, result, action),
        result=result,
        answered=False,
        lower_bound=lower,
    )


def _fixed_below(result, estimate: float, threshold: float) -> bool:
    """Alpha that every resample repeats, below the line.

    Two cases. An interval whose ends are the same finite number, and data
    in which every item carries the same labels, where the module draws no
    interval at all because every resample is the same data. Either way
    the value cannot move, so one below the line is below it. Only an
    interval of no width at or above the line leaves the question open.
    """
    if _no_width(result):
        return bool(result.ci_high < threshold)
    return bool(
        result.identical_items
        and math.isfinite(estimate)
        and estimate < threshold
    )


def _fixed_below_finding(check: str, result, threshold: float, n: int,
                         agreeing: int, slices: str = "") -> Finding:
    """Alpha below the line on every resample is below the line.

    The interval measures no sampling error, so this gives the exact
    Clopper-Pearson upper bound on the share of items that agree fully,
    out of ``n``. A judge that inverts every label then reads as far below
    the line, and is never told it may not fall short of it. ``slices`` is
    what the judge finding adds on slices the module summary only counts.
    """
    bound = _disagreement_bound(agreeing, n, result.confidence)
    items = f"{n} {_plural('item', n)}"
    level = _level(result.confidence)
    note = _threshold_note(
        result, threshold, reads="" if result.has_interval else "alpha itself"
    )
    if check == "agreement":
        opening = (
            f"The grades under this eval reproduce less well than the "
            f"{_line(threshold)} the report is holding them to."
        )
        record = (
            f"{agreeing} of the {items} graded more than once "
            f"{'shows' if agreeing == 1 else 'show'} no disagreement"
        )
        if agreeing == 0:
            record = (
                "Every item graded more than once shows some disagreement"
            )
        share = "the share of items where every rating agrees"
        who = "the raters agree fully"
        title = "Rater agreement is below the working threshold"
        action = _rater_action(result)
    else:
        opening = (
            f"The judge is standing in for the humans, and it tracks them "
            f"less closely than the {_line(threshold)} this report is "
            f"holding it to."
        )
        record = f"The judge gave the human label on {agreeing} of the {items}"
        share = "the share of items where the judge gives the human label"
        who = "the judge matches the humans"
        title = "Judge-human agreement is below the working threshold"
        action = (
            "Say which decision the judge is used for, and set "
            "judge_threshold from it."
        )
    lead = (
        f"{opening} Every resample of these items gives the same alpha, so "
        f"there is no sampling error to place against the line, and the "
        f"value itself sits below it. {record}. The exact {level} "
        f"Clopper-Pearson upper bound on {share} is {_pct(bound)}, so on "
        f"items like these {who} on at most that share."
        + note + slices
    )
    return Finding(
        check=check,
        severity="warning",
        title=title,
        detail=_detail(lead, result, action),
        result=result,
    )


# --------------------------------------------------------------------------
# Check 4. The judge against the humans
# --------------------------------------------------------------------------

def _judge_finding(judge_data: dict, cfg: AuditConfig):
    half = _half_supplied(judge_data, "human labels", "human",
                          "judge labels", "judge")
    if half:
        return (
            half + " Pass both, label sequences for the same items, to run "
            "this check."
        )
    if "human" not in judge_data or "judge" not in judge_data:
        # Neither half is here. Slices cut this check and nothing else, so
        # slices given alone would otherwise go unused without a word.
        if "slices" in judge_data:
            return (
                "The judge mapping has slices and no human or judge labels. "
                "Pass human and judge label sequences for the same items "
                "beside the slices to run this check."
            )
        return (
            "No judge labels supplied. Pass judge with human and judge "
            "label sequences for the same items, and slices alongside them "
            "if the eval is cut by difficulty or task type."
        )

    try:
        result = judge_validation(
            judge_data["human"],
            judge_data["judge"],
            slices=judge_data.get("slices"),
            level=_judge_level(cfg),
            confidence=cfg.confidence,
            n_boot=cfg.n_boot,
            seed=cfg.seed,
        )
    except InsufficientDataError as refused:
        return _refused_finding(
            "judge", "Judge-human agreement could not be measured on this "
            "data",
            "The judge is standing in for the humans, and this data is too "
            "thin to say whether it tracks them.",
            refused,
            "Label more items by hand and run this again.",
        )

    # Every slice the rule counts is read against the line. One that does
    # not clear it is critical. Slices that all clear it trail the rest
    # without falling short of the line, and the pass below says so. Every
    # finding from here on asks for more labels from the thin slices below
    # the overall interval and from the slices with no interval to place them
    # with, whatever the larger slices do.
    counted = _counted_slices(result)
    thin = _thin_slices(result)
    if _failing_slices(result, cfg.judge_threshold):
        return _slice_finding(result, cfg.judge_threshold)

    agreement = result.agreement
    if agreement != agreement:  # NaN
        return Finding(
            check="judge",
            severity="warning",
            title="Judge-human agreement is undefined on this data",
            detail=_detail(
                f"The report holds the judge to {_line(cfg.judge_threshold)}, "
                f"and this data gives no alpha to hold against it.",
                result,
                "Until there is an alpha, the eval has not shown that the "
                "judge tracks the humans. Label more items by hand and run "
                "this again. If every compared label came out the same, "
                "check that the rubric leaves the judge and the humans room "
                "to differ.",
            ),
            result=result,
            answered=False,
        )

    matched = int(round(result.accuracy * result.n_items))
    if _fixed_below(result, agreement, cfg.judge_threshold):
        return _with_label_more(_fixed_below_finding(
            "judge", result, cfg.judge_threshold, result.n_items, matched,
            _names_behind_a_count(result),
        ), result, thin)
    # The same stand-in as for the raters, on the labels the module kept,
    # and at the nominal level only.
    bound = None
    if cfg.n_boot > 0 and matched == result.n_items:
        bound = _perfect_record_bound(
            _judge_units(judge_data, result.level), cfg.confidence
        )
    if bound is not None and bound > cfg.judge_threshold and (
        _no_width(result) or not result.has_interval
    ):
        return _bound_pass_finding("judge", result, cfg, bound)
    if _no_width(result):
        return _with_label_more(_no_width_finding(
            "judge", result, result.n_items, result.n_items - matched, bound,
            _names_behind_a_count(result),
        ), result, thin)

    # The same rule as agreement. The interval decides.
    threshold = cfg.judge_threshold
    note = _threshold_note(result, threshold)
    ends = _ends_on_the_line(result, threshold)
    if result.has_interval and result.ci_high < threshold:
        return Finding(
            check="judge",
            severity="warning",
            title="Judge-human agreement is below the working threshold",
            detail=_detail(
                f"The judge is standing in for the humans, and it tracks "
                f"them less closely than the {_line(threshold)} this "
                f"report is holding it to." + note + ends
                + _names_behind_a_count(result),
                result,
                "Say which decision the judge is used for, and set "
                "judge_threshold from it." + _label_more(result, thin),
            ),
            result=result,
        )

    if not (result.has_interval and result.ci_low > threshold):
        return Finding(
            check="judge",
            severity="warning",
            title=(
                "The data cannot show that the judge clears the working "
                "threshold"
            ),
            detail=_detail(
                f"The report holds the judge to {_line(threshold)}, and "
                + _against_the_line(
                    result, threshold,
                    "the interval on its agreement with the humans",
                    "its agreement with the humans",
                )
                + note + ends + _names_behind_a_count(result),
                result,
                "The eval has not shown that the judge tracks the humans at "
                "the level this report holds it to."
                + _short_of_it(result, "it falls")
                + " Labelling more items by hand narrows the interval. Set "
                "judge_threshold from the decision the judge is used for."
                + _label_more(result, thin),
            ),
            result=result,
            answered=result.has_interval,
            lower_bound=bound,
        )

    if thin:
        return _thin_slice_finding(result, threshold)

    # The pass reads the lowest of the lower ends of the overall interval
    # and of every counted slice, each of which clears the line here too.
    low = min(
        [result.ci_low]
        + [_slice_low(result.by_slice.iloc[at]) for at in counted]
    )
    if note:
        title = "The judge clears the working threshold"
    elif low > _ALPHA_RELIABLE:
        title = "The judge tracks the humans"
    else:
        title = (
            "Judge-human agreement clears the floor for tentative conclusions"
        )
    lead = (
        f"The interval on the judge's agreement with the humans sits "
        f"wholly above the {_line(threshold)} this report is holding it "
        f"to." + note + ends
    )
    more = _label_more(result, thin).strip()
    if not counted:
        action = _pass_action(
            result, threshold,
            "Keep labelling a slice of items by hand each round, since a "
            "judge that drifts shows up nowhere else.",
            more,
        )
    else:
        lead, action = _trailing_slice(
            result, counted, threshold, lead, low, more
        )
    return Finding(
        check="judge",
        severity="info",
        title=title,
        detail=_detail(lead + _names_behind_a_count(result), result, action),
        result=result,
    )


# The most slices the judge finding names. Past these it counts the rest,
# so a table cut many ways does not fill the report with names.
_SLICES_NAMED = 3


def _slices_below(result, enough: bool) -> list:
    """The rows of ``by_slice`` wholly below the overall interval, on 30
    items or more when ``enough`` is True and on fewer when it is False.

    They come as row positions, lowest figure first, and the first row wins
    a tie.
    """
    rows = result._slice_rows()
    return _lowest_first(rows, rows.below & (rows.enough == enough))


def _counted_slices(result) -> list:
    """The rows of ``by_slice`` that ``slice_is_distinguishable`` counts,
    lowest figure first, so the first is the slice ``worst_slice`` names."""
    return _slices_below(result, True)


def _thin_slices(result) -> list:
    """The slices of fewer than 30 items below the overall interval, lowest
    figure first. Which larger slices sit below makes no difference to
    them."""
    return _slices_below(result, False)


def _failing_slices(result, threshold: float) -> list:
    """The counted slices that do not clear the line, lowest figure first."""
    return [
        at for at in _counted_slices(result)
        if not _slice_clears(result.by_slice.iloc[at], threshold)
    ]


def _bare_slices(result) -> list:
    """The slices with a figure below the overall interval and no interval to
    place them with, lowest figure first."""
    rows = result._slice_rows()
    return _lowest_first(rows, result._unplaced(rows))


def _lowest_first(rows, among: np.ndarray) -> list:
    """The row positions ``among`` marks, lowest figure first. The first row
    wins a tie."""
    at = np.flatnonzero(among)
    return [int(i) for i in at[np.argsort(rows.alpha[at], kind="stable")]]


def _slice_names(result, slices: list) -> str:
    """Slices by name, the first three, with a count of the rest.

    "slice 'hard'", "slices 'a' and 'b'", "slices 'a', 'b' and 'c'" or
    "slices 'a', 'b', 'c' and 2 more".
    """
    names = [
        repr(str(result.by_slice.iloc[at]["slice"]))
        for at in slices[:_SLICES_NAMED]
    ]
    if len(slices) == 1:
        return f"slice {names[0]}"
    more = len(slices) - len(names)
    if more:
        return f"slices {', '.join(names)} and {more} more"
    return f"slices {', '.join(names[:-1])} and {names[-1]}"


def _label_more(result, thin: list) -> str:
    """The request for more labels from the thin slices and from those with
    no interval, or nothing.

    Every judge finding with a thin slice below the overall interval asks for
    it, in the same words whatever the larger slices do. So does every one
    with a slice that has a figure below that interval and none of its own,
    since nothing places it.
    """
    bare = _bare_slices(result)
    asked = thin or bare
    if not asked:
        return ""
    text = (
        f" Have humans label more items from {_slice_names(result, asked)} "
        f"before any ranking leans on {'it' if len(asked) == 1 else 'them'}."
    )
    if thin and bare:
        text += (
            f" The same goes for {_slice_names(result, bare)}, which "
            f"{'has' if len(bare) == 1 else 'have'} no interval."
        )
    return text


def _with_label_more(finding: Finding, result, thin: list) -> Finding:
    """A finding the agreement check shares, with that request at its end."""
    return _replace(finding, detail=finding.detail + _label_more(result, thin))


def _slice_low(row) -> float:
    """The lower end of a slice's interval, NaN when it has none."""
    value = row["ci_low"]
    return float("nan") if pd.isna(value) else float(value)


def _slice_clears(row, threshold: float) -> bool:
    """Whether a slice's own interval sits wholly above the line.

    Touching the line is not clearing it. An interval with no width
    measures no sampling error, and a slice read as fixed has no interval
    at all, so neither clears a line.
    """
    low = _slice_low(row)
    high = float("nan") if pd.isna(row["ci_high"]) else float(row["ci_high"])
    return bool(
        math.isfinite(low) and math.isfinite(high) and low < high
        and low > threshold
    )


def _whole_eval(result, threshold: float) -> str:
    """Where the judge sits against the line over the whole eval, as the
    finding with no slices reads it. "below" when the interval sits wholly
    below the line, "pass" when an interval with width sits wholly above
    it, and "open" otherwise."""
    if result.has_interval and result.ci_high < threshold:
        return "below"
    if (
        result.has_interval and result.ci_low > threshold
        and not _no_width(result)
    ):
        return "pass"
    return "open"


def _slice_finding(result, threshold: float) -> Finding:
    """Counted slices that do not clear the line are critical.

    Every slice the rule counts is read against the line, lowest figure
    first. The finding names up to three of those that fall short and
    counts the rest, and its title says how many fell short. The module
    summary in the detail describes the slice ``worst_slice`` names, and
    the lead adds the interval it read there. It gives the figure and
    interval of each other slice it names. When the slice ``worst_slice``
    names clears the line, the lead says so.
    Slices of fewer than 30 items below the overall interval are named the
    same way, called provisional, and left out of the count in the title.

    The detail also says where the whole eval sits against the line, so a
    report that supplies slices never drops the verdict on the line it set.
    When the whole eval does not clear the line either, the action does not
    offer labelling or excluding the slices as enough, since that would not
    show that the rest of the data clears it.
    """
    counted = _counted_slices(result)
    failing = _failing_slices(result, threshold)
    one = len(failing) == 1
    name = _slice_names(result, failing)
    them, it = ("that slice", "it") if one else ("those slices", "them")
    line = _line(threshold)
    whole = _whole_eval(result, threshold)
    if whole == "pass":
        where = (
            f" Over the whole eval the interval on its agreement with the "
            f"humans sits wholly above the {line} this report is holding it "
            f"to, and {name} {'does' if one else 'do'} not clear that line."
        )
        action = (
            f"Any ranking that leans on {name} is unsupported, whatever the "
            f"headline agreement says. Have humans label {them}, or exclude "
            f"{it} and say so, before the comparison is used to pick "
            f"anything."
        )
    else:
        if whole == "below":
            where = (
                f" Over the whole eval it also tracks them less closely than "
                f"the {line} this report is holding it to."
            )
            short = "falls short of the line as well"
        else:
            interval = "the interval on its agreement with the humans"
            if _no_width(result) and result.ci_low > threshold:
                sits = (
                    f"{interval} has no width, so it measures no sampling "
                    f"error."
                )
            else:
                sits = _against_the_line(
                    result, threshold, interval,
                    "its agreement with the humans",
                )
            where = (
                f" The report holds the judge to {line}, and over the whole "
                f"eval {sits}"
            )
            short = "has not been shown to clear the line either"
        if not one:
            where += f" S{name[1:]} do not clear the line."
        action = (
            f"Any ranking that leans on {name} is unsupported, and over the "
            f"whole eval the judge {short}. Having humans label {them}, or "
            f"excluding {it}, does not show that the rest of the data clears "
            f"the line. Run the audit again without {them} before the "
            f"comparison is used to pick anything, and set judge_threshold "
            f"from the decision the judge is used for."
        )
    thin = _thin_slices(result)
    if thin:
        few = _slice_names(result, thin)
        action += f" S{few[1:]} " + (
            "holds fewer than 30 items, so what this finding says of it is "
            "provisional." if len(thin) == 1 else
            "hold fewer than 30 items each, so what this finding says of "
            "them is provisional."
        )
    action += _label_more(result, thin)
    # The note and the ends speak of the overall interval, so they come
    # before the interval of any slice.
    lead = (
        "The judge is standing in for the humans across the whole eval, so "
        "it has to track them everywhere the eval draws a conclusion."
        + where
        + _threshold_note(
            result, threshold,
            f"The severity here reads the slice{'' if one else 's'} against "
            f"the line this report set.",
        )
        + _ends_on_the_line(
            result, threshold, "the interval on the whole eval"
        )
        + _slice_readings(result, counted, failing, threshold)
        + _readings_of(result, thin, threshold)
        + _names_behind_a_count(result)
    )
    return Finding(
        check="judge",
        severity="critical",
        title=(
            "The judge comes apart on one slice of the data" if one
            else f"The judge comes apart on {len(failing)} slices of the data"
        ),
        detail=_detail(lead, result, action),
        result=result,
    )


def _slice_readings(result, counted: list, failing: list,
                    threshold: float) -> str:
    """What the module summary does not say about the slices read here.

    The module summary describes the slice ``worst_slice`` names, which is
    the first counted slice, and gives only the top of its interval. When
    that slice falls short, this gives both ends, since its figure and that
    top can both sit above the line. When it clears the line, this gives the
    start. It has the lowest figure only when no slice the rule passed over
    has one as low. Each other slice the finding names gets its figure and
    its interval, or the reason it has none. The module summary names one
    other slice below the overall interval and only counts several, so the
    ones that clear the line are named here then.
    """
    text = _readings_of(result, failing, threshold)
    lines = (threshold, *_CONVENTIONAL_LINES)
    clear = [at for at in counted if at not in failing]
    if counted[0] in clear:
        row = result.by_slice.iloc[counted[0]]
        lowest = result._as_low_as(result._slice_rows(), counted[0]).sum() == 1
        text += (
            f" Slice {str(row['slice'])!r} "
            + ("has the lowest figure" if lowest
               else "sits below the overall interval too")
            + f", and its own interval starts at "
            f"{_agree(_slice_low(row), lines)}, above the line."
        )
        clear = clear[1:]
    if not clear or len(counted) == 2:
        return text
    name = _slice_names(result, clear)
    if len(clear) == 1:
        return text + (
            f" S{name[1:]} sits below the overall interval too, and its own "
            f"interval starts at "
            f"{_agree(_slice_low(result.by_slice.iloc[clear[0]]), lines)}, "
            f"above the line."
        )
    return text + (
        f" S{name[1:]} sit below the overall interval too, and their own "
        f"intervals start above the line."
        + _lowest_of(result, clear, "ci_low", "lowest start", lines)
    )


def _lowest_of(result, slices: list, column: str, words: str,
               lines: tuple) -> str:
    """The lowest figure among several slices, and the slice it is on.

    When others share it, this says how many do and names none, since no one
    slice is the lowest then. Figures that differ only by rounding are
    shared, by the rule the module summary uses.
    """
    values = result.by_slice[column].to_numpy(dtype=float, na_value=np.nan)
    first = min(slices, key=lambda at: values[at])
    shared = sum(
        _no_change(values[first], values[at], values[at] - values[first])
        for at in slices
    )
    if shared == 1:
        where = f"slice {str(result.by_slice.iloc[first]['slice'])!r}"
    elif shared < len(slices):
        where = f"{shared} of them"
    else:
        where = "both of them" if shared == 2 else f"all {shared} of them"
    return f" The {words} is {_agree(values[first], lines)}, on {where}."


def _readings_of(result, slices: list, threshold: float) -> str:
    """The figure, the items and the interval of each slice named.

    ``slices`` are rows below the overall interval, and the first three are
    the ones named. The detail carries the module summary, which gives the
    figure and the items of the slice it describes and the reason when that
    slice has no interval. So only the interval of that one is given here,
    both ends of it. A slice read as fixed has no interval, and this says
    why. An interval with no width clears no line wherever it sits, and this
    says why too.
    """
    # The top of a slice's interval is read against the overall lower bound,
    # so it never prints as that bound.
    lines = (threshold, *_CONVENTIONAL_LINES, result.ci_low)
    text = ""
    for at in slices[:_SLICES_NAMED]:
        row = result.by_slice.iloc[at]
        name = repr(str(row["slice"]))
        low = _slice_low(row)
        high = float("nan") if pd.isna(row["ci_high"]) else float(
            row["ci_high"]
        )
        ends = ""
        if math.isfinite(low) and math.isfinite(high):
            # An end on the line prints as the line does.
            start, stop = (
                _line(end) if end == threshold else _agree(end, lines)
                for end in (low, high)
            )
            ends = f"runs from {start} to {stop}."
            if low == high:
                ends += (
                    " That interval has no width, so it measures no sampling "
                    "error."
                )
        if at == result._lead_slice():
            text += f" The interval on slice {name} {ends}" if ends else ""
            continue
        text += (
            f" Slice {name} agrees at {_agree(float(row['agreement']))} on "
            f"{int(row['n_items'])} items, below the overall interval"
        )
        if ends:
            text += f", and its own interval {ends}"
        else:
            text += (
                ". Every item in it carries the same two labels, so no "
                "resample can move that figure and it has no interval."
            )
    return text


def _names_behind_a_count(result) -> str:
    """The slices the module summary counts and gives no name, by name.

    A report holds no table of slices, so a count alone would leave its
    reader unable to find them. Two kinds change no title or severity and
    are named only here. One has a figure as low as the slice the summary
    describes and does not sit below the overall interval, nearly always
    because its own interval reaches that one. The other has a figure below
    the overall interval and no interval to place it with. The three lowest
    of each kind are named and the rest counted, as with the slices below
    the interval. The module summary names such a slice itself when it is
    the only one it speaks of.
    """
    rows = result._slice_rows()
    text = ""
    wide = _lowest_first(rows, result._counted_wide_slices)
    if wide:
        name = _slice_names(result, wide)
        lead = repr(str(result.by_slice.iloc[result._lead_slice()]["slice"]))
        reach = bool(rows.interval[wide].all())
        apart = " and cannot be placed below the overall interval."
        if len(wide) == 1:
            row = result.by_slice.iloc[wide[0]]
            text += (
                f" S{name[1:]} has a figure as low as that of slice {lead} or "
                f"lower, {_agree(float(row['agreement']))} on "
                f"{int(row['n_items'])} items,"
                + (" and its own interval reaches the overall one." if reach
                   else apart)
            )
        else:
            text += (
                f" S{name[1:]} have figures as low as that of slice {lead} or "
                f"lower"
                + (", and their own intervals reach the overall one." if reach
                   else apart)
                + _lowest_of(result, wide, "agreement", "lowest", ())
            )
    if not result._counts_an_unplaced_slice:
        return text
    bare = _bare_slices(result)
    name = _slice_names(result, bare)
    if len(bare) == 1:
        row = result.by_slice.iloc[bare[0]]
        return text + (
            f" S{name[1:]} has a figure below the overall interval, "
            f"{_agree(float(row['agreement']), (result.ci_low,))} on "
            f"{int(row['n_items'])} items, and no interval of its own."
        )
    return text + (
        f" S{name[1:]} have figures below the overall interval and no "
        f"interval of their own."
        + _lowest_of(result, bare, "agreement", "lowest", (result.ci_low,))
    )


def _trailing_sentence(result, counted: list, threshold: float) -> str:
    """What a finding says of counted slices that all clear the line.

    Each slice sits wholly below the overall interval and its own interval
    sits wholly above the line, so it trails the rest of the data without
    falling short of the line. The module summary prints no lower end for a
    slice, so this gives the lowest one. Empty when no slice is counted.
    """
    if not counted:
        return ""
    lines = (threshold, *_CONVENTIONAL_LINES)
    name = _slice_names(result, counted)
    if len(counted) == 1:
        start = _agree(_slice_low(result.by_slice.iloc[counted[0]]), lines)
        return (
            f" Slice {name[6:]} trails the rest of the data, and its own "
            f"interval starts at {start}, above that line too."
        )
    return (
        f" S{name[1:]} trail the rest of the data, and each one's own "
        f"interval starts above that line too."
        + _lowest_of(result, counted, "ci_low", "lowest start", lines)
    )


def _trailing_slice(result, counted: list, threshold: float, lead: str,
                    low: float, more: str = "") -> tuple:
    """The lead and action of a pass beside counted slices that all clear
    the line too, as :func:`_trailing_sentence` says.

    ``low`` is the lowest of the lower ends of the overall interval and of
    these slices, which is what the pass rests on. ``more`` is as in
    :func:`_pass_action`.
    """
    name = _slice_names(result, counted)
    lead += _trailing_sentence(result, counted, threshold)
    keep = (
        f"Keep labelling a slice of items by hand each round, with items "
        f"from {name} in it, since a judge that drifts shows up nowhere "
        f"else."
    )
    if threshold >= _ALPHA_FLOOR or low > _ALPHA_FLOOR:
        return lead, f"{more or 'Nothing to do here.'} {keep}"
    keep = f"{more} {keep}" if more else keep
    return lead, (
        f"This clears the {_line(threshold)} line this report set and not the "
        f"conventional {_line(_ALPHA_FLOOR)} floor. Say in the report which "
        f"line it uses and why, so a reader who knows the convention does not "
        f"take this as a pass against it. {keep}"
    )


def _thin_slice_finding(result, threshold: float) -> Finding:
    """A judge that clears the line, with thin slices below its interval.

    Under 30 items a slice is too small for the critical finding and too
    plain to leave inside a pass, so this is a warning that names it and
    calls it provisional. Larger slices below the interval too all clear
    the line when this is given, and the lead says so. They change nothing
    it says of the thin ones. The module summary gives the figure of one
    slice and the top of its interval, so the lead gives both ends of it and
    the figure and interval of each other thin slice named. The judge clears
    the line whatever the thin slices do, so the note on that line says the
    title and severity come from them.

    When the judge does not clear the line the overall verdict is a warning
    already, and when a larger slice falls short the finding is critical.
    Both end on the same request for labels as this one.
    """
    thin = _thin_slices(result)
    one = len(thin) == 1
    sits = (
        "a thin slice of the data sits" if one
        else f"{len(thin)} thin slices of the data sit"
    )
    notes = _threshold_note(
        result, threshold,
        f"This finding reads it against the line this report set, and takes "
        f"its title and severity from the thin slice{'' if one else 's'} "
        f"below it.",
    ) + _ends_on_the_line(result, threshold)
    return Finding(
        check="judge",
        severity="warning",
        title=_thin_slice_title(len(thin)),
        detail=_detail(
            f"The interval on the judge's agreement with the humans sits "
            f"wholly above the {_line(threshold)} this report is holding it "
            f"to, and {sits} wholly below that interval." + notes
            + _trailing_sentence(result, _counted_slices(result), threshold)
            + _readings_of(result, thin, threshold)
            + _names_behind_a_count(result),
            result,
            f"This finding is provisional, since it rests on "
            f"{'a slice' if one else 'slices'} that thin."
            + _label_more(result, thin),
        ),
        result=result,
    )


def _half_supplied(data: dict, first_words: str, first: str,
                   second_words: str, second: str) -> str:
    """Name the missing half of a check's input, or return nothing."""
    if (first in data) == (second in data):
        return ""
    given, missing = (
        (first_words, second_words) if first in data
        else (second_words, first_words)
    )
    return f"The judge mapping has {given} and no {missing}."


def _refused_finding(check: str, title: str, lead: str, refused,
                     action: str) -> Finding:
    """A check whose module refused the data as too thin.

    The module raised InsufficientDataError, so the finding is a warning
    that could not give an answer and never reads as a pass.
    """
    return Finding(
        check=check,
        severity="warning",
        title=title,
        detail=f"{lead} {_as_sentence(refused)} {action}",
        answered=False,
    )


# --------------------------------------------------------------------------
# Check 5. Position and length bias
# --------------------------------------------------------------------------

def _position_finding(comparisons, cfg: AuditConfig):
    if comparisons is None:
        return (
            "No pairwise judgements supplied. Pass comparisons as a frame "
            "with pair_id, option_a, option_b and winner columns, one row "
            "per judgement."
        )

    result = position_bias(
        comparisons, seed=cfg.seed, confidence=cfg.confidence
    )

    # Nothing scored holds in both designs, since the randomised branch
    # scores each pair that has a decisive judgement.
    if result.n_pairs_scored == 0:
        return Finding(
            check="position",
            severity="warning",
            title="Position bias is undefined on this data",
            detail=_detail(
                "This asks whether the judge is reading position rather than "
                "quality, and this data gives nothing to measure it on.",
                result,
                "Until the judge picks a side on some pairs, the eval has not "
                "shown whether position moves it. If it calls most pairs a "
                "tie, check whether the rubric makes a tie too easy an "
                "answer.",
            ),
            result=result,
            answered=False,
        )

    if _position_untestable(result):
        return _position_untestable_finding(result)

    if result.has_position_effect:
        side = "first" if result.position_a_rate > 0.5 else "second"
        return Finding(
            check="position",
            severity="warning",
            title=f"The judge favours whichever answer it reads {side}",
            detail=_detail(
                "A judge that reads position rather than quality can rank "
                "two systems wrongly while agreeing with humans often "
                "enough to pass a validation.",
                result,
                "Run every pair in both orders and keep only the pairs the "
                "judge called the same way twice. Until then the margin "
                "from these judgements carries an effect that has nothing "
                "to do with the systems.",
            ),
            result=result,
        )

    if _order_decides(result):
        return _order_decides_finding(result)

    if _direction_untestable(result):
        return _direction_untestable_finding(result)

    if result.design == "both_orders":
        sees = (
            f" {_run_both_ways(result)}, so this reads whether the "
            f"flips lean toward one position and whether the order sets the "
            f"verdict on most pairs. Neither shows here."
        )
    else:
        # The module summary that follows says how the judgements were
        # counted, so the lead does not say it again.
        sees = (
            " It tests whether one position wins more than half of the "
            "judgements that picked a side. It cannot see a judge whose "
            "verdict on a pair would change with the order, which only "
            "running each pair both ways shows."
        )
    return Finding(
        check="position",
        severity="info",
        title="The data cannot show a position effect in the pairwise "
        "judgements",
        detail=_detail(
            "This asks whether the judge is reading position rather than "
            "quality." + sees,
            result,
            "The data has not cleared the judge of position bias. Keep the "
            "order shuffled in the next round, since this is a property of "
            "the setup rather than of the model.",
        ),
        result=result,
    )


def _judged_once(result) -> bool:
    """Whether no pair has a second judgement, tied or not."""
    return result.n_judgements + result.n_repeats <= result.n_pairs


def _run_both_ways(result) -> str:
    """How many pairs a both-orders study ran both ways, to open a sentence.

    The design holds from half the pairs up, so "each pair" is only said
    when it is every pair.
    """
    n, of = result.n_both_orders, result.n_pairs
    if n == of:
        return "Each pair was run in both orders"
    return (
        f"{n} of {of} {_plural('pair', of)} {'was' if n == 1 else 'were'} "
        f"run in both orders"
    )


def _position_count(result) -> int:
    """What the position check has to work with.

    In a randomised study, the pairs with a judgement that picked a side,
    one judgement each. In a study run both ways, the pairs scored in both
    orders, since the share called the same way both times is read on all of
    them. Which way the judge leans is read on the flips alone, as the
    module reads it, and ``_direction_untestable`` checks that count.
    """
    if result.design == "both_orders":
        return result.n_pairs_scored
    return result.n_decisive


def _fewest_to_reject(confidence: float) -> int:
    """The fewest outcomes on which an exact test of a half can reject.

    All n going one way gives the two-sided exact p-value 2 * 0.5 ** n, and
    that has to fall below 1 - confidence. Powers of a half are exact in
    floating point, and the complement is taken in decimal.
    """
    limit = _complement(confidence)
    n = 1
    while 2 * 0.5 ** n >= limit:
        n += 1
    return n


def _position_untestable(result) -> bool:
    """No outcome on this many could reject a half.

    Then the check could not be made, whatever the judge did. Worked out
    here from the counts, so a result built by hand reads the same way.
    """
    n = _position_count(result)
    return 0 < n < _fewest_to_reject(result.confidence)


def _position_untestable_finding(result) -> Finding:
    n = _position_count(result)
    need = _fewest_to_reject(result.confidence)
    level = _level(result.confidence)
    smallest = _p_value(2 * 0.5 ** n, result.confidence)
    if result.design == "both_orders":
        unit = "pairs scored in both orders"
        count = (
            f"Only {n} {_plural('pair', n)} "
            f"{'was' if n == 1 else 'were'} scored in both orders."
        )
        extreme = (
            "Even if the judge had flipped on every one toward the same "
            "position, or named the same answer both ways on none of them"
        )
        action = (
            f"The eval has not shown whether position moves the judge. Run "
            f"at least {need} pairs in both orders and run this again."
        )
    else:
        unit = "decisive judgements"
        if not _judged_once(result):
            # More rows than pairs, so a count of judgements would not be a
            # count of the rows that picked a side. Rows past one a pair can
            # be ties alone, and then nothing was left out as a repeat.
            count = (
                f"Only {n} {_plural('pair', n)} had a judgement that picked "
                f"a side"
                + (", and a repeat of a pair is not counted."
                   if result.n_repeats else ".")
            )
        elif result.n_ties:
            count = (
                f"Only {n} {_plural('judgement', n)} picked a side, the rest "
                f"being ties."
            )
        else:
            count = f"Only {n} {_plural('judgement', n)} picked a side."
        extreme = "Even if every one had gone to the same position"
        action = (
            f"The eval has not shown whether position moves the judge. Judge "
            f"more pairs with the order shuffled, at least {need} that are "
            f"not ties, and run this again. Running each pair in both orders "
            f"also shows whether the verdict changes with the order."
        )
    lead = (
        f"This asks whether the judge is reading position rather than "
        f"quality. {count} {extreme}, the exact two-sided test would give "
        f"{smallest}, so no outcome here could show a position effect at "
        f"{level} confidence. That takes at least {need} {unit}."
    )
    return Finding(
        check="position",
        severity="warning",
        title="The position check could not be made on this data",
        detail=_detail(lead, result, action),
        result=result,
        answered=False,
    )


def _direction_untestable(result) -> bool:
    """Pairs run in both orders, with too few flips to show a lean.

    The test of position bias in this design is which way the flips go,
    and it reads the flips alone. Below the fewest on which an exact test of
    a half can reject, no outcome could show a lean, however many pairs
    were run. Such a check has not given an answer. No flips at all is a
    judge the order never moved, which the info finding covers.
    """
    if result.design != "both_orders":
        return False
    return 0 < result.n_decisive < _fewest_to_reject(result.confidence)


def _direction_untestable_finding(result) -> Finding:
    n = result.n_pairs_scored
    flips = result.n_decisive
    lead = (
        f"This asks whether the judge is reading position rather than "
        f"quality. {_run_both_ways(result)}, and the judge's verdict "
        f"changed with the order on {flips} of the {n} {_plural('pair', n)} "
        f"scored. "
        f"Which way those flips lean is the test of position bias, and "
        f"{flips} {_plural('flip', flips)} {'is' if flips == 1 else 'are'} "
        f"too few for any outcome to show a lean at "
        f"{_level(result.confidence)} confidence."
    )
    return Finding(
        check="position",
        severity="warning",
        title="The position check could not test the direction of the flips",
        detail=_detail(
            lead, result,
            f"The eval has not shown whether position moves the judge. Run "
            f"more pairs in both orders and run this again. The flips can "
            f"show a lean once there are at least "
            f"{_fewest_to_reject(result.confidence)} of them.",
        ),
        result=result,
        answered=False,
    )


def _consistency_upper(result) -> float:
    """The exact upper bound on the share of pairs called the same way both
    times, or NaN outside a both-orders study."""
    if result.design != "both_orders" or result.n_pairs_scored == 0:
        return float("nan")
    n = result.n_pairs_scored
    return _disagreement_bound(n - result.n_decisive, n, result.confidence)


def _order_decides(result) -> bool:
    """A both-orders study in which the order sets most verdicts.

    A judge that ignores the order picks each answer of a pair with the
    same chance p whichever is shown first, so it names the same answer
    both times with chance p ** 2 + (1 - p) ** 2, which is at least a half.
    An exact upper bound on the share called the same way that sits below a
    half rules out every such judge.
    """
    return bool(_consistency_upper(result) < 0.5)


def _order_decides_finding(result) -> Finding:
    n = result.n_pairs_scored
    same = n - result.n_decisive
    lead = (
        f"This asks whether the judge is reading position rather than "
        f"quality. {_run_both_ways(result)}, and the judge named the "
        f"same answer both times on {same} of the {n} "
        f"{_plural('pair', n)} scored. A judge that ignores the order is "
        f"expected "
        f"to do that on at least half of them, whatever its odds on each "
        f"pair. The exact "
        f"{_level(result.confidence)} Clopper-Pearson upper bound on the "
        f"share called the same way is {_pct(_consistency_upper(result))}, "
        f"below a half, so the order sets the verdict on most pairs. The "
        f"flips do not show a lean toward either position, so a test of "
        f"which position wins does not catch this."
    )
    return Finding(
        check="position",
        severity="warning",
        title="The judge's verdict changes with the order on most pairs",
        detail=_detail(
            lead, result,
            "A verdict from this judge on one order of a pair says as much "
            "about the order as about the answers. Keep only the pairs it "
            "called the same way both times, or change the prompt until the "
            "order stops deciding, and run this again.",
        ),
        result=result,
    )


def _length_finding(judge_data: dict, cfg: AuditConfig):
    half = _half_supplied(judge_data, "preferences", "preferences",
                          "lengths", "lengths")
    if half:
        return half + " Pass both, for the same pairs, to run this check."
    if "preferences" not in judge_data or "lengths" not in judge_data:
        # Neither half is here. human_preferences sharpens this check and
        # nothing else, so given alone it would otherwise go unused without
        # a word.
        if "human_preferences" in judge_data:
            return (
                "The judge mapping has human_preferences and no preferences "
                "or lengths. Pass the judge's preferences and lengths for the "
                "same pairs beside human_preferences to run this check."
            )
        return (
            "No judge preferences and lengths supplied. Pass judge with "
            "preferences and lengths for the same pairs, and "
            "human_preferences alongside them to sharpen the fit."
        )

    result = length_bias(
        judge_data["preferences"],
        judge_data["lengths"],
        human_preferences=judge_data.get("human_preferences"),
        confidence=cfg.confidence,
    )

    basis = (
        "disagreement_fit" if _uses_disagreement_fit(result)
        else "preference_fit"
    )
    # A separated fit that a judge ignoring length makes too often reads
    # as a fit that was not made.
    status = (
        _disagreement_status(result) if basis == "disagreement_fit"
        else _preference_status(result)
    )
    if (
        result.has_human
        and result.n_disagreements == 0
        and result.status in ({_FIT_FITTED} | _FIT_SEPARATED)
    ):
        return _never_disagrees_finding(result)
    missing = _missing_disagreement(result)
    swap = _swap_sentence(result)

    if status in _FIT_SEPARATED or _length_flagged(result):
        direction = _length_direction(result, basis)
        if direction == 0:
            check = (
                "Check whether the winning system is simply the longer or "
                "the shorter one. "
            )
        elif direction > 0:
            check = "Check whether the winning system is simply the longer one. "
        else:
            check = (
                "Check whether the winning system is simply the shorter one. "
            )
        return Finding(
            check="length",
            severity="warning",
            title=_length_title(basis, direction),
            detail=_detail(
                _length_lead(result, direction, basis) + swap + missing,
                result,
                check
                + "Comparing answers trimmed to a common length, or scoring "
                "with length in the rubric rather than in the judge, will "
                "say whether the margin survives.",
            ),
            result=result,
            decided_by=basis,
        )

    if status != _FIT_FITTED:
        # The deciding fit was not made, so it is the preference fit, and
        # the disagreement fit was not made either. No fit decided this.
        return Finding(
            check="length",
            severity="warning",
            title="The length check could not be made on this data",
            detail=_detail(
                _unmade_lead(result) + swap,
                result,
                "The data has not cleared the judge of rewarding length. "
                "Collect more pairs, with a spread of length differences and "
                "of choices, and run this again.",
            ),
            result=result,
            answered=False,
            decided_by=None,
        )

    if basis == "disagreement_fit":
        title = (
            "The data cannot show that the judge departs from the humans on "
            "length"
        )
        own = (
            " The judge's own choices are associated with length, and the "
            "quality of the answers could explain that. So the verdict reads "
            "the pairs where it breaks with the humans, and there the data "
            "cannot show a lean toward longer or shorter answers."
            if _preference_flagged(result) else ""
        )
    else:
        title = "The data cannot show a length effect in the judge's choices"
        own = ""
    return Finding(
        check="length",
        severity="info",
        title=title,
        detail=_detail(
            "This asks whether the judge is rewarding length rather than "
            "quality." + own + swap + missing,
            result,
            "The data has not cleared the judge of rewarding length.",
        ),
        result=result,
        decided_by=basis,
    )


def _unmade_lead(result) -> str:
    """Why no length fit decided, with the chance of any clean split.

    A fit that split the pairs as cleanly as a judge ignoring length does
    too often is read as not made. The lead says so, with the exact chance,
    so a reader does not take the module's word "perfectly" for evidence.
    """
    splits = ""
    if _chance_split(result, "preference"):
        splits += (
            f" The judge's choices line up with length with no pair out of "
            f"order, and a judge that ignores length does that with exact "
            f"probability "
            f"{_p_value(result.separation_p_value, result.confidence)}."
        )
    if result.has_human and _chance_split(result, "disagreement"):
        splits += (
            f" Its breaks with the humans line up with length with no pair "
            f"out of order, and a judge that ignores length does that with "
            f"exact probability "
            f"{_p_value(result.disagreement_separation_p_value, result.confidence)}."
        )
    opening = (
        "This asks whether the judge is rewarding length rather than "
        "quality, and "
    )
    if not splits:
        which = (
            "neither model could be fitted" if result.has_human
            else "the preference model could not be fitted"
        )
        return f"{opening}{which} on this data."
    pairs = f"these {result.n} {_plural('pair', result.n)} are too few"
    by_preference = _chance_split(result, "preference")
    by_disagreement = result.has_human and _chance_split(result, "disagreement")
    if by_preference and by_disagreement:
        which = f"{pairs} for either model to show it"
    elif not result.has_human:
        which = f"{pairs} for the preference model to show it"
    elif by_preference:
        which = (
            f"{pairs} for the preference model to show it, and the "
            f"disagreement model could not be fitted"
        )
    else:
        which = (
            f"the preference model could not be fitted, and {pairs} for the "
            f"disagreement model to show it"
        )
    return f"{opening}{which}." + splits


def _never_disagrees_finding(result) -> Finding:
    """A judge that matched the humans on every pair.

    The preference fit then measures the humans' own length association,
    since the judge's choices are the humans' choices. The disagreement fit
    is the check on a length association of the judge's own, and it has no
    pair to read. Reading the preference fit as the judge's would flag the
    one reading the data argue against, so the check could not be made.
    """
    return Finding(
        check="length",
        severity="warning",
        title=(
            "The judge matched the humans on every pair, so a length "
            "association of its own could not be checked"
        ),
        detail=_detail(
            f"The judge matched the humans on all {result.n} pairs, so "
            f"whatever association its choices have with length is the "
            f"humans' own. The check on a length association of the judge's "
            f"own reads the pairs where it breaks with the humans, and there "
            f"are none.",
            result,
            "This data cannot show whether the judge would follow length "
            "where the humans do not. Collect pairs where the judge and the "
            "humans can differ, such as close calls, and run this again.",
        ),
        result=result,
        answered=False,
        decided_by=None,
    )


def _breaks_with_most(result) -> bool:
    """Whether the judge broke with the humans on more than half the pairs."""
    return bool(result.has_human and result.n_disagreements > result.n / 2)


def _swap_sentence(result) -> str:
    """Ask whether A and B are swapped, when the judge mostly disagrees.

    A judge that breaks with the humans on more than half the pairs agrees
    with them less often than a coin. The common cause is the judge's
    preferences coded with A and B the other way round from the humans'.
    """
    if not _breaks_with_most(result):
        return ""
    return (
        f" The judge broke with the humans on {result.n_disagreements} of "
        f"{result.n} {_plural('pair', result.n)}, more than half. Check that "
        f"the judge's A and B "
        f"are the humans' A and B, since a swapped order looks like this."
    )


def _length_title(basis: str, direction: int) -> str:
    """The title of a flagged length finding, in words of association.

    Both fits measure association and neither shows that length caused a
    choice, so the title never says the judge is pulled by length.
    The disagreement fit reads where the judge departs from the humans, and
    the title says so.
    """
    subject = (
        "The judge's departures from the humans" if basis == "disagreement_fit"
        else "The judge's choices"
    )
    if direction > 0:
        return f"{subject} are associated with longer answers"
    if direction < 0:
        return f"{subject} are associated with shorter answers"
    return f"{subject} are associated with answer length"


def _length_direction(result, basis: str) -> int:
    """+1 toward the longer answer, -1 toward the shorter, 0 when unknown.

    A separated fit carries its direction. A fitted one carries the sign of
    its coefficient. Both fits use the same sign convention.

    The preference fit's direction has to agree with how often the judge
    picked the longer answer. A slope toward the longer answer beside a
    longer-pick share of a half or less, or the mirror, would put "tends to
    pick the longer answer" next to a figure that says otherwise. The slope
    then says only that the choices line up with length, so this is 0.
    """
    if basis == "disagreement_fit":
        if result.disagreement_separated:
            return int(result.disagreement_separation_direction)
        return 1 if result.disagreement_coefficient > 0 else -1
    if result.separated:
        direction = int(result.separation_direction)
    else:
        direction = 1 if result.coefficient > 0 else -1
    if direction > 0 and not result.longer_rate > 0.5:
        return 0
    if direction < 0 and not result.longer_rate < 0.5:
        return 0
    return direction


def _missing_disagreement(result) -> str:
    """Say so when human preferences were given and the sharper fit failed.

    The verdict then reads the preference fit, which cannot tell a length
    preference from longer answers being better. That has to be said, or
    the reader takes the answer to one question for the answer to another.
    """
    if not result.has_human or _uses_disagreement_fit(result):
        return ""
    if _preference_status(result) not in ({_FIT_FITTED} | _FIT_SEPARATED):
        # Neither fit was made. The finding says that on its own.
        return ""
    status = _disagreement_status(result)
    if status == _FIT_NO_OUTCOME_VARIATION:
        # A judge that never broke with the humans gets its own finding,
        # so the outcome that never varied is a break on every pair.
        reason = "the judge broke with the humans on every pair"
    elif status == _FIT_CHANCE_SPLIT:
        p_value = _p_value(
            result.disagreement_separation_p_value, result.confidence
        )
        reason = (
            f"its breaks with the humans line up with length with no pair "
            f"out of order, which a judge that ignores length does with "
            f"exact probability {p_value}, too often to count"
        )
    else:
        reason = _FIT_REASONS.get(status, result.disagreement_note)
    return (
        f" Human preferences were supplied, and the disagreement check could "
        f"not be made because {reason}. The verdict below reads the "
        f"preference model, which answers a different question. It asks "
        f"whether the judge picks longer answers, and longer answers being "
        f"better would explain that too."
    )


def _length_lead(result, direction: int, basis: str) -> str:
    """The sentence that frames the numbers, before the reader meets them.

    When the two fits sign differently the paragraph carries a title
    pointing one way and an odds ratio pointing the other, both correct,
    with nothing between them saying why. Every sentence is defensible and
    the paragraph still reads as a contradiction. So the warning goes first,
    where it arrives before the numbers rather than after them.

    Otherwise the lead says which way the deciding fit runs and why that
    matters. It speaks of association, as the fits do, and never says the
    judge prefers length "whatever it says", which a fit that clears 1 by a
    hair cannot show. It says a judge can do this while agreeing
    with humans on most pairs only when this judge did not break with them
    on more than half.
    """
    if direction and _fits_disagree(result):
        if direction > 0:
            return (
                "Two models run here and they point opposite ways. The "
                "judge picks the shorter answer more often, and on the "
                "pairs where it breaks with the humans it breaks toward "
                "the longer one. The verdict below runs on the second, "
                "which is the sharper of the two."
            )
        return (
            "Two models run here and they point opposite ways. The judge "
            "picks the longer answer more often, and on the pairs where it "
            "breaks with the humans it breaks toward the shorter one. The "
            "verdict below runs on the second, which is the sharper of the "
            "two."
        )
    agreeing = (
        "" if _breaks_with_most(result)
        else ", and it can do that while agreeing with humans on most pairs"
    )
    if direction == 0:
        return (
            "A judge whose choices line up with length can rank one system "
            "higher for its length alone" + agreeing + "."
        )
    side, system, trait = (
        ("longer", "wordier", "length") if direction > 0
        else ("shorter", "terser", "brevity")
    )
    if basis == "disagreement_fit":
        opening = (
            f"On the pairs where the judge breaks with the humans, it tends "
            f"to break toward the {side} answer."
        )
    else:
        opening = f"The judge tends to pick the {side} answer."
    return (
        f"{opening} A judge like that can rank the {system} system higher "
        f"for its {trait} alone{agreeing}."
    )


def _fits_disagree(result) -> bool:
    """True when the verdict runs on the disagreement fit and they differ.

    Two fits that sign differently are only worth warning about when the
    one the reader is being handed is not the one the raw preference number
    will suggest, and when the preference fit's own interval clears zero.
    Otherwise the lead would state a preference the data has not shown.
    """
    if not _uses_disagreement_fit(result):
        return False
    if not (
        np.isfinite(result.coefficient)
        and np.isfinite(result.disagreement_coefficient)
    ):
        return False
    if result.ci_low <= 0.0 <= result.ci_high:
        # The lead says which answer the judge picks more often, a claim
        # about the preference fit. With that fit's interval running over
        # zero the claim has not been shown, so the plain lead runs.
        return False
    return (result.coefficient > 0) != (result.disagreement_coefficient > 0)


def _length_flagged(result) -> bool:
    """Whether the deciding fit's interval clears zero, in either direction.

    Which fit that is lives in :func:`_deciding_fit`.
    """
    low, high, _ = _deciding_fit(result)
    if not (np.isfinite(low) and np.isfinite(high)):
        return False
    return not low <= 0.0 <= high


def _uses_disagreement_fit(result) -> bool:
    """Whether the verdict runs on the disagreement fit.

    The selection rule itself, kept in one place so the predicate, the
    direction and the lead cannot drift apart. The disagreement fit decides
    when human preferences were given and that fit has a slope or is
    separated. A separated fit has no finite bounds and is still the
    strongest answer the data can give, so it is read rather than passed
    over. Otherwise the preference fit decides, and the finding says why.
    """
    return bool(
        result.has_human
        and _disagreement_status(result) in ({_FIT_FITTED} | _FIT_SEPARATED)
    )


# Not a status the module reports. A separated fit that a judge ignoring
# length makes too often, which the audit reads as a fit that was not made.
_FIT_CHANCE_SPLIT = "chance_split"


def _chance_split(result, which: str) -> bool:
    """A separated fit whose exact chance under a length-blind judge is
    above 1 - confidence, so the split is no evidence of an association.

    ``which`` is "preference" or "disagreement". A chance of NaN, which a
    result built by hand carries, leaves the split counting, as before.
    """
    if which == "disagreement":
        separated = result.disagreement_separated
        chance = result.disagreement_separation_p_value
    else:
        separated = result.separated
        chance = result.separation_p_value
    return bool(
        separated
        and chance == chance
        and chance > _complement(result.confidence)
    )


def _preference_status(result) -> str:
    """The preference fit's status, with a chance split read as not made."""
    if _chance_split(result, "preference"):
        return _FIT_CHANCE_SPLIT
    return result.status


def _disagreement_status(result) -> str:
    """The disagreement fit's status, with a chance split read as not made."""
    if _chance_split(result, "disagreement"):
        return _FIT_CHANCE_SPLIT
    return result.disagreement_status


def _preference_flagged(result) -> bool:
    """The preference fit on its own shows an association with length."""
    if result.separated:
        return not _chance_split(result, "preference")
    low, high = result.ci_low, result.ci_high
    if not (np.isfinite(low) and np.isfinite(high)):
        return False
    return not low <= 0.0 <= high


def _deciding_fit(result):
    """The bounds and coefficient the verdict runs on, as one selection.

    Whether the finding fires and which way it points have to come off the
    same fit, so the rule for picking it lives in one place rather than
    twice. Positive means associated with the longer answer in both fits,
    since the disagreement model's predictor is the length the humans
    passed over minus the one they picked. The two can still sign
    differently. A judge that prefers long answers at every gap, less
    strongly as the gap widens, breaks with the humans toward the shorter
    answer.
    """
    if _uses_disagreement_fit(result):
        return (
            result.disagreement_ci_low,
            result.disagreement_ci_high,
            result.disagreement_coefficient,
        )
    return result.ci_low, result.ci_high, result.coefficient


# --------------------------------------------------------------------------
# Prose
# --------------------------------------------------------------------------

def _detail(lead: str, result, action: str) -> str:
    """What was measured, what the module said, and what to do about it.

    The middle sentence is the module's own ``summary()``, unedited. Audit
    frames it and never paraphrases it, so there is one set of sentences
    about any given number and it lives next to the arithmetic. A margin
    goes through ``_compare_detail``, which can put the systems' names in
    place of the letters.
    """
    return f"{lead} {result.summary()} {action}"


def _points(effect: float) -> str:
    """A difference on the scale people say it out loud in.

    The figure comes from the formatter the power summary uses, so an effect
    stated here and a difference in the summary beside it print one way. It
    used to print "5.0 points" next to the summary's "5-point".
    """
    figure = _point_figure(effect)
    return f"{figure} {_plural('point', float(figure))}"


def _as_sentence(refusal) -> str:
    """A module's refusal message as a sentence, kept word for word."""
    text = str(refusal).strip()
    return text if text.endswith(".") else text + "."
