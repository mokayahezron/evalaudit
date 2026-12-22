"""Tests for evalaudit.judge.

Written before the implementation. Make these pass.

Three external references hold the numbers down. Judge-human agreement goes
against the same two references agreement.py uses, the ``krippendorff``
package on PyPI and the slow pair-counting implementation in
test_agreement.py, because a judge is a rater and the statistic is the same
one. The logistic regressions go against statsmodels. The exact binomial
test goes against a sum of binomial coefficients written out in pure Python,
which is the one reference scipy cannot have influenced.

The last section mutates the slice path and the two bias paths and names,
for each mutation, the test that catches it.

The human-baseline section at the end adds a fourth reference, the MT-Bench
figures published in analysis/mt-bench.md.
"""

import dataclasses
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import krippendorff as kref
import statsmodels.api as sm
from statsmodels.stats.proportion import proportion_confint

from evalaudit import JudgeValidation, LengthBias, PositionBias
from evalaudit.judge import judge_validation, length_bias, position_bias

# The slow reference and the wide-to-long helper, borrowed rather than
# copied. If the control drifts, both test files find out together.
from tests.test_agreement import slow_alpha, to_long


LEVELS = ["nominal", "ordinal", "interval"]

# The phrase summary() opens the slice sentence with. Tests assert on this
# rather than on a bare slice name, because "hard" turns up inside plenty of
# sentences a summary legitimately contains.
NAMES_A_SLICE = "Worst slice "

# What the summary says instead when the worst slice sits inside the overall
# interval. Spelled out here rather than imported, so a test cannot pass by
# agreeing with whatever the implementation happens to say.
REFUSES_A_SLICE = "cannot show that the judge does worse on any one slice"

# The three sentences that carry REFUSES_A_SLICE, told apart. The phrase above
# is in all of them, so on its own it says a slice was refused and not why.
# The three refusals are different findings and a test that cannot separate
# them cannot tell a working rule from one that reports the wrong reason.
# Each constant runs through the shared tail and occurs once in the package,
# in one branch of JudgeValidation._slice_sentence, so pointing an assertion
# at one keeps the old check and adds the branch.
REFUSES_FOR_NO_INTERVAL = (
    "Without an interval on the overall figure there is nothing to place the "
    "slices against, so the data cannot show that the judge does worse on "
    "any one slice."
)
REFUSES_FOR_NO_FIGURE = (
    "No slice carries both an agreement figure and an interval, so the data "
    "cannot show that the judge does worse on any one slice."
)
REFUSES_FOR_OVERLAP = (
    "on the overall figure. The two overlap, so the data cannot show that the "
    "judge does worse on any one slice. That does not mean it does equally "
    "well on all of them."
)

# The clauses that tell the two position_bias verdicts apart, copied out by
# hand rather than imported.
#
# Asserting `"first" in summary` does not do this. Both verdicts print "went
# to whichever output was shown first" one sentence earlier, so that test
# holds whichever way has_position_effect goes, and a judge that took the
# first-shown output on every flip could be described as splitting evenly
# without anything failing. These are the words that differ. If the report
# is reworded, these fail and the new wording gets read.
CALLS_IT_POSITION_BIAS = (
    "The flips have a direction, so this is position bias rather than an "
    "unsteady judge. It reaches for whatever it sees first."
)
# The flips lean no clearer than chance. This used to say the flips "split
# evenly" and called the judge unsteady rather than position-biased, and it
# said so at 7 flips of 9. Nine flips cannot rule a lean out.
CANNOT_SHOW_A_DIRECTION = (
    "That share is not clear of 50% at this many flips, so the data cannot "
    "show that the flips have a direction. That does not mean the judge is "
    "free of position bias."
)
# The randomised branch's own pair. Same reasoning.
RANDOMISED_CLEARS_A_HALF = (
    "The interval clears 50%, so the judge favours whichever output it sees "
    "first."
)
RANDOMISED_INCLUDES_A_HALF = (
    "The interval includes 50%, so the data cannot show that position moved "
    "the judge. That does not mean the judge ignores position."
)

# The per-slice notes, same reasoning as the dropout notes in
# test_agreement.py. A reader is supposed to learn which case happened.
NOTE_SLICE_ONE_ITEM = "one item, too few to measure agreement"
NOTE_SLICE_NO_VARIANCE = (
    "human and judge used one label throughout, so alpha has no denominator"
)

# The notes a logistic fit returns instead of a coefficient.
NOTE_ONE_OUTCOME = "the outcome never varied, so there is nothing to model"
NOTE_NO_LENGTH_VARIATION = (
    "every pair had the same length difference, so the predictor is constant"
)
NOTE_SEPARATED = (
    "length difference splits the outcome perfectly, so the coefficient is unbounded"
)
# Added in 0.7.0. Quasi-complete separation and too few pairs used to fall
# through to Newton and come out as "the fit did not converge".
NOTE_QUASI_SEPARATED = (
    "length difference splits the outcome perfectly except for ties at the "
    "cut, so the coefficient is unbounded"
)
NOTE_TOO_FEW_PAIRS = (
    "a slope and an intercept cannot both be estimated from fewer than three "
    "pairs"
)
NOTE_NO_CONVERGENCE = "the fit did not converge"

# The status codes LengthBias carries for each fit, spelled out by hand.
# audit reads these, so a rename has to fail here first.
STATUS_FITTED = "fitted"
STATUS_TOO_FEW_PAIRS = "too_few_pairs"
STATUS_NO_OUTCOME_VARIATION = "no_outcome_variation"
STATUS_NO_PREDICTOR_VARIATION = "no_predictor_variation"
STATUS_COMPLETE_SEPARATION = "complete_separation"
STATUS_QUASI_SEPARATION = "quasi_separation"
STATUS_NOT_CONVERGED = "not_converged"
STATUS_NOT_RUN = "not_run"

# Slices thinner than this get a hedge in the summary even when they clear
# the interval. Same number ScoreCI uses to call an estimate weak.
THIN_SLICE = 30


# --------------------------------------------------------------------------
# Helpers, judge validation
# --------------------------------------------------------------------------

def judge_and_human(n, disagree_rate, rng, labels=(0, 1, 2)):
    """Human labels, and judge labels that depart from them at a set rate.

    A departure redraws the label rather than forcing a different one, so
    the effective disagreement sits a little below ``disagree_rate``. That
    is the honest version. A judge that is wrong picks something, not
    necessarily something else.
    """
    labels = np.asarray(labels)
    human = rng.choice(labels, size=n)
    judge = human.copy()
    flip = rng.random(n) < disagree_rate
    judge[flip] = rng.choice(labels, size=int(flip.sum()))
    return human, judge


def sliced_data(spec, rng, labels=(0, 1, 2)):
    """Build human, judge and slice arrays from (name, n, disagree_rate)."""
    humans, judges, slices = [], [], []
    for name, n, rate in spec:
        h, j = judge_and_human(n, rate, rng, labels)
        humans.append(h)
        judges.append(j)
        slices.extend([name] * n)
    return (
        np.concatenate(humans),
        np.concatenate(judges),
        np.asarray(slices, dtype=object),
    )


def as_long(human, judge):
    """The same two label series as a long ratings frame.

    Judge validation is a two-rater agreement problem wearing different
    words, and this is the bridge that lets the agreement references check
    it without knowing that.
    """
    stacked = np.vstack(
        [np.asarray(human, dtype=float), np.asarray(judge, dtype=float)]
    )
    return to_long(stacked, rater_names=["human", "judge"])


def reference_alpha(human, judge, level):
    """Alpha from the krippendorff package, on the same two series."""
    stacked = np.vstack(
        [np.asarray(human, dtype=float), np.asarray(judge, dtype=float)]
    )
    return kref.alpha(reliability_data=stacked, level_of_measurement=level)


# --------------------------------------------------------------------------
# Helpers, position bias
# --------------------------------------------------------------------------

COMPARISON_COLUMNS = ["pair_id", "option_a", "option_b", "winner"]


def randomised_frame(n_pairs, a_win_rate, rng):
    """One judgement per pair, presentation order already randomised."""
    rows = []
    for i in range(n_pairs):
        x, y = f"p{i}x", f"p{i}y"
        winner = x if rng.random() < a_win_rate else y
        rows.append((f"p{i}", x, y, winner))
    return pd.DataFrame(rows, columns=COMPARISON_COLUMNS)


def both_orders_frame(n_pairs, consistency, rng, first_share=1.0):
    """Every pair judged twice, once in each order.

    ``consistency`` is the share of pairs where the judge names the same
    output both times. ``first_share`` says, of the pairs where it flips,
    how often it went to whichever output was shown first. At 1.0 every flip
    is a position-A flip, which is position bias in its pure form. At 0.5
    the flips are noise.
    """
    rows = []
    for i in range(n_pairs):
        x, y = f"p{i}x", f"p{i}y"
        if rng.random() < consistency:
            pick = x if rng.random() < 0.5 else y
            w1 = w2 = pick
        elif rng.random() < first_share:
            w1, w2 = x, y      # picked position A in both presentations
        else:
            w1, w2 = y, x      # picked position B in both presentations
        rows.append((f"p{i}", x, y, w1))
        rows.append((f"p{i}", y, x, w2))
    return pd.DataFrame(rows, columns=COMPARISON_COLUMNS)


def exact_two_sided_p(k, n):
    """The exact binomial p-value against 0.5, from binomial coefficients.

    At p=0.5 the distribution is symmetric, so the two-sided p-value is
    twice the smaller tail, capped at one. Written with math.comb so the
    check does not run back through scipy, which is what the implementation
    uses.
    """
    if n == 0:
        return float("nan")
    small = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(small + 1)) / 2 ** n
    return min(1.0, 2 * tail)


# --------------------------------------------------------------------------
# Helpers, length bias
# --------------------------------------------------------------------------

def logistic(z):
    return 1.0 / (1.0 + np.exp(-z))


def quality_pairs(n, rng, length_per_quality=120.0, judge_length_weight=0.0,
                  judge_noise=0.6, length_noise=60.0):
    """Pairs where quality may drive length, and the judge may chase length.

    Human preference follows quality. The judge follows quality too, plus
    ``judge_length_weight`` times the length difference.

    Two knobs, and the pair of them is what the two models get tested
    against. ``length_per_quality`` is how much of the length difference is
    real quality, so at a high value longer answers genuinely are better.
    ``judge_length_weight`` is the judge's own pull toward length, which is
    the bias. Set the first high and the second to zero and any correlation
    between judge preference and length is honest. Set the first to zero and
    length carries no quality at all, which is the corpus where the second
    model is exact.
    """
    q_a = rng.normal(0, 1, n)
    q_b = rng.normal(0, 1, n)
    # Centred at 1000 so no length comes out negative, which length_bias
    # refuses from 0.7.0. Both fits read only the difference between the two
    # lengths, so moving both by the same amount changes no figure.
    len_a = 1000 + length_per_quality * q_a + rng.normal(0, length_noise, n)
    len_b = 1000 + length_per_quality * q_b + rng.normal(0, length_noise, n)

    human = (q_a > q_b).astype(int)

    utility = (q_a - q_b) / judge_noise + judge_length_weight * (len_a - len_b)
    judge = (rng.random(n) < logistic(utility)).astype(int)

    return human, judge, np.column_stack([len_a, len_b])


def human_oriented_difference(human, lengths):
    """Length the humans passed over, minus the length they picked.

    The predictor in the second model. Positive means the humans went for
    the shorter answer on that pair, so a positive coefficient means the
    judge breaks with them exactly where they did.
    """
    human = np.asarray(human)
    picked = np.where(human == 1, lengths[:, 0], lengths[:, 1])
    passed = np.where(human == 1, lengths[:, 1], lengths[:, 0])
    return passed - picked


def profile_reference(x, y, confidence=0.95):
    """Slope, profile likelihood interval and likelihood ratio p-value, by
    searching the log likelihood itself with scipy.optimize.

    The package solves score equations with its own Newton steps. Nothing
    here does. BFGS finds the slope and the intercept. At a fixed slope a
    bounded search finds the best intercept. Each bound is the slope at
    which twice the fall in the log likelihood reaches the chi-squared
    quantile on 1 degree of freedom, and the p-value is the chance of a fall
    as large as the one at a slope of zero.
    """
    from scipy import optimize, stats as sp_stats

    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    spread = float(np.std(x))
    u = (x - x.mean()) / spread

    def loss(a, b):
        eta = a + b * u
        return float(np.sum(np.logaddexp(0.0, eta) - y * eta))

    def gradient(v):
        miss = 1 / (1 + np.exp(-(v[0] + v[1] * u))) - y
        return np.array([miss.sum(), miss @ u])

    start = math.log(y.mean() / (1 - y.mean()))
    best = optimize.minimize(
        lambda v: loss(*v), [start, 0.0], jac=gradient, method="BFGS",
        options={"gtol": 1e-10},
    )

    def fall(b):
        eta = b * u
        least = optimize.minimize_scalar(
            lambda a: loss(a, b), method="bounded",
            bounds=(start - eta.max() - 1, start - eta.min() + 1),
            options={"xatol": 1e-11},
        ).fun
        return 2 * (least - best.fun)

    limit = sp_stats.chi2.ppf(confidence, 1)

    def bound(side):
        far = 1.0
        while fall(best.x[1] + side * far) < limit:
            far *= 2
        return best.x[1] + side * optimize.brentq(
            lambda t: fall(best.x[1] + side * t) - limit, 0.0, far,
            xtol=1e-13,
        )

    return (
        best.x[1] / spread, bound(-1) / spread, bound(1) / spread,
        float(sp_stats.chi2.sf(fall(0.0), 1)),
    )


def statsmodels_logit(x, y):
    """Slope from statsmodels, with the 95% interval and the p-value from
    profile_reference. statsmodels gives a Wald interval, which the package
    reported until 0.7.0."""
    design = sm.add_constant(np.asarray(x, dtype=float))
    fit = sm.Logit(np.asarray(y, dtype=float), design).fit(disp=0)
    _, lo, hi, p = profile_reference(x, y)
    assert p == pytest.approx(float(fit.llr_pvalue), rel=1e-6, abs=1e-12)
    return float(fit.params[1]), lo, hi, p


# --------------------------------------------------------------------------
# Guard assertions
#
# Named, because the mutation section at the bottom reuses them. A mutation
# is only caught if one of these fails on it, and each mutation test says
# which one does.
# --------------------------------------------------------------------------

def assert_slices_ascending(table):
    """Agreement rises down the table, and undefined slices sit at the end.

    Ascending is the whole point of the ordering, because a reader looks at
    the top row. Undefined last, because a slice where human and judge used
    one label throughout is not a failure and must not be shown as the worst.
    """
    values = table["agreement"].to_numpy(dtype=float)
    measured = values[~np.isnan(values)]
    assert list(measured) == sorted(measured), "slices are not in ascending order"
    seen_undefined = False
    for value in values:
        if np.isnan(value):
            seen_undefined = True
        else:
            assert not seen_undefined, (
                "an undefined slice sorted above a measured one"
            )


def assert_slice_naming_rule(result):
    """A slice is named only when its own interval clears the overall one.

    The noise guard rater_dropout uses, in the form this statistic takes.
    Both halves matter, naming when the rule says so and staying quiet when
    it does not.

    The slice sitting below the overall lower bound is necessary and not
    sufficient. A slice holds a fraction of the items, so its sampling error
    is wider, and its point estimate drops under a lower bound computed on
    the whole dataset by chance alone. Its interval has to clear as well.
    """
    text = result.summary()
    if result.worst_slice is None:
        assert NAMES_A_SLICE not in text
        # Asserted rather than guarded. Under two slices the rule has nothing
        # to choose between and neither branch of it means anything, so
        # arriving here with such a result is a broken fixture rather than a
        # case to pass over quietly.
        assert len(result.by_slice) > 1, (
            "the naming rule was asserted on a result with fewer than two "
            "slices, where the rule does not apply"
        )
        assert REFUSES_A_SLICE in text
        # Which refusal, not just that one happened. Every branch below
        # asserts, so no shape of data reaches the end of this having
        # checked nothing.
        row = result.by_slice.iloc[0]
        if not result.has_interval:
            assert REFUSES_FOR_NO_INTERVAL in text
        elif not (
            np.isfinite(row["agreement"]) and np.isfinite(row["ci_high"])
        ):
            assert REFUSES_FOR_NO_FIGURE in text
        else:
            assert REFUSES_FOR_OVERLAP in text
            # Read off the table rather than off slice_is_distinguishable,
            # which is the property under test and cannot vouch for itself.
            assert not row["ci_high"] < result.ci_low, (
                "refused a slice whose interval clears the overall one"
            )
        return

    assert NAMES_A_SLICE in text
    row = result.by_slice.iloc[0]
    assert result.worst_slice == row["slice"]
    assert result.has_interval, "named a slice with no interval to judge it against"
    assert row["agreement"] < result.ci_low, (
        "named a slice whose agreement sits inside the overall interval"
    )
    assert row["ci_high"] < result.ci_low, (
        "named a slice whose interval overlaps the overall interval"
    )
    assert REFUSES_A_SLICE not in text


def assert_slice_counts_are_per_slice(table, slices):
    """Each row carries its own item count, not the count for the whole run."""
    counted = pd.Series(list(slices)).value_counts()
    assert not table.empty
    for _, row in table.iterrows():
        assert int(row["n_items"]) == int(counted[row["slice"]]), (
            f"slice {row['slice']!r} reports {row['n_items']} items, "
            f"not the {counted[row['slice']]} it holds"
        )


def assert_slice_agreement_is_chance_corrected(table, human, judge, slices, level):
    """Each slice's number is alpha on that slice, not its raw match rate."""
    slices = np.asarray(list(slices), dtype=object)
    human = np.asarray(human)
    judge = np.asarray(judge)
    for _, row in table.iterrows():
        mask = slices == row["slice"]
        expected = slow_alpha(as_long(human[mask], judge[mask]), level)
        got = row["agreement"]
        if np.isnan(expected):
            assert np.isnan(got)
        else:
            assert got == pytest.approx(expected, abs=1e-9)


def assert_consistency_counts_outputs(result, frame):
    """Consistency counts pairs where the same output won under both orders.

    Not the pairs where the same position won, which is the opposite
    quantity on a pair the judge flipped.
    """
    same_output = 0
    total = 0
    for _, rows in frame.groupby("pair_id", sort=False):
        if len(rows) != 2:
            continue
        total += 1
        same_output += int(rows["winner"].iloc[0] == rows["winner"].iloc[1])
    assert result.consistency_rate == pytest.approx(same_output / total, abs=1e-12)


# --------------------------------------------------------------------------
# judge_validation, the headline number
# --------------------------------------------------------------------------

@pytest.mark.parametrize("level", LEVELS)
def test_agreement_matches_the_reference_package(level):
    """A judge is a rater. The number has to be the one the references give."""
    rng = np.random.default_rng(0)
    human, judge = judge_and_human(200, 0.25, rng, labels=(1, 2, 3, 4, 5))

    r = judge_validation(human, judge, level=level, n_boot=200, seed=1)

    assert r.agreement == pytest.approx(
        reference_alpha(human, judge, level), abs=1e-9
    )


@pytest.mark.parametrize("level", LEVELS)
def test_agreement_matches_the_slow_reference(level):
    """And the pair-counting implementation, which shares none of the
    vectorised shortcuts."""
    rng = np.random.default_rng(2)
    human, judge = judge_and_human(120, 0.4, rng, labels=(1, 2, 3, 4, 5))

    r = judge_validation(human, judge, level=level, n_boot=200, seed=1)

    assert r.agreement == pytest.approx(
        slow_alpha(as_long(human, judge), level), abs=1e-9
    )


def test_accuracy_is_the_plain_match_rate():
    """Accuracy is there because people ask for it, and it is not alpha.

    On a lopsided label set a judge that always guesses the common label
    scores high accuracy and no agreement at all. Both numbers are reported
    so the gap between them is visible.
    """
    human = [1] * 90 + [0] * 10
    judge = [1] * 100

    r = judge_validation(human, judge, n_boot=200, seed=1)

    assert r.accuracy == pytest.approx(0.90)
    assert r.agreement <= 0.0


def test_agreement_and_accuracy_are_both_reported():
    rng = np.random.default_rng(3)
    human, judge = judge_and_human(150, 0.3, rng)

    r = judge_validation(human, judge, n_boot=200, seed=1)

    assert r.accuracy == pytest.approx(float(np.mean(human == judge)))
    assert r.agreement < r.accuracy
    text = r.summary()
    assert f"{r.accuracy * 100:.1f}%" in text


def test_perfect_agreement_is_one():
    rng = np.random.default_rng(4)
    human = rng.choice([1, 2, 3], size=60)

    r = judge_validation(human, human.copy(), n_boot=200, seed=1)

    assert r.agreement == pytest.approx(1.0)
    assert r.accuracy == pytest.approx(1.0)


def test_levels_are_not_interchangeable():
    """A 1-5 rubric read as unordered labels throws away the fact that 4 and
    5 are nearly the same judgement, and the number moves."""
    rng = np.random.default_rng(5)
    human, judge = judge_and_human(200, 0.5, rng, labels=(1, 2, 3, 4, 5))

    values = {
        level: judge_validation(human, judge, level=level, n_boot=100, seed=1).agreement
        for level in LEVELS
    }

    assert values["nominal"] != pytest.approx(values["ordinal"], abs=1e-6)
    assert values["ordinal"] != pytest.approx(values["interval"], abs=1e-6)
    assert values["ordinal"] > values["nominal"]


def test_result_records_the_level_it_used():
    rng = np.random.default_rng(6)
    human, judge = judge_and_human(40, 0.2, rng)
    r = judge_validation(human, judge, level="ordinal", n_boot=50, seed=1)
    assert r.level == "ordinal"
    assert "ordinal" in r.summary()


def test_n_items_is_the_number_compared():
    rng = np.random.default_rng(7)
    human, judge = judge_and_human(85, 0.2, rng)
    r = judge_validation(human, judge, n_boot=50, seed=1)
    assert r.n_items == 85
    assert "85" in r.summary()


# --------------------------------------------------------------------------
# The interval on the headline number
# --------------------------------------------------------------------------

def test_bootstrap_is_deterministic_under_a_seed():
    rng = np.random.default_rng(8)
    human, judge = judge_and_human(100, 0.3, rng)

    one = judge_validation(human, judge, n_boot=300, seed=11)
    two = judge_validation(human, judge, n_boot=300, seed=11)

    assert one.ci_low == two.ci_low
    assert one.ci_high == two.ci_high


def test_bootstrap_brackets_the_estimate():
    rng = np.random.default_rng(9)
    human, judge = judge_and_human(200, 0.3, rng)

    r = judge_validation(human, judge, n_boot=500, seed=12)

    assert r.ci_low <= r.agreement <= r.ci_high
    assert r.has_interval


def test_interval_narrows_with_more_items():
    rng = np.random.default_rng(10)
    small_h, small_j = judge_and_human(40, 0.3, rng)
    big_h, big_j = judge_and_human(800, 0.3, rng)

    small = judge_validation(small_h, small_j, n_boot=400, seed=13)
    big = judge_validation(big_h, big_j, n_boot=400, seed=13)

    assert big.width < small.width


def test_bootstrap_respects_the_confidence_level():
    rng = np.random.default_rng(11)
    human, judge = judge_and_human(200, 0.3, rng)

    narrow = judge_validation(human, judge, confidence=0.80, n_boot=500, seed=14)
    wide = judge_validation(human, judge, confidence=0.99, n_boot=500, seed=14)

    assert narrow.width < wide.width
    assert narrow.confidence == 0.80
    assert "80%" in narrow.summary()


def test_bootstrap_can_be_switched_off_with_zero_resamples():
    rng = np.random.default_rng(12)
    human, judge = judge_and_human(60, 0.3, rng)

    r = judge_validation(human, judge, n_boot=0)

    assert not r.has_interval
    assert np.isnan(r.ci_low) and np.isnan(r.ci_high)
    assert r.worst_slice is None


def test_bootstrap_coverage():
    """The 95% interval should cover the population figure about 95% of the
    time when items are drawn from a fixed pool.

    Same construction as the coverage test in test_agreement.py. Alpha's
    sampling distribution is skewed and the percentile bootstrap does not
    fully correct for that.

    Band arithmetic. examples/coverage_validation_study.py ran 2,000
    datasets of this design on seed 2413 and measured 0.9545, standard
    error 0.0047. The band is 0.9545 plus or minus 3.29 times sqrt(0.9545 *
    0.0455 / 200 + 0.0047 ** 2) = 0.0509, so 0.903 to 1.005, a false-alarm
    rate of 0.001. The high edge stays at the old 0.99. Seed 15 gives
    0.965. Power against a true coverage moved by 3 and 1.5 points down and
    1.5 and 3 up: 0.12, 0.02, 0.01, 0.18. With 200 datasets only a large
    shortfall fails here.
    """
    rng = np.random.default_rng(15)
    pool = 6000
    human = rng.choice([1, 2, 3, 4, 5], size=pool)
    noisy = rng.random(pool) < 0.3
    judge = np.where(noisy, rng.choice([1, 2, 3, 4, 5], size=pool), human)

    population = reference_alpha(human, judge, "nominal")

    trials, n, covered = 200, 150, 0
    for _ in range(trials):
        take = rng.choice(pool, size=n, replace=False)
        r = judge_validation(
            human[take], judge[take], n_boot=400,
            seed=int(rng.integers(1_000_000)),
        )
        if r.ci_low <= population <= r.ci_high:
            covered += 1

    rate = covered / trials
    assert 0.903 <= rate <= 0.99, f"coverage was {rate:.3f}"


# --------------------------------------------------------------------------
# The by-slice table, which is the point of this function
# --------------------------------------------------------------------------

def test_by_slice_has_the_columns_the_docstring_promises():
    rng = np.random.default_rng(16)
    human, judge, slices = sliced_data(
        [("easy", 60, 0.05), ("hard", 60, 0.5)], rng
    )

    r = judge_validation(human, judge, slices=slices, n_boot=200, seed=1)

    assert list(r.by_slice.columns) == [
        "slice", "n_items", "agreement", "ci_low", "ci_high", "accuracy", "note"
    ]


def test_by_slice_is_sorted_ascending_by_agreement():
    """The worst slice is the finding, so it goes first."""
    rng = np.random.default_rng(17)
    human, judge, slices = sliced_data(
        [("easy", 120, 0.02), ("medium", 120, 0.25), ("hard", 120, 0.7)], rng
    )

    r = judge_validation(human, judge, slices=slices, n_boot=200, seed=1)

    assert_slices_ascending(r.by_slice)
    assert r.by_slice.iloc[0]["slice"] == "hard"


def test_by_slice_agreement_is_alpha_on_the_slice():
    rng = np.random.default_rng(18)
    human, judge, slices = sliced_data(
        [("easy", 90, 0.05), ("hard", 90, 0.6)], rng, labels=(1, 2, 3, 4, 5)
    )

    r = judge_validation(human, judge, slices=slices, n_boot=200, seed=1)

    assert_slice_agreement_is_chance_corrected(
        r.by_slice, human, judge, slices, "nominal"
    )


@pytest.mark.parametrize("level", LEVELS)
def test_by_slice_uses_the_level_it_was_given(level):
    rng = np.random.default_rng(19)
    human, judge, slices = sliced_data(
        [("easy", 80, 0.1), ("hard", 80, 0.6)], rng, labels=(1, 2, 3, 4, 5)
    )

    r = judge_validation(human, judge, slices=slices, level=level,
                         n_boot=100, seed=1)

    assert_slice_agreement_is_chance_corrected(
        r.by_slice, human, judge, slices, level
    )


def test_by_slice_reports_the_item_count_per_slice():
    """A gap on 12 items and a gap on 1200 read differently, and the reader
    cannot tell them apart without the count."""
    rng = np.random.default_rng(20)
    human, judge, slices = sliced_data(
        [("easy", 200, 0.05), ("hard", 12, 0.6), ("medium", 45, 0.3)], rng
    )

    r = judge_validation(human, judge, slices=slices, n_boot=200, seed=1)

    assert_slice_counts_are_per_slice(r.by_slice, slices)


def test_by_slice_accuracy_is_the_match_rate_within_the_slice():
    rng = np.random.default_rng(21)
    human, judge, slices = sliced_data(
        [("easy", 100, 0.05), ("hard", 100, 0.6)], rng
    )

    r = judge_validation(human, judge, slices=slices, n_boot=200, seed=1)

    for _, row in r.by_slice.iterrows():
        mask = slices == row["slice"]
        assert row["accuracy"] == pytest.approx(
            float(np.mean(human[mask] == judge[mask]))
        )


def test_by_slice_covers_every_slice_once():
    rng = np.random.default_rng(22)
    human, judge, slices = sliced_data(
        [("a", 40, 0.1), ("b", 40, 0.3), ("c", 40, 0.5)], rng
    )

    r = judge_validation(human, judge, slices=slices, n_boot=100, seed=1)

    assert sorted(r.by_slice["slice"]) == ["a", "b", "c"]


def test_no_slices_means_an_empty_table_and_no_slice_sentence():
    rng = np.random.default_rng(23)
    human, judge = judge_and_human(80, 0.3, rng)

    r = judge_validation(human, judge, n_boot=200, seed=1)

    assert r.by_slice.empty
    assert list(r.by_slice.columns) == [
        "slice", "n_items", "agreement", "ci_low", "ci_high", "accuracy", "note"
    ]
    assert r.worst_slice is None
    assert NAMES_A_SLICE not in r.summary()
    assert REFUSES_A_SLICE not in r.summary()


def test_a_single_slice_is_not_a_breakdown():
    """One slice is the whole dataset under another name. There is nothing to
    compare it against, so nobody gets named."""
    rng = np.random.default_rng(24)
    human, judge = judge_and_human(100, 0.6, rng)

    r = judge_validation(
        human, judge, slices=["all"] * 100, n_boot=300, seed=1
    )

    assert len(r.by_slice) == 1
    assert r.worst_slice is None
    assert NAMES_A_SLICE not in r.summary()


def test_a_one_item_slice_is_undefined_and_says_why():
    rng = np.random.default_rng(25)
    human, judge, slices = sliced_data(
        [("big", 100, 0.2), ("tiny", 1, 0.0)], rng
    )

    r = judge_validation(human, judge, slices=slices, n_boot=200, seed=1)

    row = r.by_slice[r.by_slice["slice"] == "tiny"].iloc[0]
    assert np.isnan(row["agreement"])
    assert row["note"] == NOTE_SLICE_ONE_ITEM
    assert int(row["n_items"]) == 1


def test_a_slice_where_nobody_varied_is_undefined_not_perfect():
    """Human and judge both said the same single label all the way through.

    Alpha has no denominator there. That is not perfect agreement and it is
    certainly not the worst slice, so it sorts last and carries a note.
    """
    rng = np.random.default_rng(26)
    human, judge, slices = sliced_data([("mixed", 100, 0.3)], rng)
    human = np.concatenate([human, np.ones(30, dtype=int)])
    judge = np.concatenate([judge, np.ones(30, dtype=int)])
    slices = np.concatenate([slices, np.array(["flat"] * 30, dtype=object)])

    r = judge_validation(human, judge, slices=slices, n_boot=200, seed=1)

    row = r.by_slice[r.by_slice["slice"] == "flat"].iloc[0]
    assert np.isnan(row["agreement"])
    assert row["accuracy"] == pytest.approx(1.0)
    assert row["note"] == NOTE_SLICE_NO_VARIANCE
    assert r.by_slice.iloc[-1]["slice"] == "flat"
    assert_slices_ascending(r.by_slice)


def test_the_two_undefined_slice_notes_are_distinct():
    assert NOTE_SLICE_ONE_ITEM != NOTE_SLICE_NO_VARIANCE


def test_note_is_empty_when_the_slice_carries_a_number():
    rng = np.random.default_rng(27)
    human, judge, slices = sliced_data(
        [("easy", 60, 0.1), ("hard", 60, 0.6)], rng
    )

    r = judge_validation(human, judge, slices=slices, n_boot=200, seed=1)

    assert (r.by_slice["note"] == "").all()


# --------------------------------------------------------------------------
# The finding, and refusing to report it when it is noise
# --------------------------------------------------------------------------

def test_a_good_headline_can_hide_a_failed_slice():
    """The reason this function exists.

    Most items are easy and the judge tracks humans on them. The close calls
    are a minority and the judge is close to useless there. The overall
    number stays respectable and the slice table does not.
    """
    rng = np.random.default_rng(28)
    human, judge, slices = sliced_data(
        [("clear", 700, 0.02), ("borderline", 120, 0.85)], rng
    )

    r = judge_validation(human, judge, slices=slices, n_boot=500, seed=29)

    assert r.agreement > 0.6
    worst = r.by_slice.iloc[0]
    assert worst["slice"] == "borderline"
    assert worst["agreement"] < 0.3
    assert r.worst_slice == "borderline"
    assert NAMES_A_SLICE in r.summary()
    assert "borderline" in r.summary()
    assert_slice_naming_rule(r)


def test_summary_names_the_worst_slice_with_its_item_count():
    rng = np.random.default_rng(30)
    human, judge, slices = sliced_data(
        [("clear", 600, 0.02), ("borderline", 90, 0.9)], rng
    )

    r = judge_validation(human, judge, slices=slices, n_boot=500, seed=31)

    text = r.summary()
    assert r.worst_slice == "borderline"
    assert "90 items" in text


def test_summary_refuses_a_slice_cut_from_one_population():
    """Slices cut from one homogeneous population differ by sampling noise
    alone. Something is always last, and naming it invites a reader to go
    rewrite a rubric that was never the problem.

    This fixture is also the one that rules out the simpler guard. Three
    hundred items at a single disagreement rate, cut into five slices of
    sixty, and the lowest slice lands below the overall lower bound. Its own
    interval overlaps by a wide margin, which is what stops it being named.
    """
    rng = np.random.default_rng(32)
    human, judge = judge_and_human(300, 0.3, rng)
    slices = np.array(
        [f"s{i % 5}" for i in range(300)], dtype=object
    )

    r = judge_validation(human, judge, slices=slices, n_boot=600, seed=33)

    worst = r.by_slice.iloc[0]
    assert worst["agreement"] < r.ci_low, (
        "the fixture no longer reaches past the overall lower bound, so it "
        "no longer rules out the point-estimate guard"
    )
    assert worst["ci_high"] > r.ci_low
    assert r.worst_slice is None
    assert NAMES_A_SLICE not in r.summary()
    assert REFUSES_FOR_OVERLAP in r.summary()
    assert_slice_naming_rule(r)


def test_the_slice_rule_needs_the_slice_interval_to_clear_as_well():
    """The rule, asserted directly, on data spread across both sides of it.

    Two alternatives are ruled out here. Naming any slice below the overall
    figure names one on every dataset ever passed in, since something is
    always last. Naming any slice below the overall lower bound is the rule
    that looks right, and the case above shows it firing on a population
    with no structure in it at all.
    """
    cases = [
        [("clear", 600, 0.02), ("borderline", 120, 0.9)],
        [("a", 150, 0.3), ("b", 150, 0.35)],
        [("a", 40, 0.2), ("b", 40, 0.45)],
        [("a", 200, 0.25), ("b", 200, 0.3), ("c", 200, 0.32)],
    ]
    named_any = False
    first_rule_checks = 0

    for i, spec in enumerate(cases):
        rng = np.random.default_rng(100 + i)
        human, judge, slices = sliced_data(spec, rng)
        r = judge_validation(human, judge, slices=slices, n_boot=600, seed=40 + i)

        worst = r.by_slice.iloc[0]
        expected = bool(
            r.has_interval
            and len(r.by_slice) > 1
            and np.isfinite(worst["agreement"])
            and np.isfinite(worst["ci_high"])
            and worst["ci_high"] < r.ci_low
        )
        assert r.slice_is_distinguishable is expected
        assert (r.worst_slice is not None) is expected
        assert_slice_naming_rule(r)

        named_any |= expected
        # Asserted rather than guarded. A worst slice with no agreement
        # figure says nothing about either rule, so a NaN here is a fixture
        # that stopped testing what it was built to test.
        assert np.isfinite(worst["agreement"]), (
            f"case {i} carries no agreement on its worst slice, so it cannot "
            f"say which rule is in use"
        )
        # The first rule that must not be in use instead. The count is
        # asserted below, so a run where nothing was refused cannot pass as
        # a check on it.
        if not expected:
            first_rule_checks += 1
            assert worst["agreement"] < r.agreement

    assert named_any and first_rule_checks, (
        "the cases did not exercise both branches"
    )


def test_every_slice_carries_its_own_interval():
    rng = np.random.default_rng(33)
    human, judge, slices = sliced_data(
        [("easy", 120, 0.05), ("hard", 120, 0.6)], rng
    )

    r = judge_validation(human, judge, slices=slices, n_boot=400, seed=34)

    for _, row in r.by_slice.iterrows():
        assert row["ci_low"] <= row["agreement"] <= row["ci_high"]


def test_slice_intervals_are_wider_than_the_overall_one():
    """The reason the slice interval has to be in the rule at all."""
    rng = np.random.default_rng(36)
    human, judge = judge_and_human(400, 0.3, rng)
    slices = np.array([f"s{i % 4}" for i in range(400)], dtype=object)

    r = judge_validation(human, judge, slices=slices, n_boot=500, seed=37)

    widths = r.by_slice["ci_high"] - r.by_slice["ci_low"]
    assert (widths > r.width).all()


def test_slices_carry_no_interval_when_the_bootstrap_is_off():
    rng = np.random.default_rng(38)
    human, judge, slices = sliced_data(
        [("easy", 60, 0.05), ("hard", 60, 0.6)], rng
    )

    r = judge_validation(human, judge, slices=slices, n_boot=0)

    assert r.by_slice["ci_low"].isna().all()
    assert r.by_slice["ci_high"].isna().all()
    assert r.worst_slice is None


def test_summary_will_not_name_a_slice_without_an_interval():
    """No interval means nothing to place the slices against."""
    rng = np.random.default_rng(34)
    human, judge, slices = sliced_data(
        [("clear", 400, 0.02), ("borderline", 80, 0.9)], rng
    )

    r = judge_validation(human, judge, slices=slices, n_boot=0)

    assert not r.has_interval
    assert r.worst_slice is None
    assert not r.slice_is_distinguishable
    assert NAMES_A_SLICE not in r.summary()
    assert REFUSES_FOR_NO_INTERVAL in r.summary()
    assert_slice_naming_rule(r)


def one_label_slices():
    """Two slices, each graded with one label throughout by both sides.

    Neither slice varies, so neither carries an agreement figure. The two
    used different labels, so the overall figure exists, with an interval.
    """
    human = np.array([0] * 40 + [1] * 40)
    slices = np.array(["refusals"] * 40 + ["answers"] * 40, dtype=object)
    return human, human.copy(), slices


def thin_slice_with_no_interval():
    """A thin slice with an agreement figure and no interval on it, beside a
    slice that used one label throughout.

    Six items and one disagreement. About a third of resamples miss that
    item and have no variance, so the interval is refused. The other slice
    has no figure and sorts last, which leaves the thin one on top.
    """
    human = np.array([0, 0, 0, 0, 0, 1] + [1] * 60)
    judge = np.array([0, 0, 0, 0, 0, 0] + [1] * 60)
    slices = np.array(["thin"] * 6 + ["answers"] * 60, dtype=object)
    return human, judge, slices


@pytest.mark.parametrize(
    "build, top_row_has_agreement",
    [(one_label_slices, False), (thin_slice_with_no_interval, True)],
    ids=["no-slice-has-agreement", "top-slice-has-no-interval"],
)
def test_summary_refuses_a_slice_when_the_top_row_has_no_figure(
    build, top_row_has_agreement
):
    """The refusal for a table whose top row cannot be measured.

    One fixture for each half of the condition. A missing agreement figure
    is enough on its own, and so is a missing interval beside a figure that
    exists.
    """
    human, judge, slices = build()
    r = judge_validation(human, judge, slices=slices, n_boot=500, seed=1)

    top = r.by_slice.iloc[0]
    assert r.has_interval, "the fixture lost the interval on the overall figure"
    assert bool(np.isfinite(top["agreement"])) is top_row_has_agreement
    assert np.isnan(top["ci_high"])
    assert r.worst_slice is None
    assert REFUSES_FOR_NO_FIGURE in r.summary()
    assert_slice_naming_rule(r)


def test_summary_calls_a_thin_slice_below_the_interval_provisional():
    """A slice of 15 items can sit clear below the overall interval and
    still be too thin to name as the worst slice.

    worst_slice stays None and the summary never says "Worst slice". It
    still describes the slice, gives its count and calls the gap
    provisional. The overall lower bound sits near 0.94 and the thin slice
    near 0.0, checked across ten seeds before this assertion was written,
    so the slice sits below with room to spare and the thin-slice sentence
    is what is actually under test.
    """
    rng = np.random.default_rng(35)
    human, judge, slices = sliced_data(
        [("clear", 600, 0.01), ("borderline", 15, 1.0)], rng
    )

    r = judge_validation(human, judge, slices=slices, n_boot=500, seed=36)

    # Below 30 items worst_slice stays None and "Worst slice" is not said.
    # The sentence still names the slice, its count and the hedge.
    assert r.worst_slice is None
    row = r.by_slice.iloc[0]
    assert int(row["n_items"]) == 15
    assert row["n_items"] < THIN_SLICE
    assert NAMES_A_SLICE not in r.summary()
    assert " Slice 'borderline' agrees at" in r.summary()
    assert "15 items" in r.summary()
    assert "provisional" in r.summary().lower()


def test_a_slice_wide_enough_to_act_on_gets_no_hedge():
    """The other side of the hedge, so the word is not simply always there."""
    rng = np.random.default_rng(38)
    human, judge, slices = sliced_data(
        [("clear", 600, 0.01), ("borderline", 200, 1.0)], rng
    )

    r = judge_validation(human, judge, slices=slices, n_boot=500, seed=39)

    assert r.worst_slice == "borderline"
    assert int(r.by_slice.iloc[0]["n_items"]) >= THIN_SLICE
    assert "provisional" not in r.summary().lower()


def test_summary_is_a_string_in_every_branch():
    rng = np.random.default_rng(37)
    cases = [
        judge_validation(*judge_and_human(50, 0.3, rng), n_boot=100, seed=1),
        judge_validation(*judge_and_human(50, 0.0, rng), n_boot=100, seed=1),
        judge_validation([1, 1, 1, 1], [1, 1, 1, 1], n_boot=100, seed=1),
        judge_validation([0, 1], [1, 0], n_boot=100, seed=1),
    ]
    human, judge, slices = sliced_data([("a", 30, 0.2), ("b", 30, 0.8)], rng)
    cases.append(
        judge_validation(human, judge, slices=slices, n_boot=200, seed=1)
    )
    cases.append(judge_validation(human, judge, slices=slices, n_boot=0))

    for r in cases:
        assert isinstance(r.summary(), str)
        assert r.summary().strip()


def test_agreement_is_undefined_when_nobody_varied():
    """Both sides gave every item the same label. Not perfect agreement, a
    scale nobody used, and the summary has to say which."""
    r = judge_validation([1] * 40, [1] * 40, n_boot=200, seed=1)

    assert np.isnan(r.agreement)
    assert r.accuracy == pytest.approx(1.0)
    text = r.summary().lower()
    assert "undefined" in text
    assert "perfect agreement" not in text.replace("not perfect agreement", "")


def test_the_nobody_varied_summary_is_in_plain_sentences():
    """The sentence used to read "That is not perfect agreement, it is a
    rubric with one label in it." That construction is banned in this
    codebase. Both halves of the meaning stay. The cause is both sides using
    one label throughout, and the result is not perfect agreement. It said
    the cause was a rubric with one label in it, which the data cannot show.
    The rubric may have had other labels nobody used."""
    text = judge_validation([1] * 40, [1] * 40, n_boot=200, seed=1).summary()
    assert text == (
        "Judge and human agreement is undefined (nominal, 40 items). Every "
        "label that could be compared was identical, so there is no "
        "disagreement to divide by. This comes from both sides using one "
        "label throughout. It is not perfect agreement. Plain accuracy is "
        "100.0%."
    )
    assert "not perfect agreement, it is" not in text


def test_one_item_is_not_called_a_rubric_nobody_varied():
    """One item, the labels differ, accuracy 0.0%.

    The summary said every label that could be compared was identical, which
    the accuracy printed after it contradicts, and it said "1 items". Alpha
    is undefined here because one item cannot carry an estimate.
    """
    r = judge_validation(["a"], ["b"], n_boot=0)
    assert np.isnan(r.agreement)
    assert r.accuracy == 0.0
    assert r.summary() == (
        "Judge and human agreement is undefined (nominal, 1 item). One item "
        "cannot carry a reliability estimate, so there is no number to report "
        "and no interval around it. Label more items and run this again. "
        "Plain accuracy is 0.0%."
    )


def test_one_item_is_too_few_whatever_its_labels():
    """The item count is checked before the variance, the order the slice
    notes use. One item is too small to measure whatever else is true."""
    text = judge_validation(["a"], ["a"], n_boot=0).summary()
    assert "One item cannot carry a reliability estimate" in text
    assert "identical" not in text
    assert "1 items" not in text


def test_one_set_aside_item_is_singular():
    r = judge_validation(["a", "b", None], ["a", "a", "b"], n_boot=0)
    assert r.n_dropped == 1
    assert " 1 item was set aside because one side had no label." in r.summary()
    assert "1 items" not in r.summary()


# --------------------------------------------------------------------------
# How many items remain after the set-aside rule
#
# Zero, one and two remaining items, and two that carry one label between
# them. judge_validation refuses zero before a result exists, so the
# zero-item summary is reached only by building the result directly. It used
# to say "One item cannot carry a reliability estimate" about no items at
# all, and print a plain accuracy of nan%.
# --------------------------------------------------------------------------

def test_no_remaining_item_is_refused_before_a_result_exists():
    with pytest.raises(ValueError) as refused:
        judge_validation(["a", "b"], [None, None], n_boot=0)
    assert str(refused.value) == "no item carries a label from both sides"


def test_a_result_with_no_remaining_item_says_there_is_nothing_to_compare():
    r = JudgeValidation(
        agreement=float("nan"),
        ci_low=float("nan"),
        ci_high=float("nan"),
        accuracy=float("nan"),
        n_items=0,
        n_dropped=2,
        level="nominal",
        by_slice=pd.DataFrame(),
    )
    assert r.n_items == 0
    assert np.isnan(r.agreement)
    assert r.summary() == (
        "Judge and human agreement is undefined (nominal, 0 items). No item "
        "has a label from both sides, so there is nothing to compare and no "
        "number to report. Label more items and run this again. 2 items were "
        "set aside because one side had no label."
    )


def test_one_remaining_item_is_too_few():
    r = judge_validation(["a", "b"], ["b", None], n_boot=0)
    assert (r.n_items, r.n_dropped) == (1, 1)
    assert np.isnan(r.agreement)
    assert r.summary() == (
        "Judge and human agreement is undefined (nominal, 1 item). One item "
        "cannot carry a reliability estimate, so there is no number to report "
        "and no interval around it. Label more items and run this again. "
        "Plain accuracy is 0.0%. 1 item was set aside because one side had no "
        "label."
    )


def test_two_remaining_items_that_vary_give_an_alpha():
    r = judge_validation(["a", "b", "a"], ["a", "b", None], n_boot=0)
    assert (r.n_items, r.n_dropped) == (2, 1)
    assert r.agreement == 1.0
    assert r.summary() == (
        "Judge and human agree at alpha 1.000 (nominal, 2 items). No interval "
        "was computed, so nothing here is placed against sampling error. "
        "Plain accuracy is 100.0%. 1 item was set aside because one side had "
        "no label. Without an interval there is nothing to place the judge's "
        "agreement with the humans against the conventional lines at 0.667 "
        "and 0.800, so the data cannot show that it clears either. That does "
        "not mean it falls short of them. These lines were set for human "
        "coders, and how closely a judge has to agree depends on the decision "
        "it is used for. Calling judge_validation with a human_baseline "
        "measures the judge against a second human instead."
    )


def test_two_remaining_items_with_one_label_have_no_disagreement():
    r = judge_validation(["a", "a", "b"], ["a", "a", None], n_boot=0)
    assert (r.n_items, r.n_dropped) == (2, 1)
    assert np.isnan(r.agreement)
    assert r.summary() == (
        "Judge and human agreement is undefined (nominal, 2 items). Every "
        "label that could be compared was identical, so there is no "
        "disagreement to divide by. This comes from both sides using one "
        "label throughout. It is not perfect agreement. Plain accuracy is "
        "100.0%. 1 item was set aside because one side had no label."
    )


# --------------------------------------------------------------------------
# judge_validation input handling
# --------------------------------------------------------------------------

def test_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        judge_validation([1, 2, 3], [1, 2])


def test_rejects_mismatched_slice_length():
    with pytest.raises(ValueError, match="slices"):
        judge_validation([1, 2, 3], [1, 2, 3], slices=["a", "b"])


def test_rejects_empty_input():
    with pytest.raises(ValueError, match="empty"):
        judge_validation([], [])


def test_rejects_unknown_level():
    with pytest.raises(ValueError, match="level"):
        judge_validation([1, 0], [1, 1], level="ordinalish")


def test_drops_items_where_either_label_is_missing():
    """An item the judge could not label is not a disagreement."""
    human = [1, 0, 1, 0, 1, 0]
    judge = [1, 0, None, 0, 1, None]

    r = judge_validation(human, judge, n_boot=100, seed=1)

    assert r.n_items == 4
    assert r.n_dropped == 2
    assert r.accuracy == pytest.approx(1.0)
    assert "2" in r.summary()


def test_accepts_pandas_series_and_string_labels():
    human = pd.Series(["good", "bad", "good", "bad"] * 10)
    judge = pd.Series(["good", "bad", "bad", "bad"] * 10)

    r = judge_validation(human, judge, n_boot=100, seed=1)

    assert 0 < r.accuracy < 1
    assert np.isfinite(r.agreement)


def test_ordinal_level_rejects_labels_that_are_not_numbers():
    with pytest.raises(ValueError, match="numeric"):
        judge_validation(["good", "bad"] * 10, ["good", "good"] * 10,
                         level="ordinal")


def test_does_not_mutate_its_inputs():
    human = np.array([1, 0, 1, 0] * 10)
    judge = np.array([1, 1, 1, 0] * 10)
    slices = np.array(["a", "b"] * 20, dtype=object)
    before = (human.copy(), judge.copy(), slices.copy())

    judge_validation(human, judge, slices=slices, n_boot=100, seed=1)

    assert np.array_equal(human, before[0])
    assert np.array_equal(judge, before[1])
    assert np.array_equal(slices, before[2])


# --------------------------------------------------------------------------
# position_bias, detecting which design it was handed
# --------------------------------------------------------------------------

def test_detects_the_randomised_design():
    rng = np.random.default_rng(40)
    frame = randomised_frame(200, 0.5, rng)

    r = position_bias(frame)

    assert r.design == "randomised"
    assert r.n_pairs == 200
    assert r.n_judgements == 200
    assert r.n_both_orders == 0
    assert "randomised" in r.summary().lower()
    assert "position-a win rate" in r.summary().lower()


def test_detects_the_both_orders_design():
    rng = np.random.default_rng(41)
    frame = both_orders_frame(150, consistency=0.8, rng=rng)

    r = position_bias(frame)

    assert r.design == "both_orders"
    assert r.n_pairs == 150
    assert r.n_judgements == 300
    assert r.n_both_orders == 150
    assert "both order" in r.summary().lower()
    assert "consistency" in r.summary().lower()


def test_the_design_is_read_from_the_data_not_asked_for():
    """One call signature, two analyses. The caller never says which."""
    rng = np.random.default_rng(42)
    one = position_bias(randomised_frame(80, 0.5, rng))
    two = position_bias(both_orders_frame(80, 0.8, rng))

    assert one.design != two.design


def test_a_repeat_in_the_same_order_is_not_a_both_orders_design():
    """The same pair judged twice with the same output in front says nothing
    about position. Only a genuine swap does."""
    rng = np.random.default_rng(43)
    frame = randomised_frame(60, 0.5, rng)
    frame = pd.concat([frame, frame.head(30)], ignore_index=True)

    r = position_bias(frame)

    assert r.design == "randomised"
    assert r.n_both_orders == 0


def test_a_stray_swapped_pair_does_not_flip_the_design():
    rng = np.random.default_rng(44)
    frame = randomised_frame(100, 0.5, rng)
    swap = frame.head(3).rename(
        columns={"option_a": "option_b", "option_b": "option_a"}
    )[COMPARISON_COLUMNS]
    frame = pd.concat([frame, swap], ignore_index=True)

    r = position_bias(frame)

    assert r.design == "randomised"
    assert r.n_both_orders == 3
    assert "3" in r.summary()


def test_one_stray_swapped_pair_is_counted_in_the_singular():
    """One pair run both ways, among a hundred run once. The summary said
    "1 pairs were also run". Compared whole, so the numbers are pinned with
    the grammar.

    The second judgement of that pair used to count as a 101st, beside
    "Each pair was judged once". Each pair now gives one judgement, so the
    figures are 48 of 100, with the interval from statsmodels and the
    p-value from the hand-written sum."""
    rng = np.random.default_rng(44)
    frame = randomised_frame(100, 0.5, rng)
    wins = int((frame["winner"] == frame["option_a"]).sum())
    lo, hi = proportion_confint(wins, 100, alpha=0.05, method="beta")
    assert wins == 48
    assert (round(lo, 3), round(hi, 3)) == (0.379, 0.582)
    assert round(exact_two_sided_p(wins, 100), 4) == 0.7644
    swap = frame.head(1).rename(
        columns={"option_a": "option_b", "option_b": "option_a"}
    )[COMPARISON_COLUMNS]
    frame = pd.concat([frame, swap], ignore_index=True)

    r = position_bias(frame)

    assert (r.design, r.n_both_orders, r.n_ties) == ("randomised", 1, 0)
    assert (r.n_judgements, r.n_repeats) == (100, 1)
    assert r.summary() == (
        "This counts one judgement from each pair and reports the position-A "
        "win rate. Position A won 48.0% of 100 judgements (95% CI: 37.9% to "
        "58.2%, exact binomial p=0.7644). The interval includes 50%, so the "
        "data cannot show that position moved the judge. That does not mean "
        "the judge ignores position. This assumes presentation order was "
        "randomised, which the data cannot confirm. If the same system sat in "
        "position A each time, the same number appears when that system is "
        "simply better. 1 pair was also run in the reverse order, too few to "
        "change which analysis applies. 1 repeat judgement of a pair already "
        "counted was left out, since repeats of one pair are not independent."
    )


def test_the_design_switches_at_half_the_pairs():
    """The boundary, pinned from both sides."""
    rng = np.random.default_rng(45)
    both = both_orders_frame(50, consistency=0.9, rng=rng)
    singles = randomised_frame(50, 0.5, rng)
    singles["pair_id"] = [f"solo{i}" for i in range(len(singles))]

    at_half = position_bias(pd.concat([both, singles], ignore_index=True))
    assert at_half.design == "both_orders"

    more_singles = randomised_frame(51, 0.5, rng)
    more_singles["pair_id"] = [f"solo{i}" for i in range(len(more_singles))]
    below_half = position_bias(
        pd.concat([both, more_singles], ignore_index=True)
    )
    assert below_half.design == "randomised"


# --------------------------------------------------------------------------
# position_bias, the randomised branch
# --------------------------------------------------------------------------

def test_position_a_rate_and_counts():
    rng = np.random.default_rng(46)
    frame = randomised_frame(200, 0.65, rng)
    wins = int((frame["winner"] == frame["option_a"]).sum())

    r = position_bias(frame)

    assert r.n_a_wins == wins
    assert r.n_decisive == 200
    assert r.position_a_rate == pytest.approx(wins / 200)
    assert r.estimate == pytest.approx(r.position_a_rate)


def test_binomial_p_value_matches_a_hand_written_exact_test():
    """Against binomial coefficients summed in pure Python. scipy cannot
    have taught this reference anything."""
    for seed, rate, n in [(47, 0.5, 60), (48, 0.62, 200), (49, 0.8, 45)]:
        rng = np.random.default_rng(seed)
        frame = randomised_frame(n, rate, rng)
        wins = int((frame["winner"] == frame["option_a"]).sum())

        r = position_bias(frame)

        assert r.p_value == pytest.approx(exact_two_sided_p(wins, n), abs=1e-12)


def test_interval_matches_statsmodels_clopper_pearson():
    """The randomised interval is Clopper-Pearson, the exact binomial
    interval, since the exact binomial p-value is printed beside it. It was
    Wilson, matched against statsmodels' Wilson at the same tolerance."""
    rng = np.random.default_rng(50)
    frame = randomised_frame(180, 0.6, rng)
    wins = int((frame["winner"] == frame["option_a"]).sum())
    lo, hi = proportion_confint(wins, 180, alpha=0.05, method="beta")

    r = position_bias(frame)

    assert r.ci_low == pytest.approx(lo, abs=1e-9)
    assert r.ci_high == pytest.approx(hi, abs=1e-9)


def test_an_unbiased_judge_covers_a_half():
    """Built with exactly 200 wins each way rather than drawn at 0.5.

    A 95% interval on data drawn from the null misses the null 5% of the
    time, so a drawn fixture would fail on one seed in twenty and the test
    would be reporting the draw rather than the arithmetic.
    """
    rng = np.random.default_rng(51)
    frame = randomised_frame(400, 0.5, rng)
    winners = list(frame["option_a"][:200]) + list(frame["option_b"][200:])
    frame["winner"] = winners

    r = position_bias(frame)

    assert r.n_a_wins == 200
    assert r.position_a_rate == pytest.approx(0.5)
    assert r.ci_low < 0.5 < r.ci_high
    assert r.p_value == pytest.approx(1.0)
    assert "cannot" in r.summary().lower() or "no position" in r.summary().lower()


def test_a_first_position_judge_is_caught():
    rng = np.random.default_rng(52)
    frame = randomised_frame(400, 0.72, rng)

    r = position_bias(frame)

    assert r.p_value < 0.001
    assert r.ci_low > 0.5
    assert r.has_position_effect
    assert RANDOMISED_CLEARS_A_HALF in r.summary()
    assert RANDOMISED_INCLUDES_A_HALF not in r.summary()


def test_the_randomised_branch_states_what_it_assumes():
    """The test cannot see whether order was randomised. If it was not, the
    same number appears when one system is simply better, and the summary
    has to say so.
    """
    rng = np.random.default_rng(53)
    r = position_bias(randomised_frame(120, 0.6, rng))
    assert "randomis" in r.summary().lower()
    assert "assum" in r.summary().lower()


def test_ties_are_dropped_and_counted():
    rng = np.random.default_rng(54)
    frame = randomised_frame(100, 0.6, rng)
    frame.loc[:9, "winner"] = None

    r = position_bias(frame)

    assert r.n_ties == 10
    assert r.n_decisive == 90
    assert "10" in r.summary()


def test_one_tie_is_counted_in_the_singular():
    """One tie in a hundred judgements. The summary said "1 judgements were
    ties and are left out". Compared whole, so the numbers are pinned with
    the grammar."""
    rng = np.random.default_rng(54)
    frame = randomised_frame(100, 0.6, rng)
    frame.loc[0, "winner"] = None

    r = position_bias(frame)

    assert (r.design, r.n_both_orders, r.n_ties) == ("randomised", 0, 1)
    assert r.summary() == (
        "Each pair was judged once, so this reports the position-A win rate. "
        "Position A won 61.6% of 99 judgements (95% CI: 51.3% to 71.2%, "
        "exact binomial p=0.0265). The interval clears 50%, so the judge "
        "favours whichever output it sees first. This assumes presentation "
        "order was randomised, which the data cannot confirm. If the same "
        "system sat in position A each time, the same number appears when "
        "that system is simply better. 1 judgement was a tie and is left out "
        "of the rates above."
    )


def test_consistency_is_undefined_in_the_randomised_branch():
    """There is nothing to be consistent with when each pair was judged once."""
    rng = np.random.default_rng(55)
    r = position_bias(randomised_frame(100, 0.5, rng))

    assert np.isnan(r.consistency_rate)
    assert "consistency" not in r.summary().lower()


# --------------------------------------------------------------------------
# position_bias, the both-orders branch
# --------------------------------------------------------------------------

def test_consistency_rate_counts_pairs_where_the_same_output_won():
    rng = np.random.default_rng(56)
    frame = both_orders_frame(200, consistency=0.75, rng=rng)

    r = position_bias(frame)

    assert_consistency_counts_outputs(r, frame)
    assert r.estimate == pytest.approx(r.consistency_rate)


def test_a_perfectly_consistent_judge_scores_one():
    rng = np.random.default_rng(57)
    frame = both_orders_frame(100, consistency=1.0, rng=rng)

    r = position_bias(frame)

    assert r.consistency_rate == pytest.approx(1.0)
    assert r.n_decisive == 0
    assert np.isnan(r.position_a_rate)
    assert np.isnan(r.p_value)


def test_a_judge_that_always_picks_the_first_output_scores_zero():
    """The pure position case. It never picks the same output twice, and
    every flip goes to whatever was shown first."""
    rng = np.random.default_rng(58)
    frame = both_orders_frame(100, consistency=0.0, rng=rng, first_share=1.0)

    r = position_bias(frame)

    assert r.consistency_rate == pytest.approx(0.0)
    assert r.position_a_rate == pytest.approx(1.0)
    assert r.n_decisive == 100
    assert r.p_value < 1e-20

    # The verdict, not just the numbers behind it. Every flip went to the
    # first-shown output, so this is the strongest position effect the
    # design can produce and the report has to name it as one.
    assert r.has_position_effect
    assert CALLS_IT_POSITION_BIAS in r.summary()
    assert CANNOT_SHOW_A_DIRECTION not in r.summary()


def test_flips_that_are_noise_split_evenly_across_positions():
    """An inconsistent judge is not automatically a position-biased one.

    The flips have a direction and it is the direction that says which.

    The band is four standard errors on the flip count rather than a fixed
    0.4 to 0.6. At 2000 pairs about a thousand pairs flip, which puts four
    standard errors at roughly plus or minus 0.063, so the assertion is
    about six failures in a hundred thousand seeds. The earlier version
    asserted a fixed band worth 2.8 standard errors on 200 flips, which is
    around one seed in two hundred.
    """
    rng = np.random.default_rng(59)
    frame = both_orders_frame(2000, consistency=0.5, rng=rng, first_share=0.5)

    r = position_bias(frame)

    assert r.consistency_rate < 0.7
    assert r.n_decisive > 800
    margin = 4 * math.sqrt(0.25 / r.n_decisive)
    assert margin < 0.08, f"the band grew to {margin:.3f}, tighten the fixture"
    assert abs(r.position_a_rate - 0.5) < margin
    assert r.p_value > 1e-5

    # The other half of the claim. An unsteady judge must not be reported as
    # a position-biased one, and this is the pair of assertions that stops
    # the two branches collapsing into whichever one the fixture happens to
    # reach.
    assert not r.has_position_effect
    assert CANNOT_SHOW_A_DIRECTION in r.summary()
    assert CALLS_IT_POSITION_BIAS not in r.summary()


def test_the_both_orders_summary_reports_both_numbers():
    rng = np.random.default_rng(60)
    frame = both_orders_frame(200, consistency=0.6, rng=rng, first_share=0.9)

    r = position_bias(frame)
    text = r.summary().lower()

    assert "consistency" in text
    assert f"{r.consistency_rate * 100:.1f}%" in r.summary()
    assert "flip" in text
    assert str(r.n_decisive) in r.summary()


def test_consistency_interval_matches_statsmodels_wilson():
    rng = np.random.default_rng(61)
    frame = both_orders_frame(150, consistency=0.7, rng=rng)
    same = sum(
        rows["winner"].iloc[0] == rows["winner"].iloc[1]
        for _, rows in frame.groupby("pair_id", sort=False)
    )
    lo, hi = proportion_confint(same, 150, alpha=0.05, method="wilson")

    r = position_bias(frame)

    assert r.ci_low == pytest.approx(lo, abs=1e-9)
    assert r.ci_high == pytest.approx(hi, abs=1e-9)


def test_a_tied_judgement_removes_its_pair_from_the_consistency_rate():
    rng = np.random.default_rng(62)
    frame = both_orders_frame(60, consistency=0.8, rng=rng)
    frame.loc[0, "winner"] = None

    r = position_bias(frame)

    assert r.n_ties == 1
    assert r.n_pairs_scored == 59


# --------------------------------------------------------------------------
# position_bias with nothing to score
#
# When every judgement that could count is a tie there is no rate, no
# interval and no verdict. The summary printed "nan%" and went on to a
# verdict, so these compare the whole summary.
# --------------------------------------------------------------------------

def test_a_randomised_frame_of_ties_reports_no_rate():
    """Three pairs judged once, each a tie. It said "Position A won nan% of
    0 judgements" and then that the interval includes 50%, when there was
    no interval."""
    frame = pd.DataFrame(
        [
            ("p0", "x", "y", None),
            ("p1", "u", "v", None),
            ("p2", "s", "t", None),
        ],
        columns=COMPARISON_COLUMNS,
    )
    r = position_bias(frame)
    assert r.design == "randomised"
    assert np.isnan(r.estimate)
    assert r.n_decisive == 0
    assert not r.has_position_effect
    assert r.summary() == (
        "Each pair was judged once, so this would report the position-A win "
        "rate. Every judgement was a tie, so there is no rate to report and "
        "nothing here tests position."
    )


def test_a_randomised_frame_of_ties_still_counts_a_pair_run_in_reverse():
    """Three pairs, every judgement a tie, and one pair also run in the
    reverse order. One of three is under half, so the design stays
    randomised, and the summary still mentions the pair run both ways. That
    pair was judged twice, so the summary does not say each pair was judged
    once."""
    frame = pd.DataFrame(
        [
            ("p0", "x", "y", None), ("p0", "y", "x", None),
            ("p1", "u", "v", None),
            ("p2", "s", "t", None),
        ],
        columns=COMPARISON_COLUMNS,
    )
    r = position_bias(frame)
    assert r.design == "randomised"
    assert r.n_decisive == 0
    assert r.n_both_orders == 1
    assert r.summary() == (
        "This would count one judgement from each pair and report the "
        "position-A win rate. Every judgement was a tie, so there is no rate "
        "to report and nothing here tests position. 1 pair was also run in "
        "the reverse order, too few to change which analysis applies."
    )


def test_a_both_orders_frame_with_a_tie_in_every_pair_reports_no_rate():
    """Two pairs run both ways, each with a tie on one side, and one pair
    judged once with a winner. The single pair is set aside under this
    design, so no pair is scored. It said "on nan% of 0 pairs" and "It never
    flipped"."""
    frame = pd.DataFrame(
        [
            ("p0", "x", "y", "x"), ("p0", "y", "x", None),
            ("p1", "u", "v", None), ("p1", "v", "u", "u"),
            ("p2", "s", "t", "s"),
        ],
        columns=COMPARISON_COLUMNS,
    )
    r = position_bias(frame)
    assert r.design == "both_orders"
    assert r.n_pairs_scored == 0
    assert r.n_both_orders == 2
    assert not r.has_position_effect
    assert r.summary() == (
        "2 of 3 pairs were run in both orders, so this would report the "
        "consistency rate. In every pair run both ways, the judge called a "
        "tie every time in at least one of the two orders, so no pair could "
        "be scored and there is no rate to report. Nothing here tests "
        "position."
    )


# --------------------------------------------------------------------------
# position_bias on a pair judged more than once in an order
#
# A pair's ties are set aside before its couple is formed, so it is scored
# on its first two remaining judgements that are reverses. The couple used
# to be formed first and the pair skipped if either side was a tie, which
# dropped a pair with a tied first couple and a decisive later one.
# --------------------------------------------------------------------------

def test_a_tied_first_couple_does_not_hide_a_decisive_later_one():
    """x/y tie, y/x tie, then x/y and y/x both name x. The pair was
    skipped, and the summary said it had a tie in one of its two
    judgements. It had four, and the last two decide it."""
    frame = pd.DataFrame(
        [
            ("p0", "x", "y", None), ("p0", "y", "x", None),
            ("p0", "x", "y", "x"), ("p0", "y", "x", "x"),
        ],
        columns=COMPARISON_COLUMNS,
    )
    r = position_bias(frame)
    assert r.design == "both_orders"
    assert r.n_pairs_scored == 1
    assert r.consistency_rate == 1.0
    assert r.n_ties == 2
    assert r.summary() == (
        "1 of 1 pair was run in both orders, so this reports the consistency "
        "rate. The judge named the same output under both orderings on "
        "100.0% of 1 pair (95% CI: 20.7% to 100.0%). It never flipped, so "
        "there is no direction to test and nothing here points at position. "
        "2 judgements were ties and are left out of the rates above."
    )


def test_a_pair_scored_on_a_later_couple_changes_the_figures():
    """Two ordinary consistent pairs, and a third whose first reversed
    couple is two ties and whose next couple flips to the output shown
    first. The old rule scored 2 pairs at 100.0% and said it never
    flipped."""
    frame = pd.DataFrame(
        [
            ("p0", "u", "v", "u"), ("p0", "v", "u", "u"),
            ("p1", "s", "t", "t"), ("p1", "t", "s", "t"),
            ("p2", "x", "y", None), ("p2", "y", "x", None),
            ("p2", "x", "y", "x"), ("p2", "y", "x", "y"),
        ],
        columns=COMPARISON_COLUMNS,
    )
    r = position_bias(frame)
    assert r.n_pairs_scored == 3
    assert r.n_decisive == 1
    assert r.summary() == (
        "3 of 3 pairs were run in both orders, so this reports the "
        "consistency rate. The judge named the same output under both "
        "orderings on 66.7% of 3 pairs (95% CI: 20.8% to 93.9%). Of the 1 "
        "pair it flipped on, 1 went to whichever output was shown first "
        "(100.0%, 95% CI: 2.5% to 100.0%, exact binomial p=1.0000). At 1 "
        "flip no outcome can clear 50% at 95%. If it went to one position, "
        "the exact binomial test would give p=1.0000, and it needs at least 6 "
        "flips to reject a half. So this check could not test the direction "
        "of the flips. That does not mean the judge is free of position bias. "
        "Inconsistency is its own problem and does not become position bias "
        "without a direction. 2 judgements were ties and are left out of the "
        "rates above."
    )


def test_a_pair_judged_twice_each_way_is_scored_on_its_first_couple():
    """No ties. The first couple names x both times and the second flips.
    Only the first couple counts, so the pair is consistent."""
    frame = pd.DataFrame(
        [
            ("p0", "x", "y", "x"), ("p0", "y", "x", "x"),
            ("p0", "x", "y", "x"), ("p0", "y", "x", "y"),
        ],
        columns=COMPARISON_COLUMNS,
    )
    r = position_bias(frame)
    assert r.n_pairs_scored == 1
    assert r.consistency_rate == 1.0
    assert r.n_decisive == 0


def test_a_pair_tied_every_time_in_one_order_stays_unscored():
    """Twice in each order, and every y/x judgement a tie. Setting the
    ties aside leaves no couple, so the pair cannot be scored."""
    frame = pd.DataFrame(
        [
            ("p0", "x", "y", "x"), ("p0", "y", "x", None),
            ("p0", "x", "y", "x"), ("p0", "y", "x", None),
        ],
        columns=COMPARISON_COLUMNS,
    )
    r = position_bias(frame)
    assert r.design == "both_orders"
    assert r.n_pairs_scored == 0
    assert r.summary() == (
        "1 of 1 pair was run in both orders, so this would report the "
        "consistency rate. In every pair run both ways, the judge called a "
        "tie every time in at least one of the two orders, so no pair could "
        "be scored and there is no rate to report. Nothing here tests "
        "position."
    )


# --------------------------------------------------------------------------
# position_bias input handling
# --------------------------------------------------------------------------

def test_position_bias_rejects_missing_columns():
    frame = pd.DataFrame({"pair_id": ["p"], "winner": ["x"]})
    with pytest.raises(ValueError, match="option_a"):
        position_bias(frame)


def test_position_bias_rejects_a_winner_that_was_not_on_offer():
    rng = np.random.default_rng(63)
    frame = randomised_frame(20, 0.5, rng)
    frame.loc[5, "winner"] = "somebody-else"

    with pytest.raises(ValueError, match="winner"):
        position_bias(frame)


def test_position_bias_rejects_a_pair_against_itself():
    frame = pd.DataFrame(
        [("p0", "x", "x", "x")], columns=COMPARISON_COLUMNS
    )
    with pytest.raises(ValueError, match="same output"):
        position_bias(frame)


def test_position_bias_rejects_an_empty_frame():
    with pytest.raises(ValueError, match="empty"):
        position_bias(pd.DataFrame(columns=COMPARISON_COLUMNS))


def test_position_bias_ignores_the_seed():
    """Neither interval here is drawn by resampling, so nothing is random.
    The argument exists to match the rest of the package and must not change
    an answer.
    """
    rng = np.random.default_rng(64)
    frame = randomised_frame(120, 0.6, rng)

    one = position_bias(frame, seed=1)
    two = position_bias(frame, seed=999)

    # field by field rather than == on the dataclass, because the unused
    # half of the result is NaN and NaN is not equal to itself
    for field in one.__dataclass_fields__:
        a, b = getattr(one, field), getattr(two, field)
        if isinstance(a, float) and np.isnan(a):
            assert np.isnan(b), field
        else:
            assert a == b, field


def test_position_bias_does_not_mutate_the_frame():
    rng = np.random.default_rng(65)
    frame = both_orders_frame(30, 0.7, rng)
    before = frame.copy()

    position_bias(frame)

    pd.testing.assert_frame_equal(frame, before)


# --------------------------------------------------------------------------
# position_bias on pairs judged more than once
#
# Repeats of one pair are not independent. Five pairs judged eight times
# each used to count as forty judgements, with p below 0.0001, beside the
# sentence "Each pair was judged once". Each pair now gives one judgement.
# --------------------------------------------------------------------------

def test_repeats_of_a_pair_are_left_out_and_counted():
    """Five pairs, each judged eight times the same way. Five of five
    cannot reject a half at 95%, since 2 * 0.5 ** 5 = 0.0625, however often
    the five are repeated."""
    once = exact_randomised_frame(5, 5)
    r = position_bias(pd.concat([once] * 8, ignore_index=True))

    assert (r.design, r.n_pairs, r.n_pairs_scored) == ("randomised", 5, 5)
    assert (r.n_decisive, r.n_judgements, r.n_repeats) == (5, 5, 35)
    assert r.p_value == pytest.approx(2 * 0.5 ** 5)
    assert r.status == "too_few_to_test"
    assert not r.has_position_effect
    text = r.summary()
    assert "judged once" not in text
    assert text.startswith(
        "This counts one judgement from each pair and reports the position-A "
        "win rate. Position A won 100.0% of 5 judgements "
    )
    assert text.endswith(
        " 35 repeat judgements of pairs already counted were left out, since "
        "repeats of one pair are not independent."
    )


def test_repeating_every_judgement_changes_no_figure():
    """The rate, the interval and the p-value are those of one judgement a
    pair, whatever the later rows say."""
    once = exact_randomised_frame(31, 50)
    later = once.assign(winner=once["option_b"])
    r = position_bias(pd.concat([once, later, later], ignore_index=True))
    plain = position_bias(once)

    assert (r.n_a_wins, r.n_decisive) == (31, 50)
    for name in ("estimate", "ci_low", "ci_high", "p_value", "n_judgements"):
        assert getattr(r, name) == getattr(plain, name), name
    assert (r.n_repeats, plain.n_repeats) == (100, 0)
    assert plain.summary().startswith("Each pair was judged once, ")


def test_a_tie_does_not_stand_in_for_a_later_decisive_judgement():
    """Ties are set aside first, as they are in the both-orders design. The
    first pair is a tie and then a pick of its first output, so it counts as
    that pick. The pick after it is a repeat. The second pair is two ties."""
    frame = pd.DataFrame(
        [
            ("p0", "x", "y", None), ("p0", "x", "y", "x"),
            ("p0", "x", "y", "y"),
            ("p1", "u", "v", None), ("p1", "u", "v", None),
            ("p2", "s", "t", "t"),
        ],
        columns=COMPARISON_COLUMNS,
    )
    r = position_bias(frame)
    assert (r.n_a_wins, r.n_decisive, r.n_pairs) == (1, 2, 3)
    assert (r.n_ties, r.n_repeats) == (3, 1)
    # The count the summary prints the rate over, with the ties it names.
    assert r.n_judgements == r.n_decisive + r.n_ties == 5
    assert r.n_judgements + r.n_repeats == len(frame)
    text = r.summary()
    assert "of 2 judgements" in text
    assert "judged once" not in text
    assert text.endswith(
        " 1 repeat judgement of a pair already counted was left out, since "
        "repeats of one pair are not independent. 3 judgements were ties and "
        "are left out of the rates above."
    )


def test_one_tie_beside_a_decisive_judgement_is_not_called_judged_once():
    """Two rows for one pair and no repeat, since one of them is a tie."""
    frame = pd.DataFrame(
        [("p0", "x", "y", None), ("p0", "x", "y", "x"), ("p1", "u", "v", "u")],
        columns=COMPARISON_COLUMNS,
    )
    r = position_bias(frame)
    assert (r.n_pairs, r.n_judgements, r.n_repeats) == (2, 3, 0)
    assert "judged once" not in r.summary()


def test_the_both_orders_summary_counts_the_repeats_it_left_out():
    """One pair judged three times in one order and once in the other, and
    one pair run once each way. The couple is the first x/y and the y/x, so
    two decisive judgements of the first pair go unused. Nothing said so."""
    frame = pd.DataFrame(
        [
            ("p0", "x", "y", "x"), ("p0", "x", "y", "x"),
            ("p0", "x", "y", "y"), ("p0", "y", "x", "x"),
            ("p1", "u", "v", "u"), ("p1", "v", "u", "u"),
        ],
        columns=COMPARISON_COLUMNS,
    )
    r = position_bias(frame)
    assert (r.design, r.n_pairs_scored) == ("both_orders", 2)
    assert (r.n_judgements, r.n_repeats) == (4, 2)
    assert (
        " 2 repeat judgements of pairs already counted were left out, since "
        "repeats of one pair are not independent."
    ) in r.summary()


def test_repeats_do_not_raise_the_false_alarm_rate():
    """12 pairs and a judge with no position effect, each judgement copied
    eight times. Seed 4021, 400 frames. The exact test at 12 judgements
    rejects at 0 to 2 and 10 to 12, which has probability 0.0386, and 3.29
    standard errors of that in 400 frames is 0.0317. Counting the copies
    rejected in more than a third of frames."""
    from scipy import stats as sp_stats

    nominal = 2 * sp_stats.binom.cdf(2, 12, 0.5)
    assert nominal == pytest.approx(0.0386, abs=5e-5)
    rng = np.random.default_rng(4021)
    fired = 0
    for _ in range(400):
        once = randomised_frame(12, 0.5, rng)
        r = position_bias(pd.concat([once] * 8, ignore_index=True))
        fired += r.has_position_effect
    assert fired / 400 <= nominal + 3.29 * math.sqrt(
        nominal * (1 - nominal) / 400
    )


def test_a_position_result_built_without_the_repeat_count_reads_as_before():
    """n_repeats defaults to 0, so a result built by hand with the older
    fields keeps the summary it had."""
    fields = dataclasses.asdict(position_bias(exact_randomised_frame(31, 50)))
    plain = PositionBias(**fields)
    del fields["n_repeats"]
    assert PositionBias(**fields).summary() == plain.summary()
    assert PositionBias(**fields).n_repeats == 0


# --------------------------------------------------------------------------
# position_bias, one pair_id for each pair of outputs
#
# A prompt id over three pairings was read as one pair judged six times, so
# 120 of 180 judgements went unread and the summary said the judge never
# flipped.
# --------------------------------------------------------------------------

def three_systems_by_prompt(pair_id):
    """30 prompts, three systems, every pairing judged in both orders. The
    judge keeps its verdict on A against B and takes the first answer shown
    on the other two pairings."""
    rows = []
    for q in range(30):
        for one, two in (("A", "B"), ("A", "C"), ("B", "C")):
            steady = (one, two) == ("A", "B")
            rows.append((pair_id(q, one, two), one, two, one))
            rows.append((pair_id(q, one, two), two, one,
                         one if steady else two))
    return pd.DataFrame(rows, columns=COMPARISON_COLUMNS)


def test_a_pair_id_over_several_pairings_is_refused_by_name():
    with pytest.raises(ValueError) as refused:
        position_bias(three_systems_by_prompt(lambda q, one, two: f"q{q}"))
    message = str(refused.value)
    assert message.startswith(
        "pair_id must stand for one pair of outputs, and 30 of 30 ids cover "
        "more than one. Pair 'q0' holds 'A' against 'B' and 'A' against 'C'."
    )
    assert "Give each pairing its own id" in message


def test_one_id_for_each_pairing_reads_every_judgement():
    r = position_bias(
        three_systems_by_prompt(lambda q, one, two: f"q{q}-{one}-{two}")
    )
    assert (r.n_pairs, r.n_pairs_scored, r.n_judgements) == (90, 90, 180)
    assert (r.n_decisive, r.n_a_wins) == (60, 60)
    assert r.has_position_effect


def test_one_pair_id_over_two_pairings_among_many_is_found():
    """One bad id in 40, in the randomised design, with a tie on the second
    pairing. The tie is still a row for another pair of outputs."""
    frame = randomised_frame(40, 0.5, np.random.default_rng(90))
    frame = pd.concat([frame, pd.DataFrame(
        [("p7", "p7y", "other", None)], columns=COMPARISON_COLUMNS
    )], ignore_index=True)
    with pytest.raises(ValueError, match=re.escape(
        "and 1 of 40 ids covers more than one. Pair 'p7' holds 'p7x' against "
        "'p7y' and 'p7y' against 'other'."
    )):
        position_bias(frame)


def test_a_pair_id_over_pairings_of_long_answers_quotes_them_briefly():
    """The options can be the answers themselves. The refusal quotes four
    of them, so each is cut to 40 characters, as the other refusals that
    quote the caller's data are."""
    answers = [f"Answer {i} from the ward log. " + "more text " * 300
               for i in range(3)]
    frame = pd.DataFrame(
        [("q0", answers[0], answers[1], answers[0]),
         ("q0", answers[0], answers[2], answers[2])],
        columns=COMPARISON_COLUMNS,
    )
    with pytest.raises(ValueError) as refused:
        position_bias(frame)
    message = str(refused.value)
    assert message.startswith("pair_id must stand for one pair of outputs")
    assert "more text more text more text" not in message
    assert message.count("Answer 0 from the ward log") == 2
    assert len(message) < 500


def test_a_winner_not_on_offer_quotes_long_answers_briefly():
    """The winner and both options can be whole answers of 3,000 characters.
    The refusal quotes each cut to 40 characters, the last three of them
    dots, as the pair_id refusal does."""
    answers = [f"Answer {i} from the ward log. " + "more text " * 300
               for i in range(3)]
    frame = pd.DataFrame(
        [("q0", answers[0], answers[1], answers[2])],
        columns=COMPARISON_COLUMNS,
    )
    with pytest.raises(ValueError) as refused:
        position_bias(frame)
    cut = [answer[:37] + "..." for answer in answers]
    assert cut[2] == "Answer 2 from the ward log. more text..."
    assert str(refused.value) == (
        f"comparisons has a winner that was not on offer: pair 'q0' names "
        f"{cut[2]!r}, which is neither {cut[0]!r} nor {cut[1]!r}. Leave "
        f"winner empty to record a tie."
    )


# --------------------------------------------------------------------------
# Two outputs that read the same once cut are shown where they differ. A
# winner that is a near copy of an option is the likeliest cause of the
# refusal, and cut to 40 characters the two printed the same.
# --------------------------------------------------------------------------

NEAR_COPY = "The patient should take 5 mg of drug X twice a day with food.\n"
OTHER_ANSWER = "The patient should stop drug X at once and see a doctor today."


def test_a_winner_that_drops_the_last_character_of_an_option_is_told_apart():
    """The winner is option_a without its closing newline. Cut to 40
    characters, both read 'The patient should take 5 mg of drug ...'. They
    first differ at index 61, so each is shown again from index 44, 17
    characters before it, after dots for the part left out."""
    frame = pd.DataFrame(
        [("q0", NEAR_COPY, OTHER_ANSWER, NEAR_COPY.strip()),
         ("q1", OTHER_ANSWER, NEAR_COPY, NEAR_COPY)],
        columns=COMPARISON_COLUMNS,
    )
    with pytest.raises(ValueError) as refused:
        position_bias(frame)
    assert str(refused.value) == (
        "comparisons has a winner that was not on offer: pair 'q0' names "
        "'The patient should take 5 mg of drug ... a day with food.', which "
        "is neither 'The patient should take 5 mg of drug ... a day with "
        "food.\\n' nor 'The patient should stop drug X at onc...'. Leave "
        "winner empty to record a tie."
    )


def test_a_winner_and_an_option_that_part_just_past_the_cut_are_shown_whole():
    """They share their first 37 characters and differ in the last four.
    Shown again from where the cut ended, each of 41 characters is whole."""
    winner, offered = "x" * 37 + "AAAA", "x" * 37 + "CCCC"
    frame = pd.DataFrame(
        [("q0", offered, "y" * 50, winner)], columns=COMPARISON_COLUMNS,
    )
    with pytest.raises(ValueError) as refused:
        position_bias(frame)
    assert str(refused.value) == (
        f"comparisons has a winner that was not on offer: pair 'q0' names "
        f"'{'x' * 37}AAAA', which is neither '{'x' * 37}CCCC' nor "
        f"'{'y' * 37}...'. Leave winner empty to record a tie."
    )


@pytest.mark.parametrize("shared, shown", [
    (57, lambda text: text),
    (58, lambda text: text[:37] + "..." + text[41:]),
], ids=["gap-of-three-is-shown", "gap-of-four-is-dots"])
def test_a_gap_of_three_characters_is_shown_and_four_become_dots(
    shared, shown
):
    """The winner and option_a share their first ``shared`` characters and
    end in four that differ. The second part starts 17 before the first
    difference. At 57 that is index 40, and dots would stand for the three
    characters from 37 to 40, so they are shown and each answer reads whole.
    At 58 it is index 41, and the four characters from 37 to 41 become
    dots."""
    winner, offered = "x" * shared + "AAAA", "x" * shared + "CCCC"
    frame = pd.DataFrame(
        [("q0", offered, "y" * 50, winner)], columns=COMPARISON_COLUMNS,
    )
    with pytest.raises(ValueError) as refused:
        position_bias(frame)
    assert str(refused.value) == (
        f"comparisons has a winner that was not on offer: pair 'q0' names "
        f"{shown(winner)!r}, which is neither {shown(offered)!r} nor "
        f"'{'y' * 37}...'. Leave winner empty to record a tie."
    )


def test_long_answers_that_part_deep_inside_are_shown_where_they_part():
    """Answers of 3,026 characters. The winner is option_a with the space
    at index 1,500 changed to X. Each of the two is shown as its first 37
    characters, dots, 37 characters from index 1,483, which is 17 before
    the change, and dots. option_b reads differently once cut, so it is cut
    as usual."""
    base = "Answer from the ward log. " + "more text " * 300
    assert (len(base), base[1500]) == (3026, " ")
    winner = base[:1500] + "X" + base[1501:]
    other = "Another answer entirely. " + "more text " * 300
    frame = pd.DataFrame(
        [("q0", base, other, winner)], columns=COMPARISON_COLUMNS,
    )
    with pytest.raises(ValueError) as refused:
        position_bias(frame)

    def shown(text):
        return text[:37] + "..." + text[1483:1520] + "..."

    message = str(refused.value)
    assert message == (
        f"comparisons has a winner that was not on offer: pair 'q0' names "
        f"{shown(winner)!r}, which is neither {shown(base)!r} nor "
        f"{other[:37] + '...'!r}. Leave winner empty to record a tie."
    )
    assert "X" in shown(winner) and shown(winner) != shown(base)
    assert len(message) < 400


def test_a_pair_id_over_near_copies_shows_the_two_pairs_apart():
    """Two rows under one id offer answers that differ only in their last
    words, food against water. Cut to 40 characters the two pairs printed
    the same. They first differ at index 56, and 17 before that is index
    39. Dots there would stand for only two characters, so each answer is
    shown on from index 37, where its cut ended, which shows it whole."""
    water = "The patient should take 5 mg of drug X twice a day with water."
    frame = pd.DataFrame(
        [("q0", NEAR_COPY, OTHER_ANSWER, NEAR_COPY),
         ("q0", water, OTHER_ANSWER, water)],
        columns=COMPARISON_COLUMNS,
    )
    with pytest.raises(ValueError) as refused:
        position_bias(frame)
    assert str(refused.value) == (
        "pair_id must stand for one pair of outputs, and 1 of 1 id covers "
        "more than one. Pair 'q0' holds 'The patient should take 5 mg of "
        "drug X twice a day with food.\\n' against 'The patient should stop "
        "drug X at onc...' and 'The patient should take 5 mg of drug X twice "
        "a day with water.' against 'The patient should stop drug X at "
        "onc...'. Rows that share a pair_id are read as repeats of one pair. "
        "Give each pairing its own id, such as the prompt id joined to the "
        "two option names."
    )


def test_picks_that_differ_only_at_the_end_are_shown_apart():
    """Three answer texts passed as picks, alike up to their last word. Cut
    to 40 characters the three examples printed the same."""
    stem = "The patient was seen on the ward and said " + "more " * 40
    picks = [stem + word for word in ("yes", "no", "maybe")]
    with pytest.raises(ValueError) as refused:
        length_bias(picks, np.ones((3, 2)))
    start = len(stem) - 17
    shown = [repr(p[:37] + "..." + p[start:]) for p in picks]
    assert len(set(shown)) == 3
    assert str(refused.value).endswith(
        f"Got 3 distinct values, {shown[0]}, {shown[1]} and {shown[2]}."
    )


def test_an_output_against_itself_quotes_a_long_pair_id_briefly():
    answer = "Answer 0 from the ward log. " + "more text " * 300
    frame = pd.DataFrame(
        [(answer, "A", "A", "A")], columns=COMPARISON_COLUMNS,
    )
    with pytest.raises(ValueError) as refused:
        position_bias(frame)
    assert str(refused.value) == (
        "comparisons pits an output against itself on pair 'Answer 0 from "
        "the ward log. more text...', where both sides are the same output. "
        "There is no position to measure on a pair like that."
    )


def _near_copies(rng):
    """Two to four strings that share long stretches, and sometimes a
    repeat of the first."""
    pieces = np.array(["a", "b", "more text ", "\n"])
    stem = "".join(rng.choice(pieces, size=int(rng.integers(0, 60))))
    values = [
        stem + "".join(rng.choice(pieces, size=int(rng.integers(0, 40))))
        for _ in range(int(rng.integers(2, 5)))
    ]
    if rng.random() < 0.3:
        values.append(values[0])
    return values


def test_values_quoted_side_by_side_never_read_the_same():
    """Brute force over 3,000 seeded sets of values built to share long
    stretches, from two letters, a newline and a repeated phrase, plus four
    answers in two near-copy pairs that part at the same depth. Two
    different values are never quoted the same and equal ones always are.
    A value no other one reads like once cut keeps its cut quote. Each
    quote holds at most 40 characters for every distinct value beside it,
    the first cut and then one more part each time a group splits."""
    import ast
    from itertools import combinations

    from evalaudit import judge as judge_module

    rng = np.random.default_rng(7)
    stem, middle = "s" * 50, "more text " * 20
    cases = [_near_copies(rng) for _ in range(3000)] + [[
        stem + "A" + middle + "1", stem + "B" + middle + "1",
        stem + "A" + middle + "2", stem + "B" + middle + "2",
    ]]
    for values in cases:
        quoted = judge_module._quoted_apart(values)
        cut = [judge_module._quoted(v) for v in values]
        for i, j in combinations(range(len(values)), 2):
            assert (quoted[i] == quoted[j]) == (values[i] == values[j]), (
                values, quoted)
        distinct = len(set(values))
        for i, value in enumerate(values):
            if {v for v, c in zip(values, cut) if c == cut[i]} == {value}:
                assert quoted[i] == cut[i]
            assert len(ast.literal_eval(quoted[i])) <= 40 * distinct


def test_the_same_pair_in_either_order_is_one_pair_of_outputs():
    """Numbers equal in value are one output, so 1 and 1.0 do not make a
    second pair."""
    frame = pd.DataFrame(
        [(1, 1, 2, 1), (1, 2.0, 1.0, 1.0), (2, 2, 3, 2)],
        columns=COMPARISON_COLUMNS,
    ).astype(object)
    assert position_bias(frame).n_pairs == 2


# --------------------------------------------------------------------------
# position_bias refuses ids that mix strings with other types, as
# rater_agreement does. 40 pairs run both ways, with int ids in one file and
# str ids in the other, read as 80 pairs judged once.
# --------------------------------------------------------------------------

def test_a_pair_id_column_of_two_types_is_refused():
    frame = both_orders_frame(40, 0.4, np.random.default_rng(91),
                              first_share=0.5)
    number = [int(p[1:]) for p in frame["pair_id"]]
    ids = [str(n) if i % 2 else n for i, n in enumerate(number)]
    with pytest.raises(ValueError, match=re.escape(
        "pair_id must not mix strings with other types, got '0' (str) and 0 "
        "(int). Convert"
    )):
        position_bias(frame.assign(pair_id=pd.Series(ids, dtype=object)))
    assert position_bias(frame.assign(pair_id=number)).n_pairs == 40
    assert position_bias(
        frame.assign(pair_id=[str(n) for n in number])
    ).n_pairs == 40


@pytest.mark.parametrize("rows", [
    # Within one column.
    [("p0", 7, 8, 7), ("p1", "7", "8", "8")],
    # One column of numbers and one of text.
    [("p0", 7, "8", 7), ("p1", 9, "7", "7")],
], ids=["within-a-column", "across-the-two"])
def test_options_of_two_types_are_refused_across_both_columns(rows):
    frame = pd.DataFrame(rows, columns=COMPARISON_COLUMNS).astype(object)
    with pytest.raises(ValueError, match=re.escape(
        "option_a and option_b must not mix strings with other types, got "
    )):
        position_bias(frame)


@pytest.mark.parametrize("rows, text, other", [
    ([("p0", 7, 8, 7), ("p1", "7", "8", "8")], "'7'", "7"),
    ([("p0", 7, "8", 7), ("p1", 9, "7", "7")], "'8'", "7"),
], ids=["within-a-column", "across-the-two"])
def test_options_of_two_types_are_refused_in_words_that_fit_outputs(
    rows, text, other
):
    """The options name outputs, so the refusal ends on outputs and does
    not call them ids. It quotes the first text and the first number in
    option_a and then option_b."""
    frame = pd.DataFrame(rows, columns=COMPARISON_COLUMNS).astype(object)
    with pytest.raises(ValueError) as refused:
        position_bias(frame)
    assert str(refused.value) == (
        f"option_a and option_b must not mix strings with other types, got "
        f"{text} (str) and {other} (int). Convert both columns and the "
        f"winner column to one type, so that the same output cannot end up "
        f"as two different ones."
    )


def test_options_of_two_types_quote_a_long_answer_briefly():
    """A whole answer beside the int 7 put 3,028 characters into the
    refusal. It is cut to 40, as the other refusals cut what they quote."""
    answers = [f"Answer {i} from the ward log. " + "more text " * 300
               for i in range(2)]
    frame = pd.DataFrame(
        [("q0", answers[0], 7, 7), ("q1", answers[1], answers[0], answers[0])],
        columns=COMPARISON_COLUMNS,
    ).astype(object)
    with pytest.raises(ValueError) as refused:
        position_bias(frame)
    assert str(refused.value) == (
        "option_a and option_b must not mix strings with other types, got "
        "'Answer 0 from the ward log. more text...' (str) and 7 (int). "
        "Convert both columns and the winner column to one type, so that "
        "the same output cannot end up as two different ones."
    )


def test_options_of_two_types_quote_a_long_bytes_answer_briefly():
    """An answer of 3,528 bytes beside text answers. The bytes value is not
    a string, and it is cut to 40 characters as it prints, the last three
    of them dots, so the message stays short."""
    answer = b"Answer 0 from the ward log. " + b"more text " * 350
    assert len(answer) == 3528
    frame = pd.DataFrame(
        [("q0", "Answer 1", answer, "Answer 1"),
         ("q1", "Answer 2", "Answer 3", "Answer 3")],
        columns=COMPARISON_COLUMNS,
    ).astype(object)
    with pytest.raises(ValueError) as refused:
        position_bias(frame)
    message = str(refused.value)
    assert message == (
        "option_a and option_b must not mix strings with other types, got "
        "'Answer 1' (str) and b'Answer 0 from the ward log. more te... "
        "(bytes). Convert both columns and the winner column to one type, so "
        "that the same output cannot end up as two different ones."
    )
    assert "more text more text" not in message
    assert len(message) < 300


def test_pair_ids_of_two_types_quote_a_long_tuple_briefly():
    """A pair_id that is a tuple of 300 numbers, beside text ids. The tuple
    prints as about 1,400 characters and is cut to 40."""
    pair_id = tuple(range(300))
    assert len(repr(pair_id)) > 1000
    frame = pd.DataFrame(
        [(pair_id, "A1", "B1", "A1"), ("q1", "A2", "B2", "B2")],
        columns=COMPARISON_COLUMNS,
    ).astype(object)
    with pytest.raises(ValueError) as refused:
        position_bias(frame)
    message = str(refused.value)
    assert message == (
        "pair_id must not mix strings with other types, got 'q1' (str) and "
        "(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11... (tuple). Convert the column "
        "to one type, so that the same id cannot end up as two different "
        "ones."
    )
    assert "299" not in message
    assert len(message) < 250


# --------------------------------------------------------------------------
# 0.7.0, round five. A value that is not a string is cut as it prints, so
# it can end in the three dots of the cut. A refusal that put such a value
# last in a sentence added its own full stop and printed four dots, as in
# "nor (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1.... Leave winner empty". The
# dots of the cut now end the sentence. A value that is not cut keeps the
# full stop.
# --------------------------------------------------------------------------

def _as_cut(value):
    """A value that is not a string as a refusal quotes it, worked out here
    from its repr. Longer than 42 characters, it is cut to its first 37 and
    three dots."""
    text = repr(value)
    return text if len(text) <= 42 else text[:37] + "..."


_LONG_TUPLES = (tuple(range(100)), tuple(range(1, 101)), tuple(range(2, 102)))
_LONG_BYTES = (b"a" * 100, b"b" * 100, b"c" * 100)


@pytest.mark.parametrize("a, b, w, closing", [
    (*_LONG_TUPLES, ""), (*_LONG_BYTES, ""), (1, 2, 3, "."),
    ((0, 1), (1, 2), (2, 3), "."),
], ids=["long-tuples", "long-bytes", "ints", "short-tuples"])
def test_a_winner_not_on_offer_ends_on_the_dots_of_a_cut_value(
    a, b, w, closing
):
    frame = pd.DataFrame({
        "pair_id": [0, 1], "option_a": [a, a], "option_b": [b, b],
        "winner": [w, a],
    })
    with pytest.raises(ValueError) as refused:
        position_bias(frame)
    message = str(refused.value)
    assert message == (
        f"comparisons has a winner that was not on offer: pair 0 names "
        f"{_as_cut(w)}, which is neither {_as_cut(a)} nor "
        f"{_as_cut(b)}{closing} Leave winner empty to record a tie."
    )
    assert "...." not in message
    assert message.count(".. Leave") == (0 if closing else 1)


@pytest.mark.parametrize("a, b, w, closing", [
    (*_LONG_TUPLES, ""), (*_LONG_BYTES, ""), (1, 2, 3, "."),
], ids=["long-tuples", "long-bytes", "ints"])
def test_a_pair_id_over_two_pairs_ends_on_the_dots_of_a_cut_value(
    a, b, w, closing
):
    frame = pd.DataFrame({
        "pair_id": [0, 0], "option_a": [a, a], "option_b": [b, w],
        "winner": [a, a],
    })
    with pytest.raises(ValueError) as refused:
        position_bias(frame)
    message = str(refused.value)
    assert message == (
        f"pair_id must stand for one pair of outputs, and 1 of 1 id covers "
        f"more than one. Pair 0 holds {_as_cut(a)} against {_as_cut(b)} and "
        f"{_as_cut(a)} against {_as_cut(w)}{closing} Rows that share a "
        f"pair_id are read as repeats of one pair. Give each pairing its own "
        f"id, such as the prompt id joined to the two option names."
    )
    assert "...." not in message


# --------------------------------------------------------------------------
# length_bias, the preference model
# --------------------------------------------------------------------------

def test_preference_coefficient_matches_statsmodels():
    rng = np.random.default_rng(70)
    human, judge, lengths = quality_pairs(400, rng, judge_length_weight=0.004)

    r = length_bias(judge, lengths)
    coef, lo, hi, p = statsmodels_logit(lengths[:, 0] - lengths[:, 1], judge)

    assert r.coefficient == pytest.approx(coef, rel=1e-6, abs=1e-10)
    assert r.ci_low == pytest.approx(lo, rel=1e-5, abs=1e-9)
    assert r.ci_high == pytest.approx(hi, rel=1e-5, abs=1e-9)
    assert r.p_value == pytest.approx(p, rel=1e-5, abs=1e-12)


def test_the_predictor_is_the_signed_length_difference():
    """Not the absolute difference. A judge that favours longer answers and
    one that favours shorter ones are opposite findings, and an unsigned
    predictor cannot tell them apart.
    """
    rng = np.random.default_rng(71)
    _, judge, lengths = quality_pairs(500, rng, judge_length_weight=0.01)
    longer = length_bias(judge, lengths)

    swapped = length_bias(1 - judge, lengths)

    assert longer.coefficient > 0
    assert swapped.coefficient == pytest.approx(-longer.coefficient, rel=1e-6)


def test_a_judge_that_chases_length_gets_a_positive_coefficient():
    rng = np.random.default_rng(72)
    _, judge, lengths = quality_pairs(600, rng, judge_length_weight=0.02)

    r = length_bias(judge, lengths)

    assert r.coefficient > 0
    assert r.ci_low > 0
    assert r.p_value < 0.001


def test_a_judge_indifferent_to_length_reports_no_effect():
    """The claim is that the effect is small, not that a 95% interval
    happened to cover zero on this draw.

    An interval covering the null covers it 95% of the time, so asserting
    that directly is a one-in-twenty failure across seeds. The assertion is
    on the size of the effect instead. Length has to move the odds by less
    than a quarter across a full standard deviation of length difference,
    which is about four standard errors out at this sample size.
    """
    rng = np.random.default_rng(73)
    n = 3000
    # Centred at 1000 so no length is negative. The fit reads differences
    # only, so the centre changes no figure.
    lengths = np.column_stack([
        rng.normal(1000, 150, n), rng.normal(1000, 150, n)
    ])
    judge = rng.integers(0, 2, n)

    r = length_bias(judge, lengths)

    assert 0.8 < r.odds_ratio_per_sd < 1.25
    assert r.p_value > 1e-4
    assert "cannot" in r.summary().lower()


def test_the_coefficient_is_reported_against_a_readable_length_step():
    """A per-character log-odds is unreadable. The summary translates it to
    the odds change over one standard deviation of the observed differences,
    and the result carries that standard deviation so the reader can check.
    """
    rng = np.random.default_rng(74)
    _, judge, lengths = quality_pairs(400, rng, judge_length_weight=0.01)

    r = length_bias(judge, lengths)

    expected = float(np.std(lengths[:, 0] - lengths[:, 1], ddof=1))
    assert r.sd_difference == pytest.approx(expected)
    assert r.odds_ratio_per_sd == pytest.approx(
        math.exp(r.coefficient * expected)
    )
    assert f"{expected:.0f}" in r.summary()


def test_longer_rate_is_reported():
    rng = np.random.default_rng(75)
    _, judge, lengths = quality_pairs(300, rng, judge_length_weight=0.01)

    r = length_bias(judge, lengths)

    picked_longer = np.where(judge == 1, lengths[:, 0] > lengths[:, 1],
                             lengths[:, 1] > lengths[:, 0])
    assert r.longer_rate == pytest.approx(float(np.mean(picked_longer)))


# --------------------------------------------------------------------------
# length_bias, the disagreement model
# --------------------------------------------------------------------------

def test_disagreement_model_matches_statsmodels():
    rng = np.random.default_rng(76)
    human, judge, lengths = quality_pairs(500, rng, judge_length_weight=0.01)

    r = length_bias(judge, lengths, human_preferences=human)

    coef, lo, hi, p = statsmodels_logit(
        human_oriented_difference(human, lengths), (judge != human).astype(int)
    )

    assert r.disagreement_coefficient == pytest.approx(coef, rel=1e-6, abs=1e-10)
    assert r.disagreement_ci_low == pytest.approx(lo, rel=1e-5, abs=1e-9)
    assert r.disagreement_ci_high == pytest.approx(hi, rel=1e-5, abs=1e-9)
    assert r.disagreement_p_value == pytest.approx(p, rel=1e-5, abs=1e-12)


def test_disagreement_model_is_oriented_by_the_human_choice():
    """The predictor is the length the humans passed over minus the length
    they picked, so a positive coefficient means the judge breaks with them
    on the pairs where they went short.

    Orienting by the judge's own choice instead makes the predictor a
    consequence of the outcome. Every disagreement is a pair where the judge
    took the option the humans rejected, which on a corpus where length
    tracks quality is the shorter one, and that swamps the bias. Orienting
    by option A asks whether disagreement rises when A happens to be longer,
    which is a question about column order in the file. Neither can be told
    from this one by shape alone, so the test is that relabelling A and B
    must not move either coefficient.
    """
    rng = np.random.default_rng(77)
    human, judge, lengths = quality_pairs(500, rng, judge_length_weight=0.015)

    straight = length_bias(judge, lengths, human_preferences=human)
    flipped = length_bias(
        1 - judge, lengths[:, ::-1], human_preferences=1 - human
    )

    assert flipped.disagreement_coefficient == pytest.approx(
        straight.disagreement_coefficient, rel=1e-6
    )
    assert flipped.coefficient == pytest.approx(straight.coefficient, rel=1e-6)


def test_both_models_read_flat_when_length_carries_no_quality():
    """The corpus where the second model is exact.

    Length here is noise, unrelated to quality, so an unbiased judge has
    nothing to correlate with and both models sit on zero.
    """
    rng = np.random.default_rng(78)
    human, judge, lengths = quality_pairs(
        3000, rng, length_per_quality=0.0, length_noise=150.0,
        judge_length_weight=0.0,
    )

    r = length_bias(judge, lengths, human_preferences=human)

    assert 0.8 < r.odds_ratio_per_sd < 1.25
    assert 0.8 < r.disagreement_odds_ratio_per_sd < 1.25


def test_a_length_biased_judge_shows_up_in_both_models():
    rng = np.random.default_rng(79)
    human, judge, lengths = quality_pairs(
        1500, rng, length_per_quality=140.0, judge_length_weight=0.02
    )

    r = length_bias(judge, lengths, human_preferences=human)

    assert r.coefficient > 0
    assert r.ci_low > 0
    assert r.disagreement_coefficient > 0
    assert r.disagreement_ci_low > 0


def test_bias_on_a_corpus_where_length_carries_no_quality():
    """A biased judge, and nothing for the bias to hide behind."""
    rng = np.random.default_rng(80)
    human, judge, lengths = quality_pairs(
        3000, rng, length_per_quality=0.0, length_noise=150.0,
        judge_length_weight=0.01,
    )

    r = length_bias(judge, lengths, human_preferences=human)

    assert r.coefficient > 0 and r.ci_low > 0
    assert r.disagreement_coefficient > 0 and r.disagreement_ci_low > 0


def test_the_disagreement_model_shrinks_the_confound_without_removing_it():
    """The honest size of the second model's claim, measured.

    The judge here has no length preference at all. Quality drives length,
    so the judge's preference tracks length and the first model reports a
    strong effect that is not bias. Holding the human verdict fixed pulls
    the coefficient down by roughly a third and it stays clear of zero,
    because a binary human label is a coarse measure of quality and the
    length difference still carries quality information the label missed.

    So the second model is the sharper of the two and it is not a clean
    separation. The summary has to say that rather than sell it as one.
    """
    rng = np.random.default_rng(81)
    human, judge, lengths = quality_pairs(
        3000, rng, length_per_quality=140.0, judge_length_weight=0.0
    )

    r = length_bias(judge, lengths, human_preferences=human)

    assert r.coefficient > 0
    assert 0 < r.disagreement_coefficient < r.coefficient
    assert r.disagreement_ci_low > 0, (
        "the fixture no longer shows the residual confound this test is about"
    )
    assert "does not remove" in r.summary().lower()


def test_the_summary_says_which_model_is_which():
    rng = np.random.default_rng(82)
    human, judge, lengths = quality_pairs(600, rng, judge_length_weight=0.01)

    text = length_bias(judge, lengths, human_preferences=human).summary()

    assert "preference" in text.lower()
    assert "disagree" in text.lower()
    assert "longer answers may simply be better" in text.lower()


def test_without_human_labels_only_the_first_model_is_reported():
    rng = np.random.default_rng(81)
    _, judge, lengths = quality_pairs(300, rng, judge_length_weight=0.01)

    r = length_bias(judge, lengths)

    assert not r.has_human
    assert np.isnan(r.disagreement_coefficient)
    assert np.isnan(r.disagreement_ci_low)
    assert np.isnan(r.disagreement_p_value)
    assert np.isfinite(r.coefficient)
    text = r.summary().lower()
    assert "without human labels" in text or "no human labels" in text
    assert "cannot separate" in text


def test_the_disagreement_caveat_does_not_claim_to_be_the_sharper_number():
    """The caveat hedges the second fit without ranking it.

    "The sharper of the two" belongs in the audit's lead, where it tells a
    reader which of two fits the verdict was written from before they meet
    the numbers. Repeating it here says the same thing a second time in the
    same paragraph, and the second time carries no information the first
    did not.

    The string is written out rather than imported, so rewording it fails
    here and the new wording gets read.
    """
    rng = np.random.default_rng(82)
    human, judge, lengths = quality_pairs(300, rng, judge_length_weight=0.01)

    text = length_bias(judge, lengths, human_preferences=human).summary()

    assert "Read this as an indication rather than as proof." in text
    assert "sharper of the two" not in text


def test_n_disagreements_is_reported():
    rng = np.random.default_rng(82)
    human, judge, lengths = quality_pairs(300, rng, judge_length_weight=0.01)

    r = length_bias(judge, lengths, human_preferences=human)

    assert r.n_disagreements == int(np.sum(human != judge))
    assert str(r.n_disagreements) in r.summary()


# --------------------------------------------------------------------------
# length_bias, the fits that cannot be made
# --------------------------------------------------------------------------

def test_a_judge_that_always_picks_a_has_nothing_to_model():
    rng = np.random.default_rng(83)
    lengths = np.column_stack([rng.normal(400, 100, 50), rng.normal(400, 100, 50)])

    r = length_bias(np.ones(50, dtype=int), lengths)

    assert np.isnan(r.coefficient)
    assert r.note == NOTE_ONE_OUTCOME
    assert isinstance(r.summary(), str)


def test_identical_lengths_leave_no_predictor():
    rng = np.random.default_rng(84)
    lengths = np.column_stack([np.full(60, 300.0), np.full(60, 300.0)])
    judge = rng.integers(0, 2, 60)

    r = length_bias(judge, lengths)

    assert np.isnan(r.coefficient)
    assert r.note == NOTE_NO_LENGTH_VARIATION


def test_perfect_separation_is_refused_not_reported():
    """Every long answer won and every short one lost. The maximum
    likelihood coefficient is infinite, and any finite number printed here
    would be an artefact of where the optimiser gave up.
    """
    n = 60
    diff = np.concatenate([np.linspace(-200, -10, n // 2),
                           np.linspace(10, 200, n // 2)])
    lengths = np.column_stack([400 + diff / 2, 400 - diff / 2])
    judge = (diff > 0).astype(int)

    r = length_bias(judge, lengths)

    assert np.isnan(r.coefficient)
    assert np.isnan(r.ci_low)
    assert r.note == NOTE_SEPARATED
    assert "unbounded" in r.summary().lower()


def test_a_judge_that_never_disagrees_leaves_the_second_model_empty():
    rng = np.random.default_rng(85)
    _, judge, lengths = quality_pairs(200, rng, judge_length_weight=0.01)

    r = length_bias(judge, lengths, human_preferences=judge.copy())

    assert r.n_disagreements == 0
    assert np.isnan(r.disagreement_coefficient)
    assert r.disagreement_note == NOTE_ONE_OUTCOME


# --------------------------------------------------------------------------
# length_bias, the profile likelihood interval
#
# The Wald interval widened faster than the slope grew as the picks neared a
# clean split, so a judge that took the longer answer on 39 of 40 pairs had
# p = 0.12 and one that took it on all 40 was flagged. The interval and the
# p-value now come from the likelihood ratio.
# --------------------------------------------------------------------------

def length_pairs(difference):
    """Lengths around 1000 with these differences, A minus B."""
    d = np.asarray(difference, dtype=float)
    return np.column_stack([1000 + np.maximum(d, 0), 1000 + np.maximum(-d, 0)])


def forty_gaps():
    """Gaps of 10 to 200 characters, each once with A longer and once with
    B longer."""
    return np.array([g * s for g in range(10, 210, 10) for s in (1, -1)])


def one_contrary_pick(gap):
    """The longer answer on every pair of forty_gaps except one."""
    d = forty_gaps()
    picks = (d > 0).astype(int)
    picks[list(d).index(gap)] = 0
    return picks, d


def test_one_contrary_pick_at_a_small_gap_does_not_hide_the_association():
    """39 of 40, with the miss at a gap of 20 characters."""
    picks, d = one_contrary_pick(20)
    r = length_bias(picks, length_pairs(d))

    slope, lo, hi, p = profile_reference(d, picks)
    assert p < 1e-11
    assert r.status == STATUS_FITTED
    assert r.coefficient == pytest.approx(slope, rel=1e-5)
    assert r.ci_low == pytest.approx(lo, rel=1e-5)
    assert r.ci_high == pytest.approx(hi, rel=1e-5)
    assert r.p_value == pytest.approx(p, rel=1e-3)
    assert r.ci_low > 0
    text = r.summary()
    assert "It picked the longer answer on 97.5% of pairs." in text
    assert "cannot show that length moved the judge" not in text


@pytest.mark.parametrize("side", [1, -1], ids=["longer", "shorter"])
def test_a_contrary_pick_at_any_gap_leaves_the_association_showing(side):
    """A miss at the smallest gap still splits the pairs in two, with the
    cut a little above zero, and a miss at any other has a slope. Every one
    shows the association, and it points the way the judge picked. The wider
    the gap the judge missed, the weaker the evidence, so the p-value rises
    with it."""
    previous = 0.0
    for gap in range(10, 210, 10):
        picks, d = one_contrary_pick(gap)
        if side < 0:
            picks = 1 - picks
        r = length_bias(picks, length_pairs(d))
        if gap == 10:
            assert r.status == STATUS_COMPLETE_SEPARATION
            assert r.separation_direction == side
            continue
        assert r.status == STATUS_FITTED, gap
        assert side * r.coefficient > 0, gap
        assert min(side * r.ci_low, side * r.ci_high) > 0, gap
        assert previous < r.p_value < 1e-8, gap
        previous = r.p_value


@pytest.mark.parametrize("confidence", [0.5, 0.8, 0.95, 0.99, 0.999])
def test_the_length_bounds_are_the_profile_likelihood_bounds(confidence):
    """20 datasets of 8 to 80 pairs against a direct search of the log
    likelihood, on normal gaps and on heavy-tailed ones."""
    rng = np.random.default_rng(4040)
    checked = 0
    while checked < 20:
        n = int(rng.integers(8, 81))
        d = rng.normal(0, 120, n)
        if checked % 2:
            d = np.round(rng.lognormal(4, 1, n)) * rng.choice([-1, 1], n)
        picks = (rng.random(n) < logistic(0.3 + 0.006 * d)).astype(int)
        if len(set(picks)) < 2 or splits_at_all(d, picks):
            continue
        checked += 1
        r = length_bias(picks, length_pairs(d), confidence=confidence)
        slope, lo, hi, p = profile_reference(d, picks, confidence)
        sd = float(np.std(d))
        assert r.coefficient * sd == pytest.approx(slope * sd, abs=1e-6)
        assert r.ci_low * sd == pytest.approx(lo * sd, rel=1e-6, abs=1e-6)
        assert r.ci_high * sd == pytest.approx(hi * sd, rel=1e-6, abs=1e-6)
        assert r.p_value == pytest.approx(p, rel=1e-6, abs=1e-12)


def splits_at_all(x, y):
    """Complete or quasi-complete separation, from the definition."""
    x, y = np.asarray(x, float), np.asarray(y)
    zeros, ones = x[y == 0], x[y == 1]
    return bool(zeros.max() <= ones.min() or ones.max() <= zeros.min())


def test_the_length_interval_and_p_value_agree_about_zero_at_every_level():
    """The interval leaves out zero exactly when the p-value is below
    1 - confidence, in both fits. The levels include ones a hair either side
    of each p-value."""
    rng = np.random.default_rng(4041)
    checked = 0
    for _ in range(60):
        n = int(rng.integers(6, 50))
        d = np.round(rng.normal(0, 60, n))
        judge = (rng.random(n) < logistic(rng.normal(0, 0.02) * d)).astype(int)
        human = (rng.random(n) < 0.5).astype(int)
        first = length_bias(judge, length_pairs(d), human_preferences=human)
        levels = [0.01, 0.2, 0.5, 0.9, 0.95, 0.99, 0.999]
        for p in (first.p_value, first.disagreement_p_value):
            levels += [
                level for level in (1 - p * (1 + 1e-9), 1 - p * (1 - 1e-9))
                if 0 < level < 1
            ]
        for level in levels:
            r = length_bias(judge, length_pairs(d), human_preferences=human,
                            confidence=level)
            for low, slope, high, p in (
                (r.ci_low, r.coefficient, r.ci_high, r.p_value),
                (r.disagreement_ci_low, r.disagreement_coefficient,
                 r.disagreement_ci_high, r.disagreement_p_value),
            ):
                if np.isnan(slope):
                    continue
                checked += 1
                assert low < slope < high
                clear = not low <= 0 <= high
                assert clear is bool(p < 1 - level), (p, level)
    assert checked > 500


def test_the_length_bounds_are_finite_whenever_the_outcomes_overlap():
    """A finite maximum exists exactly when the two outcomes overlap along
    the length difference. 400 overlapping datasets with heavy tails, one
    far outlier or two nearly equal gaps. Newton from a flat start, as it
    ran before, gave up on about a quarter of data like these."""
    import warnings

    rng = np.random.default_rng(4042)
    fitted = 0
    while fitted < 400:
        n = int(rng.integers(4, 60))
        kind = fitted % 4
        if kind == 0:
            d = rng.lognormal(4, rng.uniform(1, 5), n) * rng.choice([-1, 1], n)
        elif kind == 1:
            d = np.round(rng.normal(0, 200, n))
            d[0] = 1e7
        elif kind == 2:
            d = rng.normal(0, 200, n)
            d[1] = d[0] + 1e-6
        else:
            d = np.round(rng.normal(0, 3, n))
        # The longer answer on every pair, with the two pairs at one cut
        # swapped. That is as near a clean split as an overlap gets.
        order = np.argsort(d, kind="stable")
        cut = int(rng.integers(1, n))
        picks = np.zeros(n, dtype=int)
        picks[order[cut:]] = 1
        picks[order[cut - 1]], picks[order[cut]] = 1, 0
        if len(set(picks)) < 2 or np.ptp(d) == 0 or splits_at_all(d, picks):
            continue
        fitted += 1
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r = length_bias(picks, length_pairs(d))
            assert isinstance(r.summary(), str)
        assert r.status == STATUS_FITTED, (kind, d, picks)
        assert np.isfinite([r.ci_low, r.coefficient, r.ci_high, r.p_value]).all()
        assert r.ci_low < r.coefficient < r.ci_high
        assert (not r.ci_low <= 0 <= r.ci_high) is (r.p_value < 0.05)


def test_the_length_interval_mirrors_when_the_picks_are_swapped():
    picks, d = one_contrary_pick(60)
    r = length_bias(picks, length_pairs(d))
    mirror = length_bias(1 - picks, length_pairs(d))
    assert mirror.coefficient == pytest.approx(-r.coefficient, rel=1e-9)
    assert mirror.ci_low == pytest.approx(-r.ci_high, rel=1e-9)
    assert mirror.ci_high == pytest.approx(-r.ci_low, rel=1e-9)
    assert mirror.p_value == pytest.approx(r.p_value, rel=1e-6)


def test_an_odds_ratio_past_a_million_is_not_printed_digit_by_digit():
    """The slope on 39 of 40 gives an odds ratio of about 1.4 million per
    SD and an upper bound past 1e20. Printing the digits would say more than
    the data do. The fields keep the figures."""
    picks, d = one_contrary_pick(20)
    r = length_bias(picks, length_pairs(d))
    assert r.odds_ratio_per_sd > 1e6
    low = math.exp(r.ci_low * r.sd_difference)
    assert (
        f"by over 1000000 (95% CI: {low:.2f} to over 1000000, p<0.0001, 40 "
        f"pairs)"
    ) in r.summary()
    mirror = length_bias(1 - picks, length_pairs(d))
    assert (
        f"by under 0.000001 (95% CI: under 0.000001 to {1 / low:.2f}, "
        f"p<0.0001, 40 pairs)"
    ) in mirror.summary()


def test_a_judge_that_favours_length_at_every_gap_can_be_missed_and_says_so():
    """The fit reads the size of the gap. Here the judge takes the longer
    answer on 7 of 10 pairs at every gap, in a fixed pattern, over gaps of 1
    to 10,000 characters. The sign test on 70 of 100 has p below 0.0001 and
    the fit shows nothing, so the summary gives the share and says what the
    fit can miss."""
    from scipy import stats as sp_stats

    gap = np.round(np.geomspace(1, 10000, 50)).astype(int)
    d = np.concatenate([gap, -gap])
    longer = ~np.isin(np.arange(100) % 10, (2, 5, 8))
    picks = np.where(longer, d > 0, d < 0).astype(int)
    assert sp_stats.binomtest(int(longer.sum()), 100).pvalue < 1e-4

    r = length_bias(picks, length_pairs(d))

    assert r.longer_rate == pytest.approx(0.70)
    assert profile_reference(d, picks)[3] > 0.05
    assert r.ci_low < 0 < r.ci_high
    assert (
        "It picked the longer answer on 70.0% of pairs. The interval includes "
        "an odds ratio of 1, so the data cannot show that length moved the "
        "judge. That does not mean length plays no part in its choices. The "
        "model reads the size of the gap, so it can miss a judge that favours "
        "the longer answer as often at a small gap as at a large one. The "
        "share of longer picks above is the figure to read for that."
    ) in r.summary()


def test_the_length_docstring_quotes_the_length_study():
    """The coverage, false alarm and missed-judge figures in the docstring
    are the ones the study recorded, rounded to one decimal. The docstring
    names the method, says why the Wald figures went, and says what the fit
    can miss."""
    study = (
        Path(__file__).resolve().parents[1] / "examples"
        / "length_bias_study.py"
    ).read_text(encoding="utf-8")
    doc = " ".join(length_bias.__doc__.split())
    rows = re.findall(
        r"^ +(\d+) +([\d.]+)% +([\d.]+)% +([\d.]+)%$", study, re.M
    )
    assert [row[0] for row in rows] == ["10", "20", "40", "100", "200"]
    cover = [f"{float(row[1]):.1f}%" for row in rows]
    alarm = [f"{float(row[3]):.1f}%" for row in rows]
    assert (
        f"covered the slope on {cover[0]} of the fitted datasets at 10 "
        f"pairs, {cover[1]} at 20, {cover[2]} at 40, {cover[3]} at 100 and "
        f"{cover[4]} at 200"
    ) in doc
    assert alarm[3] == alarm[4]
    assert (
        f"on {alarm[0]} of datasets at 10 pairs, {alarm[1]} at 20, "
        f"{alarm[2]} at 40, and {alarm[3]} at 100 and at 200"
    ) in doc
    missed = re.findall(r"^    (?:normal|log-normal).*? +([\d.]+)% +[\d.]+%$",
                        study, re.M)
    assert (
        f"missed on {missed[0]}% of 4,000 datasets when the gaps were "
        f"normal, {missed[1]}% when they were log-normal with a log SD of 1, "
        f"and {missed[2]}% with a log SD of 2"
    ) in doc
    assert "profile likelihood interval" in doc
    assert "Hauck and Donner, 1977" in doc
    assert "The fit reads the size of the gap." in doc
    assert "Wald intervals" not in doc


# --------------------------------------------------------------------------
# length_bias input handling
# --------------------------------------------------------------------------

def test_accepts_a_and_b_labels():
    rng = np.random.default_rng(86)
    human, judge, lengths = quality_pairs(200, rng, judge_length_weight=0.01)
    letters = np.where(judge == 1, "A", "B")
    human_letters = np.where(human == 1, "A", "B")

    numeric = length_bias(judge, lengths, human_preferences=human)
    lettered = length_bias(letters, lengths, human_preferences=human_letters)

    assert lettered.coefficient == pytest.approx(numeric.coefficient)
    assert lettered.disagreement_coefficient == pytest.approx(
        numeric.disagreement_coefficient
    )


def test_accepts_a_dataframe_of_lengths():
    rng = np.random.default_rng(87)
    _, judge, lengths = quality_pairs(200, rng, judge_length_weight=0.01)
    frame = pd.DataFrame(lengths, columns=["a", "b"])

    assert length_bias(judge, frame).coefficient == pytest.approx(
        length_bias(judge, lengths).coefficient
    )


def test_length_bias_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        length_bias([1, 0, 1], np.zeros((2, 2)))


def test_length_bias_rejects_a_bad_length_shape():
    with pytest.raises(ValueError, match="two columns"):
        length_bias([1, 0], np.zeros((2, 3)))


def test_length_bias_rejects_three_valued_preferences():
    with pytest.raises(ValueError, match="two"):
        length_bias([1, 0, 2], np.zeros((3, 2)))


def test_length_bias_rejects_empty_input():
    with pytest.raises(ValueError, match="empty"):
        length_bias([], np.zeros((0, 2)))


def test_length_bias_rejects_mismatched_human_labels():
    with pytest.raises(ValueError, match="human_preferences"):
        length_bias([1, 0], np.zeros((2, 2)), human_preferences=[1])


@pytest.mark.parametrize("name", ["preferences", "human_preferences"])
def test_a_wrong_column_of_picks_is_quoted_briefly(name):
    """5,000 answer texts passed as picks put every one of them into the
    message, 354,030 characters of it. The refusal gives the count and at
    most three examples, each cut short."""
    texts = [
        f"Patient {i:04d} was seen on ward {i % 7} and " + "said more " * 40
        for i in range(5000)
    ]
    lengths = np.tile([400, 380], (5000, 1))
    with pytest.raises(ValueError) as refused:
        if name == "preferences":
            length_bias(texts, lengths)
        else:
            length_bias([1, 0] * 2500, lengths, human_preferences=texts)
    message = str(refused.value)
    assert message.startswith(f"{name} must take exactly two values, ")
    assert "Got 5,000 distinct values, such as 'Patient 0000 " in message
    assert len(message) < 400
    assert message.count("Patient") == 3
    assert "said more" not in message


@pytest.mark.parametrize("picks, said", [
    ([1, 0, 2], "Got 3 distinct values, 1, 0 and 2."),
    (["A", "B", "tie"], "Got 3 distinct values, 'A', 'B' and 'tie'."),
    (["x", "y", "x"], "Got 2 distinct values, 'x' and 'y'."),
    (["x", "x", "x"], "Got 1 distinct value, 'x'."),
    (np.array([3, 4, 5, 6]), "Got 4 distinct values, such as 3, 4 and 5."),
])
def test_a_refused_pick_column_names_its_values_in_order(picks, said):
    with pytest.raises(ValueError) as refused:
        length_bias(picks, np.ones((len(picks), 2)))
    assert str(refused.value).endswith(said)


def test_an_answer_text_passed_as_a_length_is_quoted_briefly():
    text = "The patient said " + "more " * 2000
    with pytest.raises(ValueError) as refused:
        length_bias([1, 0], [[400, 380], [text, 420]])
    message = str(refused.value)
    assert message.startswith(
        "lengths must be numbers, got the string 'The patient said "
    )
    assert len(message) < 200


@pytest.mark.parametrize("picks", [list(_LONG_TUPLES), list(_LONG_BYTES)],
                         ids=["long-tuples", "long-bytes"])
@pytest.mark.parametrize("name", ["preferences", "human_preferences"])
def test_a_refused_pick_column_ends_on_the_dots_of_a_cut_value(picks, name):
    """Three picks that are not strings, each printing past 42 characters.
    The list of examples ends the refusal, and the last one ends in the
    dots of its cut."""
    values = picks * 4
    lengths = np.tile([400, 380], (len(values), 1))
    with pytest.raises(ValueError) as refused:
        if name == "preferences":
            length_bias(values, lengths)
        else:
            length_bias([1, 0] * 6, lengths, human_preferences=values)
    message = str(refused.value)
    cut = [_as_cut(value) for value in picks]
    assert message == (
        f"{name} must take exactly two values, either 0 and 1, True and "
        f"False, or 'A' and 'B', where 1, True and 'A' mean the first "
        f"option. Got 3 distinct values, {cut[0]}, {cut[1]} and {cut[2]}"
    )
    assert cut[2].endswith("...")
    assert "...." not in message


@pytest.mark.parametrize("cell", [
    tuple(range(100)), list(range(100)), dict(zip(range(30), range(30))),
    frozenset(range(100, 200)), frozenset({1}), (1, 2),
], ids=["long-tuple", "long-list", "long-dict", "long-frozenset",
        "short-frozenset", "short-tuple"])
def test_a_length_that_is_not_a_number_ends_on_the_dots_of_a_cut_value(cell):
    lengths = pd.DataFrame({
        "a": pd.Series([cell, 10, 10, 10], dtype=object),
        "b": [20, 20, 20, 20],
    })
    with pytest.raises(ValueError) as refused:
        length_bias([1, 0, 1, 0], lengths)
    message = str(refused.value)
    shown = _as_cut(cell)
    closing = "" if shown.endswith("...") else "."
    assert message == (
        f"lengths must be numbers, got {shown}{closing} Count the characters "
        f"in each answer and pass the counts."
    )
    assert "...." not in message


@pytest.mark.parametrize("make, kind", [
    (lambda rows: (row for row in rows), "a generator"),
    (lambda rows: zip(*map(list, zip(*rows))), "a zip"),
    (lambda rows: map(tuple, rows), "a map"),
    (lambda rows: {"a": 1, "b": 2}, "a dict"),
    (lambda rows: 5, "an int"),
], ids=["generator", "zip", "map", "dict", "int"])
def test_lengths_that_are_not_rows_are_named_by_their_type(make, kind):
    """numpy reads each of these as one value, so the refusal said the shape
    was () and sent the caller to look for a missing column."""
    rows = [(1, 2), (3, 4), (5, 5), (6, 2)]
    with pytest.raises(ValueError) as refused:
        length_bias([1, 0, 1, 0], make(rows))
    assert str(refused.value) == (
        f"lengths must have two columns, one per option, got {kind}. Pass a "
        f"list with the two lengths of each pair, or an (n, 2) array."
    )


# --------------------------------------------------------------------------
# Mutation tests
#
# Each one applies a plausible wrong implementation and asserts that a named
# guard fails on it. The docstring says which test in this file is the one
# that would catch the mutation in the ordinary course of running the suite.
# The pattern is the one test_the_ordinal_metric_moves_between_resamples
# uses in test_agreement.py. It shows the discriminating condition really
# does discriminate, rather than trusting that it would.
# --------------------------------------------------------------------------

def test_mutation_sorting_slices_descending():
    """Mutation: sort by_slice by agreement descending.

    Caught by test_by_slice_is_sorted_ascending_by_agreement, through
    assert_slices_ascending.
    """
    rng = np.random.default_rng(90)
    human, judge, slices = sliced_data(
        [("easy", 120, 0.02), ("medium", 120, 0.25), ("hard", 120, 0.7)], rng
    )
    r = judge_validation(human, judge, slices=slices, n_boot=200, seed=1)

    mutant = r.by_slice.sort_values(
        "agreement", ascending=False, na_position="last"
    ).reset_index(drop=True)

    assert_slices_ascending(r.by_slice)
    with pytest.raises(AssertionError, match="ascending order"):
        assert_slices_ascending(mutant)


def test_mutation_sorting_undefined_slices_first():
    """Mutation: let a slice with no variance sort to the top, where
    ascending order with NaN treated as the smallest value would put it.

    Caught by test_a_slice_where_nobody_varied_is_undefined_not_perfect,
    through assert_slices_ascending.
    """
    rng = np.random.default_rng(91)
    human, judge, slices = sliced_data([("mixed", 100, 0.3)], rng)
    human = np.concatenate([human, np.ones(30, dtype=int)])
    judge = np.concatenate([judge, np.ones(30, dtype=int)])
    slices = np.concatenate([slices, np.array(["flat"] * 30, dtype=object)])
    r = judge_validation(human, judge, slices=slices, n_boot=200, seed=1)

    mutant = r.by_slice.sort_values(
        "agreement", ascending=True, na_position="first"
    ).reset_index(drop=True)

    assert_slices_ascending(r.by_slice)
    with pytest.raises(AssertionError, match="sorted above"):
        assert_slices_ascending(mutant)
    assert mutant.iloc[0]["slice"] == "flat"


def test_mutation_naming_a_slice_below_the_point_estimate(monkeypatch):
    """Mutation: name the worst slice whenever it falls below the overall
    agreement, rather than below the lower bound.

    Caught by test_summary_refuses_a_slice_cut_from_one_population and by
    test_the_slice_rule_needs_the_slice_interval_to_clear_as_well, both
    through assert_slice_naming_rule.
    """
    rng = np.random.default_rng(92)
    human, judge = judge_and_human(300, 0.3, rng)
    slices = np.array([f"s{i % 5}" for i in range(300)], dtype=object)

    real = judge_validation(human, judge, slices=slices, n_boot=600, seed=33)
    assert_slice_naming_rule(real)

    def mutant(self):
        if self.by_slice.empty or len(self.by_slice) < 2:
            return False
        worst = self.by_slice.iloc[0]["agreement"]
        return bool(np.isfinite(worst) and worst < self.agreement)

    monkeypatch.setattr(
        JudgeValidation, "slice_is_distinguishable", property(mutant)
    )
    mutated = judge_validation(human, judge, slices=slices, n_boot=600, seed=33)

    assert mutated.slice_is_distinguishable
    with pytest.raises(AssertionError, match="overlaps the overall interval"):
        assert_slice_naming_rule(mutated)


def test_mutation_naming_a_slice_below_the_upper_bound(monkeypatch):
    """Mutation: compare the worst slice to ci_high instead of ci_low.

    The loosest of the three bars. The fixture is picked so the worst slice
    sits squarely inside the overall interval, above the lower bound, which
    no defensible rule can name and this one does.

    Caught by test_summary_refuses_a_slice_cut_from_one_population and by
    test_the_slice_rule_needs_the_slice_interval_to_clear_as_well.
    """
    rng = np.random.default_rng(93)
    human, judge = judge_and_human(300, 0.3, rng)
    slices = np.array([f"s{i % 3}" for i in range(300)], dtype=object)

    real = judge_validation(human, judge, slices=slices, n_boot=600, seed=33)
    worst = real.by_slice.iloc[0]["agreement"]
    assert real.ci_low < worst < real.ci_high, (
        "the fixture no longer puts the worst slice inside the overall interval"
    )
    assert real.worst_slice is None

    def mutant(self):
        if self.by_slice.empty or len(self.by_slice) < 2 or not self.has_interval:
            return False
        lowest = self.by_slice.iloc[0]["agreement"]
        return bool(np.isfinite(lowest) and lowest < self.ci_high)

    monkeypatch.setattr(
        JudgeValidation, "slice_is_distinguishable", property(mutant)
    )
    mutated = judge_validation(human, judge, slices=slices, n_boot=600, seed=33)

    assert mutated.slice_is_distinguishable
    with pytest.raises(AssertionError, match="inside the overall interval"):
        assert_slice_naming_rule(mutated)


def test_mutation_ignoring_the_slice_interval(monkeypatch):
    """Mutation: name the worst slice on its point estimate falling below
    the overall lower bound, without asking what its own interval does.

    The rule that reads correctly and is not. A slice carries a fraction of
    the items and a correspondingly wider sampling error, so on a population
    with no structure in it the lowest of five slices drops under a lower
    bound computed on all of them. This is the mutation the shipped rule
    exists to avoid, and it is the one a careful reader is most likely to
    propose.

    Caught by test_summary_refuses_a_slice_cut_from_one_population and by
    test_the_slice_rule_needs_the_slice_interval_to_clear_as_well.
    """
    rng = np.random.default_rng(94)
    human, judge = judge_and_human(300, 0.3, rng)
    slices = np.array([f"s{i % 5}" for i in range(300)], dtype=object)

    real = judge_validation(human, judge, slices=slices, n_boot=600, seed=33)
    assert real.worst_slice is None
    assert_slice_naming_rule(real)

    def mutant(self):
        if self.by_slice.empty or len(self.by_slice) < 2 or not self.has_interval:
            return False
        worst = self.by_slice.iloc[0]["agreement"]
        return bool(np.isfinite(worst) and worst < self.ci_low)

    monkeypatch.setattr(
        JudgeValidation, "slice_is_distinguishable", property(mutant)
    )
    mutated = judge_validation(human, judge, slices=slices, n_boot=600, seed=33)

    assert mutated.slice_is_distinguishable, (
        "the fixture no longer reaches past the overall lower bound"
    )
    with pytest.raises(AssertionError, match="overlaps the overall interval"):
        assert_slice_naming_rule(mutated)


def test_mutation_reporting_accuracy_as_the_slice_agreement():
    """Mutation: fill the agreement column with the raw match rate.

    Caught by test_by_slice_agreement_is_alpha_on_the_slice, through
    assert_slice_agreement_is_chance_corrected. Also flips the ordering when
    label balance differs between slices, which
    test_by_slice_is_sorted_ascending_by_agreement then sees.
    """
    rng = np.random.default_rng(94)
    human, judge, slices = sliced_data(
        [("easy", 90, 0.05), ("hard", 90, 0.6)], rng, labels=(1, 2, 3, 4, 5)
    )
    r = judge_validation(human, judge, slices=slices, n_boot=200, seed=1)

    mutant = r.by_slice.assign(agreement=r.by_slice["accuracy"])

    assert_slice_agreement_is_chance_corrected(
        r.by_slice, human, judge, slices, "nominal"
    )
    with pytest.raises(AssertionError):
        assert_slice_agreement_is_chance_corrected(
            mutant, human, judge, slices, "nominal"
        )


def test_mutation_reporting_the_overall_count_on_every_slice():
    """Mutation: fill n_items with the total item count.

    Caught by test_by_slice_reports_the_item_count_per_slice, through
    assert_slice_counts_are_per_slice. This is the mutation that makes a
    twelve-item slice look like a finding.
    """
    rng = np.random.default_rng(95)
    human, judge, slices = sliced_data(
        [("easy", 200, 0.05), ("hard", 12, 0.6), ("medium", 45, 0.3)], rng
    )
    r = judge_validation(human, judge, slices=slices, n_boot=200, seed=1)

    mutant = r.by_slice.assign(n_items=r.n_items)

    assert_slice_counts_are_per_slice(r.by_slice, slices)
    with pytest.raises(AssertionError, match="reports"):
        assert_slice_counts_are_per_slice(mutant, slices)


def test_mutation_always_reading_the_data_as_randomised(monkeypatch):
    """Mutation: skip the detection and always run the binomial test.

    Caught by test_detects_the_both_orders_design.

    The frame is built by hand so the demonstration is exact. Two hundred
    pairs, every one of them flipped, half of the flips toward the output
    shown first and half toward the one shown second. The randomised branch
    counts one judgement from each pair, the first, which is the x-first row.
    The first 100 pairs went to x there and the other 100 to y, so the
    A-wins come to exactly half of 200, and it reports a rate of 0.5 and a
    p-value of 1. A clean bill of health for a judge that never once named
    the same output twice.
    """
    import evalaudit.judge as judge_module

    rows = []
    for i in range(200):
        x, y = f"p{i}x", f"p{i}y"
        if i < 100:
            w1, w2 = x, y      # went to whatever was in front, both times
        else:
            w1, w2 = y, x      # went to whatever came second, both times
        rows.append((f"p{i}", x, y, w1))
        rows.append((f"p{i}", y, x, w2))
    frame = pd.DataFrame(rows, columns=COMPARISON_COLUMNS)

    real = position_bias(frame)
    assert real.design == "both_orders"
    assert real.consistency_rate == pytest.approx(0.0)
    assert real.position_a_rate == pytest.approx(0.5)

    monkeypatch.setattr(
        judge_module, "_detect_design", lambda data: ("randomised", 0)
    )
    mutated = position_bias(frame)

    assert mutated.design == "randomised"
    assert mutated.n_decisive == 200
    assert mutated.n_a_wins == 100
    assert mutated.position_a_rate == pytest.approx(0.5)
    assert mutated.p_value == pytest.approx(1.0)
    assert np.isnan(mutated.consistency_rate)


def test_mutation_consistency_counted_by_position(monkeypatch):
    """Mutation: count a pair as consistent when the same position won twice
    rather than when the same output won twice.

    Caught by test_consistency_rate_counts_pairs_where_the_same_output_won,
    through assert_consistency_counts_outputs, and by
    test_a_judge_that_always_picks_the_first_output_scores_zero, where the
    mutation turns the worst possible judge into a perfect score of 1.0.
    """
    import evalaudit.judge as judge_module

    rng = np.random.default_rng(97)
    frame = both_orders_frame(120, consistency=0.0, rng=rng, first_share=1.0)

    real = position_bias(frame)
    assert_consistency_counts_outputs(real, frame)
    assert real.consistency_rate == pytest.approx(0.0)

    monkeypatch.setattr(
        judge_module,
        "_pair_is_consistent",
        lambda rows: (rows["winner"] == rows["option_a"]).nunique() == 1,
    )
    mutated = position_bias(frame)

    assert mutated.consistency_rate == pytest.approx(1.0)
    with pytest.raises(AssertionError):
        assert_consistency_counts_outputs(mutated, frame)


def test_mutation_unsigned_length_difference(monkeypatch):
    """Mutation: regress preference on the absolute length difference.

    Caught by test_a_judge_that_chases_length_gets_a_positive_coefficient
    and by the first assertion in
    test_the_predictor_is_the_signed_length_difference. Under the mutation a
    judge that plainly reaches for longer answers returns a slope near zero
    with an interval covering it, because an unsigned predictor cannot tell
    a long winner from a short one.

    The mirror half of that test does not catch this. Flipping the outcome
    negates the slope whatever the predictor is, so the symmetry survives
    the mutation. Worth stating, because the mirror assertion looks like the
    one doing the work and it is not.
    """
    import evalaudit.judge as judge_module

    rng = np.random.default_rng(98)
    _, judge, lengths = quality_pairs(500, rng, judge_length_weight=0.01)

    real = length_bias(judge, lengths)
    assert real.coefficient > 0 and real.ci_low > 0

    monkeypatch.setattr(
        judge_module, "_length_difference", lambda a, b: np.abs(a - b)
    )
    mutated = length_bias(judge, lengths)
    mutated_mirror = length_bias(1 - judge, lengths)

    assert not (mutated.coefficient > 0 and mutated.ci_low > 0), (
        "the mutation should destroy the direction the real fit finds"
    )
    assert mutated.ci_low < 0 < mutated.ci_high
    # and the half of the sibling test that the mutation survives
    assert mutated_mirror.coefficient == pytest.approx(
        -mutated.coefficient, rel=1e-6
    )


def test_mutation_disagreement_oriented_by_option_a(monkeypatch):
    """Mutation: regress disagreement on len_a - len_b instead of on the
    length the humans passed over minus the length they picked.

    Caught by test_disagreement_model_is_oriented_by_the_human_choice, since
    the mutated coefficient moves when A and B are relabelled, and by
    test_disagreement_model_matches_statsmodels.
    """
    import evalaudit.judge as judge_module

    rng = np.random.default_rng(99)
    human, judge, lengths = quality_pairs(500, rng, judge_length_weight=0.015)

    real = length_bias(judge, lengths, human_preferences=human)
    flipped = length_bias(1 - judge, lengths[:, ::-1], human_preferences=1 - human)
    assert flipped.disagreement_coefficient == pytest.approx(
        real.disagreement_coefficient, rel=1e-6
    )

    monkeypatch.setattr(
        judge_module,
        "_oriented_length_difference",
        lambda human_chose_a, len_a, len_b: len_a - len_b,
    )
    mutated = length_bias(judge, lengths, human_preferences=human)
    mutated_flipped = length_bias(
        1 - judge, lengths[:, ::-1], human_preferences=1 - human
    )

    assert mutated_flipped.disagreement_coefficient != pytest.approx(
        mutated.disagreement_coefficient, rel=1e-6
    )


def test_mutation_disagreement_oriented_by_the_judge_choice(monkeypatch):
    """Mutation: orient by the judge's own pick rather than the humans'.

    The one that looks right and is not. Every disagreement is by definition
    a pair where the judge took what the humans rejected, so on a corpus
    where length tracks quality the predictor is negative on exactly the
    rows where the outcome is one, and the coefficient comes out negative
    whether or not the judge is biased. It is invariant under relabelling A
    and B, so the orientation test above does not see it.

    Caught by test_the_disagreement_model_shrinks_the_confound_without_
    removing_it, where the sign flips, and by
    test_disagreement_model_matches_statsmodels.
    """
    import evalaudit.judge as judge_module

    rng = np.random.default_rng(100)
    human, judge, lengths = quality_pairs(
        3000, rng, length_per_quality=140.0, judge_length_weight=0.0
    )

    real = length_bias(judge, lengths, human_preferences=human)
    assert 0 < real.disagreement_coefficient < real.coefficient

    judge_pick = {"value": None}

    def mutant(human_chose_a, len_a, len_b):
        chose = np.asarray(judge_pick["value"], dtype=bool)
        return np.where(chose, len_a - len_b, len_b - len_a)

    judge_pick["value"] = judge == 1
    monkeypatch.setattr(judge_module, "_oriented_length_difference", mutant)
    mutated = length_bias(judge, lengths, human_preferences=human)

    assert mutated.disagreement_coefficient < 0, (
        "the judge-oriented predictor should invert the sign on this corpus"
    )
    with pytest.raises(AssertionError):
        assert 0 < mutated.disagreement_coefficient < mutated.coefficient


def test_mutation_reporting_the_preference_fit_twice():
    """Mutation: copy the preference coefficient into the disagreement slot.

    Caught by test_the_disagreement_model_shrinks_the_confound_without_
    removing_it, which asserts the second coefficient is strictly below the
    first on a corpus built so that holding the human verdict fixed has to
    pull it down.
    """
    rng = np.random.default_rng(101)
    human, judge, lengths = quality_pairs(
        3000, rng, length_per_quality=140.0, judge_length_weight=0.0
    )

    r = length_bias(judge, lengths, human_preferences=human)
    mutated = r.disagreement_coefficient

    assert 0 < mutated < r.coefficient
    with pytest.raises(AssertionError):
        assert 0 < r.coefficient < r.coefficient


# --------------------------------------------------------------------------
# Types and the package surface
# --------------------------------------------------------------------------

def test_results_are_frozen():
    rng = np.random.default_rng(102)
    human, judge, lengths = quality_pairs(60, rng, judge_length_weight=0.01)
    frame = randomised_frame(30, 0.5, rng)

    results = [
        judge_validation(human, judge, n_boot=50, seed=1),
        position_bias(frame),
        length_bias(judge, lengths),
    ]
    for r in results:
        with pytest.raises(Exception):
            r.n_items = 0


def test_result_types():
    rng = np.random.default_rng(103)
    human, judge, lengths = quality_pairs(60, rng, judge_length_weight=0.01)

    assert isinstance(
        judge_validation(human, judge, n_boot=50, seed=1), JudgeValidation
    )
    assert isinstance(
        position_bias(randomised_frame(30, 0.5, np.random.default_rng(1))),
        PositionBias,
    )
    assert isinstance(length_bias(judge, lengths), LengthBias)


def test_judge_is_importable_from_the_package_root():
    import evalaudit

    for name in [
        "judge_validation", "position_bias", "length_bias",
        "JudgeValidation", "PositionBias", "LengthBias",
    ]:
        assert hasattr(evalaudit, name)
        assert name in evalaudit.__all__


def test_every_result_has_a_summary():
    rng = np.random.default_rng(104)
    human, judge, lengths = quality_pairs(80, rng, judge_length_weight=0.01)

    for r in [
        judge_validation(human, judge, n_boot=50, seed=1),
        position_bias(randomised_frame(40, 0.5, rng)),
        position_bias(both_orders_frame(40, 0.8, rng)),
        length_bias(judge, lengths),
        length_bias(judge, lengths, human_preferences=human),
    ]:
        assert isinstance(r.summary(), str)
        assert len(r.summary()) > 40
        assert str(r) == r.summary()


# --------------------------------------------------------------------------
# The both-orders design prints the interval on the flip share, and decides
# on it
#
# The interval on the flip share was computed and thrown away, and the
# summary printed the share with a bare p-value. It is printed now in the
# form the randomised design uses, and the verdict reads it. It is
# Clopper-Pearson, which inverts the exact test, so the verdict and the
# p-value cannot disagree about 50%.
# --------------------------------------------------------------------------

def flips_frame(first, flipped, consistent):
    """Pairs run both ways. ``first`` of the ``flipped`` pairs went to the
    output shown first, and ``consistent`` more pairs never flipped."""
    rows = []
    for p in range(flipped):
        toward_first = p < first
        rows += [
            (p, "x", "y", "x" if toward_first else "y"),
            (p, "y", "x", "y" if toward_first else "x"),
        ]
    for p in range(flipped, flipped + consistent):
        rows += [(p, "x", "y", "x"), (p, "y", "x", "x")]
    return pd.DataFrame(rows, columns=COMPARISON_COLUMNS)


def test_both_orders_prints_the_interval_on_the_flip_share():
    r = position_bias(flips_frame(7, 9, 21))
    lo, hi = proportion_confint(7, 9, method="beta")
    assert r.position_a_ci_low == pytest.approx(lo, abs=1e-12)
    assert r.position_a_ci_high == pytest.approx(hi, abs=1e-12)
    assert (
        " Of the 9 pairs it flipped on, 7 went to whichever output was shown "
        "first (77.8%, 95% CI: 40.0% to 97.2%, exact binomial p=0.1797)."
    ) in r.summary()
    assert "(77.8%, exact binomial" not in r.summary()


def test_both_orders_decides_on_the_interval_it_prints():
    """11 of 14 flips toward the first answer, exact binomial p=0.0574.

    Written for the Wilson interval, 52.4% to 92.4%, which cleared 50% and
    called position bias beside that p-value. The interval is
    Clopper-Pearson now, 49.2% to 95.3%, which inverts the exact test and so
    includes 50% whenever p is above 0.05. The verdict flips back to what
    0.3.0 said, and now the interval printed beside it agrees.
    """
    r = position_bias(flips_frame(11, 14, 16))
    assert r.p_value > 0.05
    assert r.position_a_ci_low < 0.5 < r.position_a_ci_high
    assert not r.has_position_effect
    assert CANNOT_SHOW_A_DIRECTION in r.summary()
    assert CALLS_IT_POSITION_BIAS not in r.summary()
    assert (
        "(78.6%, 95% CI: 49.2% to 95.3%, exact binomial p=0.0574)."
    ) in r.summary()


def test_the_both_orders_verdict_always_agrees_with_its_interval():
    # Below the fewest flips at which any split can reject a half, the
    # summary says the check could not test direction, in place of saying
    # this share is not clear of a half.
    need = _smallest_testable(0.95)
    for flipped in range(1, 17):
        for first in range(flipped + 1):
            r = position_bias(flips_frame(first, flipped, 4))
            clears = not (r.position_a_ci_low <= 0.5 <= r.position_a_ci_high)
            testable = flipped >= need
            assert r.has_position_effect == clears, (first, flipped)
            assert (CANNOT_SHOW_A_DIRECTION in r.summary()) is (
                testable and not clears
            ), (first, flipped)
            assert (
                "could not test the direction of the flips" in r.summary()
            ) is (not testable), (first, flipped)


def test_the_randomised_design_carries_the_same_interval_fields():
    r = position_bias(randomised_frame(200, 0.5, np.random.default_rng(3)))
    assert r.design == "randomised"
    assert (r.position_a_ci_low, r.position_a_ci_high) == (r.ci_low, r.ci_high)


def test_no_flips_leaves_no_interval_on_the_share():
    r = position_bias(flips_frame(0, 0, 10))
    assert r.design == "both_orders"
    assert np.isnan(r.position_a_ci_low)
    assert np.isnan(r.position_a_ci_high)
    assert not r.has_position_effect



# --------------------------------------------------------------------------
# Clopper-Pearson where an exact p is printed
#
# The rate tested against a half now gets the Clopper-Pearson interval,
# which inverts the exact binomial test whose p-value is printed beside it.
# Wilson and that test disagree at a half in 188 of the 20,300 (n, k) cells
# up to n=200, with Wilson on the permissive side every time.
# --------------------------------------------------------------------------

def exact_randomised_frame(k, n):
    """n singly judged pairs, k of them won by the output shown first."""
    return pd.DataFrame(
        [(f"p{i}", "x", "y", "x" if i < k else "y") for i in range(n)],
        columns=COMPARISON_COLUMNS,
    )


def test_the_verdict_and_the_p_value_never_disagree_about_a_half():
    """Every k <= n <= 30, in both designs. The interval matches scipy's
    exact interval, and the verdict read off it matches the p-value printed
    beside it. That holds by construction, since the interval inverts the
    test, so this pins the construction."""
    from scipy import stats as sp_stats

    for n in range(1, 31):
        for k in range(n + 1):
            exact = sp_stats.binomtest(k, n, 0.5)
            ci = exact.proportion_ci(confidence_level=0.95, method="exact")
            for r in (
                position_bias(exact_randomised_frame(k, n)),
                position_bias(flips_frame(k, n, 2)),
            ):
                where = (r.design, k, n)
                assert r.position_a_ci_low == pytest.approx(ci.low, abs=1e-12), where
                assert r.position_a_ci_high == pytest.approx(ci.high, abs=1e-12), where
                assert r.p_value == pytest.approx(exact.pvalue, abs=1e-12), where
                assert r.has_position_effect is (r.p_value < 0.05), where


def test_the_randomised_eleven_of_fourteen_flips_to_no_direction():
    """11 of 14 position-A wins, exact binomial p=0.0574. The Wilson
    interval, 52.4% to 92.4%, cleared 50%, so 0.3.0 said the judge favours
    the first output beside that p-value. Clopper-Pearson runs from 49.2% to
    95.3% and includes 50%."""
    r = position_bias(exact_randomised_frame(11, 14))
    assert r.design == "randomised"
    assert r.p_value > 0.05
    assert r.ci_low < 0.5 < r.ci_high
    assert not r.has_position_effect
    assert (
        "Position A won 78.6% of 14 judgements (95% CI: 49.2% to 95.3%, "
        "exact binomial p=0.0574)."
    ) in r.summary()
    assert RANDOMISED_INCLUDES_A_HALF in r.summary()
    assert RANDOMISED_CLEARS_A_HALF not in r.summary()


def test_the_consistency_interval_stays_wilson():
    """No test sits beside the consistency rate, so it keeps Wilson."""
    r = position_bias(flips_frame(7, 9, 21))
    lo, hi = proportion_confint(21, 30, method="wilson")
    assert r.ci_low == pytest.approx(lo, abs=1e-12)
    assert r.ci_high == pytest.approx(hi, abs=1e-12)


# --------------------------------------------------------------------------
# judge_validation against a human baseline
#
# Written before the implementation. The baseline is a long frame of items
# graded by two or more humans, with item_id, cluster_id, rater_id and
# rating. The function reports judge-human alpha and human-human alpha on
# the same items, and a percentile interval on judge-human minus
# human-human that resamples cluster_id. The verdict reads that interval
# and nothing else.
#
# validate_with_baseline makes the call for every test here except the
# refusals, which call judge_validation directly. item_ids names the item
# at each position of human and judge, and the baseline's item_id column is
# matched against it to find the judge's label on each baseline item. ties
# defaults to None. "category" keeps a tie as a label of its own, and
# "drop" sets it aside as no label. With a baseline, ties sets the coding
# for every figure in the result, the headline included. Under "drop" a
# headline item with a tie on either side is set aside and counted in
# n_dropped_ties, apart from the items with no label that n_dropped counts.
#
# A tie is a rating that reads "tie" once case and surrounding spaces are
# ignored, as bradley_terry's _is_tie reads one. A missing rating stays no
# label. It is never a tie here, where bradley_terry would count it as one.
#
# judge_validation raises ValueError for a baseline with no ties, for ties
# or item_ids with no baseline, for a repeated value in item_ids, for a
# baseline item that item_ids does not name, for a repeated (item_id,
# rater_id) pair in the baseline, and for a baseline at any level other
# than "nominal".
#
# Baseline items are set aside before anything is computed, by three rules
# in this order. An item with no judge label goes first. An item with fewer
# than two human labels goes next, and under "drop" only decisive labels
# count toward the two. Last, under "drop", an item whose judge label is a
# tie goes. Each item is counted once, under the first rule it fails. Both
# alphas use the items that remain. A baseline row with a missing rating is
# no label, so it counts toward nothing and changes nothing.
#
# The result carries baseline_judge_human, baseline_human_human,
# baseline_difference, baseline_ci_low, baseline_ci_high, baseline_n_items,
# baseline_n_no_judge_label, baseline_n_too_few_humans,
# baseline_n_judge_ties and baseline_n_boot_usable, and n_dropped_ties
# beside the existing n_dropped.
#
# The bootstrap is the one analysis/q5_judge_against_human_baseline.py ran.
# It is written down here because the published MT-Bench intervals pin it
# to the third decimal. Clusters are numbered in order of first appearance
# among the baseline rows that remain. One index matrix comes from
# default_rng(seed).integers(0, n_clusters, size=(n_boot, n_clusters)),
# and both alphas are computed on every draw from it. A draw where either
# alpha is undefined is left out, and the bounds are numpy's default
# percentiles of the difference over the draws that remain. Human-human is
# undefined exactly when every human label in a draw is the same, and
# judge-human can only be undefined then too. When the usable draws fall
# below _MIN_USABLE_SHARE there is no interval on the difference and no
# verdict. baseline_reference below does all of this apart from the
# package, and the intervals in the pinned summaries are the ones it gives.
#
# With a baseline, the summary has no band sentence. Under "drop" it says
# the judge's own ties decide which items it is scored on whenever the
# judge-tie rule set an item aside. When the interval on the difference
# excludes zero and the items that remain span fewer than THIN_SLICE
# clusters, a sentence after the verdict gives the cluster count and calls
# the verdict provisional. THIN_SLICE is 30, the line ScoreCI and the slice
# table use. The pinned summaries below show every sentence it can carry.
# --------------------------------------------------------------------------

PREFERENCE = np.array(["first", "second"], dtype=object)
TIE = "tie"
BASELINE_BOOT = 2000
BASELINE_SEED = 0

# The package's _MIN_USABLE_SHARE, copied out by hand. Below this share of
# usable draws there is no interval on the difference.
USABLE_SHARE = 0.90

MT_BENCH_DATA = Path(__file__).resolve().parent / "data"
MT_BENCH_BOOT = 5000
MT_BENCH_SEED = 0

# As analysis/mt-bench.md prints them. Judge-human, human-human, the
# difference, and the two bounds on the difference.
PUBLISHED_ALL_COMPARISONS = ("0.479", "0.478", "0.001", "-0.055", "0.054")
PUBLISHED_DECISIVE_ONLY = ("0.737", "0.692", "0.045", "0.002", "0.088")

# The same five at full precision, from run() in
# analysis/q5_judge_against_human_baseline.py, coded by alphabetical
# position, with 5,000 question resamples at seed 0. The published bounds
# were produced under NumPy 2.5.3, the version analysis/README.md records.
# These values come from q5 run again under NumPy 2.5.3 with evalaudit
# 0.4.0 from PyPI.
Q5_ALL_COMPARISONS = (
    0.4785201983909394, 0.4779214095927723, 0.0005987887981671047,
    -0.05499709908783848, 0.05449167095807316,
)
Q5_DECISIVE_ONLY = (
    0.7368054671588595, 0.6915237503781908, 0.045281716780668724,
    0.0019998554309556714, 0.0878113776308402,
)


def graded_items(human_accuracy, judge_accuracy, items_per_cluster, seed,
                 humans_per_item=3, human_tie=0.0, judge_tie=0.0):
    """A human baseline and the judge's label on each of its items.

    One cluster per entry of the two accuracy arrays. Each item has a true
    preference, first or second. Every human and the judge report it at
    their cluster's accuracy and report the other label otherwise. Raters
    h0, h1 and so on grade every item.

    human_tie and judge_tie are the chance that a label is replaced by
    "tie". Those draws come after all the others, so a fixture with no ties
    is the same whether or not the arguments exist.

    Returns the baseline frame and the judge's labels as a Series indexed
    by item_id.
    """
    rng = np.random.default_rng(seed)
    human_accuracy = np.asarray(human_accuracy, dtype=float)
    judge_accuracy = np.asarray(judge_accuracy, dtype=float)
    cluster = np.repeat(np.arange(human_accuracy.size), items_per_cluster)
    truth = rng.integers(0, 2, size=cluster.size)
    human_right = (
        rng.random((cluster.size, humans_per_item))
        < human_accuracy[cluster][:, None]
    )
    human = np.where(human_right, truth[:, None], 1 - truth[:, None])
    judge_right = rng.random(cluster.size) < judge_accuracy[cluster]
    judge = np.where(judge_right, truth, 1 - truth)
    human_labels = PREFERENCE[human]
    judge_labels = PREFERENCE[judge]
    human_labels[rng.random(human_labels.shape) < human_tie] = TIE
    judge_labels[rng.random(judge_labels.shape) < judge_tie] = TIE

    items = np.array([f"i{u}" for u in range(cluster.size)], dtype=object)
    frame = pd.DataFrame({
        "item_id": np.repeat(items, humans_per_item),
        "cluster_id": np.repeat([f"c{c}" for c in cluster], humans_per_item),
        "rater_id": np.tile(
            [f"h{r}" for r in range(humans_per_item)], cluster.size
        ),
        "rating": human_labels.ravel(),
    })
    return frame, pd.Series(judge_labels, index=items, name="judge")


def is_tie(values):
    """True where a rating is a tie.

    Read the way bradley_terry's _is_tie reads one, with case and
    surrounding spaces ignored, except that a missing rating is never a tie.
    Keeps the index of a Series.
    """
    values = pd.Series(values, dtype=object)
    present = values.notna()
    words = values.where(present, "").astype(str).str.strip().str.lower()
    return present & (words == TIE)


def headline_ties(frame, judge_labels):
    """How many headline items ties="drop" sets aside for a tie.

    An item where either side has no label is counted by n_dropped
    instead, so it is left out here.
    """
    human, judge, _ = headline_inputs(frame, judge_labels)
    present = pd.Series(human).notna() & pd.Series(judge).notna()
    return int((present & (is_tie(human) | is_tie(judge))).sum())


def kref_human_human(frame):
    """Human-human alpha from the krippendorff package, nominal, on exactly
    the ratings in the frame."""
    item_codes, items = pd.factorize(frame["item_id"], sort=False)
    rater_codes, raters = pd.factorize(frame["rater_id"], sort=False)
    values, coded = np.unique(frame["rating"].to_numpy(dtype=str),
                              return_inverse=True)
    matrix = np.full((raters.size, items.size), np.nan)
    matrix[rater_codes, item_codes] = coded
    return float(kref.alpha(reliability_data=matrix,
                            level_of_measurement="nominal"))


def kref_figures(frame, judge_labels):
    """Judge-human and human-human alpha from the krippendorff package,
    nominal, on exactly the items and ratings given.

    Judge-human pairs every human rating with the judge's label on its
    item. The caller builds the item set by hand, so this is the reference
    for which items the package keeps.
    """
    item_codes, items = pd.factorize(frame["item_id"], sort=False)
    ratings = frame["rating"].to_numpy(dtype=str)
    judged = judge_labels.loc[items].to_numpy(dtype=str)[item_codes]
    values = np.unique(np.concatenate([ratings, judged]))
    pairs = np.vstack([np.searchsorted(values, ratings),
                       np.searchsorted(values, judged)]).astype(float)
    judge_human = float(kref.alpha(reliability_data=pairs,
                                   level_of_measurement="nominal"))
    return judge_human, kref_human_human(frame)


def nominal_alpha(numerator, marginals):
    """Alpha from summed per-item disagreement and summed value counts."""
    n = marginals.sum(axis=-1)
    expected = n ** 2 - (marginals ** 2).sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = 1.0 - (n - 1) * numerator / expected
    return np.where(expected > 0, alpha, np.nan)


def baseline_reference(frame, judge_labels, unit="cluster_id",
                       n_boot=BASELINE_BOOT, seed=BASELINE_SEED,
                       confidence=0.95):
    """Both alphas, their difference, and percentile intervals on all
    three, computed apart from the package on the items given.

    The caller sets items aside first. Every item in the frame is used.

    ``unit`` is what one draw picks up. "cluster_id" is the design under
    test. "item_id" draws whole items. "row" draws single human ratings,
    each carrying the judge's label on its item, and rebuilds the items
    from whatever rows came up. The last two are the wrong units, and the
    tests use them to show that a fixture can tell them apart.

    Nominal only. The point figures are checked against kref_figures
    before anything is returned. The counts of undefined draws are split
    by which alpha was undefined, so a fixture can say which one it
    leaves undefined.
    """
    item_codes, items = pd.factorize(frame["item_id"], sort=False)
    ratings = frame["rating"].to_numpy(dtype=str)
    judged = judge_labels.loc[items].to_numpy(dtype=str)[item_codes]
    values = np.unique(np.concatenate([ratings, judged]))
    human = np.eye(values.size)[np.searchsorted(values, ratings)]
    judge = np.eye(values.size)[np.searchsorted(values, judged)]
    disagree = 1.0 - (human * judge).sum(axis=1)
    member = np.zeros((items.size, len(frame)))
    member[item_codes, np.arange(len(frame))] = 1.0

    def from_items(copies):
        """Both alphas for each row of ``copies``, a count per item."""
        counts = member @ human
        size = counts.sum(axis=1)
        hh_num = copies @ ((size ** 2 - (counts ** 2).sum(axis=1)) / (size - 1))
        jh_num = copies @ (2.0 * (member @ disagree))
        return (
            nominal_alpha(jh_num, copies @ (counts + member @ judge)),
            nominal_alpha(hh_num, copies @ counts),
        )

    def from_rows(copies):
        """Both alphas for each row of ``copies``, a count per rating."""
        counts = np.stack(
            [(copies * human[:, v]) @ member.T for v in range(values.size)],
            axis=-1,
        )
        size = counts.sum(axis=-1)
        pairable = size >= 2
        with np.errstate(divide="ignore", invalid="ignore"):
            per_item = (size ** 2 - (counts ** 2).sum(axis=-1)) / (size - 1)
        hh_num = np.where(pairable, per_item, 0.0).sum(axis=1)
        hh_marg = (counts * pairable[..., None]).sum(axis=1)
        jh_num = copies @ (2.0 * disagree)
        return (
            nominal_alpha(jh_num, copies @ (human + judge)),
            nominal_alpha(hh_num, hh_marg),
        )

    jh, hh = (float(a[0]) for a in from_items(np.ones((1, items.size))))
    assert (jh, hh) == pytest.approx(kref_figures(frame, judge_labels), abs=1e-9)

    group = {
        "cluster_id": pd.factorize(frame["cluster_id"], sort=False)[0],
        "item_id": item_codes,
        "row": np.arange(len(frame)),
    }[unit]
    n_groups = int(group.max()) + 1
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_groups, size=(n_boot, n_groups))
    offset = idx + np.arange(n_boot)[:, None] * n_groups
    drawn = np.bincount(offset.ravel(), minlength=n_boot * n_groups)
    drawn = drawn.reshape(n_boot, n_groups).astype(float)

    first_row = pd.Series(np.arange(len(frame))).groupby(item_codes).first()
    jh_b, hh_b = (
        from_rows(drawn) if unit == "row"
        else from_items(drawn[:, group[first_row.to_numpy()]])
    )
    judge_defined = np.isfinite(jh_b)
    human_defined = np.isfinite(hh_b)
    usable = judge_defined & human_defined
    tail = 100 * (1 - confidence) / 2

    def bounds(x):
        low, high = np.percentile(x[usable], [tail, 100 - tail])
        return float(low), float(high)

    return {
        "judge_human": jh,
        "human_human": hh,
        "difference": jh - hh,
        "difference_ci": bounds(jh_b - hh_b),
        "judge_human_ci": bounds(jh_b),
        "human_human_ci": bounds(hh_b),
        "n_undefined": int((~usable).sum()),
        "n_usable": int(usable.sum()),
        "n_judge_human_undefined": int((~judge_defined).sum()),
        "n_human_human_undefined": int((~human_defined).sum()),
    }


def baseline_items(frame, judge_labels, ties):
    """The baseline items the package keeps, built by hand.

    The three rules run in their fixed order, and each item counts under
    the first one it fails. Items with no judge label go first. A row with
    a missing rating is no label and never counts. Under "drop" the tie
    ratings go as no label too. Items left with fewer than two human labels
    go next. Last, under "drop", items whose judge label is a tie go. Every
    tie comes back spelled "tie", whatever its case and spacing were.

    Returns the remaining frame in its original row order, the judge's
    labels on its items, and the three counts in rule order.
    """
    judge_labels = judge_labels.where(~is_tie(judge_labels), TIE)
    frame = frame.assign(
        rating=frame["rating"].where(~is_tie(frame["rating"]), TIE)
    )
    no_judge = judge_labels.index[judge_labels.isna()]
    rest = frame[~frame["item_id"].isin(no_judge)]
    candidates = pd.unique(rest["item_id"])
    labelled = rest[rest["rating"].notna()]
    labelled = labelled[labelled["rating"] != TIE] if ties == "drop" else labelled
    raters = labelled.groupby("item_id")["rater_id"].nunique()
    enough = raters.index[raters >= 2]
    labelled = labelled[labelled["item_id"].isin(enough)]
    judged = judge_labels.loc[pd.unique(labelled["item_id"])]
    judge_ties = judged.index[(judged == TIE) & (ties == "drop")]
    kept = labelled[~labelled["item_id"].isin(judge_ties)].reset_index(drop=True)
    kept_labels = judge_labels.loc[pd.unique(kept["item_id"])]
    counts = (no_judge.size, candidates.size - enough.size, judge_ties.size)
    return kept, kept_labels, counts


def reference_figures(reference):
    low, high = reference["difference_ci"]
    return (reference["judge_human"], reference["human_human"],
            reference["difference"], low, high)


def baseline_figures(result):
    return (result.baseline_judge_human, result.baseline_human_human,
            result.baseline_difference, result.baseline_ci_low,
            result.baseline_ci_high)


def three_decimals(figures):
    return tuple(f"{x:.3f}" for x in figures)


def interval_width(reference):
    low, high = reference["difference_ci"]
    return high - low


def headline_inputs(frame, judge_labels):
    """The first human listed on each item, the judge's labels, and the
    item ids, one position per item."""
    first_human = (
        frame.drop_duplicates("item_id").set_index("item_id")["rating"]
    )
    return (
        first_human.loc[judge_labels.index].to_numpy(),
        judge_labels.to_numpy(),
        judge_labels.index.to_numpy(),
    )


def validate_with_baseline(frame, judge_labels, ties, n_boot=BASELINE_BOOT,
                           seed=BASELINE_SEED, confidence=0.95):
    """judge_validation with a human baseline, the call every test here
    makes except the refusals.

    The headline pair is the judge against the first human listed on each
    item. The baseline is every human rating in the frame.
    """
    human, judge, item_ids = headline_inputs(frame, judge_labels)
    return judge_validation(
        human, judge, item_ids=item_ids, human_baseline=frame, ties=ties,
        n_boot=n_boot, seed=seed, confidence=confidence,
    )


def every_figure(result):
    """Every number the result carries about the headline and the
    baseline, for comparing two results whole."""
    return (
        result.agreement, result.ci_low, result.ci_high, result.accuracy,
        result.n_items, result.n_dropped, result.n_dropped_ties,
        *baseline_figures(result),
        result.baseline_n_items, result.baseline_n_no_judge_label,
        result.baseline_n_too_few_humans, result.baseline_n_judge_ties,
        result.baseline_n_boot_usable,
    )


# Fixtures. Each docstring states the property the tests rely on, and each
# test asserts that property on the fixture before it calls the package.

def judge_like_a_fourth_human():
    """Three humans and a judge, all drawn the same way.

    Every rater, the judge included, reports an item's true preference 80%
    of the time, over 24 clusters of six items. Judge-human and human-human
    agreement estimate the same number.

    The property the tests rely on is that the interval on the difference
    includes zero, and that the bounds move when the seed does.
    """
    return graded_items([0.8] * 24, [0.8] * 24, items_per_cluster=6, seed=1)


def judge_more_reliable_than_the_humans():
    """The judge is right 98% of the time and each human 72%, over 24
    clusters of ten items.

    The property the test relies on is that the interval on the difference
    sits wholly above zero. The separate intervals on the two alphas do not
    overlap either, and the test checks that too. So this fixture cannot
    tell a verdict read off the difference from one read off the two
    intervals. The fixture for test_baseline_verdict_reads_the_difference
    can.
    """
    return graded_items([0.72] * 24, [0.98] * 24, items_per_cluster=10, seed=0)


def judge_less_reliable_than_the_humans():
    """The humans are right 90% of the time and the judge 60%, over 24
    clusters of six items.

    The property the test relies on is that the interval on the difference
    sits wholly below zero.
    """
    return graded_items([0.9] * 24, [0.6] * 24, items_per_cluster=6, seed=0)


def judge_that_guesses_in_half_the_clusters():
    """The humans are right 85% of the time everywhere. The judge is right
    95% of the time in the even clusters and guesses in the odd ones.

    Twelve clusters of 25 items, three ratings per item. Every item in a
    cluster gets the same judge, so the clusters differ from each other far
    more than the items inside one do. A bootstrap that draws items or rows
    treats 300 items or 900 ratings as independent evidence about a
    difference that mostly varies between 12 clusters.

    The property the test relies on is that resampling items and resampling
    rows each give an interval on the difference less than half as wide as
    resampling clusters. Both of those intervals also sit wholly below zero,
    where the cluster interval includes it.
    """
    return graded_items(
        [0.85] * 12, [0.95, 0.5] * 6, items_per_cluster=25, seed=0
    )


def judge_a_little_ahead_in_every_cluster():
    """Human accuracy runs from 60% to 94% over ten clusters of 30 items,
    and the judge is 8 points more accurate than the humans in each.

    The spread between clusters moves both alphas together, so each one has
    a wide interval. Their difference moves much less, because what the two
    share cancels in it.

    The property the test relies on is that the separate intervals on the
    two alphas overlap, and that the interval on the difference sits wholly
    above zero.
    """
    accuracy = np.linspace(0.6, 0.94, 10)
    return graded_items(
        accuracy, np.minimum(accuracy + 0.08, 1.0), items_per_cluster=30, seed=0
    )


def ties_on_both_sides():
    """Humans right 80% of the time and the judge 85%, over 24 clusters of
    six items, with 30% of human labels and 20% of judge labels replaced by
    a tie.

    The property the test relies on is that ties are on both sides, 131
    human labels and 29 judge labels, and that the two codings give
    different alphas. Under ties="drop" the too-few-humans rule sets aside
    30 items and the judge-tie rule 23 more. Six items fail both rules, so
    the counts would read 24 and 29 if the judge-tie rule ran first.
    """
    return graded_items(
        [0.8] * 24, [0.85] * 24, items_per_cluster=6, seed=2,
        human_tie=0.3, judge_tie=0.2,
    )


def judge_silent_on_some_items():
    """Humans right 80% of the time and the judge 85%, over 16 clusters of
    six items. The judge gives no label on the first twelve items where all
    three humans agree.

    The property the test relies on is that human-human alpha over every
    baseline item differs from human-human alpha over the items the judge
    labelled. Taking unanimous items out lowers it from 0.308 to 0.209.
    """
    frame, judge_labels = graded_items(
        [0.8] * 16, [0.85] * 16, items_per_cluster=6, seed=5
    )
    distinct = frame.groupby("item_id", sort=False)["rating"].nunique()
    silent = distinct.index[distinct == 1][:12]
    judge_labels = judge_labels.astype(object)
    judge_labels.loc[silent] = None
    return frame, judge_labels


def one_decisive_human_and_a_tie():
    """Two humans per item, right 80% of the time, and a judge right 80% of
    the time, over 16 clusters of six items. On the first twelve items
    where the judge disagrees with h0, h1's label is replaced by a tie.

    The property the test relies on is that those twelve items each hold
    one decisive human label and one tie, the judge gives no tie anywhere,
    and keeping the twelve items with their one decisive label would lower
    judge-human alpha from 0.417 to 0.323. Human-human alpha is the same
    either way, since an item with one label has no pair to compare.
    """
    frame, judge_labels = graded_items(
        [0.8] * 16, [0.8] * 16, items_per_cluster=6, seed=7, humans_per_item=2
    )
    h0 = frame[frame["rater_id"] == "h0"].set_index("item_id")["rating"]
    against = h0.index[(h0 != judge_labels.loc[h0.index]).to_numpy()][:12]
    tied = frame["item_id"].isin(against) & (frame["rater_id"] == "h1")
    frame.loc[tied, "rating"] = TIE
    return frame, judge_labels


def one_cluster_where_every_human_says_first():
    """Three clusters of ten items, humans and judge right 80% of the time.
    In c0 every human label is "first", and the judge alternates between
    "first" and "second".

    A draw that picks c0 three times holds human labels of one value only,
    so human-human alpha is undefined there. The judge's labels still vary,
    so judge-human alpha is defined.

    The property the test relies on is that 68 of 2,000 draws leave
    human-human alpha undefined and none leave judge-human undefined. That
    is 3.4%, under the 10% past which the package refuses an interval.
    """
    return clusters_where_every_human_says_first(["c0"])


def two_clusters_where_every_human_says_first():
    """The same three clusters, with every human label "first" in c1 as
    well as c0, and the judge alternating in both.

    A draw that picks only c0 and c1 leaves human-human alpha undefined.
    That happens in about (2/3) ** 3 of draws, near 30%.

    The property the test relies on is that 591 of 2,000
    draws leave human-human alpha undefined, which is past the 10% line,
    and none leave judge-human undefined.
    """
    return clusters_where_every_human_says_first(["c0", "c1"])


def clusters_where_every_human_says_first(clusters):
    """Three clusters of ten items, humans and judge right 80% of the time,
    and in each named cluster every human label set to "first" and the
    judge alternating between "first" and "second"."""
    frame, judge_labels = graded_items(
        [0.8] * 3, [0.8] * 3, items_per_cluster=10, seed=11
    )
    judge_labels = judge_labels.copy()
    for cluster in clusters:
        inside = frame["cluster_id"] == cluster
        frame.loc[inside, "rating"] = "first"
        items = pd.unique(frame.loc[inside, "item_id"])
        judge_labels.loc[items] = np.where(
            np.arange(items.size) % 2 == 0, "first", "second"
        )
    return frame, judge_labels


def some_items_graded_by_one_human():
    """judge_like_a_fourth_human with h1 and h2 removed from the first item
    of every third cluster, so eight items keep one human label each.

    The property the test relies on is that those eight items hold one
    human label, and that keeping them would move judge-human alpha from
    0.427 to 0.419. Human-human alpha is the
    same either way, since an item with one label has no pair to compare.
    """
    frame, judge_labels = judge_like_a_fourth_human()
    first_items = frame.drop_duplicates("cluster_id")["item_id"].iloc[::3]
    thinned = frame["item_id"].isin(first_items) & (frame["rater_id"] != "h0")
    return frame[~thinned].reset_index(drop=True), judge_labels


def judge_silent_among_ties():
    """ties_on_both_sides, with the judge's label removed on the first four
    items that have fewer than two decisive human labels and a decisive
    judge label.

    The property the test relies on is that four items fail both the
    no-judge-label rule and the too-few-humans rule, and six items fail
    both the too-few-humans rule and the judge-tie rule. An item cannot
    fail the first and last rules together, since a missing label is not a
    tie. So the counts come out 4, 26 and 23 only when the rules run
    no-judge-label, then too-few-humans, then judge-tie. Every other order
    moves one of the two groups of overlapping items to another count.
    """
    frame, judge_labels = ties_on_both_sides()
    decisive = frame[frame["rating"] != TIE].groupby("item_id")["rater_id"]
    decisive_humans = decisive.nunique().reindex(judge_labels.index, fill_value=0)
    thin = judge_labels.index[
        (decisive_humans < 2).to_numpy() & (judge_labels != TIE).to_numpy()
    ]
    judge_labels = judge_labels.astype(object)
    judge_labels.loc[thin[:4]] = None
    return frame, judge_labels


def ties_spelled_two_ways():
    """ties_on_both_sides, with every tie respelled. Human ties alternate
    between "Tie" and " tie ", and judge ties between " tie " and "Tie".

    The property the test relies on is that no tie is spelled "tie", both
    spellings appear on both sides, and reading the spellings as labels of
    their own would move the alphas. kref on the respelled data gives
    judge-human 0.144 and human-human 0.071, against 0.149 and 0.122 on the
    data as generated.
    """
    frame, judge_labels = ties_on_both_sides()
    human_ties = np.flatnonzero((frame["rating"] == TIE).to_numpy())
    frame.loc[human_ties, "rating"] = np.where(
        np.arange(human_ties.size) % 2 == 0, "Tie", " tie "
    )
    judge_labels = judge_labels.astype(object)
    judge_ties = np.flatnonzero((judge_labels == TIE).to_numpy())
    judge_labels.iloc[judge_ties] = np.where(
        np.arange(judge_ties.size) % 2 == 0, " tie ", "Tie"
    )
    return frame, judge_labels


def ties_with_a_missing_rating():
    """ties_on_both_sides with one row added at the end. Rater h3, who
    grades nothing else, has a row with no rating on i5, the
    first item with exactly one decisive human label and a decisive judge
    label.

    A missing rating is no label, so every figure, count and summary should
    be the one ties_on_both_sides gives. The property the test relies on is
    that reading the missing rating any other way would show. Read as a
    decisive label under "drop", it gives i5 a second decisive
    label and keeps it, so the too-few-humans count falls from 30 to 29.
    Under "category", read as a label of its own it moves human-human alpha
    from 0.122 to 0.121, and read as a tie, the way bradley_terry
    reads a missing winner, it moves it to 0.124.
    """
    frame, judge_labels = ties_on_both_sides()
    decisive = frame[frame["rating"] != TIE].groupby("item_id")["rater_id"]
    decisive_humans = decisive.nunique().reindex(judge_labels.index, fill_value=0)
    item = judge_labels.index[
        (decisive_humans == 1).to_numpy() & (judge_labels != TIE).to_numpy()
    ][0]
    cluster = frame.loc[frame["item_id"] == item, "cluster_id"].iloc[0]
    extra = pd.DataFrame({
        "item_id": [item], "cluster_id": [cluster], "rater_id": ["h3"],
        "rating": pd.Series([None], dtype=object),
    })
    return pd.concat([frame, extra], ignore_index=True), judge_labels


def headline_items_with_a_tie_and_no_label():
    """ties_on_both_sides with two headline items changed. On
    i1, where h0 says tie and the judge does not, the
    judge's label is removed. On i4, where the judge says tie
    and h0 does not, h0's rating is removed.

    Both were among the 64 headline items set aside for a tie. The property
    the test relies on is that each now has no label on one side and a tie
    on the other, so under "drop" they belong in n_dropped, which becomes 2,
    and n_dropped_ties falls to 62.
    """
    frame, judge_labels = ties_on_both_sides()
    human, judge, item_ids = headline_inputs(frame, judge_labels)
    human_tie = is_tie(human).to_numpy()
    judge_tie = is_tie(judge).to_numpy()
    tie_then_none = item_ids[human_tie & ~judge_tie][0]
    none_then_tie = item_ids[judge_tie & ~human_tie][0]
    judge_labels = judge_labels.astype(object)
    judge_labels.loc[tie_then_none] = None
    first_row = frame.index[frame["item_id"] == none_then_tie][0]
    frame = frame.astype({"rating": object})
    frame.loc[first_row, "rating"] = None
    return frame, judge_labels


def one_item_under_each_rule():
    """judge_like_a_fourth_human, which has no ties, with three items
    changed. The judge gives no label on i0. h1 and h2 say tie on i6, so it
    keeps one decisive human label. The judge says tie on i12.

    The property the test relies on is that under "drop" each baseline rule
    sets aside exactly one item, i0, i6 and i12 in rule order, one headline
    item has no label, i0, and one headline item has a tie, i12. Every count
    in the summary is one, so every sentence that gives a count is in the
    singular.
    """
    frame, judge_labels = judge_like_a_fourth_human()
    judge_labels = judge_labels.astype(object)
    judge_labels.loc["i0"] = None
    judge_labels.loc["i12"] = TIE
    frame.loc[(frame["item_id"] == "i6") & (frame["rater_id"] != "h0"), "rating"] = TIE
    return frame, judge_labels


def six_clusters_where_everyone_says_first():
    """Eight clusters of three items, three humans per item. In c0 to c5
    every human and the judge say "first". c6 and c7 come from graded_items
    and each hold at least one other human label.

    A draw is undefined when it picks only from c0 to c5, which happens
    with probability 0.75 ** 8, just over 10%. So the usable share of 2,000
    draws falls either side of the 90% line depending on the seed.

    The property the test relies on is that seed 1 leaves exactly 1,800
    usable draws, on the line, and seed 20 leaves exactly 1,799, under it.
    """
    frame, judge_labels = graded_items(
        [0.8] * 8, [0.8] * 8, items_per_cluster=3, seed=3
    )
    unanimous = frame["cluster_id"].isin([f"c{c}" for c in range(6)])
    frame.loc[unanimous, "rating"] = "first"
    judge_labels = judge_labels.copy()
    judge_labels.loc[pd.unique(frame.loc[unanimous, "item_id"])] = "first"
    return frame, judge_labels


def three_items_two_of_them_unanimous():
    """Three items in three clusters, three humans each. On i0 and i1 every
    human and the judge say "first". On i2 the humans say "second", "first"
    and "second", and the judge says "first".

    A draw that picks only i0 and i1 holds one label, on the headline pair
    and in the baseline alike, and that happens in about (2/3) ** 3 of
    draws. The property the test relies on is that both the headline
    interval and the baseline interval are refused.
    """
    frame = pd.DataFrame({
        "item_id": np.repeat(["i0", "i1", "i2"], 3),
        "cluster_id": np.repeat(["c0", "c1", "c2"], 3),
        "rater_id": np.tile(["h0", "h1", "h2"], 3),
        "rating": ["first"] * 6 + ["second", "first", "second"],
    })
    judge_labels = pd.Series(
        ["first", "first", "first"], index=["i0", "i1", "i2"], dtype=object,
        name="judge",
    )
    return frame, judge_labels


def judge_ahead_on_29_clusters():
    """The judge right 98% of the time and each human 72%, over 29 clusters
    of ten items.

    The property the test relies on is that the interval on the difference
    sits wholly above zero and rests on 29 clusters, one under THIN_SLICE.
    """
    return graded_items([0.72] * 29, [0.98] * 29, items_per_cluster=10, seed=0)


def judge_ahead_on_30_clusters():
    """The same design over 30 clusters of ten items.

    The property the test relies on is that the interval on the difference
    sits wholly above zero and rests on 30 clusters, exactly THIN_SLICE.
    """
    return graded_items([0.72] * 30, [0.98] * 30, items_per_cluster=10, seed=0)


def judge_ahead_on_30_clusters_with_one_unjudged():
    """judge_ahead_on_30_clusters with the judge's label removed on every
    item of c0.

    The property the test relies on is that the frame spans 30 clusters,
    the no-judge-label rule sets aside all ten items of c0, so the items
    that remain span 29, and the interval on the difference still sits
    wholly above zero.
    """
    frame, judge_labels = judge_ahead_on_30_clusters()
    judge_labels = judge_labels.astype(object)
    judge_labels.loc[pd.unique(frame.loc[frame["cluster_id"] == "c0", "item_id"])] = None
    return frame, judge_labels


def mt_bench_splits():
    """The human and gpt4_pair splits of lmsys/mt_bench_human_judgments at
    revision f7d2896, as committed under tests/data.

    tests/data/make_mt_bench_csv.py wrote them from the parquet files by
    selecting six columns. winner keeps its raw strings. Every string is
    read as it is, so no value turns into a missing one.
    """
    return tuple(
        pd.read_csv(MT_BENCH_DATA / f"mt_bench_{split}.csv",
                    keep_default_na=False, na_values=[])
        for split in ("human", "gpt4_pair")
    )


def mt_bench_baseline(human, gpt4):
    """Every MT-Bench comparison two or more humans judged, ties kept.

    Built the way analysis/q5_judge_against_human_baseline.py builds its
    units. An item is one question, one ordered pair of models and one
    turn. A human's first vote on an item is kept, and an item needs two or
    more distinct humans. The label is the winner's alphabetical position
    in the pair, "first" or "second", or "tie". gpt4_pair's "tie" and "tie
    (inconsistent)" both become "tie". The cluster is question_id. Rows
    stay in the order of the human split.

    The property the MT-Bench tests rely on is checked by
    assert_mt_bench_is_the_published_data.
    """
    def labelled(votes):
        lo = votes[["model_a", "model_b"]].min(axis=1).to_numpy()
        winner = np.where(
            votes["winner"] == "model_a", votes["model_a"],
            np.where(votes["winner"] == "model_b", votes["model_b"], TIE),
        )
        return votes.assign(
            lo=lo,
            hi=votes[["model_a", "model_b"]].max(axis=1),
            label=np.where(
                winner == TIE, TIE, np.where(winner == lo, "first", "second")
            ),
        )

    judged = labelled(gpt4)[["question_id", "lo", "hi", "turn", "label"]]
    votes = labelled(human).merge(
        judged.rename(columns={"label": "judge_label"}),
        on=["question_id", "lo", "hi", "turn"], how="left", validate="m:1",
    )
    votes["item_id"] = (
        votes["question_id"].astype(str) + "|" + votes["model_a"] + "|"
        + votes["model_b"] + "|t" + votes["turn"].astype(str)
    )
    votes = votes.drop_duplicates(["item_id", "judge"], keep="first")
    raters = votes.groupby("item_id")["judge"].nunique()
    votes = votes[votes["item_id"].isin(raters.index[raters >= 2])]
    votes = votes.reset_index(drop=True)

    frame = pd.DataFrame({
        "item_id": votes["item_id"],
        "cluster_id": votes["question_id"],
        "rater_id": votes["judge"],
        "rating": votes["label"],
    })
    judge_labels = votes.groupby("item_id", sort=False)["judge_label"].first()
    return frame, judge_labels


def assert_mt_bench_is_the_published_data(human, gpt4, frame, judge_labels):
    """The committed files are the two splits, with raw winner strings, and
    the frame built from them is the one the write-up measured.

    Ties are on both sides, 386 human labels and 193 judge labels. The 80
    clusters hold between 2 and 18 items each, and the 761 items carry
    between two and five human labels, 1,720 in all. So clusters, items and
    rows are three different units. Every item has a judge label.
    """
    assert (len(human), len(gpt4)) == (3355, 2400)
    assert set(human["winner"]) == {"model_a", "model_b", "tie"}
    assert set(gpt4["winner"]) == {
        "model_a", "model_b", "tie", "tie (inconsistent)"
    }
    labels_per_item = frame.groupby("item_id").size()
    items_per_cluster = frame.groupby("cluster_id")["item_id"].nunique()
    assert (len(frame), len(labels_per_item), len(items_per_cluster)) == (
        1720, 761, 80
    )
    assert (
        int((frame["rating"] == TIE).sum()), int((judge_labels == TIE).sum())
    ) == (386, 193)
    assert sorted(labels_per_item.unique()) == [2, 3, 4, 5]
    assert (items_per_cluster.min(), items_per_cluster.max()) == (2, 18)
    assert set(judge_labels) == {"first", "second", TIE}


# The full summaries. Written out whole and compared whole. The wording is
# new, the figures are what baseline_reference gives on each fixture, and
# the headline is what judge_validation already prints for the first human
# on each item, on the items the tie coding keeps.

SUMMARY_MT_BENCH_ALL_COMPARISONS = (
    "Judge and human agree at alpha 0.497 (95% CI: 0.448 to 0.547, nominal,"
    " 761 items). Plain accuracy is 66.9%. Against the human baseline, on "
    "761 items, the judge agrees with the human labels at alpha 0.479 and "
    "the humans agree with each other at alpha 0.478. Judge-human minus "
    "human-human is +0.001 (95% CI: -0.055 to +0.054, resampling 80 "
    "clusters). Ties count as a label of their own on both sides. The "
    "interval includes zero, so the data cannot show that the judge agrees "
    "with a human any more or less than a second human does. That does not "
    "mean it agrees equally well."
)


SUMMARY_MT_BENCH_DECISIVE_ONLY = (
    "Judge and human agree at alpha 0.761 (95% CI: 0.701 to 0.816, nominal,"
    " 468 items). Plain accuracy is 88.0%. 293 items were set aside because"
    " one side called it a tie. Against the human baseline, on 453 items, "
    "the judge agrees with the human labels at alpha 0.737 and the humans "
    "agree with each other at alpha 0.692. Judge-human minus human-human is"
    " +0.045 (95% CI: +0.002 to +0.088, resampling 78 clusters). Ties are "
    "set aside as no label on both sides. 225 baseline items were set aside"
    " because fewer than two humans gave a decisive label. 83 baseline "
    "items were set aside because the judge's label was a tie. The judge's "
    "own ties decide which items it is scored on. The whole interval sits "
    "above zero, so the judge agrees with a human more than a second human "
    "does. A judge that sits nearer the middle of the human spread than a "
    "typical human does will score this way, so this does not show that the"
    " judge is better than a human."
)


SUMMARY_INCLUDES_ZERO = (
    "Judge and human agree at alpha 0.363 (95% CI: 0.211 to 0.505, nominal,"
    " 144 items). Plain accuracy is 68.1%. Against the human baseline, on "
    "144 items, the judge agrees with the human labels at alpha 0.408 and "
    "the humans agree with each other at alpha 0.427. Judge-human minus "
    "human-human is -0.019 (95% CI: -0.106 to +0.074, resampling 24 "
    "clusters). Ties count as a label of their own on both sides. The "
    "interval includes zero, so the data cannot show that the judge agrees "
    "with a human any more or less than a second human does. That does not "
    "mean it agrees equally well."
)


SUMMARY_ABOVE_ZERO = (
    "Judge and human agree at alpha 0.409 (95% CI: 0.292 to 0.526, nominal,"
    " 240 items). Plain accuracy is 70.4%. Against the human baseline, on "
    "240 items, the judge agrees with the human labels at alpha 0.414 and "
    "the humans agree with each other at alpha 0.115. Judge-human minus "
    "human-human is +0.299 (95% CI: +0.237 to +0.357, resampling 24 "
    "clusters). Ties count as a label of their own on both sides. The whole"
    " interval sits above zero, so the judge agrees with a human more than "
    "a second human does. A judge that sits nearer the middle of the human "
    "spread than a typical human does will score this way, so this does not"
    " show that the judge is better than a human. That interval rests on "
    "only 24 clusters, so treat the verdict as provisional."
)


SUMMARY_BELOW_ZERO = (
    "Judge and human agree at alpha 0.156 (95% CI: -0.012 to 0.308, "
    "nominal, 144 items). Plain accuracy is 57.6%. Against the human "
    "baseline, on 144 items, the judge agrees with the human labels at "
    "alpha 0.153 and the humans agree with each other at alpha 0.551. "
    "Judge-human minus human-human is -0.398 (95% CI: -0.569 to -0.246, "
    "resampling 24 clusters). Ties count as a label of their own on both "
    "sides. The whole interval sits below zero, so the judge agrees with a "
    "human less than a second human does. On these items the judge is not a"
    " stand-in for a second human. That interval rests on only 24 clusters,"
    " so treat the verdict as provisional."
)


SUMMARY_OVERLAPPING_INTERVALS = (
    "Judge and human agree at alpha 0.418 (95% CI: 0.317 to 0.520, nominal,"
    " 300 items). Plain accuracy is 71.0%. Against the human baseline, on "
    "300 items, the judge agrees with the human labels at alpha 0.436 and "
    "the humans agree with each other at alpha 0.362. Judge-human minus "
    "human-human is +0.074 (95% CI: +0.036 to +0.105, resampling 10 "
    "clusters). Ties count as a label of their own on both sides. The whole"
    " interval sits above zero, so the judge agrees with a human more than "
    "a second human does. A judge that sits nearer the middle of the human "
    "spread than a typical human does will score this way, so this does not"
    " show that the judge is better than a human. That interval rests on "
    "only 10 clusters, so treat the verdict as provisional."
)


SUMMARY_TIES_AS_CATEGORY = (
    "Judge and human agree at alpha 0.103 (95% CI: -0.022 to 0.220, "
    "nominal, 144 items). Plain accuracy is 41.0%. Against the human "
    "baseline, on 144 items, the judge agrees with the human labels at "
    "alpha 0.149 and the humans agree with each other at alpha 0.122. "
    "Judge-human minus human-human is +0.027 (95% CI: -0.077 to +0.125, "
    "resampling 24 clusters). Ties count as a label of their own on both "
    "sides. The interval includes zero, so the data cannot show that the "
    "judge agrees with a human any more or less than a second human does. "
    "That does not mean it agrees equally well."
)


SUMMARY_TIES_DROPPED = (
    "Judge and human agree at alpha 0.277 (95% CI: 0.054 to 0.464, nominal,"
    " 80 items). Plain accuracy is 63.7%. 64 items were set aside because "
    "one side called it a tie. Against the human baseline, on 91 items, the"
    " judge agrees with the human labels at alpha 0.374 and the humans "
    "agree with each other at alpha 0.360. Judge-human minus human-human is"
    " +0.014 (95% CI: -0.185 to +0.194, resampling 24 clusters). Ties are "
    "set aside as no label on both sides. 30 baseline items were set aside "
    "because fewer than two humans gave a decisive label. 23 baseline items"
    " were set aside because the judge's label was a tie. The judge's own "
    "ties decide which items it is scored on. The interval includes zero, "
    "so the data cannot show that the judge agrees with a human any more or"
    " less than a second human does. That does not mean it agrees equally "
    "well."
)


SUMMARY_UNDEFINED_RESAMPLES = (
    "Judge and human agree at alpha 0.409 (95% CI: 0.066 to 0.718, nominal,"
    " 30 items). Plain accuracy is 70.0%. Against the human baseline, on 30"
    " items, the judge agrees with the human labels at alpha 0.381 and the "
    "humans agree with each other at alpha 0.546. Judge-human minus human-"
    "human is -0.165 (95% CI: -0.571 to +0.359, resampling 3 clusters). 68 "
    "of 2000 resamples left an alpha undefined, and the interval comes from"
    " the other 1932. Those are the resamples where every human label was "
    "the same, so leaving them out shifts the interval in the judge's "
    "favour. Ties count as a label of their own on both sides. The interval"
    " includes zero, so the data cannot show that the judge agrees with a "
    "human any more or less than a second human does. That does not mean it"
    " agrees equally well."
)


SUMMARY_NO_INTERVAL = (
    "Judge and human agree at alpha 0.063 (95% CI: -0.317 to 0.388, "
    "nominal, 30 items). Plain accuracy is 56.7%. Against the human "
    "baseline, on 30 items, the judge agrees with the human labels at alpha"
    " 0.070 and the humans agree with each other at alpha 0.641. Judge-"
    "human minus human-human is -0.571. Ties count as a label of their own "
    "on both sides. There is no interval on the difference, and so no "
    "verdict. 591 of 2000 resamples left an alpha undefined, above the 10% "
    "this reports through. Those are the resamples where every human label "
    "was the same, so an interval from the rest would lean in the judge's "
    "favour."
)


SUMMARY_ONE_HUMAN = (
    "Judge and human agree at alpha 0.363 (95% CI: 0.211 to 0.505, nominal,"
    " 144 items). Plain accuracy is 68.1%. Against the human baseline, on "
    "136 items, the judge agrees with the human labels at alpha 0.427 and "
    "the humans agree with each other at alpha 0.432. Judge-human minus "
    "human-human is -0.006 (95% CI: -0.097 to +0.084, resampling 24 "
    "clusters). Ties count as a label of their own on both sides. 8 "
    "baseline items were set aside because fewer than two humans graded "
    "them. The interval includes zero, so the data cannot show that the "
    "judge agrees with a human any more or less than a second human does. "
    "That does not mean it agrees equally well."
)


SUMMARY_JUDGE_SILENT = (
    "Judge and human agree at alpha 0.286 (95% CI: 0.077 to 0.479, nominal,"
    " 84 items). Plain accuracy is 64.3%. 12 items were set aside because "
    "one side had no label. Against the human baseline, on 84 items, the "
    "judge agrees with the human labels at alpha 0.348 and the humans agree"
    " with each other at alpha 0.209. Judge-human minus human-human is "
    "+0.139 (95% CI: -0.030 to +0.293, resampling 16 clusters). Ties count "
    "as a label of their own on both sides. 12 baseline items were set "
    "aside because the judge gave no label. The interval includes zero, so "
    "the data cannot show that the judge agrees with a human any more or "
    "less than a second human does. That does not mean it agrees equally "
    "well."
)


SUMMARY_ON_THE_LINE = (
    "Judge and human agree at alpha 0.781 (95% CI: -0.022 to 1.000, "
    "nominal, 24 items). Plain accuracy is 95.8%. Against the human "
    "baseline, on 24 items, the judge agrees with the human labels at alpha"
    " 0.580 and the humans agree with each other at alpha 0.376. Judge-"
    "human minus human-human is +0.204 (95% CI: -0.328 to +0.341, "
    "resampling 8 clusters). 200 of 2000 resamples left an alpha undefined,"
    " and the interval comes from the other 1800. Those are the resamples "
    "where every human label was the same, so leaving them out shifts the "
    "interval in the judge's favour. Ties count as a label of their own on "
    "both sides. The interval includes zero, so the data cannot show that "
    "the judge agrees with a human any more or less than a second human "
    "does. That does not mean it agrees equally well."
)

SUMMARY_UNDER_THE_LINE = (
    "Judge and human agree at alpha 0.781 (95% CI: -0.022 to 1.000, "
    "nominal, 24 items). Plain accuracy is 95.8%. Against the human "
    "baseline, on 24 items, the judge agrees with the human labels at alpha"
    " 0.580 and the humans agree with each other at alpha 0.376. Judge-"
    "human minus human-human is +0.204. Ties count as a label of their own "
    "on both sides. There is no interval on the difference, and so no "
    "verdict. 201 of 2000 resamples left an alpha undefined, above the 10% "
    "this reports through. Those are the resamples where every human label "
    "was the same, so an interval from the rest would lean in the judge's "
    "favour."
)

SUMMARY_ONE_OF_EACH = (
    "Judge and human agree at alpha 0.368 (95% CI: 0.206 to 0.521, nominal,"
    " 142 items). Plain accuracy is 68.3%. 1 item was set aside because one"
    " side had no label. 1 item was set aside because one side called it a "
    "tie. Against the human baseline, on 141 items, the judge agrees with "
    "the human labels at alpha 0.410 and the humans agree with each other "
    "at alpha 0.434. Judge-human minus human-human is -0.024 (95% CI: "
    "-0.111 to +0.070, resampling 24 clusters). Ties are set aside as no "
    "label on both sides. 1 baseline item was set aside because the judge "
    "gave no label. 1 baseline item was set aside because fewer than two "
    "humans gave a decisive label. 1 baseline item was set aside because "
    "the judge's label was a tie. The judge's own ties decide which items "
    "it is scored on. The interval includes zero, so the data cannot show "
    "that the judge agrees with a human any more or less than a second "
    "human does. That does not mean it agrees equally well."
)

SUMMARY_BOTH_REFUSE = (
    "Judge and human agree at alpha 0.000 (nominal, 3 items). There is no "
    "interval on that alpha. 591 of 2000 resamples left it undefined, above"
    " the 10% this reports through. Those are the resamples where every "
    "label was the same, so percentiles of the rest would understate the "
    "upper bound. Plain accuracy is 66.7%. Against the human baseline, on 3"
    " items, the judge agrees with the human labels at alpha -0.062 and the"
    " humans agree with each other at alpha 0.429. Judge-human minus human-"
    "human is -0.491. Ties count as a label of their own on both sides. "
    "There is no interval on the difference, and so no verdict. 591 of 2000"
    " resamples left an alpha undefined, above the 10% this reports "
    "through. Those are the resamples where every human label was the same,"
    " so an interval from the rest would lean in the judge's favour."
)


SUMMARY_ONE_DECISIVE_HUMAN = (
    "Judge and human agree at alpha 0.398 (95% CI: 0.211 to 0.567, nominal,"
    " 96 items). Plain accuracy is 69.8%. Against the human baseline, on 84"
    " items, the judge agrees with the human labels at alpha 0.417 and the "
    "humans agree with each other at alpha 0.302. Judge-human minus human-"
    "human is +0.116 (95% CI: -0.100 to +0.314, resampling 16 clusters). "
    "Ties are set aside as no label on both sides. 12 baseline items were "
    "set aside because fewer than two humans gave a decisive label. The "
    "interval includes zero, so the data cannot show that the judge agrees "
    "with a human any more or less than a second human does. That does not "
    "mean it agrees equally well."
)

HEADLINE_WITHOUT_RESAMPLES = (
    "Judge and human agree at alpha 0.363 (nominal, 144 items). No interval"
    " was computed, so nothing here is placed against sampling error. Plain"
    " accuracy is 68.1%. Without an interval there is nothing to place the "
    "judge's agreement with the humans against the conventional lines at "
    "0.667 and 0.800, so the data cannot show that it clears either. That "
    "does not mean it falls short of them. These lines were set for human "
    "coders, and how closely a judge has to agree depends on the decision it "
    "is used for. Calling judge_validation with a human_baseline measures the "
    "judge against a second human instead."
)

HEADLINE_REFUSED = (
    "Judge and human agree at alpha 0.000 (nominal, 3 items). There is no "
    "interval on that alpha. 591 of 2000 resamples left it undefined, above"
    " the 10% this reports through. Those are the resamples where every "
    "label was the same, so percentiles of the rest would understate the "
    "upper bound. Plain accuracy is 66.7%. Without an interval there is "
    "nothing to place the judge's agreement with the humans against the "
    "conventional lines at 0.667 and 0.800, so the data cannot show that it"
    " clears either. That does not mean it falls short of them. These lines "
    "were set for human coders, and how closely a judge has to agree depends "
    "on the decision it is used for. Calling judge_validation with a "
    "human_baseline measures the judge against a second human instead."
)


SUMMARY_29_CLUSTERS = (
    "Judge and human agree at alpha 0.382 (95% CI: 0.270 to 0.492, nominal,"
    " 290 items). Plain accuracy is 69.3%. Against the human baseline, on "
    "290 items, the judge agrees with the human labels at alpha 0.410 and "
    "the humans agree with each other at alpha 0.156. Judge-human minus "
    "human-human is +0.255 (95% CI: +0.202 to +0.309, resampling 29 "
    "clusters). Ties count as a label of their own on both sides. The whole"
    " interval sits above zero, so the judge agrees with a human more than "
    "a second human does. A judge that sits nearer the middle of the human "
    "spread than a typical human does will score this way, so this does not"
    " show that the judge is better than a human. That interval rests on "
    "only 29 clusters, so treat the verdict as provisional."
)

SUMMARY_30_CLUSTERS = (
    "Judge and human agree at alpha 0.418 (95% CI: 0.317 to 0.519, nominal,"
    " 300 items). Plain accuracy is 71.0%. Against the human baseline, on "
    "300 items, the judge agrees with the human labels at alpha 0.417 and "
    "the humans agree with each other at alpha 0.142. Judge-human minus "
    "human-human is +0.274 (95% CI: +0.224 to +0.323, resampling 30 "
    "clusters). Ties count as a label of their own on both sides. The whole"
    " interval sits above zero, so the judge agrees with a human more than "
    "a second human does. A judge that sits nearer the middle of the human "
    "spread than a typical human does will score this way, so this does not"
    " show that the judge is better than a human."
)


SUMMARY_30_CLUSTERS_ONE_UNJUDGED = (
    "Judge and human agree at alpha 0.432 (95% CI: 0.327 to 0.529, nominal,"
    " 290 items). Plain accuracy is 71.7%. 10 items were set aside because "
    "one side had no label. Against the human baseline, on 290 items, the "
    "judge agrees with the human labels at alpha 0.424 and the humans agree"
    " with each other at alpha 0.140. Judge-human minus human-human is "
    "+0.284 (95% CI: +0.233 to +0.331, resampling 29 clusters). Ties count "
    "as a label of their own on both sides. 10 baseline items were set "
    "aside because the judge gave no label. The whole interval sits above "
    "zero, so the judge agrees with a human more than a second human does. "
    "A judge that sits nearer the middle of the human spread than a typical"
    " human does will score this way, so this does not show that the judge "
    "is better than a human. That interval rests on only 29 clusters, so "
    "treat the verdict as provisional."
)


# baseline_reference on judge_like_a_fourth_human at seed 1. At seed 0
# the bounds are -0.10578 and 0.07356.
SEED_1_BOUNDS = (-0.11088995448993597, 0.06908082521187421)


# baseline_reference on judge_like_a_fourth_human at confidence 0.90 and
# seed 0. At 0.95 the bounds are -0.10578 and 0.07356.
CONFIDENCE_90_BOUNDS = (-0.0923096724775582, 0.0595140973148152)


def test_baseline_reproduces_the_published_mt_bench_figures():
    """The ties-as-a-label row of analysis/mt-bench.md, coded by the
    winner's alphabetical position.

    The write-up reports judge-human alpha 0.479, human-human 0.478, and a
    difference of +0.001 with a 95% interval from -0.055 to +0.054, from
    5,000 question resamples at seed 0. The fixture is built the way q5
    built it, and the published figures are the reference, at three
    decimals and at full precision from q5's run().

    These are the inputs on which a wrong implementation would still match.

    - The ties argument ignored and "tie" read as an ordinary label. Under
      ties="category" that is the same computation. The decisive-only test
      catches it, since there a tie has to leave.
    - Clusters in sorted order. The human split is sorted by question_id,
      so sorted order and first-appearance order draw the same resamples.
      The synthetic fixtures name clusters c0 to c23, where the two orders
      differ.
    - A seed ignored in favour of default_rng(0). The seed-1 test catches
      it.
    - A confidence argument ignored. Only 0.95 runs here. The
      confidence-0.90 test catches it.
    - Items without a judge label. Every item here has one. The silent-judge
      test covers them.
    - Items graded by one human. The frame is filtered to two or more
      before the call, as q5 did. The one-human test covers them.
    - A tie recognised only when spelled exactly "tie". Every tie here is
      spelled that way. The spelling test catches it.
    - A rule for undefined resamples. All 5,000 resamples define both
      alphas here. The two undefined-resample tests cover it, on each side
      of the refusal line.

    These are the inputs that do tell the implementations apart.

    - Ties dropped on both sides. That gives 453 items at 0.737 against
      0.692, a difference of +0.045 (+0.002 to +0.088).
    - Clusters equal to items or to rows. Here 80 clusters hold 761 items
      and 1,720 ratings. Resampling items gives -0.045 to +0.046, and
      resampling rows gives -0.262 to -0.180.
    - The judge added as one more rater on each item gives 0.481.
    - Human-human from the first two humans on each item gives 0.497.

    Three margins are thin. The upper bound is 0.054492, which is 0.000008
    under the point where it prints as 0.055, so a percentile rule other
    than numpy's default can move it. An n_boot of 1,000 or 2,000 in place
    of 5,000 is caught by that bound alone. And the sign rests on the third
    decimal. With the subtraction reversed the result prints as -0.001, from
    -0.054 to 0.055. The full-precision pins close all three.
    """
    human, gpt4 = mt_bench_splits()
    frame, judge_labels = mt_bench_baseline(human, gpt4)
    assert_mt_bench_is_the_published_data(human, gpt4, frame, judge_labels)
    reference = baseline_reference(
        frame, judge_labels, n_boot=MT_BENCH_BOOT, seed=MT_BENCH_SEED
    )
    assert three_decimals(reference_figures(reference)) == PUBLISHED_ALL_COMPARISONS
    assert reference_figures(reference) == pytest.approx(
        Q5_ALL_COMPARISONS, abs=1e-9
    )

    result = validate_with_baseline(
        frame, judge_labels, ties="category",
        n_boot=MT_BENCH_BOOT, seed=MT_BENCH_SEED,
    )

    assert three_decimals(baseline_figures(result)) == PUBLISHED_ALL_COMPARISONS
    assert baseline_figures(result) == pytest.approx(
        Q5_ALL_COMPARISONS, abs=1e-9
    )
    assert result.summary() == SUMMARY_MT_BENCH_ALL_COMPARISONS


def test_baseline_reproduces_the_published_decisive_only_figures():
    """The decisive-only row of analysis/mt-bench.md, coded by the winner's
    alphabetical position, under ties="drop".

    The package gets all 761 items with their ties and has to set aside the
    same ones q5 did. The too-few-humans rule takes 225 items with fewer
    than two decisive human labels, and the judge-tie rule then takes 83
    the judge called a tie, which leaves 453 items in 78 clusters. The
    write-up reports judge-human 0.737, human-human 0.692, and a difference
    of +0.045 from +0.002 to +0.088. Its separate intervals, 0.667 to 0.800
    and 0.622 to 0.757, overlap, so only the interval on the difference
    separates the two figures.

    ties="drop" also sets the headline's coding. 293 of the
    761 headline items have a tie from the first human or the judge, and
    they leave the headline too.

    These are the inputs on which a wrong implementation would still match.

    - Rule order, on the figures. Whichever rule runs first, the same 453
      items remain. The counts catch a reversed order, which reads 193
      judge ties and then 115 items with too few humans. No item here lacks
      a judge label, so the place of that rule shows only in the rule-order
      test.
    - A judge tie counted as a missing judge label. The figures are the
      same. The counts catch it, since baseline_n_judge_ties would be zero.
    - Clusters in sorted order. The 78 question_ids appear in sorted order.
    - A seed ignored in favour of default_rng(0), or a confidence argument
      ignored. The seed-1 and confidence-0.90 tests catch them.
    - A rule for undefined resamples. All 5,000 resamples define both
      alphas here.
    - Items without a judge label, and items graded by one human. Neither
      occurs here.
    - Which of gpt4_pair's two tie strings counts as a tie, and ties spelled
      with another case or spacing. Both of gpt4_pair's strings become
      "tie" before the call, so the package never sees any of these.

    These are the inputs that do tell the implementations apart.

    - Items with one decisive human label kept for judge-human. 91 of the
      225 have exactly one decisive label and a decisive judge label, and
      keeping them moves judge-human from 0.737 to 0.719.
    - The judge's tie kept as a label. That puts the 83 items back and
      moves both figures.
    - Ties kept as a category, which is the other MT-Bench test.
    - Headline ties kept as a label, or counted with the items that have no
      label. The pinned summary and n_dropped_ties catch both.

    One margin is thin. The upper bound on judge-human alpha is 0.800456,
    which is 0.000044 under the point where it prints as 0.801.
    """
    human, gpt4 = mt_bench_splits()
    frame, judge_labels = mt_bench_baseline(human, gpt4)
    assert_mt_bench_is_the_published_data(human, gpt4, frame, judge_labels)
    kept, kept_labels, counts = baseline_items(frame, judge_labels, "drop")
    assert (kept_labels.size, *counts) == (453, 0, 225, 83)
    assert kept["cluster_id"].nunique() == 78
    assert headline_ties(frame, judge_labels) == 293
    reference = baseline_reference(
        kept, kept_labels, n_boot=MT_BENCH_BOOT, seed=MT_BENCH_SEED
    )
    assert three_decimals(reference_figures(reference)) == PUBLISHED_DECISIVE_ONLY
    assert reference_figures(reference) == pytest.approx(
        Q5_DECISIVE_ONLY, abs=1e-9
    )
    judge_low, judge_high = reference["judge_human_ci"]
    human_low, human_high = reference["human_human_ci"]
    assert three_decimals((judge_low, judge_high)) == ("0.667", "0.800")
    assert three_decimals((human_low, human_high)) == ("0.622", "0.757")
    assert judge_low < human_high

    result = validate_with_baseline(
        frame, judge_labels, ties="drop",
        n_boot=MT_BENCH_BOOT, seed=MT_BENCH_SEED,
    )

    assert (
        result.baseline_n_items,
        result.baseline_n_judge_ties,
        result.baseline_n_too_few_humans,
    ) == (453, 83, 225)
    assert (result.n_dropped_ties, result.n_dropped) == (293, 0)
    assert three_decimals(baseline_figures(result)) == PUBLISHED_DECISIVE_ONLY
    assert baseline_figures(result) == pytest.approx(Q5_DECISIVE_ONLY, abs=1e-9)
    assert result.summary() == SUMMARY_MT_BENCH_DECISIVE_ONLY


def test_baseline_summary_when_the_interval_includes_zero():
    frame, judge_labels = judge_like_a_fourth_human()
    reference = baseline_reference(frame, judge_labels)
    low, high = reference["difference_ci"]
    assert low < 0 < high
    assert three_decimals(reference_figures(reference)) == (
        "0.408", "0.427", "-0.019", "-0.106", "0.074"
    )

    result = validate_with_baseline(frame, judge_labels, ties="category")

    assert result.summary() == SUMMARY_INCLUDES_ZERO


def test_baseline_summary_when_the_interval_sits_above_zero():
    frame, judge_labels = judge_more_reliable_than_the_humans()
    reference = baseline_reference(frame, judge_labels)
    assert reference["difference_ci"][0] > 0
    assert reference["judge_human_ci"][0] > reference["human_human_ci"][1]
    assert three_decimals(reference_figures(reference)) == (
        "0.414", "0.115", "0.299", "0.237", "0.357"
    )

    result = validate_with_baseline(frame, judge_labels, ties="category")

    assert result.summary() == SUMMARY_ABOVE_ZERO


def test_baseline_summary_when_the_interval_sits_below_zero():
    frame, judge_labels = judge_less_reliable_than_the_humans()
    reference = baseline_reference(frame, judge_labels)
    assert reference["difference_ci"][1] < 0
    assert three_decimals(reference_figures(reference)) == (
        "0.153", "0.551", "-0.398", "-0.569", "-0.246"
    )

    result = validate_with_baseline(frame, judge_labels, ties="category")

    assert result.summary() == SUMMARY_BELOW_ZERO


def test_baseline_interval_resamples_clusters():
    """The interval on the difference is as wide as the clusters make it.

    On this fixture the reference interval on the difference is 0.449 wide
    when clusters are drawn, 0.198 when items are, and 0.148 when rows are.
    An implementation that draws items or rows cannot print 0.449, so this
    fails whichever of the two it does.
    """
    frame, judge_labels = judge_that_guesses_in_half_the_clusters()
    clusters = baseline_reference(frame, judge_labels, unit="cluster_id")
    items = baseline_reference(frame, judge_labels, unit="item_id")
    rows = baseline_reference(frame, judge_labels, unit="row")
    assert interval_width(items) < interval_width(clusters) / 2
    assert interval_width(rows) < interval_width(clusters) / 2
    assert clusters["difference_ci"][0] < 0 < clusters["difference_ci"][1]
    assert items["difference_ci"][1] < 0
    assert rows["difference_ci"][1] < 0
    assert f"{interval_width(clusters):.3f}" == "0.449"

    result = validate_with_baseline(frame, judge_labels, ties="category")

    assert f"{result.baseline_ci_high - result.baseline_ci_low:.3f}" == "0.449"


def test_baseline_verdict_reads_the_difference():
    """Both alphas come from the same draws, so what they share cancels in
    the difference. Their separate intervals can overlap while the
    difference is well measured. The write-up makes the same point about
    leaderboard ratings. A verdict read off the overlap would call these two
    the same, and the interval on the difference says they differ.
    """
    frame, judge_labels = judge_a_little_ahead_in_every_cluster()
    reference = baseline_reference(frame, judge_labels)
    judge_low, judge_high = reference["judge_human_ci"]
    human_low, human_high = reference["human_human_ci"]
    assert judge_low < human_high
    assert human_low < judge_high
    assert reference["difference_ci"][0] > 0
    assert three_decimals(reference_figures(reference)) == (
        "0.436", "0.362", "0.074", "0.036", "0.105"
    )

    result = validate_with_baseline(frame, judge_labels, ties="category")

    assert result.summary() == SUMMARY_OVERLAPPING_INTERVALS


def test_baseline_calls_a_verdict_on_few_clusters_provisional():
    """An interval that excludes zero on fewer than THIN_SLICE clusters gets
    a sentence after the verdict saying how many clusters it rests on and
    that the verdict is provisional. On 29 clusters it appears, and on 30
    it does not.
    """
    few, few_labels = judge_ahead_on_29_clusters()
    enough, enough_labels = judge_ahead_on_30_clusters()
    on_few = baseline_reference(few, few_labels)
    on_enough = baseline_reference(enough, enough_labels)
    assert (few["cluster_id"].nunique(), enough["cluster_id"].nunique()) == (
        THIN_SLICE - 1, THIN_SLICE
    )
    assert on_few["difference_ci"][0] > 0
    assert on_enough["difference_ci"][0] > 0

    few_result = validate_with_baseline(few, few_labels, ties="category")
    enough_result = validate_with_baseline(enough, enough_labels, ties="category")

    assert few_result.summary() == SUMMARY_29_CLUSTERS
    assert enough_result.summary() == SUMMARY_30_CLUSTERS


def test_baseline_counts_clusters_after_items_are_set_aside():
    """The thin-cluster count is taken on the items that remain. This frame
    spans 30 clusters and the rules leave 29, so the summary carries the
    29-cluster sentence. Counting before the rules would give 30 and leave
    it out.
    """
    frame, judge_labels = judge_ahead_on_30_clusters_with_one_unjudged()
    kept, kept_labels, counts = baseline_items(frame, judge_labels, "category")
    assert counts == (10, 0, 0)
    assert (frame["cluster_id"].nunique(), kept["cluster_id"].nunique()) == (
        THIN_SLICE, THIN_SLICE - 1
    )
    reference = baseline_reference(kept, kept_labels)
    assert reference["difference_ci"][0] > 0

    result = validate_with_baseline(frame, judge_labels, ties="category")

    assert result.summary() == SUMMARY_30_CLUSTERS_ONE_UNJUDGED


def test_baseline_summary_names_the_tie_coding():
    """Ties are on both sides, so the two codings see different data. Each
    summary names its coding, and the drop summary gives the count each
    rule set aside and says the judge's ties pick its items.
    """
    frame, judge_labels = ties_on_both_sides()
    assert (
        int((frame["rating"] == TIE).sum()), int((judge_labels == TIE).sum())
    ) == (131, 29)
    kept, kept_labels, counts = baseline_items(frame, judge_labels, "drop")
    assert counts == (0, 30, 23)
    assert headline_ties(frame, judge_labels) == 64
    as_category = kref_figures(frame, judge_labels)
    as_dropped = kref_figures(kept, kept_labels)
    assert abs(as_category[0] - as_dropped[0]) > 0.1
    assert abs(as_category[1] - as_dropped[1]) > 0.1

    kept_result = validate_with_baseline(frame, judge_labels, ties="category")
    dropped_result = validate_with_baseline(frame, judge_labels, ties="drop")

    assert (kept_result.n_dropped_ties, dropped_result.n_dropped_ties) == (
        0, 64
    )
    assert kept_result.summary() == SUMMARY_TIES_AS_CATEGORY
    assert dropped_result.summary() == SUMMARY_TIES_DROPPED


def test_baseline_sets_aside_items_the_judge_did_not_label():
    """Twelve baseline items have no judge label. They leave both figures
    and are counted, and both alphas come from the other 84 items.
    """
    frame, judge_labels = judge_silent_on_some_items()
    silent = judge_labels.index[judge_labels.isna()]
    labelled = frame[~frame["item_id"].isin(silent)].reset_index(drop=True)
    expected = kref_figures(labelled, judge_labels.drop(silent))
    assert silent.size == 12
    assert three_decimals(
        (kref_human_human(frame), expected[1])
    ) == ("0.308", "0.209")

    result = validate_with_baseline(frame, judge_labels, ties="category")

    assert (
        result.baseline_n_no_judge_label,
        result.baseline_n_too_few_humans,
        result.baseline_n_items,
    ) == (12, 0, 84)
    assert (result.baseline_judge_human, result.baseline_human_human) == (
        pytest.approx(expected, abs=1e-9)
    )
    assert result.summary() == SUMMARY_JUDGE_SILENT


def test_baseline_drop_sets_aside_items_left_with_one_decisive_human():
    """Under ties="drop" an item with one decisive human label and one tie
    has no human pair, and it leaves judge-human alpha as well. Keeping it
    there would score the judge on items the humans never agreed on.

    This is the one drop fixture with no judge ties, so its summary is the
    one that pins the judge-ties sentence as absent.
    """
    frame, judge_labels = one_decisive_human_and_a_tie()
    one_label = frame.loc[frame["rating"] == TIE, "item_id"]
    on_them = frame[frame["item_id"].isin(one_label)]
    assert (one_label.nunique(), len(on_them)) == (12, 24)
    assert set(judge_labels) == {"first", "second"}
    expected = kref_figures(
        frame[~frame["item_id"].isin(one_label)].reset_index(drop=True),
        judge_labels.drop(one_label),
    )
    kept_anyway = kref_figures(
        frame[frame["rating"] != TIE].reset_index(drop=True), judge_labels
    )
    assert three_decimals((expected[0], kept_anyway[0])) == ("0.417", "0.323")
    assert kept_anyway[1] == pytest.approx(expected[1], abs=1e-12)

    result = validate_with_baseline(frame, judge_labels, ties="drop")

    assert (
        result.baseline_n_items,
        result.baseline_n_too_few_humans,
        result.baseline_n_judge_ties,
    ) == (84, 12, 0)
    assert (result.baseline_judge_human, result.baseline_human_human) == (
        pytest.approx(expected, abs=1e-9)
    )
    assert result.summary() == SUMMARY_ONE_DECISIVE_HUMAN


def test_baseline_drops_resamples_that_leave_an_alpha_undefined():
    """A draw that leaves either alpha undefined leaves the interval, and
    the summary says how many did and which way that pushes the interval.

    Here only human-human is undefined on those draws. An implementation
    that dropped a draw only when both alphas were undefined would keep
    them, and a NaN in the difference would reach the percentiles.
    """
    frame, judge_labels = one_cluster_where_every_human_says_first()
    reference = baseline_reference(frame, judge_labels)
    assert (
        reference["n_undefined"],
        reference["n_human_human_undefined"],
        reference["n_judge_human_undefined"],
    ) == (68, 68, 0)
    assert reference["n_usable"] / BASELINE_BOOT >= USABLE_SHARE

    result = validate_with_baseline(frame, judge_labels, ties="category")

    assert result.baseline_n_boot_usable == 1932
    assert result.summary() == SUMMARY_UNDEFINED_RESAMPLES


def test_baseline_refuses_an_interval_past_the_usable_share():
    """Past the usable share there is no interval on the difference and no
    verdict, and the summary says why. The point figures still stand.
    """
    frame, judge_labels = two_clusters_where_every_human_says_first()
    reference = baseline_reference(frame, judge_labels)
    assert (
        reference["n_undefined"],
        reference["n_human_human_undefined"],
        reference["n_judge_human_undefined"],
    ) == (591, 591, 0)
    assert reference["n_usable"] / BASELINE_BOOT < USABLE_SHARE

    result = validate_with_baseline(frame, judge_labels, ties="category")

    assert result.baseline_n_boot_usable == 1409
    assert np.isnan(result.baseline_ci_low)
    assert np.isnan(result.baseline_ci_high)
    assert result.summary() == SUMMARY_NO_INTERVAL


def test_baseline_bootstrap_follows_the_seed():
    """One call at seed 1. The bounds come from baseline_reference at seed
    1, and they differ from the seed-0 bounds, so an implementation that
    ignores the seed fails here.
    """
    frame, judge_labels = judge_like_a_fourth_human()
    at_seed_0 = baseline_reference(frame, judge_labels, seed=0)
    at_seed_1 = baseline_reference(frame, judge_labels, seed=1)
    assert at_seed_1["difference_ci"] == pytest.approx(SEED_1_BOUNDS, abs=1e-9)
    assert abs(at_seed_1["difference_ci"][0] - at_seed_0["difference_ci"][0]) > 1e-3
    assert abs(at_seed_1["difference_ci"][1] - at_seed_0["difference_ci"][1]) > 1e-3

    result = validate_with_baseline(frame, judge_labels, ties="category", seed=1)

    assert (result.baseline_ci_low, result.baseline_ci_high) == pytest.approx(
        SEED_1_BOUNDS, abs=1e-9
    )


def test_baseline_interval_follows_the_confidence_level():
    """One call at confidence=0.90. The bounds come from baseline_reference
    at 0.90, and they sit inside the 0.95 bounds, so an implementation that
    ignores the confidence level fails here.
    """
    frame, judge_labels = judge_like_a_fourth_human()
    at_95 = baseline_reference(frame, judge_labels)["difference_ci"]
    at_90 = baseline_reference(frame, judge_labels, confidence=0.90)
    assert at_90["difference_ci"] == pytest.approx(CONFIDENCE_90_BOUNDS, abs=1e-9)
    assert at_95[0] < at_90["difference_ci"][0]
    assert at_90["difference_ci"][1] < at_95[1]

    result = validate_with_baseline(
        frame, judge_labels, ties="category", confidence=0.90
    )

    assert (result.baseline_ci_low, result.baseline_ci_high) == pytest.approx(
        CONFIDENCE_90_BOUNDS, abs=1e-9
    )


def test_baseline_sets_aside_items_graded_by_one_human():
    """Under ties="category" an item with one human label has no human pair,
    and it leaves judge-human alpha as well. It counts as too few humans.
    """
    frame, judge_labels = some_items_graded_by_one_human()
    labels_per_item = frame.groupby("item_id").size()
    assert int((labels_per_item == 1).sum()) == 8
    kept, kept_labels, counts = baseline_items(frame, judge_labels, "category")
    assert counts == (0, 8, 0)
    expected = kref_figures(kept, kept_labels)
    kept_anyway = kref_figures(frame, judge_labels)
    assert three_decimals((expected[0], kept_anyway[0])) == (
        "0.427", "0.419"
    )
    assert kept_anyway[1] == pytest.approx(expected[1], abs=1e-12)

    result = validate_with_baseline(frame, judge_labels, ties="category")

    assert (
        result.baseline_n_no_judge_label,
        result.baseline_n_too_few_humans,
        result.baseline_n_items,
    ) == (0, 8, 136)
    assert (result.baseline_judge_human, result.baseline_human_human) == (
        pytest.approx(expected, abs=1e-9)
    )
    assert result.summary() == SUMMARY_ONE_HUMAN


def test_baseline_counts_each_item_under_the_first_rule_it_fails():
    """Under ties="drop", four items have no judge label and too few
    decisive humans, and they count as having no judge label. Six items
    have too few decisive humans and a judge tie, and they count as too few
    humans. Any other order of the rules moves one of those groups.
    """
    frame, judge_labels = judge_silent_among_ties()
    decisive = frame[frame["rating"] != TIE].groupby("item_id")["rater_id"]
    too_few = (
        decisive.nunique().reindex(judge_labels.index, fill_value=0) < 2
    ).to_numpy()
    silent = judge_labels.isna().to_numpy()
    tied = (judge_labels == TIE).to_numpy()
    assert (int((silent & too_few).sum()), int((too_few & tied).sum())) == (4, 6)
    assert baseline_items(frame, judge_labels, "drop")[2] == (4, 26, 23)

    result = validate_with_baseline(frame, judge_labels, ties="drop")

    assert (
        result.baseline_n_no_judge_label,
        result.baseline_n_too_few_humans,
        result.baseline_n_judge_ties,
        result.baseline_n_items,
    ) == (4, 26, 23, 91)


def test_baseline_reads_ties_whatever_their_case_and_spacing():
    """Ties spelled "Tie" and " tie " are ties. Under ties="drop" they are
    set aside, headline and baseline alike. Under ties="category" every
    figure equals the figure on the same data with each tie spelled "tie".
    """
    respelled, respelled_labels = ties_spelled_two_ways()
    plain, plain_labels = ties_on_both_sides()
    human_spellings = set(respelled.loc[is_tie(respelled["rating"]), "rating"])
    judge_spellings = set(respelled_labels[is_tie(respelled_labels)])
    assert human_spellings == judge_spellings == {"Tie", " tie "}
    assert TIE not in set(respelled["rating"]) | set(respelled_labels)
    assert three_decimals(kref_figures(respelled, respelled_labels)) == (
        "0.144", "0.071"
    )
    assert three_decimals(kref_figures(plain, plain_labels)) == ("0.149", "0.122")
    assert headline_ties(respelled, respelled_labels) == 64

    dropped = validate_with_baseline(respelled, respelled_labels, ties="drop")
    kept = validate_with_baseline(respelled, respelled_labels, ties="category")
    plain_dropped = validate_with_baseline(plain, plain_labels, ties="drop")
    plain_kept = validate_with_baseline(plain, plain_labels, ties="category")

    assert (
        dropped.n_dropped_ties,
        dropped.baseline_n_too_few_humans,
        dropped.baseline_n_judge_ties,
        dropped.baseline_n_items,
    ) == (64, 30, 23, 91)
    assert every_figure(dropped) == pytest.approx(
        every_figure(plain_dropped), abs=1e-12
    )
    assert every_figure(kept) == pytest.approx(
        every_figure(plain_kept), abs=1e-12
    )


def test_baseline_keeps_the_interval_at_exactly_the_usable_share():
    """1,800 usable draws of 2,000 is exactly 90%, which keeps the interval
    and the verdict. 1,799 is under it and refuses both. Same data, two
    seeds, so nothing but the count of usable draws differs.
    """
    frame, judge_labels = six_clusters_where_everyone_says_first()
    clusters = frame.groupby("cluster_id", sort=False)
    labels_in = clusters["rating"].agg(lambda r: frozenset(r))
    judged_in = clusters["item_id"].agg(
        lambda items: frozenset(judge_labels.loc[pd.unique(items)])
    )
    assert list(labels_in.index) == [f"c{c}" for c in range(8)]
    assert set(labels_in.iloc[:6]) == set(judged_in.iloc[:6]) == {
        frozenset({"first"})
    }
    assert list(labels_in.iloc[6:]) == [frozenset({"first", "second"})] * 2
    on_the_line = baseline_reference(frame, judge_labels, seed=1)
    under_the_line = baseline_reference(frame, judge_labels, seed=20)
    assert (on_the_line["n_usable"], under_the_line["n_usable"]) == (1800, 1799)
    assert (
        on_the_line["n_usable"]
        >= USABLE_SHARE * BASELINE_BOOT
        > under_the_line["n_usable"]
    )

    kept = validate_with_baseline(frame, judge_labels, ties="category", seed=1)
    refused = validate_with_baseline(frame, judge_labels, ties="category", seed=20)

    assert (kept.baseline_n_boot_usable, refused.baseline_n_boot_usable) == (
        1800, 1799
    )
    assert kept.summary() == SUMMARY_ON_THE_LINE
    assert refused.summary() == SUMMARY_UNDER_THE_LINE


def test_baseline_ignores_a_row_with_a_missing_rating():
    """A missing rating is no label. Under each coding every figure, count
    and summary is the one the tie fixture gives without the extra row.
    """
    frame, judge_labels = ties_with_a_missing_rating()
    plain, plain_labels = ties_on_both_sides()
    added = frame.iloc[len(plain):]
    assert (len(added), added["rater_id"].tolist()) == (1, ["h3"])
    assert added["rating"].isna().all()
    assert (frame.iloc[:len(plain)].to_numpy() == plain.to_numpy()).all()
    as_label = frame.assign(rating=frame["rating"].fillna("missing"))
    as_tie = frame.assign(rating=frame["rating"].fillna(TIE))
    assert baseline_items(frame, judge_labels, "drop")[2] == (0, 30, 23)
    assert baseline_items(as_label, judge_labels, "drop")[2] == (0, 29, 23)
    assert three_decimals(
        (kref_human_human(plain), kref_human_human(as_label),
         kref_human_human(as_tie))
    ) == ("0.122", "0.121", "0.124")

    kept = validate_with_baseline(frame, judge_labels, ties="category")
    dropped = validate_with_baseline(frame, judge_labels, ties="drop")
    plain_kept = validate_with_baseline(plain, plain_labels, ties="category")
    plain_dropped = validate_with_baseline(plain, plain_labels, ties="drop")

    assert kept.summary() == SUMMARY_TIES_AS_CATEGORY
    assert dropped.summary() == SUMMARY_TIES_DROPPED
    assert (
        kept.baseline_n_too_few_humans, kept.baseline_n_items,
        dropped.baseline_n_too_few_humans, dropped.baseline_n_judge_ties,
        dropped.baseline_n_items,
    ) == (0, 144, 30, 23, 91)
    assert every_figure(kept) == pytest.approx(
        every_figure(plain_kept), abs=1e-12
    )
    assert every_figure(dropped) == pytest.approx(
        every_figure(plain_dropped), abs=1e-12
    )


def test_baseline_counts_no_label_before_a_headline_tie():
    """A headline item with no label on one side and a tie on the other
    counts in n_dropped, once, and not in n_dropped_ties.
    """
    frame, judge_labels = headline_items_with_a_tie_and_no_label()
    human, judge, item_ids = headline_inputs(frame, judge_labels)
    tie_then_none = int(np.flatnonzero(item_ids == "i1")[0])
    none_then_tie = int(np.flatnonzero(item_ids == "i4")[0])
    assert human[tie_then_none] == TIE
    assert pd.isna(judge[tie_then_none])
    assert pd.isna(human[none_then_tie])
    assert judge[none_then_tie] == TIE
    missing = (pd.Series(human).isna() | pd.Series(judge).isna()).to_numpy()
    assert list(item_ids[missing]) == ["i1", "i4"]
    assert headline_ties(frame, judge_labels) == 62

    result = validate_with_baseline(frame, judge_labels, ties="drop")

    assert (result.n_dropped, result.n_dropped_ties) == (2, 62)


def test_baseline_summary_counts_one_item_in_the_singular():
    frame, judge_labels = one_item_under_each_rule()
    assert baseline_items(frame, judge_labels, "drop")[2] == (1, 1, 1)
    assert int(judge_labels.isna().sum()) == 1
    assert headline_ties(frame, judge_labels) == 1

    result = validate_with_baseline(frame, judge_labels, ties="drop")

    assert (result.n_dropped, result.n_dropped_ties) == (1, 1)
    assert result.summary() == SUMMARY_ONE_OF_EACH


def test_baseline_summary_when_both_intervals_refuse():
    frame, judge_labels = three_items_two_of_them_unanimous()
    human, judge, _ = headline_inputs(frame, judge_labels)
    headline_alone = judge_validation(
        human, judge, n_boot=BASELINE_BOOT, seed=BASELINE_SEED
    )
    reference = baseline_reference(frame, judge_labels)
    assert headline_alone.n_boot_usable / BASELINE_BOOT < USABLE_SHARE
    assert reference["n_usable"] / BASELINE_BOOT < USABLE_SHARE

    result = validate_with_baseline(frame, judge_labels, ties="category")

    assert result.summary() == SUMMARY_BOTH_REFUSE


# The headline alone, with no baseline. Its head has two ways to have no
# interval. With n_boot=0 nothing was drawn, and the sentence is the one
# judge_validation prints today. When the draws were made and too few of
# them were usable, the head says how many were undefined and which way
# that biases an interval from the rest, in the form of the baseline's
# refusal sentence.

def test_headline_summary_without_resamples():
    """n_boot=0 draws nothing. This passes on the code as it stands."""
    frame, judge_labels = judge_like_a_fourth_human()
    human, judge, _ = headline_inputs(frame, judge_labels)
    assert (pd.Series(human).isna() | pd.Series(judge).isna()).sum() == 0

    result = judge_validation(human, judge, n_boot=0)

    assert (result.n_boot, result.n_boot_usable) == (0, 0)
    assert result.summary() == HEADLINE_WITHOUT_RESAMPLES


def test_headline_summary_when_its_interval_is_refused():
    """The three-item fixture on its own. A draw that picks only i0 and i1
    holds one label on both sides, so alpha is undefined there, and 591 of
    2,000 draws do that. The count is taken here from the same index matrix
    the package draws, apart from the package.
    """
    frame, judge_labels = three_items_two_of_them_unanimous()
    human, judge, _ = headline_inputs(frame, judge_labels)
    draws = np.random.default_rng(BASELINE_SEED).integers(
        0, 3, size=(BASELINE_BOOT, 3)
    )
    only_unanimous_items = (draws < 2).all(axis=1)
    assert int(only_unanimous_items.sum()) == 591
    assert (BASELINE_BOOT - 591) / BASELINE_BOOT < USABLE_SHARE

    result = judge_validation(human, judge, n_boot=BASELINE_BOOT, seed=BASELINE_SEED)

    assert (result.n_boot, result.n_boot_usable) == (BASELINE_BOOT, 1409)
    assert result.summary() == HEADLINE_REFUSED


# --------------------------------------------------------------------------
# The band sentence without a baseline
#
# Krippendorff's lines at 0.667 and 0.800 were set for human coders. Below
# 0.667 the summary used to add "The judge is not a stand-in for the humans
# at this level.", a verdict the lines cannot give about a judge. Each band
# now says what the lines were set for and points at human_baseline. The
# branch with no interval is pinned whole above, in
# HEADLINE_WITHOUT_RESAMPLES and HEADLINE_REFUSED.
# --------------------------------------------------------------------------

def flipped_judge(seed, n, flip):
    """Human labels, and judge labels flipped at a set rate."""
    rng = np.random.default_rng(seed)
    human = rng.integers(0, 2, n)
    judge = human.copy()
    flipped = rng.random(n) < flip
    judge[flipped] = 1 - judge[flipped]
    return human, judge


BAND_SUMMARY_ABOVE = (
    "Judge and human agree at alpha 0.887 (95% CI: 0.855 to 0.919, nominal, "
    "800 items). Plain accuracy is 94.4%. The whole interval sits above 0.800, "
    "the conventional bar for treating coded data as reliable. These lines "
    "were set for human coders, and how closely a judge has to agree depends "
    "on the decision it is used for. Calling judge_validation with a "
    "human_baseline measures the judge against a second human instead."
)

BAND_SUMMARY_BELOW = (
    "Judge and human agree at alpha 0.405 (95% CI: 0.269 to 0.525, nominal, "
    "200 items). Plain accuracy is 70.5%. The whole interval sits below 0.667, "
    "the conventional floor for drawing any conclusion from coded data. These "
    "lines were set for human coders, and how closely a judge has to agree "
    "depends on the decision it is used for. Calling judge_validation with a "
    "human_baseline measures the judge against a second human instead."
)

BAND_SUMMARY_BETWEEN = (
    "Judge and human agree at alpha 0.740 (95% CI: 0.694 to 0.785, nominal, "
    "800 items). Plain accuracy is 87.0%. The whole interval sits between "
    "0.667 and 0.800, which supports tentative conclusions and no firm ones. "
    "These lines were set for human coders, and how closely a judge has to "
    "agree depends on the decision it is used for. Calling judge_validation "
    "with a human_baseline measures the judge against a second human instead."
)

BAND_SUMMARY_CLEARS_FLOOR_ONLY = (
    "Judge and human agree at alpha 0.870 (95% CI: 0.790 to 0.940, nominal, "
    "200 items). Plain accuracy is 93.5%. The interval clears 0.667, which "
    "supports tentative conclusions. It runs both sides of 0.800, so the data "
    "cannot show that the judge's agreement with the humans reaches the bar "
    "for reliable coded data. That does not mean it falls short of it. These "
    "lines were set for human coders, and how closely a judge has to agree "
    "depends on the decision it is used for. Calling judge_validation with a "
    "human_baseline measures the judge against a second human instead."
)

BAND_SUMMARY_OVER_FLOOR = (
    "Judge and human agree at alpha 0.801 (95% CI: 0.601 to 0.951, nominal, "
    "40 items). Plain accuracy is 90.0%. The interval runs both sides of "
    "0.667, the conventional floor for drawing any conclusion from coded "
    "data, so the data cannot show that the judge's agreement with the humans "
    "clears it. That does not mean it falls short of it. These lines were set "
    "for human coders, and how closely a judge has to agree depends on the "
    "decision it is used for. Calling judge_validation with a human_baseline "
    "measures the judge against a second human instead."
)

# (seed, n, flip), where the interval sits against the two lines, and the
# whole summary. The interval is checked first, so a fixture that drifts
# into another band fails on the guard and not on the wording.
BAND_SUMMARIES = [
    ("above", (0, 800, 0.07), BAND_SUMMARY_ABOVE),
    ("below", (0, 200, 0.35), BAND_SUMMARY_BELOW),
    ("between", (3, 800, 0.12), BAND_SUMMARY_BETWEEN),
    ("clears floor only", (22, 200, 0.05), BAND_SUMMARY_CLEARS_FLOOR_ONLY),
    ("over floor", (0, 40, 0.1), BAND_SUMMARY_OVER_FLOOR),
]


def band_of_interval(low, high):
    if low > 0.800:
        return "above"
    if high < 0.667:
        return "below"
    if low > 0.667:
        return "between" if high < 0.800 else "clears floor only"
    return "over floor"


@pytest.mark.parametrize(
    "band, args, expected", BAND_SUMMARIES, ids=[b for b, _, _ in BAND_SUMMARIES]
)
def test_judge_summary_without_a_baseline_in_each_band(band, args, expected):
    result = judge_validation(*flipped_judge(*args), n_boot=1000, seed=1)
    assert not result.has_baseline
    assert band_of_interval(result.ci_low, result.ci_high) == band
    assert result.summary() == expected


# Refusals. Each message is compared whole.

def test_baseline_refuses_a_baseline_without_ties():
    frame, judge_labels = judge_like_a_fourth_human()
    human, judge, item_ids = headline_inputs(frame, judge_labels)

    with pytest.raises(ValueError) as excinfo:
        judge_validation(human, judge, item_ids=item_ids, human_baseline=frame)

    assert str(excinfo.value) == (
        "ties must be 'category' or 'drop' when human_baseline is given, got "
        "None. The two codings give different alphas, so the choice has to be "
        "made and stated."
    )


def test_baseline_refuses_ties_without_a_baseline():
    frame, judge_labels = judge_like_a_fourth_human()
    human, judge, _ = headline_inputs(frame, judge_labels)

    with pytest.raises(ValueError) as excinfo:
        judge_validation(human, judge, ties="category")

    assert str(excinfo.value) == (
        "ties applies only with a human_baseline, got ties='category' and no "
        "human_baseline."
    )


def test_baseline_refuses_item_ids_without_a_baseline():
    frame, judge_labels = judge_like_a_fourth_human()
    human, judge, item_ids = headline_inputs(frame, judge_labels)

    with pytest.raises(ValueError) as excinfo:
        judge_validation(human, judge, item_ids=item_ids)

    assert str(excinfo.value) == (
        "item_ids applies only with a human_baseline, got item_ids and no "
        "human_baseline."
    )


def test_baseline_refuses_repeated_item_ids():
    """Item i5's rows leave the baseline, so every baseline item is still
    named in item_ids and the repeated id is the only defect."""
    frame, judge_labels = judge_like_a_fourth_human()
    human, judge, item_ids = headline_inputs(frame, judge_labels)
    item_ids = item_ids.copy()
    item_ids[5] = item_ids[3]
    baseline = frame[frame["item_id"] != "i5"].reset_index(drop=True)
    assert (item_ids[3], item_ids[5]) == ("i3", "i3")
    assert set(baseline["item_id"]) <= set(item_ids)

    with pytest.raises(ValueError) as excinfo:
        judge_validation(
            human, judge, item_ids=item_ids, human_baseline=baseline,
            ties="category",
        )

    assert str(excinfo.value) == (
        "item_ids must name each item once, got 'i3' more than once. The "
        "judge's label on a baseline item is found by its id."
    )


def test_baseline_refuses_a_baseline_item_that_item_ids_does_not_name():
    """Items i5 and i9 are in the baseline and not in item_ids. The message
    names i5, the first of them in the baseline's order."""
    frame, judge_labels = judge_like_a_fourth_human()
    human, judge, item_ids = headline_inputs(
        frame, judge_labels.drop(["i5", "i9"])
    )
    assert set(frame["item_id"]) - set(item_ids) == {"i5", "i9"}
    assert len(set(item_ids)) == len(item_ids)

    with pytest.raises(ValueError) as excinfo:
        judge_validation(
            human, judge, item_ids=item_ids, human_baseline=frame,
            ties="category",
        )

    assert str(excinfo.value) == (
        "human_baseline names item 'i5', and item_ids does not. The usual "
        "cause is ids of different types, such as 5 in one and '5' in the "
        "other. An item the judge never graded still goes in item_ids, with "
        "no judge label."
    )


def test_baseline_refuses_a_rater_grading_one_item_twice():
    frame, judge_labels = judge_like_a_fourth_human()
    human, judge, item_ids = headline_inputs(frame, judge_labels)
    repeat = frame[(frame["item_id"] == "i0") & (frame["rater_id"] == "h1")]
    doubled = pd.concat([frame, repeat], ignore_index=True)
    assert int(doubled.duplicated(["item_id", "rater_id"]).sum()) == 1

    with pytest.raises(ValueError) as excinfo:
        judge_validation(
            human, judge, item_ids=item_ids, human_baseline=doubled,
            ties="category",
        )

    assert str(excinfo.value) == (
        "human_baseline has duplicate rater/item pairs, starting with item "
        "'i0' rated twice by 'h1'. Two rows for one rater on one item count "
        "that rater twice. Keep one row per rater and item."
    )


def test_baseline_refuses_levels_other_than_nominal():
    """Numeric labels, so the headline is valid at every level and only the
    baseline can be refused. The headline alone runs at both levels first,
    on every item."""
    frame, judge_labels = judge_like_a_fourth_human()
    as_number = {"first": 1, "second": 2}
    frame = frame.assign(rating=frame["rating"].map(as_number))
    judge_labels = judge_labels.map(as_number)
    human, judge, item_ids = headline_inputs(frame, judge_labels)

    ordinal_headline = judge_validation(human, judge, level="ordinal", n_boot=0)
    interval_headline = judge_validation(human, judge, level="interval", n_boot=0)
    assert (ordinal_headline.n_items, ordinal_headline.n_dropped) == (144, 0)
    assert (interval_headline.n_items, interval_headline.n_dropped) == (144, 0)

    with pytest.raises(ValueError) as ordinal:
        judge_validation(
            human, judge, level="ordinal", item_ids=item_ids,
            human_baseline=frame, ties="category",
        )
    with pytest.raises(ValueError) as interval:
        judge_validation(
            human, judge, level="interval", item_ids=item_ids,
            human_baseline=frame, ties="category",
        )

    assert str(ordinal.value) == (
        "human_baseline supports level='nominal' only, got level='ordinal'. "
        "Ordinal and interval baselines are not implemented yet."
    )
    assert str(interval.value) == (
        "human_baseline supports level='nominal' only, got level='interval'. "
        "Ordinal and interval baselines are not implemented yet."
    )


# --------------------------------------------------------------------------
# judge_validation against a human baseline, the branches the tests above
# do not reach
#
# Mutation testing of the implementation found five branches that no test
# above reaches. The first five tests here pin them as the code has them.
# They are a refusal for a baseline with no item_ids, a refusal for item_ids
# of the wrong length, "graded it" when exactly one item has too few humans,
# the refusal when the items that remain sit in one cluster, and the
# summary at n_boot=0.
#
# The rest are written before the code and fail until it changes. When
# human-human alpha is undefined, the summary names the cause, in the words
# JudgeValidation._undefined uses for its own two causes. A human_baseline
# that is not a DataFrame, lacks a column or is empty is refused in the
# words bradley_terry uses for the same three. An item whose rows carry more
# than one cluster_id is refused, because the interval moves an item with
# its cluster and such an item has no one cluster to move with.
# --------------------------------------------------------------------------

def one_item_graded_by_one_human():
    """judge_like_a_fourth_human with h1 and h2 removed from i0, so i0 holds
    one human label and every other item holds three.

    The property the test relies on is that under ties="category" the
    too-few-humans rule sets aside exactly one item and no other rule sets
    anything aside. Its sentence is the one place a summary says "graded
    it".
    """
    frame, judge_labels = judge_like_a_fourth_human()
    thinned = (frame["item_id"] == "i0") & (frame["rater_id"] != "h0")
    return frame[~thinned].reset_index(drop=True), judge_labels


def judge_silent_on_a_whole_cluster():
    """Two clusters of 20 items, humans and judge right 80% of the time, and
    no judge label on any item of c0.

    The property the test relies on is that the frame spans two clusters,
    the no-judge-label rule sets aside all 20 items of c0, and the 20 items
    that remain sit in c1 alone. Both alphas are defined on those items,
    judge-human 0.502 and human-human 0.631, so the difference has a value
    and only the interval is missing.
    """
    frame, judge_labels = graded_items(
        [0.8, 0.8], [0.8, 0.8], items_per_cluster=20, seed=3
    )
    judge_labels = judge_labels.astype(object)
    judge_labels.loc[
        pd.unique(frame.loc[frame["cluster_id"] == "c0", "item_id"])
    ] = None
    return frame, judge_labels


def both_alphas_defined():
    """judge_like_a_fourth_human, for a call with n_boot=0.

    The property the test relies on is that both alphas are defined on its
    144 items, judge-human 0.408 and human-human 0.427, so the difference
    has a value and the interval is the only thing missing.
    """
    return judge_like_a_fourth_human()


def one_item_left_with_humans_to_compare():
    """judge_like_a_fourth_human with h1 and h2 kept only on i0, so i0 is
    the one item with more than one human label.

    The property the test relies on is that under ties="category" the
    too-few-humans rule sets aside the other 143 items and one item
    remains. Its three humans do not all agree, so one item is the only
    reason human-human alpha is undefined. The headline pairs h0 with the
    judge on all 144 items and has an alpha of its own.
    """
    frame, judge_labels = judge_like_a_fourth_human()
    thinned = (frame["item_id"] != "i0") & (frame["rater_id"] != "h0")
    return frame[~thinned].reset_index(drop=True), judge_labels


def every_human_says_first():
    """Three clusters of ten items, every human label "first", and the
    judge alternating between "first" and "second".

    The property the test relies on is that every item keeps three human
    labels, so no rule sets anything aside, and every human label is the
    same, so identical labels are the only reason human-human alpha is
    undefined. The judge's labels vary, so the headline has an alpha.
    """
    return clusters_where_every_human_says_first(["c0", "c1", "c2"])


def items_in_two_clusters():
    """judge_like_a_fourth_human with h2's row on i8 moved to c5 and h1's
    row on i12 moved to c7.

    i8 sits in c1 and i12 in c2, so each of the two now has rows in two
    clusters. The property the test relies on is that they are the only
    such items, and that i8 comes first in the baseline's order while i12
    comes first in sorted order. Nothing else about the call is wrong.
    """
    frame, judge_labels = judge_like_a_fourth_human()
    frame = frame.copy()
    frame.loc[(frame["item_id"] == "i8") & (frame["rater_id"] == "h2"),
              "cluster_id"] = "c5"
    frame.loc[(frame["item_id"] == "i12") & (frame["rater_id"] == "h1"),
              "cluster_id"] = "c7"
    return frame, judge_labels


def every_item_left_with_one_decisive_human():
    """judge_like_a_fourth_human with h1 and h2 saying tie on every item.

    The property the test relies on is that under ties="drop" each item
    keeps one decisive human label, h0's, so the too-few-humans rule sets
    aside all 144 items and no baseline item remains. Neither h0 nor the
    judge ever says tie, so the headline keeps all 144 of its items.
    """
    frame, judge_labels = judge_like_a_fourth_human()
    frame = frame.copy()
    frame.loc[frame["rater_id"] != "h0", "rating"] = TIE
    return frame, judge_labels


# As the code has them now. The figures are what baseline_reference and
# kref_figures give on each fixture.

SUMMARY_ONE_ITEM_TOO_FEW_HUMANS = (
    "Judge and human agree at alpha 0.363 (95% CI: 0.211 to 0.505, nominal,"
    " 144 items). Plain accuracy is 68.1%. Against the human baseline, on "
    "143 items, the judge agrees with the human labels at alpha 0.408 and "
    "the humans agree with each other at alpha 0.432. Judge-human minus "
    "human-human is -0.024 (95% CI: -0.110 to +0.069, resampling 24 "
    "clusters). Ties count as a label of their own on both sides. 1 "
    "baseline item was set aside because fewer than two humans graded it. "
    "The interval includes zero, so the data cannot show that the judge "
    "agrees with a human any more or less than a second human does. That "
    "does not mean it agrees equally well."
)

SUMMARY_ONE_CLUSTER = (
    "Judge and human agree at alpha 0.594 (95% CI: 0.188 to 0.900, nominal,"
    " 20 items). Plain accuracy is 80.0%. 20 items were set aside because "
    "one side had no label. Against the human baseline, on 20 items, the "
    "judge agrees with the human labels at alpha 0.502 and the humans agree"
    " with each other at alpha 0.631. Judge-human minus human-human is "
    "-0.129. Ties count as a label of their own on both sides. 20 baseline "
    "items were set aside because the judge gave no label. There is no "
    "interval on the difference, and so no verdict. The items that remain "
    "sit in one cluster, and resampling one cluster draws the same items "
    "every time."
)

SUMMARY_BASELINE_WITHOUT_RESAMPLES = (
    "Judge and human agree at alpha 0.363 (nominal, 144 items). No interval"
    " was computed, so nothing here is placed against sampling error. Plain"
    " accuracy is 68.1%. Against the human baseline, on 144 items, the "
    "judge agrees with the human labels at alpha 0.408 and the humans agree"
    " with each other at alpha 0.427. Judge-human minus human-human is "
    "-0.019. Ties count as a label of their own on both sides. No interval "
    "was computed on the difference, so there is no verdict."
)

# Written before the code. The headline and the sentences after the first
# baseline sentence are what the code says now. The first baseline
# sentence names the cause in the words JudgeValidation._undefined uses.

SUMMARY_UNDEFINED_ON_ONE_ITEM = (
    "Judge and human agree at alpha 0.363 (95% CI: 0.211 to 0.505, nominal,"
    " 144 items). Plain accuracy is 68.1%. Against the human baseline, "
    "human-human agreement is undefined (nominal, 1 item). One item cannot "
    "carry a reliability estimate, so there is no difference to report and "
    "no interval around it. Have two or more humans grade more items and "
    "run this again. Ties count as a label of their own on both sides. 143 "
    "baseline items were set aside because fewer than two humans graded "
    "them."
)

SUMMARY_UNDEFINED_ON_IDENTICAL_LABELS = (
    "Judge and human agree at alpha -0.311 (95% CI: -0.475 to -0.180, "
    "nominal, 30 items). Plain accuracy is 50.0%. Against the human "
    "baseline, human-human agreement is undefined (nominal, 30 items). "
    "Every human label that could be compared was identical, so there is no"
    " disagreement to divide by and no difference to report. This comes "
    "from humans who used one label throughout. It is not perfect "
    "agreement. Ties count as a label of their own on both sides."
)

SUMMARY_NO_ITEM_REMAINS = (
    "Judge and human agree at alpha 0.363 (95% CI: 0.211 to 0.505, nominal,"
    " 144 items). Plain accuracy is 68.1%. Against the human baseline, "
    "every item was set aside, so there is no difference to report and no "
    "verdict. Ties are set aside as no label on both sides. 144 baseline "
    "items were set aside because fewer than two humans gave a decisive "
    "label."
)


# Pinned as the code has them now.

def test_baseline_refuses_a_baseline_without_item_ids():
    """The same call with item_ids runs, so the missing item_ids is the only
    defect."""
    frame, judge_labels = judge_like_a_fourth_human()
    human, judge, item_ids = headline_inputs(frame, judge_labels)
    judge_validation(
        human, judge, item_ids=item_ids, human_baseline=frame,
        ties="category", n_boot=0,
    )

    with pytest.raises(ValueError) as excinfo:
        judge_validation(human, judge, human_baseline=frame, ties="category")

    assert str(excinfo.value) == (
        "item_ids is required with a human_baseline. It names the item at "
        "each position of human and judge, which is how the judge's label on "
        "each baseline item is found."
    )


def test_baseline_refuses_item_ids_of_the_wrong_length():
    """One id too many, added at the end. Every baseline item is still named
    once, so the length is the only defect."""
    frame, judge_labels = judge_like_a_fourth_human()
    human, judge, item_ids = headline_inputs(frame, judge_labels)
    item_ids = np.append(item_ids, "i999")
    assert (len(item_ids), len(human)) == (145, 144)
    assert set(frame["item_id"]) <= set(item_ids)
    assert len(set(item_ids)) == len(item_ids)

    with pytest.raises(ValueError) as excinfo:
        judge_validation(
            human, judge, item_ids=item_ids, human_baseline=frame,
            ties="category",
        )

    assert str(excinfo.value) == (
        "item_ids must be the same length as human and judge, got 145 and 144"
    )


def test_baseline_summary_says_graded_it_for_one_item():
    frame, judge_labels = one_item_graded_by_one_human()
    labels_per_item = frame.groupby("item_id", sort=False).size()
    assert list(labels_per_item.index[labels_per_item != 3]) == ["i0"]
    assert labels_per_item["i0"] == 1
    kept, kept_labels, counts = baseline_items(frame, judge_labels, "category")
    assert counts == (0, 1, 0)
    reference = baseline_reference(kept, kept_labels)
    assert three_decimals(reference_figures(reference)) == (
        "0.408", "0.432", "-0.024", "-0.110", "0.069"
    )

    result = validate_with_baseline(frame, judge_labels, ties="category")

    assert result.summary() == SUMMARY_ONE_ITEM_TOO_FEW_HUMANS


def test_baseline_refuses_an_interval_on_one_cluster():
    """Resampling one cluster draws the same items every time, so an
    interval would have no width and a verdict would rest on nothing."""
    frame, judge_labels = judge_silent_on_a_whole_cluster()
    kept, kept_labels, counts = baseline_items(frame, judge_labels, "category")
    assert counts == (20, 0, 0)
    assert frame["cluster_id"].nunique() == 2
    assert list(pd.unique(kept["cluster_id"])) == ["c1"]
    assert three_decimals(kref_figures(kept, kept_labels)) == ("0.502", "0.631")

    result = validate_with_baseline(frame, judge_labels, ties="category")

    assert np.isnan(result.baseline_ci_low)
    assert np.isnan(result.baseline_ci_high)
    assert result.summary() == SUMMARY_ONE_CLUSTER


def test_baseline_summary_without_resamples():
    frame, judge_labels = both_alphas_defined()
    assert three_decimals(kref_figures(frame, judge_labels)) == (
        "0.408", "0.427"
    )

    result = validate_with_baseline(
        frame, judge_labels, ties="category", n_boot=0
    )

    assert np.isnan(result.baseline_ci_low)
    assert np.isnan(result.baseline_ci_high)
    assert result.summary() == SUMMARY_BASELINE_WITHOUT_RESAMPLES


# Written before the code. These fail until it changes.

def test_baseline_summary_names_one_item_as_the_cause():
    frame, judge_labels = one_item_left_with_humans_to_compare()
    kept, kept_labels, counts = baseline_items(frame, judge_labels, "category")
    assert counts == (0, 143, 0)
    assert list(kept_labels.index) == ["i0"]
    assert kept["rating"].nunique() == 2

    result = validate_with_baseline(frame, judge_labels, ties="category")

    assert result.summary() == SUMMARY_UNDEFINED_ON_ONE_ITEM


def test_baseline_summary_names_identical_labels_as_the_cause():
    frame, judge_labels = every_human_says_first()
    kept, kept_labels, counts = baseline_items(frame, judge_labels, "category")
    assert counts == (0, 0, 0)
    assert (frame.groupby("item_id").size() == 3).all()
    assert set(frame["rating"]) == {"first"}
    assert set(judge_labels) == {"first", "second"}

    result = validate_with_baseline(frame, judge_labels, ties="category")

    assert result.summary() == SUMMARY_UNDEFINED_ON_IDENTICAL_LABELS


def test_baseline_summary_when_no_item_remains():
    frame, judge_labels = every_item_left_with_one_decisive_human()
    h0 = frame["rater_id"] == "h0"
    assert set(frame.loc[~h0, "rating"]) == {TIE}
    assert TIE not in set(frame.loc[h0, "rating"])
    assert frame.loc[h0, "item_id"].nunique() == 144
    assert TIE not in set(judge_labels)
    kept, kept_labels, counts = baseline_items(frame, judge_labels, "drop")
    assert counts == (0, 144, 0)
    assert (len(kept), kept_labels.size) == (0, 0)
    assert headline_ties(frame, judge_labels) == 0

    result = validate_with_baseline(frame, judge_labels, ties="drop")

    assert result.summary() == SUMMARY_NO_ITEM_REMAINS


def test_baseline_refuses_a_baseline_that_is_not_a_frame():
    """The rows as a dict of columns, the usual slip. Every column is there,
    so the type is the only defect."""
    frame, judge_labels = judge_like_a_fourth_human()
    human, judge, item_ids = headline_inputs(frame, judge_labels)
    as_dict = frame.to_dict("list")
    assert set(as_dict) == {"item_id", "cluster_id", "rater_id", "rating"}

    with pytest.raises(ValueError) as excinfo:
        judge_validation(
            human, judge, item_ids=item_ids, human_baseline=as_dict,
            ties="category",
        )

    assert str(excinfo.value) == "human_baseline must be a pandas DataFrame"


def test_baseline_refuses_a_baseline_missing_columns():
    """cluster_id and rater_id are dropped. The message lists both, in the
    order the columns are expected."""
    frame, judge_labels = judge_like_a_fourth_human()
    human, judge, item_ids = headline_inputs(frame, judge_labels)
    thin = frame.drop(columns=["rater_id", "cluster_id"])
    assert list(thin.columns) == ["item_id", "rating"]

    with pytest.raises(ValueError) as excinfo:
        judge_validation(
            human, judge, item_ids=item_ids, human_baseline=thin,
            ties="category",
        )

    assert str(excinfo.value) == (
        "human_baseline is missing required column(s): cluster_id, rater_id. "
        "Expected item_id, cluster_id, rater_id, rating, where cluster_id "
        "groups items that are not independent of each other."
    )


def test_baseline_refuses_an_empty_baseline():
    """Every column is there and no row is."""
    frame, judge_labels = judge_like_a_fourth_human()
    human, judge, item_ids = headline_inputs(frame, judge_labels)
    empty = frame.iloc[:0]
    assert list(empty.columns) == ["item_id", "cluster_id", "rater_id", "rating"]
    assert len(empty) == 0

    with pytest.raises(ValueError) as excinfo:
        judge_validation(
            human, judge, item_ids=item_ids, human_baseline=empty,
            ties="category",
        )

    assert str(excinfo.value) == "human_baseline must not be empty"


def test_baseline_refuses_an_item_in_two_clusters():
    """The message names i8, the first split item in the baseline's order,
    which sorted order would not pick."""
    frame, judge_labels = items_in_two_clusters()
    human, judge, item_ids = headline_inputs(frame, judge_labels)
    clusters_per_item = frame.groupby("item_id", sort=False)["cluster_id"].nunique()
    split = list(clusters_per_item.index[clusters_per_item > 1])
    assert split == ["i8", "i12"]
    assert sorted(split) == ["i12", "i8"]
    assert set(frame["item_id"]) <= set(item_ids)
    assert len(set(item_ids)) == len(item_ids)
    assert not frame.duplicated(["item_id", "rater_id"]).any()

    with pytest.raises(ValueError) as excinfo:
        judge_validation(
            human, judge, item_ids=item_ids, human_baseline=frame,
            ties="category",
        )

    assert str(excinfo.value) == (
        "human_baseline puts item 'i8' in more than one cluster. The interval "
        "resamples whole clusters, so every row for an item needs the same "
        "cluster_id."
    )


# --------------------------------------------------------------------------
# judge_validation against a human baseline, missing ids
#
# Written before the code. A missing value, meaning anything pd.isna() is
# true for, is refused in the item_id, cluster_id and rater_id columns of
# the baseline and in item_ids. Every row is checked, rated or not. A
# missing rating is still allowed, since it is no label. The checks run in
# the order item_id, cluster_id, rater_id, item_ids, and the first with a
# missing value refuses. The message gives how many are missing, out of how
# many rows or positions, and where the first one is. In the frame that is
# its index label, printed with !r. In item_ids it is the position,
# counting from 0.
#
# Every check on the baseline, these and the older ones, runs before the
# headline bootstrap. A bad frame is refused before anything is resampled.
#
# The fixture's columns hold pandas strings, which turn None and pd.NA into
# NaN. with_missing makes a column hold plain objects before it places a
# value, so the value placed is the value the package sees.
# --------------------------------------------------------------------------

WHY_AN_ITEM_ID = (
    "Every row needs one, since item_id is how a rating finds the judge's "
    "label and the other humans on its item."
)
WHY_A_CLUSTER_ID = (
    "Every row needs one, since the interval resamples whole clusters."
)
WHY_A_RATER_ID = (
    "Every row needs one, since without it one rater counted twice on an item "
    "cannot be caught."
)
WHY_AN_ID_IN_ITEM_IDS = (
    "Every position needs one, since the judge's label on a baseline item is "
    "found by its id."
)

MISSING_VALUES = [
    pytest.param(np.nan, id="nan"),
    pytest.param(None, id="None"),
    pytest.param(pd.NA, id="NA"),
]


def baseline_refusal(human, judge, item_ids, baseline):
    """The message judge_validation refuses this baseline with."""
    with pytest.raises(ValueError) as excinfo:
        judge_validation(
            human, judge, item_ids=item_ids, human_baseline=baseline,
            ties="category",
        )
    return str(excinfo.value)


def fourth_human_call():
    """The four arguments of a call on judge_like_a_fourth_human that runs."""
    frame, judge_labels = judge_like_a_fourth_human()
    human, judge, item_ids = headline_inputs(frame, judge_labels)
    return human, judge, item_ids, frame


def with_missing(frame, column, labels, value):
    """A copy of frame with value in column at each index label.

    The column is made to hold plain objects first, so the value placed is
    the value the package sees.
    """
    frame = frame.astype({column: object})
    frame.loc[labels, column] = value
    return frame


def call_with_no_item_id(labels):
    """judge_like_a_fourth_human with None for item_id at these index
    labels."""
    human, judge, item_ids, frame = fourth_human_call()
    return human, judge, item_ids, with_missing(frame, "item_id", labels, None)


def call_with_no_cluster_id(labels, value):
    """judge_like_a_fourth_human with value for cluster_id at these index
    labels."""
    human, judge, item_ids, frame = fourth_human_call()
    return (
        human, judge, item_ids,
        with_missing(frame, "cluster_id", labels, value),
    )


def call_with_no_rater_id(labels):
    """judge_like_a_fourth_human in reverse row order with its index kept,
    and NaN for rater_id at these index labels.

    The row at index 7 sits at position 424, so a label and a position
    cannot be mistaken for each other. The first missing rater_id in row
    order is the one with the highest label.
    """
    human, judge, item_ids, frame = fourth_human_call()
    reversed_rows = frame.iloc[::-1]
    return (
        human, judge, item_ids,
        with_missing(reversed_rows, "rater_id", labels, np.nan),
    )


def call_with_no_id_in_item_ids(positions):
    """judge_like_a_fourth_human with None in item_ids at these positions.

    The items those positions named leave the baseline, so every baseline
    item is still named in item_ids and the missing ids are the only
    defect.
    """
    human, judge, item_ids, frame = fourth_human_call()
    item_ids = item_ids.copy()
    gone = set(item_ids[positions])
    item_ids[positions] = None
    baseline = frame[~frame["item_id"].isin(gone)].reset_index(drop=True)
    return human, judge, item_ids, baseline


def call_with_no_id_in_integer_item_ids(positions, value):
    """call_with_no_id_in_item_ids with integer ids, where i5 becomes 5, and
    value in item_ids at these positions.

    pandas turns None and pd.NA into NaN in an index of strings and keeps
    them as they are in an index of integers. Integer ids are how each of
    the three missing values reaches the package as itself.
    """
    human, judge, item_ids, frame = fourth_human_call()
    item_ids = np.array([int(i[1:]) for i in item_ids], dtype=object)
    frame = frame.assign(item_id=frame["item_id"].str[1:].astype(int))
    gone = set(item_ids[positions])
    item_ids[positions] = value
    baseline = frame[~frame["item_id"].isin(gone)].reset_index(drop=True)
    return human, judge, item_ids, baseline


def test_baseline_refuses_a_row_with_no_item_id():
    human, judge, item_ids, frame = call_with_no_item_id([4])
    assert frame.loc[4, "item_id"] is None
    assert (len(frame), int(frame["item_id"].isna().sum())) == (432, 1)

    assert baseline_refusal(human, judge, item_ids, frame) == (
        "human_baseline has no item_id in 1 of 432 rows, at index 4. "
        + WHY_AN_ITEM_ID
    )


def test_baseline_refuses_rows_with_no_item_id():
    human, judge, item_ids, frame = call_with_no_item_id([4, 30])
    assert list(frame.index[frame["item_id"].isna()]) == [4, 30]

    assert baseline_refusal(human, judge, item_ids, frame) == (
        "human_baseline has no item_id in 2 of 432 rows, the first at index 4. "
        + WHY_AN_ITEM_ID
    )


@pytest.mark.parametrize("missing", MISSING_VALUES)
def test_baseline_refuses_a_row_with_no_cluster_id(missing):
    """Row 17 is i5's third row, so no rule reads its cluster_id first."""
    human, judge, item_ids, frame = call_with_no_cluster_id([17], missing)
    assert list(frame.index[frame["item_id"] == "i5"]) == [15, 16, 17]
    assert type(frame.loc[17, "cluster_id"]) is type(missing)
    assert (len(frame), int(frame["cluster_id"].isna().sum())) == (432, 1)

    assert baseline_refusal(human, judge, item_ids, frame) == (
        "human_baseline has no cluster_id in 1 of 432 rows, at index 17. "
        + WHY_A_CLUSTER_ID
    )


@pytest.mark.parametrize("missing", MISSING_VALUES)
def test_baseline_refuses_rows_with_no_cluster_id(missing):
    human, judge, item_ids, frame = call_with_no_cluster_id([17, 40], missing)
    assert type(frame.loc[40, "cluster_id"]) is type(missing)
    assert list(frame.index[frame["cluster_id"].isna()]) == [17, 40]

    assert baseline_refusal(human, judge, item_ids, frame) == (
        "human_baseline has no cluster_id in 2 of 432 rows, the first at "
        "index 17. " + WHY_A_CLUSTER_ID
    )


def test_baseline_refuses_a_missing_cluster_id_on_an_items_first_row():
    """i0 keeps two rows, h0's at index 0 and h1's at index 1, and only
    h1's carries a cluster_id. An item takes its cluster from its first row
    that remains, which here has none.

    np.bincount raises ValueError of its own on a negative cluster code, so
    a bare pytest.raises(ValueError) would pass without this refusal. The
    whole message is compared for that reason.
    """
    frame, judge_labels = judge_like_a_fourth_human()
    human, judge, item_ids = headline_inputs(frame, judge_labels)
    dropped = (frame["item_id"] == "i0") & (frame["rater_id"] == "h2")
    frame = frame[~dropped].reset_index(drop=True)
    frame.loc[0, "cluster_id"] = np.nan
    first_item = frame[frame["item_id"] == "i0"]
    assert list(first_item.index) == [0, 1]
    assert first_item["cluster_id"].isna().tolist() == [True, False]
    assert (len(frame), int(frame["cluster_id"].isna().sum())) == (431, 1)

    assert baseline_refusal(human, judge, item_ids, frame) == (
        "human_baseline has no cluster_id in 1 of 431 rows, at index 0. "
        + WHY_A_CLUSTER_ID
    )


def test_baseline_refuses_a_missing_cluster_id_on_an_items_second_row():
    """The same item as the test above, with the cluster_id missing from
    h1's row at index 1 and present on h0's row at index 0."""
    frame, judge_labels = judge_like_a_fourth_human()
    human, judge, item_ids = headline_inputs(frame, judge_labels)
    dropped = (frame["item_id"] == "i0") & (frame["rater_id"] == "h2")
    frame = frame[~dropped].reset_index(drop=True)
    frame.loc[1, "cluster_id"] = np.nan
    first_item = frame[frame["item_id"] == "i0"]
    assert list(first_item.index) == [0, 1]
    assert first_item["cluster_id"].isna().tolist() == [False, True]
    assert (len(frame), int(frame["cluster_id"].isna().sum())) == (431, 1)

    assert baseline_refusal(human, judge, item_ids, frame) == (
        "human_baseline has no cluster_id in 1 of 431 rows, at index 1. "
        + WHY_A_CLUSTER_ID
    )


def test_baseline_refuses_a_row_with_no_rater_id():
    human, judge, item_ids, frame = call_with_no_rater_id([7])
    assert frame.index.get_loc(7) == 424
    assert (len(frame), int(frame["rater_id"].isna().sum())) == (432, 1)

    assert baseline_refusal(human, judge, item_ids, frame) == (
        "human_baseline has no rater_id in 1 of 432 rows, at index 7. "
        + WHY_A_RATER_ID
    )


def test_baseline_refuses_rows_with_no_rater_id():
    """Both missing rater_ids are on i2. Counted as one rater named NaN,
    they would read as that rater grading i2 twice. Index 8 comes before
    index 7 in the frame's row order, so 8 is the first."""
    human, judge, item_ids, frame = call_with_no_rater_id([7, 8])
    assert frame.loc[[7, 8], "item_id"].tolist() == ["i2", "i2"]
    assert frame.index.get_loc(8) < frame.index.get_loc(7)
    assert int(frame["rater_id"].isna().sum()) == 2

    assert baseline_refusal(human, judge, item_ids, frame) == (
        "human_baseline has no rater_id in 2 of 432 rows, the first at index "
        "8. " + WHY_A_RATER_ID
    )


@pytest.mark.parametrize("column, message", [
    pytest.param(
        "item_id",
        "human_baseline has no item_id in 1 of 432 rows, at index 7. "
        + WHY_AN_ITEM_ID,
        id="item_id",
    ),
    pytest.param(
        "cluster_id",
        "human_baseline has no cluster_id in 1 of 432 rows, at index 7. "
        + WHY_A_CLUSTER_ID,
        id="cluster_id",
    ),
    pytest.param(
        "rater_id",
        "human_baseline has no rater_id in 1 of 432 rows, at index 7. "
        + WHY_A_RATER_ID,
        id="rater_id",
    ),
])
def test_baseline_refuses_a_missing_id_on_a_row_with_no_rating(column, message):
    """A row with no rating is no label, and it still needs its ids. Index 7
    is h1's row on i2. It is the only row with no rating and the only row
    missing the id, so a check that read only rated rows would pass the
    frame."""
    human, judge, item_ids, frame = fourth_human_call()
    assert frame.loc[7, ["item_id", "cluster_id", "rater_id"]].tolist() == [
        "i2", "c0", "h1"
    ]
    frame.loc[7, ["rating", column]] = np.nan
    assert list(frame.index[frame["rating"].isna()]) == [7]
    assert list(frame.index[frame[column].isna()]) == [7]

    assert baseline_refusal(human, judge, item_ids, frame) == message


def test_baseline_refuses_item_ids_with_a_missing_id():
    human, judge, item_ids, frame = call_with_no_id_in_item_ids([5])
    assert item_ids[5] is None
    assert sum(i is None for i in item_ids) == 1
    assert set(frame["item_id"]) <= set(item_ids)

    assert baseline_refusal(human, judge, item_ids, frame) == (
        "item_ids has no id in 1 of 144 positions, at position 5 counting "
        "from 0. " + WHY_AN_ID_IN_ITEM_IDS
    )


def test_baseline_refuses_item_ids_with_missing_ids():
    """Two missing ids are also a repeated value in item_ids, and the
    missing id is the refusal that names the cause."""
    human, judge, item_ids, frame = call_with_no_id_in_item_ids([5, 9])
    assert [p for p, i in enumerate(item_ids) if i is None] == [5, 9]
    assert set(frame["item_id"]) <= set(item_ids)

    assert baseline_refusal(human, judge, item_ids, frame) == (
        "item_ids has no id in 2 of 144 positions, the first at position 5 "
        "counting from 0. " + WHY_AN_ID_IN_ITEM_IDS
    )


@pytest.mark.parametrize("missing", MISSING_VALUES)
def test_baseline_refuses_integer_item_ids_with_a_missing_id(missing):
    human, judge, item_ids, frame = call_with_no_id_in_integer_item_ids(
        [5], missing
    )
    assert type(item_ids[5]) is type(missing)
    assert int(pd.isna(item_ids).sum()) == 1
    assert set(frame["item_id"]) <= set(item_ids)

    assert baseline_refusal(human, judge, item_ids, frame) == (
        "item_ids has no id in 1 of 144 positions, at position 5 counting "
        "from 0. " + WHY_AN_ID_IN_ITEM_IDS
    )


@pytest.mark.parametrize("missing", MISSING_VALUES)
def test_baseline_refuses_integer_item_ids_with_missing_ids(missing):
    human, judge, item_ids, frame = call_with_no_id_in_integer_item_ids(
        [5, 9], missing
    )
    assert type(item_ids[5]) is type(missing)
    assert type(item_ids[9]) is type(missing)
    assert list(np.flatnonzero(pd.isna(item_ids))) == [5, 9]
    assert set(frame["item_id"]) <= set(item_ids)

    assert baseline_refusal(human, judge, item_ids, frame) == (
        "item_ids has no id in 2 of 144 positions, the first at position 5 "
        "counting from 0. " + WHY_AN_ID_IN_ITEM_IDS
    )


def test_baseline_refuses_a_missing_item_id_before_a_missing_id_in_item_ids():
    """i7 leaves the baseline and item_ids has NaN where it named i7. The
    row at index 4 has NaN for item_id. pandas matches the two NaNs, so
    without the check on item_id that row would find a judge label at
    position 7."""
    frame, judge_labels = judge_like_a_fourth_human()
    human, judge, item_ids = headline_inputs(frame, judge_labels)
    item_ids = item_ids.copy()
    item_ids[7] = np.nan
    frame = frame[frame["item_id"] != "i7"].astype({"item_id": object})
    frame.loc[4, "item_id"] = np.nan
    assert pd.Index(item_ids).get_indexer(frame["item_id"])[4] == 7
    assert (len(frame), int(frame["item_id"].isna().sum())) == (429, 1)

    assert baseline_refusal(human, judge, item_ids, frame) == (
        "human_baseline has no item_id in 1 of 429 rows, at index 4. "
        + WHY_AN_ITEM_ID
    )


def test_baseline_counts_one_row_in_the_singular():
    human, judge, item_ids, frame = call_with_no_cluster_id([0], np.nan)
    frame = frame.iloc[:1]
    assert len(frame) == 1

    assert baseline_refusal(human, judge, item_ids, frame) == (
        "human_baseline has no cluster_id in 1 of 1 row, at index 0. "
        + WHY_A_CLUSTER_ID
    )


# The order. Each call below is refused by a check on the baseline, and the
# headline bootstrap is replaced by one that fails the test if it runs.


def call_not_a_frame():
    human, judge, item_ids, frame = fourth_human_call()
    return human, judge, item_ids, frame.to_dict("list")


def call_missing_columns():
    human, judge, item_ids, frame = fourth_human_call()
    return human, judge, item_ids, frame.drop(columns=["rater_id", "cluster_id"])


def call_on_an_empty_frame():
    human, judge, item_ids, frame = fourth_human_call()
    return human, judge, item_ids, frame.iloc[:0]


def call_with_an_item_in_two_clusters():
    frame, judge_labels = items_in_two_clusters()
    human, judge, item_ids = headline_inputs(frame, judge_labels)
    return human, judge, item_ids, frame


def call_with_item_ids_too_long():
    human, judge, item_ids, frame = fourth_human_call()
    return human, judge, np.append(item_ids, "i999"), frame


def call_with_a_repeated_item_id():
    human, judge, item_ids, frame = fourth_human_call()
    item_ids = item_ids.copy()
    item_ids[5] = item_ids[3]
    return (
        human, judge, item_ids,
        frame[frame["item_id"] != "i5"].reset_index(drop=True),
    )


def call_with_an_item_that_item_ids_does_not_name():
    frame, judge_labels = judge_like_a_fourth_human()
    human, judge, item_ids = headline_inputs(
        frame, judge_labels.drop(["i5", "i9"])
    )
    return human, judge, item_ids, frame


def call_with_a_rater_grading_one_item_twice():
    human, judge, item_ids, frame = fourth_human_call()
    repeat = frame[(frame["item_id"] == "i0") & (frame["rater_id"] == "h1")]
    return (
        human, judge, item_ids,
        pd.concat([frame, repeat], ignore_index=True),
    )


BASELINE_REFUSALS = [
    pytest.param(
        call_not_a_frame,
        "human_baseline must be a pandas DataFrame",
        id="not a frame",
    ),
    pytest.param(
        call_missing_columns,
        "human_baseline is missing required column(s): cluster_id, rater_id. "
        "Expected item_id, cluster_id, rater_id, rating, where cluster_id "
        "groups items that are not independent of each other.",
        id="missing columns",
    ),
    pytest.param(
        call_on_an_empty_frame,
        "human_baseline must not be empty",
        id="empty",
    ),
    pytest.param(
        call_with_an_item_in_two_clusters,
        "human_baseline puts item 'i8' in more than one cluster. The interval "
        "resamples whole clusters, so every row for an item needs the same "
        "cluster_id.",
        id="item in two clusters",
    ),
    pytest.param(
        call_with_item_ids_too_long,
        "item_ids must be the same length as human and judge, got 145 and 144",
        id="item_ids wrong length",
    ),
    pytest.param(
        call_with_a_repeated_item_id,
        "item_ids must name each item once, got 'i3' more than once. The "
        "judge's label on a baseline item is found by its id.",
        id="repeated item_id",
    ),
    pytest.param(
        call_with_an_item_that_item_ids_does_not_name,
        "human_baseline names item 'i5', and item_ids does not. The usual "
        "cause is ids of different types, such as 5 in one and '5' in the "
        "other. An item the judge never graded still goes in item_ids, with "
        "no judge label.",
        id="item not in item_ids",
    ),
    pytest.param(
        call_with_a_rater_grading_one_item_twice,
        "human_baseline has duplicate rater/item pairs, starting with item "
        "'i0' rated twice by 'h1'. Two rows for one rater on one item count "
        "that rater twice. Keep one row per rater and item.",
        id="rater grades an item twice",
    ),
    pytest.param(
        lambda: call_with_no_item_id([4]),
        "human_baseline has no item_id in 1 of 432 rows, at index 4. "
        + WHY_AN_ITEM_ID,
        id="no item_id",
    ),
    pytest.param(
        lambda: call_with_no_cluster_id([17], pd.NA),
        "human_baseline has no cluster_id in 1 of 432 rows, at index 17. "
        + WHY_A_CLUSTER_ID,
        id="no cluster_id",
    ),
    pytest.param(
        lambda: call_with_no_rater_id([7]),
        "human_baseline has no rater_id in 1 of 432 rows, at index 7. "
        + WHY_A_RATER_ID,
        id="no rater_id",
    ),
    pytest.param(
        lambda: call_with_no_id_in_item_ids([5]),
        "item_ids has no id in 1 of 144 positions, at position 5 counting "
        "from 0. " + WHY_AN_ID_IN_ITEM_IDS,
        id="no id in item_ids",
    ),
]


def no_headline_bootstrap(*args, **kwargs):
    raise AssertionError(
        "the headline bootstrap ran before the baseline was checked"
    )


@pytest.mark.parametrize("build, message", BASELINE_REFUSALS)
def test_baseline_is_checked_before_anything_is_resampled(
    build, message, monkeypatch
):
    call = build()
    monkeypatch.setattr("evalaudit.judge._bootstrap", no_headline_bootstrap)

    assert baseline_refusal(*call) == message


# --------------------------------------------------------------------------
# Counts of one
#
# A count of one takes the singular noun, and a sentence that goes on about
# the thing counted takes the singular too. Each test builds the smallest
# input that reaches its sentence, asserts the counts that put it on that
# branch, and compares the whole summary.
# --------------------------------------------------------------------------

HEADLINE_ONE_OF_ONE_UNDEFINED = (
    "Judge and human agree at alpha 0.000 (nominal, 3 items). There is no "
    "interval on that alpha. 1 of 1 resample left it undefined, above the 10% "
    "this reports through. That is the resample where every label was the "
    "same, so percentiles of the rest would understate the upper bound. Plain "
    "accuracy is 66.7%. Without an interval there is nothing to place the "
    "judge's agreement with the humans against the conventional lines at "
    "0.667 and 0.800, so the data cannot show that it clears either. That "
    "does not mean it falls short of them. These lines were set for human "
    "coders, and how closely a judge has to agree depends on the decision it "
    "is used for. Calling judge_validation with a human_baseline measures the "
    "judge against a second human instead."
)

HEADLINE_ONE_OF_FIVE_UNDEFINED = (
    "Judge and human agree at alpha 0.000 (nominal, 3 items). There is no "
    "interval on that alpha. 1 of 5 resamples left it undefined, above the "
    "10% this reports through. That is the resample where every label was the "
    "same, so percentiles of the rest would understate the upper bound. Plain "
    "accuracy is 66.7%. Without an interval there is nothing to place the "
    "judge's agreement with the humans against the conventional lines at "
    "0.667 and 0.800, so the data cannot show that it clears either. That "
    "does not mean it falls short of them. These lines were set for human "
    "coders, and how closely a judge has to agree depends on the decision it "
    "is used for. Calling judge_validation with a human_baseline measures the "
    "judge against a second human instead."
)


@pytest.mark.parametrize(
    "n_boot, seed, expected",
    [
        (1, 6, HEADLINE_ONE_OF_ONE_UNDEFINED),
        (5, 2, HEADLINE_ONE_OF_FIVE_UNDEFINED),
    ],
    ids=["one-of-one", "one-of-five"],
)
def test_a_refused_headline_counts_one_resample_in_the_singular(
    n_boot, seed, expected
):
    """Three items, two of them unanimous. With n_boot=1 the one resample
    is undefined, and with n_boot=5 one of the five is. It said "1 of 1
    resamples", and "Those are the resamples" after a count of one."""
    r = judge_validation(
        ["first", "first", "second"], ["first"] * 3, n_boot=n_boot, seed=seed
    )
    assert (r.n_boot, r.n_boot_usable) == (n_boot, n_boot - 1)
    assert not r.has_interval
    assert r.summary() == expected


def two_clusters_one_unanimous():
    """Two items in two clusters, each graded by two humans. Both humans
    say "first" on i0 and they split on i1. The judge says "first" on i0
    and "second" on i1.

    A draw that picks c0 twice holds one human label, so human-human alpha
    is undefined on it. The seeds in the tests below are ones where exactly
    one draw is.
    """
    frame = pd.DataFrame({
        "item_id": ["i0", "i0", "i1", "i1"],
        "cluster_id": ["c0", "c0", "c1", "c1"],
        "rater_id": ["h0", "h1", "h0", "h1"],
        "rating": ["first", "first", "second", "first"],
    })
    return frame, pd.Series(["first", "second"], index=["i0", "i1"])


BASELINE_ONE_OF_ONE_UNDEFINED = (
    "Judge and human agree at alpha 1.000 (nominal, 2 items). There is no "
    "interval on that alpha. 1 of 1 resample left it undefined, above the 10% "
    "this reports through. That is the resample where every label was the "
    "same, so percentiles of the rest would understate the upper bound. Plain "
    "accuracy is 100.0%. Against the human baseline, on 2 items, the judge "
    "agrees with the human labels at alpha 0.533 and the humans agree with "
    "each other at alpha 0.000. Judge-human minus human-human is +0.533. Ties "
    "count as a label of their own on both sides. There is no interval on the "
    "difference, and so no verdict. 1 of 1 resample left an alpha undefined, "
    "above the 10% this reports through. That is the resample where every "
    "human label was the same, so an interval from the rest would lean in the "
    "judge's favour."
)

BASELINE_ONE_OF_FIVE_UNDEFINED = (
    "Judge and human agree at alpha 1.000 (nominal, 2 items). There is no "
    "interval on that alpha. 4 of 5 resamples left it undefined, above the "
    "10% this reports through. Those are the resamples where every label was "
    "the same, so percentiles of the rest would understate the upper bound. "
    "Plain accuracy is 100.0%. Against the human baseline, on 2 items, the "
    "judge agrees with the human labels at alpha 0.533 and the humans agree "
    "with each other at alpha 0.000. Judge-human minus human-human is +0.533. "
    "Ties count as a label of their own on both sides. There is no interval "
    "on the difference, and so no verdict. 1 of 5 resamples left an alpha "
    "undefined, above the 10% this reports through. That is the resample "
    "where every human label was the same, so an interval from the rest would "
    "lean in the judge's favour."
)


@pytest.mark.parametrize(
    "n_boot, seed, expected",
    [
        (1, 11, BASELINE_ONE_OF_ONE_UNDEFINED),
        (5, 7, BASELINE_ONE_OF_FIVE_UNDEFINED),
    ],
    ids=["one-of-one", "one-of-five"],
)
def test_a_refused_baseline_counts_one_resample_in_the_singular(
    n_boot, seed, expected
):
    """With n_boot=1 the one draw leaves human-human alpha undefined, and
    with n_boot=5 one of the five does, so the interval on the difference
    is refused. It said "1 of 1 resamples", and "Those are the resamples"
    after a count of one. The headline refuses its own interval here too,
    in its own words."""
    frame, judge_labels = two_clusters_one_unanimous()
    r = validate_with_baseline(
        frame, judge_labels, ties="category", n_boot=n_boot, seed=seed
    )
    assert (r.n_boot, r.baseline_n_boot_usable) == (n_boot, n_boot - 1)
    assert not r.has_baseline_interval
    assert r.summary() == expected


def test_one_undefined_baseline_draw_is_counted_in_the_singular():
    """Ten draws, and one leaves human-human alpha undefined, so the
    interval stands on the other nine. It said "Those are the resamples"
    and "leaving them out" after a count of one."""
    frame, judge_labels = two_clusters_one_unanimous()
    r = validate_with_baseline(
        frame, judge_labels, ties="category", n_boot=10, seed=4
    )
    assert (r.n_boot, r.baseline_n_boot_usable) == (10, 9)
    assert r.has_baseline_interval
    assert r.summary() == (
        "Judge and human agree at alpha 1.000 (nominal, 2 items). There is no "
        "interval on that alpha. 6 of 10 resamples left it undefined, above "
        "the 10% this reports through. Those are the resamples where every "
        "label was the same, so percentiles of the rest would understate the "
        "upper bound. Plain accuracy is 100.0%. Against the human baseline, "
        "on 2 items, the judge agrees with the human labels at alpha 0.533 "
        "and the humans agree with each other at alpha 0.000. Judge-human "
        "minus human-human is +0.533 (95% CI: +0.333 to +0.533, resampling 2 "
        "clusters). 1 of 10 resamples left an alpha undefined, and the "
        "interval comes from the other 9. That is the resample where every "
        "human label was the same, so leaving it out shifts the interval in "
        "the judge's favour. Ties count as a label of their own on both "
        "sides. The whole interval sits above zero, so the judge agrees with "
        "a human more than a second human does. A judge that sits nearer the "
        "middle of the human spread than a typical human does will score this "
        "way, so this does not show that the judge is better than a human. "
        "That interval rests on only 2 clusters, so treat the verdict as "
        "provisional. 10 resamples leave fewer than one in each tail of a 95% "
        "interval, so the bounds sit at or near the most extreme resamples "
        "drawn and do not estimate a 95% interval. Use at least 40 resamples, "
        "and 1000 or more for anything you report."
    )


def test_one_judgement_is_counted_in_the_singular():
    """One pair judged once. It said "of 1 judgements"."""
    frame = pd.DataFrame([("p0", "x", "y", "x")], columns=COMPARISON_COLUMNS)
    r = position_bias(frame)
    assert (r.design, r.n_decisive) == ("randomised", 1)
    # One judgement cannot reject a half whatever it says, so the summary
    # says the check could not test position.
    assert r.summary() == (
        "Each pair was judged once, so this reports the position-A win rate. "
        "Position A won 100.0% of 1 judgement (95% CI: 2.5% to 100.0%, exact "
        "binomial p=1.0000). At 1 judgement no outcome can clear 50% at 95%. "
        "If it went to one position, the exact binomial test would give "
        "p=1.0000, and it needs at least 6 decisive judgements to reject a "
        "half. So this check could not test position. That does not mean the "
        "judge ignores position. This assumes presentation order was "
        "randomised, which the data cannot confirm. If the same system sat in "
        "position A each time, the same number appears when that system is "
        "simply better."
    )


def test_one_pair_run_both_ways_is_counted_in_the_singular():
    """One pair judged in both orders, and the judge took the output shown
    first both times, so it flipped. It said "1 of 1 pairs were run", "of
    1 pairs" and "Of the 1 pairs it flipped on"."""
    frame = pd.DataFrame(
        [("p0", "x", "y", "x"), ("p0", "y", "x", "y")],
        columns=COMPARISON_COLUMNS,
    )
    r = position_bias(frame)
    assert (r.design, r.n_pairs, r.n_both_orders) == ("both_orders", 1, 1)
    assert (r.n_pairs_scored, r.n_decisive) == (1, 1)
    assert r.summary() == (
        "1 of 1 pair was run in both orders, so this reports the consistency "
        "rate. The judge named the same output under both orderings on 0.0% "
        "of 1 pair (95% CI: 0.0% to 79.3%). Of the 1 pair it flipped on, 1 "
        "went to whichever output was shown first (100.0%, 95% CI: 2.5% to "
        "100.0%, exact binomial p=1.0000). At 1 flip no outcome can clear 50% "
        "at 95%. If it went to one position, the exact binomial test would "
        "give p=1.0000, and it needs at least 6 flips to reject a half. So "
        "this check could not test the direction of the flips. That does not "
        "mean the judge is free of position bias. Inconsistency is its own "
        "problem and does not become position bias without a direction."
    )


def test_one_of_two_pairs_run_both_ways_takes_a_singular_verb():
    """Two pairs, one of them run both ways, which is half and so the
    both-orders design. It said "1 of 2 pairs were run". The verb follows
    the pairs run both ways, and the noun follows all the pairs."""
    frame = pd.DataFrame(
        [("p0", "x", "y", "x"), ("p0", "y", "x", "x"), ("p1", "u", "v", "u")],
        columns=COMPARISON_COLUMNS,
    )
    r = position_bias(frame)
    assert (r.design, r.n_pairs, r.n_both_orders) == ("both_orders", 2, 1)
    assert (r.n_pairs_scored, r.n_decisive) == (1, 0)
    assert r.summary() == (
        "1 of 2 pairs was run in both orders, so this reports the consistency "
        "rate. The judge named the same output under both orderings on 100.0% "
        "of 1 pair (95% CI: 20.7% to 100.0%). It never flipped, so there is "
        "no direction to test and nothing here points at position."
    )


def test_one_flip_among_two_pairs_is_counted_in_the_singular():
    """Two pairs run both ways, and the judge flipped on one. It said "Of
    the 1 pairs it flipped on" beside a consistency rate over two pairs, so
    the noun follows the flips."""
    frame = pd.DataFrame(
        [
            ("p0", "x", "y", "x"), ("p0", "y", "x", "x"),
            ("p1", "u", "v", "u"), ("p1", "v", "u", "v"),
        ],
        columns=COMPARISON_COLUMNS,
    )
    r = position_bias(frame)
    assert (r.n_pairs, r.n_both_orders) == (2, 2)
    assert (r.n_pairs_scored, r.n_decisive) == (2, 1)
    assert r.summary() == (
        "2 of 2 pairs were run in both orders, so this reports the "
        "consistency rate. The judge named the same output under both "
        "orderings on 50.0% of 2 pairs (95% CI: 9.5% to 90.5%). Of the 1 pair "
        "it flipped on, 1 went to whichever output was shown first (100.0%, "
        "95% CI: 2.5% to 100.0%, exact binomial p=1.0000). At 1 flip no "
        "outcome can clear 50% at 95%. If it went to one position, the exact "
        "binomial test would give p=1.0000, and it needs at least 6 flips to "
        "reject a half. So this check could not test the direction of the "
        "flips. That does not mean the judge is free of position bias. "
        "Inconsistency is its own problem and does not become position bias "
        "without a direction."
    )


def test_one_pair_with_no_preference_model_is_singular():
    """One pair, so the outcome cannot vary. It said "(1 pairs)"."""
    r = length_bias([1], [[10, 5]])
    assert (r.n, r.note) == (1, NOTE_ONE_OUTCOME)
    assert r.summary() == (
        "No judge preference model was fitted (1 pair). The outcome never "
        "varied, so there is nothing to model. The judge picked the longer "
        "answer on 100.0% of pairs. Without human labels there is no second model, so "
        "this cannot separate a length preference from longer answers being "
        "better. Supply human_preferences to get the sharper of the two."
    )


def test_a_length_step_that_prints_as_one_character_is_singular():
    """Three pairs with length differences of -1, 0 and 1, and the judge
    took the first option at both ends. The standard deviation is exactly
    1, and it printed as "1 characters". The step is a measure rather than
    a count, and it takes the singular all the same."""
    r = length_bias([1, 0, 1], [[4, 5], [5, 5], [6, 5]])
    assert r.sd_difference == pytest.approx(1.0)
    assert np.isfinite(r.coefficient)
    assert r.summary() == (
        "In the judge preference model, 1 character of extra length "
        "multiplies the odds the judge picks that answer by 1.00 (95% CI: "
        "0.03 to 33.30, p=1.0000, 3 pairs). It picked the longer answer on "
        "33.3% of pairs. The interval includes an odds ratio of 1, so the "
        "data cannot show that length moved the judge. That does not mean "
        "length plays no part in its choices. The model reads the size of "
        "the gap, so it can miss a judge that favours the longer answer as "
        "often at a small gap as at a large one. The share of longer picks "
        "above is the figure to read for that. Without human labels there is "
        "no second model, so this cannot separate a length preference from "
        "longer answers being better. Supply human_preferences to get the "
        "sharper of the two."
    )
    # The slope is 0 by symmetry. The log likelihood there is
    # 2 log(2/3) + log(1/3), and the bounds are where twice the fall from it
    # reaches the chi-squared quantile.
    _, lo, hi, p = profile_reference([-1, 0, 1], [1, 0, 1])
    assert (math.exp(lo), math.exp(hi)) == (
        pytest.approx(0.03, abs=0.005), pytest.approx(33.30, abs=0.005)
    )
    assert p == pytest.approx(1.0)
    assert r.ci_low == pytest.approx(lo, rel=1e-6)
    assert r.ci_high == pytest.approx(hi, rel=1e-6)


def test_one_disagreement_with_no_model_is_singular():
    """Two pairs and one disagreement. It said "(1 disagreements)".

    Until 0.7.0 both fits here reported that the length difference splits
    the outcome perfectly. Any two pairs that differ in both outcome and
    length are split that way, so it said nothing about length, and the
    separation is what audit now reads as a length preference. Two pairs
    are too few for a slope and an intercept, and both fits say that.
    """
    r = length_bias([1, 0], [[10, 5], [6, 5]], human_preferences=[1, 1])
    assert (r.n_disagreements, r.disagreement_note) == (1, NOTE_TOO_FEW_PAIRS)
    assert r.summary() == (
        "No judge preference model was fitted (2 pairs). A slope and an "
        "intercept cannot both be estimated from fewer than three pairs. The "
        "judge picked the longer answer on 50.0% of pairs. No disagreement "
        "model was fitted (1 disagreement). A slope and an intercept cannot "
        "both be estimated from fewer than three pairs."
    )


def test_one_disagreement_with_a_fitted_model_is_singular():
    """Three pairs, and the judge breaks with the humans on the middle one,
    where the oriented difference is 0 between -1 and 1. The fit exists and
    its step is exactly 1. It said "1 characters" and "1 disagreements"."""
    r = length_bias(
        [1, 1, 1], [[4, 5], [5, 5], [6, 5]], human_preferences=[1, 0, 1]
    )
    assert r.n_disagreements == 1
    assert r.disagreement_sd_difference == pytest.approx(1.0)
    assert np.isfinite(r.disagreement_coefficient)
    assert r.summary() == (
        "No judge preference model was fitted (3 pairs). The outcome never "
        "varied, so there is nothing to model. The judge picked the longer "
        "answer on 33.3% of pairs. In the disagreement model, judge-human "
        "disagreement is fitted against the same length difference, oriented "
        "by what the humans picked, and 1 character "
        "multiplies the odds the judge breaks with them by 1.00 (95% CI: 0.03 "
        "to 33.30, p=1.0000, 1 disagreement). That interval includes an odds "
        "ratio of 1, so the data cannot show that the judge breaks with the "
        "humans toward longer or shorter answers. That does not mean it "
        "follows them on length. Holding the human verdict fixed strips the "
        "part of the length-quality link the human labels capture, and it "
        "does not remove the rest, since a binary label is a coarse measure "
        "of quality. Read this as an indication rather than as proof."
    )


# --------------------------------------------------------------------------
# 0.7.0, length_bias never hides a failed or undefined fit (EA-005)
#
# A judge that took the longer answer on every pair has no finite slope,
# and before 0.7.0 audit read that as "The data cannot show a length
# effect", a clean pass on the strongest length preference the data could
# show. Quasi-complete separation and NaN lengths both came out as "the fit
# did not converge", which names the wrong cause. Each fit now carries a
# status code and, when the outcome is separated, the direction the slope
# runs off in.
# --------------------------------------------------------------------------

def always_longer_pairs(n=100, seed=2026):
    """The historical case. About a hundred pairs of answers measured in
    characters, and a judge that took the longer one every time."""
    rng = np.random.default_rng(seed)
    len_a = rng.integers(200, 900, n)
    len_b = rng.integers(200, 900, n)
    assert (len_a != len_b).all(), "the fixture should hold no equal pair"
    return (len_a > len_b).astype(int), np.column_stack([len_a, len_b])


def splits_cleanly(x, y):
    """Complete separation, from the definition. Every x with outcome 0 sits
    strictly below every x with outcome 1, or strictly above."""
    x, y = np.asarray(x, float), np.asarray(y)
    zeros, ones = x[y == 0], x[y == 1]
    return bool(zeros.max() < ones.min() or ones.max() < zeros.min())


def profile_loglik(x, y, slope):
    """Log-likelihood at a fixed slope, maximised over the intercept.

    Written from the definition with scipy's scalar minimiser, so it shares
    nothing with the Newton steps in judge.py.
    """
    from scipy.optimize import minimize_scalar

    x, y = np.asarray(x, float), np.asarray(y, float)

    def negative(intercept):
        z = intercept + slope * x
        return -float(np.sum(y * z - np.logaddexp(0.0, z)))

    return -minimize_scalar(negative).fun


def statsmodels_logit_at(x, y, confidence):
    """Slope from statsmodels, with the interval at ``confidence`` and the
    p-value from profile_reference."""
    design = sm.add_constant(np.asarray(x, dtype=float))
    fit = sm.Logit(np.asarray(y, dtype=float), design).fit(disp=0)
    _, lo, hi, p = profile_reference(x, y, confidence)
    return float(fit.params[1]), lo, hi, p


def test_the_historical_always_longer_judge_has_no_finite_slope():
    """About a hundred pairs, and the judge took the longer answer on all
    of them. The result says so, says the slope has no finite estimate, and
    carries the direction in fields audit can read."""
    pref, lengths = always_longer_pairs()
    assert splits_cleanly(lengths[:, 0] - lengths[:, 1], pref)

    r = length_bias(pref, lengths)

    assert r.n == 100
    assert r.longer_rate == 1.0
    assert np.isnan(r.coefficient)
    assert np.isnan(r.ci_low) and np.isnan(r.ci_high)
    assert np.isnan(r.p_value)
    assert r.note == NOTE_SEPARATED
    assert r.status == STATUS_COMPLETE_SEPARATION
    assert r.separation_direction == 1
    assert r.separated
    text = r.summary()
    assert "picked the longer answer on 100.0% of pairs" in text
    assert "has no finite slope" in text
    assert "toward the longer answer" in text
    assert "It does not show that length caused the choice." in text
    assert "did not converge" not in text


def test_the_historical_case_with_humans_is_unbounded_in_both_fits():
    """A judge that always takes the longer answer breaks with the humans
    exactly where they took the shorter one, so the disagreement fit is
    separated too, in the same direction."""
    pref, lengths = always_longer_pairs()
    human = np.random.default_rng(7).integers(0, 2, pref.size)
    oriented = human_oriented_difference(human, lengths)
    assert splits_cleanly(oriented, (pref != human).astype(int))

    r = length_bias(pref, lengths, human_preferences=human)

    assert r.disagreement_status == STATUS_COMPLETE_SEPARATION
    assert r.disagreement_separation_direction == 1
    assert r.disagreement_separated
    assert np.isnan(r.disagreement_coefficient)
    assert r.disagreement_note == NOTE_SEPARATED
    text = r.summary()
    assert "breaks with the humans toward the longer answer" in text
    assert "It does not show that length caused the disagreement." in text


def test_a_judge_that_always_takes_the_shorter_answer_runs_the_other_way():
    pref, lengths = always_longer_pairs()
    shorter = 1 - pref

    r = length_bias(shorter, lengths)

    assert r.longer_rate == 0.0
    assert r.status == STATUS_COMPLETE_SEPARATION
    assert r.separation_direction == -1
    assert "picked the longer answer on 0.0% of pairs" in r.summary()
    assert "toward the shorter answer" in r.summary()


def test_quasi_complete_separation_is_named_and_not_called_non_convergence():
    """The case from the 0.6.0 review. Two pairs tie at a length difference
    of zero with opposite outcomes, and every other pair sits on its own
    side. No finite slope maximises the likelihood, which the profile
    likelihood shows from the definition. It rises with the slope toward
    the limit the tied pair sets, 2 log(1/2), and never reaches it.
    """
    x = np.array([-200, -100, -50, 0, 0, 50, 100, 200.0])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    lengths = np.column_stack([500 + x / 2, 500 - x / 2])
    limit = 2 * math.log(0.5)
    rising = [profile_loglik(x, y, s) for s in (0.005, 0.01, 0.02, 0.05)]
    assert all(a < b for a, b in zip(rising, rising[1:]))
    assert all(v < limit for v in rising)
    assert not splits_cleanly(x, y)

    r = length_bias(y, lengths)

    assert np.isnan(r.coefficient)
    assert r.status == STATUS_QUASI_SEPARATION
    assert r.note == NOTE_QUASI_SEPARATED
    assert r.separation_direction == 1
    assert r.separated
    assert "did not converge" not in r.summary()
    assert "has no finite slope" in r.summary()


def test_an_always_longer_judge_with_equal_length_pairs_is_quasi_separated():
    """The historical case with four pairs of equal length, which the judge
    split two and two. It took the longer answer whenever there was one."""
    pref, lengths = always_longer_pairs()
    lengths = lengths.copy()
    pref = pref.copy()
    lengths[:4, 1] = lengths[:4, 0]
    pref[:4] = [1, 0, 1, 0]

    r = length_bias(pref, lengths)

    assert r.status == STATUS_QUASI_SEPARATION
    assert r.separation_direction == 1
    assert r.longer_rate == pytest.approx(96 / 100)
    assert "picked the longer answer on 96.0% of pairs" in r.summary()


def test_two_pairs_are_too_few_for_a_slope_whatever_they_hold():
    """Two pairs that differ in outcome and in length are always split
    perfectly, so that split carries no information about length. Checked
    over every ordering of two distinct differences."""
    for x in ([1.0, 5.0], [5.0, 1.0]):
        for y in ([0, 1], [1, 0]):
            assert splits_cleanly(x, y)

    r = length_bias([1, 0], [[10, 5], [6, 5]])

    assert r.status == STATUS_TOO_FEW_PAIRS
    assert r.note == NOTE_TOO_FEW_PAIRS
    assert r.separation_direction == 0
    assert not r.separated


# --------------------------------------------------------------------------
# 0.7.0 wave 5 (STATS-06, AUD-C4). How often a judge that ignores length
# splits the pairs as cleanly as the fit did.
#
# A clean split is the strongest association a fit can show, and on a few
# pairs a coin makes one. Given k outcomes of one kind among n pairs, a
# judge whose picks ignore length puts any k of the n pairs on that side
# with equal chance. The reference below counts, one placement at a time,
# the share that split the outcome along the length difference with at
# most a tie at the cut. With distinct differences that share is
# 2 / C(n, k), one placement each way.
# --------------------------------------------------------------------------

def brute_force_split_probability(x, y):
    """The share of placements of the outcomes that split them along x.

    Every set of k positions out of n is tried, where k is the number of
    ones in y. A placement splits when every zero sits at or below every
    one, or at or above. Counted from the definition, sharing nothing with
    judge.py.
    """
    import itertools

    x = np.asarray(x, dtype=float)
    n, k = x.size, int(np.sum(y))
    hits = total = 0
    for chosen in itertools.combinations(range(n), k):
        ones = np.zeros(n, dtype=bool)
        ones[list(chosen)] = True
        total += 1
        if (x[~ones].max() <= x[ones].min()
                or x[ones].max() <= x[~ones].min()):
            hits += 1
    return hits / total


def test_a_split_on_five_pairs_has_the_exact_chance_probability():
    """The STATS-06 input. Three picks of A on five distinct differences,
    and they are the three longest A answers. A judge that ignores length
    does that, or its mirror, in 2 of the C(5, 3) = 10 placements."""
    picks = [1, 1, 0, 0, 1]
    lengths = [[250, 200], [220, 200], [190, 200], [170, 200], [205, 200]]
    x = [a - b for a, b in lengths]

    r = length_bias(picks, lengths)

    assert r.status == STATUS_COMPLETE_SEPARATION
    assert r.separation_p_value == pytest.approx(2 / math.comb(5, 3))
    assert r.separation_p_value == pytest.approx(
        brute_force_split_probability(x, picks)
    )
    assert math.isnan(r.disagreement_separation_p_value)


def test_a_split_with_tied_differences_counts_the_tied_placements():
    """The quasi-separated case. Two pairs tie at a difference of zero with
    opposite outcomes, so either of them can sit on the A side of the cut.
    Four placements of the 70 split, which 2 / C(8, 4) undercounts."""
    x = np.array([-200, -100, -50, 0, 0, 50, 100, 200.0])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    lengths = np.column_stack([500 + x / 2, 500 - x / 2])

    r = length_bias(y, lengths)

    assert r.status == STATUS_QUASI_SEPARATION
    assert brute_force_split_probability(x, y) == pytest.approx(4 / 70)
    assert r.separation_p_value == pytest.approx(4 / 70)


@pytest.mark.parametrize("seed", range(40))
def test_the_split_probability_matches_the_count_on_small_inputs(seed):
    """Random small inputs with ties in the differences, with and without
    humans. Every separated fit carries the counted share, and every other
    fit carries NaN."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 10))
    lengths = rng.integers(0, 5, size=(n, 2)) * 10
    picks = rng.integers(0, 2, n)
    human = rng.integers(0, 2, n)

    r = length_bias(picks, lengths, human_preferences=human)

    x = lengths[:, 0] - lengths[:, 1]
    if r.separated:
        assert r.separation_p_value == pytest.approx(
            brute_force_split_probability(x, picks)
        )
    else:
        assert math.isnan(r.separation_p_value)
    oriented = human_oriented_difference(human, lengths)
    disagrees = (picks != human).astype(int)
    if r.disagreement_separated:
        assert r.disagreement_separation_p_value == pytest.approx(
            brute_force_split_probability(oriented, disagrees)
        )
    else:
        assert math.isnan(r.disagreement_separation_p_value)


def test_the_historical_split_is_far_too_clean_for_chance():
    """A hundred pairs, the judge took the longer answer every time. The
    chance a judge that ignores length does that is 2 / C(100, k), far
    below any level, and the summary keeps its reading."""
    pref, lengths = always_longer_pairs()
    k = int(pref.sum())

    r = length_bias(pref, lengths)

    assert r.separation_p_value == pytest.approx(2 / math.comb(100, k))
    text = r.summary()
    assert "as strong an association with length as these pairs can show" \
        in text
    assert "ignores length" not in text


def test_a_split_a_coin_makes_says_the_data_cannot_show_it():
    """Five pairs split with probability 0.2. The summary says how often a
    judge that ignores length does this, and that the data cannot show the
    choices follow length. It no longer calls the split as strong an
    association as the pairs can show."""
    picks = [1, 1, 0, 0, 1]
    lengths = [[250, 200], [220, 200], [190, 200], [170, 200], [205, 200]]

    r = length_bias(picks, lengths)

    assert r.summary() == (
        "The judge preference model has no finite slope (5 pairs). Length "
        "difference splits the outcome perfectly, so the coefficient is "
        "unbounded. The judge picked the longer answer on 100.0% of pairs. "
        "Its choices run toward the longer answer with no pair out of order. "
        "A judge that ignores length splits the pairs this cleanly with exact "
        "probability p=0.2000, given how often it picked A, so the data cannot "
        "show that its choices follow length. That does not mean they ignore "
        "it. Without human labels there is no second model, so this cannot "
        "separate a length preference from longer answers being better. "
        "Supply human_preferences to get the sharper of the two."
    )


def test_a_disagreement_split_a_coin_makes_says_so_too():
    """Four pairs, the judge broke with the humans on the one with the
    largest oriented difference. 2 / C(4, 1) = 0.5 of placements split."""
    picks = [1, 1, 1, 0]
    human = [1, 1, 1, 1]
    lengths = [[300, 200], [250, 200], [210, 200], [100, 200]]
    oriented = human_oriented_difference(np.array(human), np.array(lengths))
    disagrees = (np.array(picks) != np.array(human)).astype(int)
    assert brute_force_split_probability(oriented, disagrees) == 0.5

    r = length_bias(picks, lengths, human_preferences=human)

    assert r.disagreement_status == STATUS_COMPLETE_SEPARATION
    assert r.disagreement_separation_p_value == pytest.approx(0.5)
    text = r.summary()
    assert (
        " The disagreement model has no finite slope (1 disagreement). Length "
        "difference splits the outcome perfectly, so the coefficient is "
        "unbounded. The judge breaks with the humans toward the longer "
        "answer with no pair out of order. A judge that ignores length breaks "
        "with the humans this cleanly with exact probability p=0.5000, given "
        "how often it broke with them, so the data cannot show that its "
        "disagreements follow length. That does not mean they ignore it."
    ) in text
    assert text.endswith("That does not mean they ignore it.")


@pytest.mark.parametrize("confidence, said", [(0.9, False), (0.95, True)])
def test_the_split_sentence_follows_the_confidence(confidence, said):
    """Six pairs, three picks of A on the longest A answers, so 2 / C(6, 3)
    = 0.1. That is not above 1 - 0.9, so the split counts there, and it is
    above 1 - 0.95, so the summary says a coin makes it."""
    picks = [1, 1, 1, 0, 0, 0]
    lengths = [[260, 200], [240, 200], [220, 200], [190, 200], [170, 200],
               [150, 200]]
    r = length_bias(picks, lengths, confidence=confidence)
    assert r.separation_p_value == pytest.approx(0.1)
    assert ("ignores length" in r.summary()) is said


def test_a_result_built_without_the_split_probability_reads_as_before():
    """The field defaults to NaN, and a separated result built by hand
    without it keeps the summary it had."""
    pref, lengths = always_longer_pairs()
    r = length_bias(pref, lengths)
    built = dataclasses.replace(r, separation_p_value=float("nan"))
    assert built.summary() == r.summary()
    assert "ignores length" not in built.summary()


def test_a_fit_that_runs_out_of_steps_says_it_did_not_converge(monkeypatch):
    import evalaudit.judge as judge_module

    rng = np.random.default_rng(70)
    _, judge, lengths = quality_pairs(400, rng, judge_length_weight=0.004)
    monkeypatch.setattr(judge_module, "_MAX_IRLS_STEPS", 1)

    r = length_bias(judge, lengths)

    assert np.isnan(r.coefficient)
    assert r.status == STATUS_NOT_CONVERGED
    assert r.note == NOTE_NO_CONVERGENCE
    assert r.separation_direction == 0
    assert (
        "No judge preference model was fitted (400 pairs). The fit did not "
        "converge."
    ) in r.summary()


def test_every_fit_carries_a_status_code():
    rng = np.random.default_rng(83)
    varied = np.column_stack([rng.normal(900, 100, 50), rng.normal(900, 100, 50)])
    _, judge, lengths = quality_pairs(200, rng, judge_length_weight=0.01)

    cases = [
        (length_bias(np.ones(50, dtype=int), varied), STATUS_NO_OUTCOME_VARIATION),
        (
            length_bias(rng.integers(0, 2, 60), np.full((60, 2), 300.0)),
            STATUS_NO_PREDICTOR_VARIATION,
        ),
        (length_bias(judge, lengths), STATUS_FITTED),
    ]
    for r, status in cases:
        assert r.status == status
        assert r.separation_direction == 0
        assert r.disagreement_status == STATUS_NOT_RUN
        assert r.disagreement_separation_direction == 0

    agreeing = length_bias(judge, lengths, human_preferences=judge.copy())
    assert agreeing.disagreement_status == STATUS_NO_OUTCOME_VARIATION


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf], ids=str)
def test_length_bias_refuses_a_length_that_is_not_finite(bad):
    lengths = np.array([[400.0, 380.0], [350.0, 420.0], [500.0, 300.0]])
    lengths[1, 0] = bad
    with pytest.raises(ValueError, match=re.escape(
        f"lengths must be finite, got {bad} in row 1 counting from 0."
    )):
        length_bias([1, 0, 1], lengths)


def test_length_bias_counts_the_rows_that_are_not_finite():
    lengths = np.array([[400.0, 380.0], [np.nan, 420.0], [500.0, np.nan]])
    with pytest.raises(ValueError, match=re.escape(
        "lengths must be finite, got nan in 2 of 3 rows, the first in row 1 "
        "counting from 0."
    )):
        length_bias([1, 0, 1], lengths)


def test_length_bias_refuses_a_nan_length_in_a_frame():
    frame = pd.DataFrame({"a": [400.0, None, 500.0], "b": [380.0, 420.0, 300.0]})
    with pytest.raises(ValueError, match="lengths must be finite, got nan"):
        length_bias([1, 0, 1], frame)


def test_length_bias_refuses_a_negative_length():
    with pytest.raises(ValueError, match=re.escape(
        "lengths must not be negative, got -5.0 in row 2 counting from 0."
    )):
        length_bias([1, 0, 1], [[400, 380], [350, 420], [-5, 300]])


def test_length_bias_accepts_a_zero_length():
    """An empty answer has length zero, and it is a real answer."""
    r = length_bias([1, 0, 1, 0], [[0, 380], [350, 0], [500, 300], [10, 20]])
    assert r.n == 4


def test_length_bias_refuses_lengths_that_are_not_numbers():
    with pytest.raises(ValueError, match=re.escape(
        "lengths must be numbers, got the string 'long' in row 1, column 0, "
        "counting from 0."
    )):
        length_bias([1, 0], [[400, 380], ["long", 420]])


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA], ids=str)
@pytest.mark.parametrize("name", ["preferences", "human_preferences"])
def test_length_bias_refuses_a_missing_pick(name, missing):
    picks = [1, 0, missing, 1]
    lengths = [[400, 380], [350, 420], [500, 300], [10, 20]]
    message = re.escape(
        f"{name} must name a pick for every pair, got a missing value in "
        f"row 2 counting from 0."
    )
    with pytest.raises(ValueError, match=message):
        if name == "preferences":
            length_bias(picks, lengths)
        else:
            length_bias([1, 0, 1, 1], lengths, human_preferences=picks)


def test_length_bias_does_not_mutate_its_inputs():
    rng = np.random.default_rng(88)
    human, judge, lengths = quality_pairs(100, rng, judge_length_weight=0.01)
    frame = pd.DataFrame(lengths, columns=["a", "b"])
    before = (human.copy(), judge.copy(), lengths.copy(), frame.copy())

    length_bias(judge, lengths, human_preferences=human)
    length_bias(judge, frame, human_preferences=human)

    assert np.array_equal(human, before[0])
    assert np.array_equal(judge, before[1])
    assert np.array_equal(lengths, before[2])
    pd.testing.assert_frame_equal(frame, before[3])


@pytest.mark.parametrize("scale", [1e-9, 1e6])
def test_lengths_far_from_characters_fit_the_same_slope(scale):
    """The slope in any unit is the slope in characters divided by the
    scale. statsmodels fits the character-scale data, and the reference is
    scaled from there. At 1e-9 the unscaled Newton steps never met their
    absolute step tolerance and reported "the fit did not converge"."""
    rng = np.random.default_rng(70)
    _, judge, lengths = quality_pairs(400, rng, judge_length_weight=0.004)
    coef, lo, hi, p = statsmodels_logit(lengths[:, 0] - lengths[:, 1], judge)

    r = length_bias(judge, lengths * scale)

    assert r.status == STATUS_FITTED
    assert r.coefficient * scale == pytest.approx(coef, rel=1e-6)
    assert r.ci_low * scale == pytest.approx(lo, rel=1e-6)
    assert r.ci_high * scale == pytest.approx(hi, rel=1e-6)
    assert r.p_value == pytest.approx(p, rel=1e-6)
    assert r.odds_ratio_per_sd == pytest.approx(
        length_bias(judge, lengths).odds_ratio_per_sd, rel=1e-9
    )


def test_lengths_near_a_billion_fit_the_same_slope():
    """Answers around 1e9 characters long, so the differences sit on top of
    a large offset. The slope reads the differences only."""
    rng = np.random.default_rng(70)
    _, judge, lengths = quality_pairs(400, rng, judge_length_weight=0.004)
    coef, lo, hi, p = statsmodels_logit(lengths[:, 0] - lengths[:, 1], judge)

    r = length_bias(judge, lengths + 1e9)

    assert r.coefficient == pytest.approx(coef, rel=1e-6)
    assert r.ci_low == pytest.approx(lo, rel=1e-6)
    assert r.ci_high == pytest.approx(hi, rel=1e-6)


@pytest.mark.parametrize("offset", [2.0**30, 2.0**40])
def test_length_differences_on_a_large_offset_fit_the_same_slope(offset):
    """Answer A is about a billion characters longer every time, so the
    differences themselves sit on a large offset. Whole-number lengths keep
    every difference exact in floating point, and the offset only moves the
    intercept, so the slope, both bounds and the p-value must come out as
    they do without it. Read from 0, the differences lost their gaps to
    rounding. On these pairs the slope was off by 0.3% at 2 ** 30 and by
    14% at 2 ** 40, and the p-value by 176% at 2 ** 40."""
    rng = np.random.default_rng(70)
    _, judge, lengths = quality_pairs(400, rng, judge_length_weight=0.004)
    lengths = np.round(lengths)
    shifted = lengths + [offset, 0.0]
    assert np.array_equal(shifted[:, 0] - shifted[:, 1] - offset,
                          lengths[:, 0] - lengths[:, 1])

    plain = length_bias(judge, lengths)
    r = length_bias(judge, shifted)

    assert plain.status == r.status == STATUS_FITTED
    assert r.coefficient == pytest.approx(plain.coefficient, rel=1e-9)
    assert r.ci_low == pytest.approx(plain.ci_low, rel=1e-9)
    assert r.ci_high == pytest.approx(plain.ci_high, rel=1e-9)
    assert r.p_value == pytest.approx(plain.p_value, rel=1e-9)


# --------------------------------------------------------------------------
# 0.7.0, position_bias and length_bias take a confidence level (AUDIT 14b)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("confidence", [0.80, 0.90, 0.99])
def test_both_length_fits_match_statsmodels_at_each_level(confidence):
    rng = np.random.default_rng(76)
    human, judge, lengths = quality_pairs(500, rng, judge_length_weight=0.01)

    r = length_bias(judge, lengths, human_preferences=human, confidence=confidence)

    coef, lo, hi, p = statsmodels_logit_at(
        lengths[:, 0] - lengths[:, 1], judge, confidence
    )
    assert r.coefficient == pytest.approx(coef, rel=1e-6, abs=1e-10)
    assert r.ci_low == pytest.approx(lo, rel=1e-5, abs=1e-9)
    assert r.ci_high == pytest.approx(hi, rel=1e-5, abs=1e-9)
    assert r.p_value == pytest.approx(p, rel=1e-5, abs=1e-12)

    coef, lo, hi, p = statsmodels_logit_at(
        human_oriented_difference(human, lengths),
        (judge != human).astype(int), confidence,
    )
    assert r.disagreement_coefficient == pytest.approx(coef, rel=1e-6, abs=1e-10)
    assert r.disagreement_ci_low == pytest.approx(lo, rel=1e-5, abs=1e-9)
    assert r.disagreement_ci_high == pytest.approx(hi, rel=1e-5, abs=1e-9)
    assert r.disagreement_p_value == pytest.approx(p, rel=1e-5, abs=1e-12)

    assert r.confidence == confidence
    assert r.summary().count(f"({confidence * 100:.0f}% CI:") == 2


@pytest.mark.parametrize("confidence", [0.90, 0.99])
def test_position_bias_intervals_follow_the_confidence_level(confidence):
    alpha = 1 - confidence
    randomised = position_bias(
        randomised_frame(120, 0.6, np.random.default_rng(64)),
        confidence=confidence,
    )
    lo, hi = proportion_confint(
        randomised.n_a_wins, randomised.n_decisive, alpha=alpha, method="beta"
    )
    assert randomised.ci_low == pytest.approx(lo, abs=1e-12)
    assert randomised.ci_high == pytest.approx(hi, abs=1e-12)
    assert randomised.confidence == confidence
    assert f"({confidence * 100:.0f}% CI:" in randomised.summary()

    both = position_bias(flips_frame(7, 9, 21), confidence=confidence)
    lo, hi = proportion_confint(7, 9, alpha=alpha, method="beta")
    assert both.position_a_ci_low == pytest.approx(lo, abs=1e-12)
    assert both.position_a_ci_high == pytest.approx(hi, abs=1e-12)
    lo, hi = proportion_confint(21, 30, alpha=alpha, method="wilson")
    assert both.ci_low == pytest.approx(lo, abs=1e-12)
    assert both.ci_high == pytest.approx(hi, abs=1e-12)
    assert both.summary().count(f"{confidence * 100:.0f}% CI:") == 2


@pytest.mark.parametrize("confidence", [0.90, 0.99])
def test_the_position_verdict_matches_the_exact_test_at_each_level(confidence):
    """The interval inverts the exact test at any level, so the verdict and
    the p-value agree about a half at 1 - confidence. The p-value is the
    hand-written sum of binomial coefficients."""
    for n in range(1, 26):
        for k in range(n + 1):
            r = position_bias(exact_randomised_frame(k, n), confidence=confidence)
            p = exact_two_sided_p(k, n)
            assert r.p_value == pytest.approx(p, abs=1e-12), (k, n)
            assert r.has_position_effect is (p < 1 - confidence), (k, n)


def test_the_same_judge_clears_a_half_at_95_and_not_at_99():
    """21 of 30, exact p = 0.0428."""
    assert exact_two_sided_p(21, 30) == pytest.approx(0.0428, abs=5e-5)
    frame = exact_randomised_frame(21, 30)

    assert position_bias(frame).has_position_effect
    assert not position_bias(frame, confidence=0.99).has_position_effect
    assert RANDOMISED_INCLUDES_A_HALF in position_bias(
        frame, confidence=0.99
    ).summary()


# --------------------------------------------------------------------------
# 0.7.0, position_bias's seed has no effect (EA-027, AUDIT 14a)
# --------------------------------------------------------------------------

def assert_same_result(one, two):
    """Field by field, so NaN on both sides counts as the same."""
    for field in one.__dataclass_fields__:
        a, b = getattr(one, field), getattr(two, field)
        if isinstance(a, float) and np.isnan(a):
            assert np.isnan(b), field
        else:
            assert a == b, field


def test_position_bias_seed_changes_nothing_in_the_both_orders_design():
    frame = both_orders_frame(60, 0.6, np.random.default_rng(66), first_share=0.8)

    base = position_bias(frame)
    for seed in (1, 12345, 2 ** 31):
        assert_same_result(base, position_bias(frame, seed=seed))


# --------------------------------------------------------------------------
# 0.7.0, missing and malformed ids (EA-012, EA-025)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("missing", [None, np.nan, pd.NA], ids=str)
def test_position_bias_refuses_a_row_with_no_pair_id(missing):
    """The row was dropped by groupby in the both-orders branch and still
    counted in n_judgements."""
    frame = pd.DataFrame(
        [("p1", "x", "y", "x"), ("p1", "y", "x", "x"), (missing, "x", "y", "y")],
        columns=COMPARISON_COLUMNS,
    )
    with pytest.raises(ValueError, match=re.escape(
        "comparisons has no pair_id in 1 of 3 rows, at index 2."
    )):
        position_bias(frame)


def test_position_bias_refuses_rows_with_no_pair_id_in_the_randomised_design():
    frame = pd.DataFrame(
        [(None, "x", "y", "x"), (np.nan, "y", "x", "x"), ("p1", "u", "v", "u")],
        columns=COMPARISON_COLUMNS,
    )
    with pytest.raises(ValueError, match=re.escape(
        "comparisons has no pair_id in 2 of 3 rows, the first at index 0."
    )):
        position_bias(frame)


@pytest.mark.parametrize("column", ["option_a", "option_b"])
def test_position_bias_refuses_a_row_with_a_missing_option(column):
    frame = randomised_frame(10, 0.5, np.random.default_rng(67))
    frame[column] = frame[column].astype(object)
    frame.loc[4, column] = None
    frame.loc[4, "winner"] = None
    with pytest.raises(ValueError, match=re.escape(
        f"comparisons has no {column} in 1 of 10 rows, at index 4."
    )):
        position_bias(frame)


def test_position_bias_reads_an_empty_string_pair_id_as_an_id():
    """Only None, NaN and pd.NA are missing. An empty string is an id like
    any other, the way human_baseline reads its ids."""
    frame = pd.DataFrame(
        [("", "x", "y", "x"), ("", "y", "x", "x")], columns=COMPARISON_COLUMNS
    )
    r = position_bias(frame)
    assert (r.design, r.n_pairs, r.n_pairs_scored) == ("both_orders", 1, 1)


def test_position_bias_leaves_a_repeated_row_out_and_counts_it():
    """A row that appears twice is one pair judged again, or a copied row.
    Neither is a second independent judgement, so the pair counts once and
    the extra row is counted as a repeat. It used to be a sixth judgement."""
    frame = exact_randomised_frame(3, 5)
    doubled = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)

    r = position_bias(doubled)

    assert (r.n_judgements, r.n_decisive, r.n_a_wins) == (5, 5, 3)
    assert r.n_repeats == 1
    assert r.n_pairs == 5


def test_position_bias_refuses_the_word_tie_as_a_winner():
    """A missing winner is a tie in position_bias. The literal word is
    refused, since it names neither output."""
    frame = pd.DataFrame(
        [("p0", "x", "y", "x"), ("p1", "x", "y", "tie")],
        columns=COMPARISON_COLUMNS,
    )
    with pytest.raises(ValueError, match="Leave winner empty to record a tie"):
        position_bias(frame)


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA], ids=str)
def test_judge_validation_refuses_a_missing_slice_label(missing):
    """The item used to land in a slice of its own with no items, noted as
    one item."""
    human = [0, 1, 1, 0, 1, 0]
    judge = [0, 1, 0, 0, 1, 1]
    slices = ["a", "a", missing, "b", "b", "b"]
    with pytest.raises(ValueError, match=re.escape(
        "slices has no label in 1 of 6 positions, at position 2 counting "
        "from 0."
    )):
        judge_validation(human, judge, slices=slices, n_boot=0)


def test_judge_validation_counts_the_missing_slice_labels():
    with pytest.raises(ValueError, match=re.escape(
        "slices has no label in 2 of 4 positions, the first at position 1 "
        "counting from 0."
    )):
        judge_validation([0, 1, 1, 0], [0, 1, 0, 0], slices=["a", None, "b", None])


def test_judge_validation_keeps_an_empty_string_slice_as_a_label():
    human = [0, 1, 1, 0, 1, 0, 1, 1]
    judge = [0, 1, 0, 0, 1, 1, 1, 0]
    slices = ["", "", "", "", "b", "b", "b", "b"]

    r = judge_validation(human, judge, slices=slices, n_boot=0)

    assert sorted(r.by_slice["slice"]) == ["", "b"]
    assert r.by_slice["n_items"].sum() == 8


def test_judge_validation_refuses_slices_that_mix_text_and_numbers():
    """'1' and 1 print the same in the summary, so two slices would read as
    one."""
    with pytest.raises(ValueError, match=re.escape(
        "slices must be all text or all non-text labels, got '1' and 1."
    )):
        judge_validation(
            [0, 1, 1, 0], [0, 1, 0, 0], slices=["1", "1", 1, 1], n_boot=0
        )


def test_judge_validation_refuses_slices_that_mix_booleans_and_numbers():
    """True and 1 are one key in Python, so they would merge without a
    word."""
    with pytest.raises(ValueError, match=re.escape(
        "slices must not mix booleans and numbers, got True and 1."
    )):
        judge_validation(
            [0, 1, 1, 0], [0, 1, 0, 0], slices=[True, True, 1, 1], n_boot=0
        )


def test_judge_validation_without_a_baseline_reads_tie_as_an_ordinary_label():
    """Tie handling belongs to the baseline coding. Without one, labels are
    compared as given, so "Tie" and "tie" are two labels."""
    r = judge_validation(["tie", "a", "b", "a"], ["Tie", "a", "b", "a"], n_boot=0)
    assert r.accuracy == pytest.approx(0.75)
    assert r.n_dropped_ties == 0


# --------------------------------------------------------------------------
# 0.7.0, nominal labels are compared as given (EA-003)
# --------------------------------------------------------------------------

def test_nominal_labels_one_and_zero_one_stay_distinct():
    """"1" and "01" are two labels at the nominal level. They used to be
    read as the number 1, so this judge, which disagrees on half the items,
    came out with no alpha at all."""
    human = ["1", "01", "1", "01", "1", "01", "1", "1"]
    judge = ["1", "01", "01", "1", "1", "01", "1", "01"]
    code = {"1": 0.0, "01": 1.0}
    expected = kref.alpha(
        reliability_data=np.vstack(
            [[code[v] for v in human], [code[v] for v in judge]]
        ),
        level_of_measurement="nominal",
    )

    r = judge_validation(human, judge, n_boot=0)

    assert np.isfinite(r.agreement)
    assert r.agreement == pytest.approx(expected, abs=1e-12)
    assert r.accuracy == pytest.approx(5 / 8)


def test_nominal_slices_keep_one_and_zero_one_apart():
    human = ["1", "01", "1", "01"] * 3
    judge = ["1", "01", "01", "01"] * 3
    slices = ["s"] * 12

    r = judge_validation(human, judge, slices=slices, n_boot=0)

    row = r.by_slice.iloc[0]
    assert np.isfinite(row["agreement"])
    assert row["agreement"] == pytest.approx(r.agreement, abs=1e-12)


def test_nominal_numbers_equal_in_value_are_one_category():
    human = [1, 2, 1, 2, 3, 3]
    judge = [1.0, 2.0, 2.0, 2.0, 3.0, 3.0]
    expected = kref.alpha(
        reliability_data=np.vstack([human, judge]).astype(float),
        level_of_measurement="nominal",
    )

    r = judge_validation(human, judge, n_boot=0)

    assert r.agreement == pytest.approx(expected, abs=1e-12)
    assert r.accuracy == pytest.approx(5 / 6)


def test_nominal_text_and_numbers_are_refused():
    """"1" from one side and 1 from the other cannot be matched up without
    guessing, so the call is refused."""
    with pytest.raises(ValueError):
        judge_validation(["1", "2", "1", "2"], [1, 2, 2, 2], n_boot=0)


@pytest.mark.parametrize("level", ["ordinal", "interval"])
def test_accuracy_reads_labels_the_way_alpha_does(level):
    """At ordinal and interval levels the labels are read as numbers, so
    "01" and "1" are the same rating. Accuracy compared the raw strings and
    called them a mismatch beside an alpha of one."""
    human = ["1", "2", "3", "1", "2", "3"]
    judge = ["01", "2", "3", "1", "02", "3"]

    r = judge_validation(human, judge, level=level, n_boot=0)

    assert r.agreement == pytest.approx(1.0)
    assert r.accuracy == pytest.approx(1.0)


# --------------------------------------------------------------------------
# 0.7.0, n_boot is checked (EA-026)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("bad, message", [
    (-1, "n_boot must be 0 for no interval or a positive whole number, got -1"),
    (2.5, "n_boot must be a whole number, got 2.5"),
    (True, "n_boot must be a whole number, got True"),
])
def test_judge_validation_refuses_a_bad_n_boot(bad, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        judge_validation([0, 1, 1, 0], [0, 1, 0, 0], n_boot=bad)


def test_judge_validation_still_takes_zero_resamples():
    r = judge_validation([0, 1, 1, 0], [0, 1, 0, 0], n_boot=0)
    assert not r.has_interval
    assert r.n_boot == 0


# --------------------------------------------------------------------------
# 0.7.0, returned frames share nothing with the caller (EA-029)
# --------------------------------------------------------------------------

def test_by_slice_is_a_fresh_frame_that_shares_nothing_with_the_input():
    """The dataclass is frozen at the top level only. by_slice is a pandas
    frame and stays editable, so each call builds its own, and nothing in it
    points back at the caller's arrays."""
    rng = np.random.default_rng(89)
    human, judge, slices = sliced_data(
        [("easy", 60, 0.1), ("hard", 60, 0.4)], rng
    )
    labels = slices.copy()

    one = judge_validation(human, judge, slices=slices, n_boot=50, seed=1)
    two = judge_validation(human, judge, slices=slices, n_boot=50, seed=1)
    assert one.by_slice is not two.by_slice

    one.by_slice.loc[0, "agreement"] = 99.0
    assert two.by_slice.loc[0, "agreement"] != 99.0

    slices[:] = "renamed"
    assert set(two.by_slice["slice"]) == set(labels)

    with pytest.raises(dataclasses.FrozenInstanceError):
        two.by_slice = pd.DataFrame()


def test_judge_validation_leaves_a_series_input_alone():
    human = pd.Series([1, 0, 1, 0] * 10, index=range(100, 140))
    judge = pd.Series([1, 1, 1, 0] * 10, index=range(100, 140))
    slices = pd.Series(["a", "b"] * 20, index=range(100, 140))
    before = (human.copy(), judge.copy(), slices.copy())

    judge_validation(human, judge, slices=slices, n_boot=20, seed=1)

    pd.testing.assert_series_equal(human, before[0])
    pd.testing.assert_series_equal(judge, before[1])
    pd.testing.assert_series_equal(slices, before[2])


# --------------------------------------------------------------------------
# 0.7.0 wave 2. The shared item bootstrap withholds a one-point interval
#
# judge_validation resamples items through the same bootstrap as
# rater_agreement. When every item carries the same two labels, whichever
# side gave which, every resample is the same data and the interval is one
# point. It printed as "CI: -0.917 to -0.917" and the band sentence placed
# that point below the conventional floor as if it were measured.
# --------------------------------------------------------------------------

JUDGE_NO_SPREAD = (
    "There is no interval on that alpha. Every item carries the same two "
    "labels, whichever side gave which, so every resample is the same data "
    "and there is no spread to measure."
)


@pytest.mark.parametrize("level", LEVELS)
def test_judge_interval_is_withheld_when_every_item_carries_the_same_labels(level):
    human = [1, 3] * 6
    judge = [3, 1] * 6
    expected = slow_alpha(to_long(np.array([human, judge], dtype=float)), level)
    r = judge_validation(human, judge, level=level, n_boot=400, seed=1)
    assert r.agreement == pytest.approx(expected, abs=1e-12)
    assert np.isnan(r.ci_low) and np.isnan(r.ci_high)
    assert not r.has_interval
    assert r.identical_items is True
    assert (r.n_boot, r.n_boot_usable) == (400, 0)
    text = r.summary()
    assert JUDGE_NO_SPREAD in text
    assert "CI" not in text
    assert "left it undefined" not in text


def test_judge_interval_is_drawn_once_one_item_differs():
    """Guard. One item with other labels makes the resamples differ."""
    human = [1, 3] * 6 + [1]
    judge = [3, 1] * 6 + [1]
    r = judge_validation(human, judge, n_boot=400, seed=1)
    assert r.identical_items is False
    assert r.has_interval
    assert r.ci_low < r.ci_high
    assert JUDGE_NO_SPREAD not in r.summary()


def test_a_slice_where_every_item_carries_the_same_labels_has_no_interval():
    """The slice table goes through the same bootstrap, so a slice whose
    items all carry the same labels gets NaN bounds, and the other slice
    keeps its interval."""
    rng = np.random.default_rng(8)
    varied_h = list(rng.choice([1, 2, 3], size=20))
    varied_j = list(rng.choice([1, 2, 3], size=20))
    human = [1, 3] * 6 + varied_h
    judge = [3, 1] * 6 + varied_j
    slices = ["same"] * 12 + ["varied"] * 20
    r = judge_validation(human, judge, slices=slices, n_boot=300, seed=2)
    table = r.by_slice.set_index("slice")
    same = table.loc["same"]
    expected = slow_alpha(to_long(np.array([[1, 3] * 6, [3, 1] * 6], dtype=float)), "nominal")
    assert same["agreement"] == pytest.approx(expected, abs=1e-12)
    assert np.isnan(same["ci_low"]) and np.isnan(same["ci_high"])
    varied = table.loc["varied"]
    assert varied["ci_low"] < varied["ci_high"]


def test_a_judge_result_built_without_the_new_field_reads_as_before():
    """identical_items was added in 0.7.0 at the end with a default of
    False, so a result built by hand keeps its old head."""
    r = JudgeValidation(
        agreement=0.4,
        ci_low=float("nan"),
        ci_high=float("nan"),
        accuracy=0.7,
        n_items=10,
        n_dropped=0,
        level="nominal",
        by_slice=pd.DataFrame(),
        n_boot=100,
        n_boot_usable=50,
    )
    assert r.identical_items is False
    text = r.summary()
    assert "50 of 100 resamples left it undefined" in text
    assert JUDGE_NO_SPREAD not in text


@pytest.mark.parametrize("level", ["ordinal", "interval"])
@pytest.mark.parametrize("bad", [np.inf, -np.inf, "inf"], ids=["inf", "minus-inf", "string-inf"])
def test_judge_refuses_non_finite_labels_at_the_ordered_levels(level, bad):
    """judge_validation codes labels through the same path as
    rater_agreement, so the non-finite refusal reaches it too."""
    human = [1.0, 2.0, 3.0, 2.0, 1.0, 3.0]
    judge = [1.0, 2.0, 2.0, bad, 1.0, 3.0]
    with pytest.raises(ValueError) as refused:
        judge_validation(human, judge, level=level, n_boot=50, seed=0)
    assert f"must be finite numbers at level={level!r}" in str(refused.value)


# --------------------------------------------------------------------------
# Wave 3 item 7. A slice whose interval is withheld says why.
#
# A slice whose items all carry the same two labels gets NaN bounds, since
# every resample of it is the same data. Its note was empty, so a reader of
# the table could not tell that case from a slice nobody resampled.
# --------------------------------------------------------------------------

NOTE_SLICE_IDENTICAL = (
    "every item carries the same two labels, whichever side gave which, so "
    "every resample would be the same data and no interval is drawn"
)


def _slices_with_one_identical(n_boot):
    rng = np.random.default_rng(8)
    varied_h = list(rng.choice([1, 2, 3], size=20))
    varied_j = list(rng.choice([1, 2, 3], size=20))
    human = [1, 3] * 6 + varied_h
    judge = [3, 1] * 6 + varied_j
    slices = ["same"] * 12 + ["varied"] * 20
    r = judge_validation(human, judge, slices=slices, n_boot=n_boot, seed=2)
    return r.by_slice.set_index("slice")


def test_a_slice_with_identical_items_says_why_it_has_no_interval():
    table = _slices_with_one_identical(300)
    same = table.loc["same"]
    assert np.isnan(same["ci_low"]) and np.isnan(same["ci_high"])
    assert same["note"] == NOTE_SLICE_IDENTICAL
    assert table.loc["varied", "note"] == ""


def test_the_identical_items_note_does_not_depend_on_the_resample_count():
    """The note describes the slice, as identical_items describes the whole
    result even when no interval was asked for."""
    table = _slices_with_one_identical(0)
    assert table.loc["same", "note"] == NOTE_SLICE_IDENTICAL


def test_the_earlier_slice_notes_still_win():
    """One item is too few whatever else holds, and a slice where both
    sides used one label keeps its own note, though its items are also all
    alike."""
    human = [1, 1, 1, 2, 1, 3, 2]
    judge = [1, 1, 1, 2, 2, 3, 1]
    slices = ["one-label"] * 3 + ["single"] + ["varied"] * 3
    table = judge_validation(
        human, judge, slices=slices, n_boot=50, seed=0
    ).by_slice.set_index("slice")
    assert table.loc["one-label", "note"] == NOTE_SLICE_NO_VARIANCE
    assert table.loc["single", "note"] == NOTE_SLICE_ONE_ITEM
    assert NOTE_SLICE_IDENTICAL not in {NOTE_SLICE_ONE_ITEM,
                                        NOTE_SLICE_NO_VARIANCE}


# --------------------------------------------------------------------------
# Wave 3 item 8. No "No ... model:" form in a length summary.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("judge, lengths, human", [
    ([1], [[10, 5]], None),
    ([1, 0], [[10, 5], [6, 5]], [1, 1]),
    ([1, 0, 1, 0], [[6, 5]] * 4, [1, 0, 0, 0]),
    ([1, 1, 1], [[4, 5], [5, 5], [6, 5]], [1, 1, 1]),
], ids=["one-outcome", "two-pairs", "no-length-variation", "no-disagreement"])
def test_a_missing_length_model_is_said_in_plain_sentences(judge, lengths,
                                                            human):
    r = length_bias(judge, lengths, human_preferences=human)
    text = r.summary()
    assert not re.search(r"No (judge preference|disagreement) model:", text)
    assert "No interval:" not in text
    if np.isnan(r.coefficient):
        assert text.startswith(
            f"No judge preference model was fitted ({r.n} "
        )
        assert r.note[:1].upper() + r.note[1:] + "." in text


def test_a_length_result_built_without_a_note_reads_cleanly():
    """A result built by hand may carry no note. The summary then has no
    empty sentence."""
    r = length_bias([1], [[10, 5]])
    import dataclasses

    text = dataclasses.replace(r, note="").summary()
    assert ". ." not in text
    assert text.startswith(
        "No judge preference model was fitted (1 pair). The judge picked"
    )


# --------------------------------------------------------------------------
# Wave 3 item 10. A label refusal names the side the labels came from.
#
# judge_validation codes its labels through the long frame rater_agreement
# reads, so the non-finite and empty-string refusals named 'rating'. The
# caller passed human and judge.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("level", ["ordinal", "interval"])
@pytest.mark.parametrize("side", ["human", "judge"])
def test_a_non_finite_label_refusal_names_its_side(level, side):
    good = [1.0, 2.0, 3.0, 2.0, 1.0, 3.0]
    bad = [1.0, 2.0, 2.0, np.inf, 1.0, 3.0]
    human, judge = (bad, good) if side == "human" else (good, bad)
    with pytest.raises(ValueError) as refused:
        judge_validation(human, judge, level=level, n_boot=50, seed=0)
    assert str(refused.value) == (
        f"{side} must be finite numbers at level={level!r}, got 1 label "
        f"that reads as infinite or NaN, the first inf (float). An infinite "
        f"or NaN value is not a point on any rating scale. Fix or drop those "
        f"labels. Use None or NaN for a missing label, and it will be left "
        f"out."
    )


@pytest.mark.parametrize("level", ["nominal", "ordinal", "interval"])
@pytest.mark.parametrize("side", ["human", "judge"])
def test_an_empty_string_label_refusal_names_its_side(level, side):
    good = ["1", "2", "3", "2", "1", "3"]
    bad = ["1", "2", "", "2", "", "3"]
    human, judge = (bad, good) if side == "human" else (good, bad)
    with pytest.raises(ValueError) as refused:
        judge_validation(human, judge, level=level, n_boot=50, seed=0)
    assert str(refused.value) == (
        f"{side} must not be an empty string, got '' in 2 labels. Use None "
        f"or NaN for a missing label, and it will be left out."
    )


def test_labels_that_mix_across_the_two_sides_name_both():
    """Each side alone is fine. Together they mix text and numbers, which
    nominal labels cannot settle without guessing."""
    with pytest.raises(ValueError) as refused:
        judge_validation(["a", "b"] * 5, [1, 2] * 5, n_boot=50, seed=0)
    assert str(refused.value).startswith(
        "human and judge must not mix strings with other values at "
        "level='nominal', got 'a' (str) and 1 (int)."
    )


def test_rater_agreement_still_names_the_rating_column():
    """Guard. The shared coder keeps its rater_agreement wording."""
    from evalaudit import rater_agreement

    df = pd.DataFrame({
        "item_id": [0, 0, 1, 1, 2, 2],
        "rater_id": ["a", "b"] * 3,
        "rating": [1.0, 2.0, np.inf, 1.0, 2.0, 2.0],
    })
    with pytest.raises(ValueError) as refused:
        rater_agreement(df, level="interval", seed=0)
    assert str(refused.value).startswith(
        "rating must be finite numbers at level='interval', got 1 rating "
        "that reads as infinite or NaN"
    )
    assert str(refused.value).endswith(
        "Fix or drop those rows. Use None or NaN for a missing rating, and "
        "it will be left out."
    )


# --------------------------------------------------------------------------
# Wave 3 item 5. A judge interval with no width says so.
#
# A judge that matches the humans on every item gives every resample alpha
# 1.000, so the interval is 1.000 to 1.000. The summary used to read that
# as the whole interval sitting above 0.800.
# --------------------------------------------------------------------------

def test_a_judge_that_matches_every_label_says_its_interval_has_no_width():
    labels = [1, 2, 3, 1, 2, 3, 1, 2, 3, 2]
    r = judge_validation(labels, labels, n_boot=300, seed=0)
    assert (r.ci_low, r.ci_high) == (1.0, 1.0)
    assert r.n_boot_usable == r.n_boot
    assert r.summary() == (
        "Judge and human agree at alpha 1.000 (95% CI: 1.000 to 1.000, "
        "nominal, 10 items). Plain accuracy is 100.0%. Every resample gave "
        "alpha 1.000, so the interval has no width and does not measure "
        "sampling error. A perfect record on 10 items is still consistent "
        "with some disagreement on items like these. The point estimate "
        "sits above 0.800, the conventional bar for treating coded data as "
        "reliable. This interval cannot show how far below 1.000 agreement "
        "could fall on more items. These lines were set for human coders, "
        "and how closely a judge has to agree depends on the decision it is "
        "used for. Calling judge_validation with a human_baseline measures "
        "the judge against a second human instead."
    )


def test_a_hand_built_judge_interval_with_no_width_below_one_says_so():
    r = JudgeValidation(
        agreement=0.5, ci_low=0.4, ci_high=0.4, accuracy=0.7, n_items=30,
        n_dropped=0, level="nominal", by_slice=pd.DataFrame(),
        n_boot=200, n_boot_usable=200,
    )
    text = r.summary()
    assert (
        "The interval has no width, because the resamples at both of its "
        "ends gave alpha 0.400. An interval with no width does not measure "
        "sampling error. The whole interval sits below 0.667"
    ) in text
    assert "perfect record" not in text


# --------------------------------------------------------------------------
# 0.7.0 wave 3b, E2E-08. A judge and humans with no label in common.
#
# The humans write '1' and '0' and the judge writes '01' and '00'. At the
# nominal level labels are compared as given, so those are four labels,
# plain accuracy is 0.0% and alpha is negative. That is an encoding
# signal, and the summary says so before anything is read as disagreement
# over the rubric.
# --------------------------------------------------------------------------

JUDGE_NO_LABEL_IN_COMMON = (
    "The judge and the humans used no label in common, so no item could "
    "match. That usually means the two sides wrote the same grade in "
    "different ways, such as '1' and '01'. Check how each side wrote the "
    "labels before reading this as disagreement over the rubric."
)


def test_a_judge_with_no_label_in_common_is_pointed_at_the_encoding():
    r = judge_validation(["1", "0"] * 30, ["01", "00"] * 30, seed=0)
    assert r.n_shared_labels == 0
    assert r.accuracy == 0.0
    assert r.summary() == (
        "Judge and human agree at alpha -0.322 (95% CI: -0.363 to -0.322, "
        "nominal, 60 items). Plain accuracy is 0.0%. "
        + JUDGE_NO_LABEL_IN_COMMON + " The whole interval sits below 0.667, "
        "the conventional floor for drawing any conclusion from coded data. "
        "These lines were set for human coders, and how closely a judge has "
        "to agree depends on the decision it is used for. Calling "
        "judge_validation with a human_baseline measures the judge against "
        "a second human instead."
    )


def test_no_label_in_common_is_said_with_no_interval_too():
    r = judge_validation(["pass", "fail"] * 10, ["PASS", "FAIL"] * 10, n_boot=0)
    assert r.n_shared_labels == 0
    assert JUDGE_NO_LABEL_IN_COMMON in r.summary()


def test_the_same_spellings_read_as_numbers_are_shared_labels():
    """At the ordinal level '1' and '01' are both 1, so the judge matches
    every label and nothing about encoding is said."""
    r = judge_validation(["1", "0"] * 30, ["01", "00"] * 30, level="ordinal", seed=0)
    assert r.n_shared_labels == 2
    assert "label in common" not in r.summary()


def test_a_judge_that_shares_one_label_gets_no_encoding_sentence():
    human = ["pass", "fail"] * 20
    judge = ["pass", "FAIL"] * 20
    r = judge_validation(human, judge, seed=0)
    assert r.n_shared_labels == 1
    assert "label in common" not in r.summary()


def test_a_hand_built_judge_result_does_not_claim_a_label_count():
    r = JudgeValidation(
        agreement=-0.3, ci_low=-0.4, ci_high=-0.2, accuracy=0.0, n_items=30,
        n_dropped=0, level="nominal", by_slice=pd.DataFrame(),
        n_boot=200, n_boot_usable=200,
    )
    assert r.n_shared_labels is None
    assert "label in common" not in r.summary()


# --------------------------------------------------------------------------
# 0.7.0 wave 3b, E2E-12 (i). Labels passed as one string are refused, the
# way scores refuse one. judge_validation("xyxy", "xyyy") used to read each
# string as four one-character labels and report alpha 0.533 on 4 items.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("human, judge, side, kind", [
    ("xyxy", "xyyy", "human", "str"),
    (["x", "y", "x", "y"], "xyyy", "judge", "str"),
    (b"xy", ["x", "y"], "human", "bytes"),
    (["x", "y"], 7, "judge", "int"),
])
def test_labels_given_as_one_value_are_refused(human, judge, side, kind):
    with pytest.raises(ValueError) as refused:
        judge_validation(human, judge)
    assert str(refused.value) == (
        f"{side} must be one-dimensional, one label per item, got a single "
        f"value of type {kind}. Pass a list or array with one label for each "
        f"item"
    )


def test_labels_in_lists_arrays_and_series_are_still_read():
    human = ["x", "y", "x", "y", "x", "x"]
    judge = ["x", "y", "y", "y", "x", "x"]
    expected = judge_validation(human, judge, seed=1).agreement
    for wrap in (list, tuple, np.array, pd.Series):
        assert judge_validation(wrap(human), wrap(judge), seed=1).agreement == expected


# --------------------------------------------------------------------------
# 0.7.0 wave 5. A NaN of any float width is a missing label (INP-01).
# float32, float16 and longdouble NaN used to be counted as a label. The
# missing item was kept, its code indexed the last category, and alpha came
# out 0.808 on 10 items where float64 gives 0.779 on 9.
# --------------------------------------------------------------------------

NAN_HUMAN = [1, 0, None, 1, 0, 1, 0, 0, 1, 1]
NAN_JUDGE = [1, 0, 0, 1, 0, 1, 0, 1, 1, 1]


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.longdouble])
def test_a_nan_of_any_float_width_sets_the_item_aside(dtype):
    human = np.array(
        [np.nan if v is None else v for v in NAN_HUMAN], dtype=dtype
    )
    r = judge_validation(human, NAN_JUDGE, n_boot=0)
    kept = [k for k, v in enumerate(NAN_HUMAN) if v is not None]
    reference = kref.alpha(
        reliability_data=np.array(
            [[NAN_HUMAN[k] for k in kept], [NAN_JUDGE[k] for k in kept]],
            dtype=float,
        ),
        level_of_measurement="nominal",
    )
    assert (r.n_items, r.n_dropped) == (9, 1)
    assert r.agreement == pytest.approx(reference, abs=1e-12)
    assert r.accuracy == pytest.approx(8 / 9)


def test_a_float32_nan_is_set_aside_inside_each_slice():
    human = np.array(
        [np.nan if v is None else v for v in NAN_HUMAN], dtype=np.float32
    )
    r = judge_validation(
        human, NAN_JUDGE, slices=["a"] * 5 + ["b"] * 5, n_boot=200, seed=0
    )
    row = r.by_slice.set_index("slice").loc["a"]
    # Slice a keeps items 0, 1, 3 and 4, and the judge matches on all four.
    assert row["n_items"] == 4
    assert row["accuracy"] == 1.0
    assert row["agreement"] == pytest.approx(1.0)


def test_a_float32_nan_judge_label_has_no_label_in_the_baseline():
    ids = ["i0", "i1", "i2", "i3"]
    frame = pd.DataFrame(
        [(i, i, r, v) for i, v in zip(ids, ["x", "y", "x", "y"])
         for r in ("r1", "r2")],
        columns=["item_id", "cluster_id", "rater_id", "rating"],
    )
    judge = np.empty(4, dtype=object)
    judge[:] = ["x", "y", np.float32("nan"), "y"]
    r = judge_validation(
        ["x", "y", "x", "y"], judge, item_ids=ids, human_baseline=frame,
        ties="category", n_boot=0,
    )
    assert r.baseline_n_no_judge_label == 1
    assert r.baseline_n_items == 3
    assert (r.n_items, r.n_dropped) == (3, 1)


# --------------------------------------------------------------------------
# 0.7.0 wave 5. Every label argument is one label per item, read one way
# (INP-02, INP-06, INP-12, INP-13). A dict was read as its keys, so two dicts
# that disagree on every item scored alpha 1.0. A one-column frame was read
# as its column name. A set of item ids scrambled the baseline differently
# in each process. A bare string was split into characters for slices, and
# nested slice labels gave a message that contradicted itself.
# --------------------------------------------------------------------------

ONE_LABEL = "must be one-dimensional, one label per item, got"

DISAGREE_HUMAN = {
    "q1": "pass", "q2": "fail", "q3": "pass", "q4": "fail", "q5": "pass",
    "q6": "fail",
}
DISAGREE_JUDGE = {k: ("fail" if v == "pass" else "pass")
                  for k, v in DISAGREE_HUMAN.items()}


@pytest.mark.parametrize("side", ["human", "judge"])
def test_a_mapping_of_labels_is_refused(side):
    args = {"human": DISAGREE_HUMAN, "judge": DISAGREE_JUDGE}
    if side == "judge":
        args["human"] = list(DISAGREE_HUMAN.values())
    with pytest.raises(ValueError) as refused:
        judge_validation(args["human"], args["judge"], n_boot=0)
    assert str(refused.value) == (
        f"{side} {ONE_LABEL} a dict. Python reads a mapping as its keys, which "
        f"are not the labels. Pass the labels in item order, as a list or as "
        f"pd.Series(mapping)"
    )


def test_the_same_labels_as_series_score_the_disagreement():
    """The advice in the refusal works. The true alpha is the hand formula
    for two raters who disagree on all six items with three of each label,
    1 - 11 * 6 / (6 * 6) = -0.833."""
    r = judge_validation(
        pd.Series(DISAGREE_HUMAN), pd.Series(DISAGREE_JUDGE), n_boot=0
    )
    assert r.accuracy == 0.0
    assert r.agreement == pytest.approx(1 - 11 * 6 / 36)


def test_a_one_column_frame_of_labels_is_refused():
    frame = pd.DataFrame({"a": ["pass", "fail"] * 3})
    with pytest.raises(ValueError) as refused:
        judge_validation(frame, ["pass", "fail"] * 3, n_boot=0)
    assert str(refused.value) == (
        f"human {ONE_LABEL} a DataFrame of shape (6, 1). Pass the one column "
        f"that holds the labels, such as df['label']"
    )


SET_REFUSAL = (
    "{side} " + ONE_LABEL + " a {kind}. A set has no order, so it cannot say "
    "which item each label belongs to. Pass a list in item order"
)


@pytest.mark.parametrize("kind", [set, frozenset])
def test_labels_given_as_a_set_are_refused(kind):
    with pytest.raises(ValueError) as refused:
        judge_validation(kind(["a", "b", "c"]), ["a", "b", "c"], n_boot=0)
    assert str(refused.value) == SET_REFUSAL.format(
        side="human", kind=kind.__name__
    )


def test_item_ids_given_as_a_set_are_refused():
    ids = [f"i{k}" for k in range(8)]
    labels = ["A", "B", "A", "A", "B", "B", "A", "B"]
    frame = pd.DataFrame(
        [(i, i, r, v) for i, v in zip(ids, labels) for r in ("r1", "r2")],
        columns=["item_id", "cluster_id", "rater_id", "rating"],
    )
    with pytest.raises(ValueError) as refused:
        judge_validation(
            labels, list(labels), item_ids=set(ids), human_baseline=frame,
            ties="category", n_boot=0,
        )
    assert str(refused.value) == SET_REFUSAL.format(side="item_ids", kind="set")


@pytest.mark.parametrize("slices, message", [
    ("ababababab",
     f"slices {ONE_LABEL} a single value of type str. Pass a list or array "
     f"with one label for each item"),
    (3,
     f"slices {ONE_LABEL} a single value of type int. Pass a list or array "
     f"with one label for each item"),
    ([[1], [2]] * 5,
     f"slices {ONE_LABEL} a list of length 1 at position 0. Give each item "
     f"one label"),
    (np.array([["a"]] * 10),
     f"slices {ONE_LABEL} an array of shape (10, 1). Nothing here can tell "
     f"which axis holds the items, so pass one label per item"),
], ids=["string", "int", "nested", "two-dimensional"])
def test_slices_that_are_not_one_label_per_item_are_refused(slices, message):
    human = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1]
    judge = [1, 0, 0, 1, 0, 1, 0, 1, 1, 1]
    with pytest.raises(ValueError) as refused:
        judge_validation(human, judge, slices=slices, n_boot=0)
    assert str(refused.value) == message


def test_tuple_slice_labels_are_one_label_each():
    human = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1]
    judge = [1, 0, 0, 1, 0, 1, 0, 1, 1, 1]
    tuples = [("a", 1), ("b", 2)] * 5
    named = ["a1", "b2"] * 5
    by_tuple = judge_validation(human, judge, slices=tuples, n_boot=0).by_slice
    by_name = judge_validation(human, judge, slices=named, n_boot=0).by_slice
    assert sorted(by_tuple["slice"]) == [("a", 1), ("b", 2)]
    assert by_tuple["agreement"].tolist() == by_name["agreement"].tolist()
    assert by_tuple["n_items"].tolist() == [5, 5]


def test_two_dimensional_labels_are_refused_with_their_shape():
    with pytest.raises(ValueError) as refused:
        judge_validation(np.ones((10, 1)), np.ones((10, 1)), n_boot=0)
    assert str(refused.value) == (
        f"human {ONE_LABEL} an array of shape (10, 1). Nothing here can tell "
        f"which axis holds the items, so pass one label per item"
    )


@pytest.mark.parametrize("level", LEVELS)
def test_generator_labels_are_read_once_and_give_the_list_result(level):
    human = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 2, 3]
    judge = [1, 2, 3, 4, 4, 1, 2, 3, 5, 5, 2, 3]
    from_lists = judge_validation(human, judge, level=level, n_boot=0)
    from_generators = judge_validation(
        (x for x in human), (x for x in judge), level=level, n_boot=0
    )
    assert from_generators.agreement == from_lists.agreement
    assert from_generators.n_items == 12


def test_preferences_given_as_a_string_are_refused():
    with pytest.raises(ValueError) as refused:
        length_bias("ABABAB", [[1, 2]] * 6)
    assert str(refused.value) == (
        f"preferences {ONE_LABEL} a single value of type str. Pass a list or "
        f"array with one label for each item"
    )


def test_two_dimensional_preferences_are_refused():
    with pytest.raises(ValueError) as refused:
        length_bias([[1, 0]] * 6, [[1, 2]] * 6)
    assert str(refused.value) == (
        f"preferences {ONE_LABEL} a list of length 2 at position 0. Give each "
        f"item one label"
    )


def test_human_preferences_given_as_a_dict_are_refused():
    with pytest.raises(ValueError, match=r"^human_preferences must be one-"):
        length_bias([1, 0] * 3, [[1, 2]] * 6, human_preferences={0: 1, 1: 0})


# --------------------------------------------------------------------------
# 0.7.0 wave 5. Booleans are picks in length_bias, whatever holds them
# (INP-11). A numpy or nullable boolean column was refused, with a message
# that listed only 0 and 1 and 'A' and 'B', while a list of Python booleans
# was read as 0 and 1.
# --------------------------------------------------------------------------

LENGTHS_SIX = [[100, 50], [80, 120], [200, 210], [90, 300], [150, 40], [60, 70]]
PICKS_SIX = [True, False, True, False, True, False]


@pytest.mark.parametrize("wrap", [
    list,
    np.array,
    lambda v: pd.Series(v, dtype="boolean"),
    lambda v: pd.Series(v, dtype=bool),
], ids=["python", "numpy", "nullable", "pandas"])
def test_boolean_picks_read_as_one_and_zero_in_every_container(wrap):
    as_ints = length_bias([int(v) for v in PICKS_SIX], LENGTHS_SIX)
    r = length_bias(wrap(PICKS_SIX), LENGTHS_SIX)
    assert r.longer_rate == as_ints.longer_rate
    assert r.status == as_ints.status
    assert r.n == 6


def test_the_preference_refusal_names_booleans():
    with pytest.raises(ValueError) as refused:
        length_bias(["x", "y"] * 3, LENGTHS_SIX)
    assert "True and False" in str(refused.value)


# --------------------------------------------------------------------------
# 0.7.0 wave 5. No item left with a label from both sides is too little
# data, so audit can report it and keep the rest of the report (API-6).
# --------------------------------------------------------------------------

def test_no_item_with_two_labels_is_insufficient_data():
    from evalaudit import InsufficientDataError

    with pytest.raises(InsufficientDataError) as refused:
        judge_validation([None] * 6, [1, 0, 1, 1, 0, 1], n_boot=0)
    assert str(refused.value) == "no item carries a label from both sides"


def test_audit_keeps_its_other_findings_when_no_judge_item_has_two_labels():
    from evalaudit import audit

    scores = {"new": [1, 0, 1, 1, 0, 1, 1, 1] * 5,
              "old": [0, 0, 1, 0, 0, 1, 0, 1] * 5}
    r = audit(
        scores=scores,
        judge={"human": [None] * 6, "judge": [1, 0, 1, 1, 0, 1]},
        config={"seed": 0, "paired": True},
    )
    checks = [f.check for f in r.findings]
    assert "judge" in r.unanswered
    assert "compare" in checks


# --------------------------------------------------------------------------
# 0.7.0 wave 5. Numeric labels with nothing in common get advice that fits
# numbers (DOCS-3). The '1' and '01' example cannot happen when both sides
# wrote numbers, since numbers equal in value are one label.
# --------------------------------------------------------------------------

def test_numeric_labels_with_nothing_shared_point_at_the_scale():
    r = judge_validation(
        [4 + i % 2 for i in range(30)], [1 + i % 2 for i in range(30)], seed=0
    )
    assert r.n_shared_labels == 0
    text = r.summary()
    assert "'01'" not in text
    assert (
        " The judge and the humans used no label in common, so no item could "
        "match. The labels are numbers, so the two sides used different "
        "parts of the scale, such as 1 and 2 against 4 and 5. Check that both "
        "sides used the same scale before reading this as disagreement over "
        "the rubric."
    ) in text


def test_text_labels_with_nothing_shared_still_point_at_the_spelling():
    r = judge_validation(["1", "2"] * 15, ["01", "02"] * 15, seed=0)
    assert r.n_shared_labels == 0
    assert "such as '1' and '01'" in r.summary()


# --------------------------------------------------------------------------
# 0.7.0 wave 5. Interval labels a rounding error apart are one value, and
# interval alpha does not depend on the unit (STATS-03, INP-16).
# --------------------------------------------------------------------------

def test_interval_labels_a_rounding_error_apart_are_one_value():
    human = [0.3] * 40
    judge = [0.1 + 0.2 if i % 13 == 0 else 0.3 for i in range(40)]
    r = judge_validation(human, judge, level="interval", n_boot=0)
    exact = judge_validation(human, [0.3] * 40, level="interval", n_boot=0)
    assert np.isnan(r.agreement) and np.isnan(exact.agreement)
    assert r.accuracy == exact.accuracy == 1.0
    assert r.summary().replace(" ", "") == exact.summary().replace(" ", "")


@pytest.mark.parametrize("scale", [1e-200, 1e-170, 1e150, 1e200])
def test_interval_agreement_does_not_depend_on_the_unit(scale):
    human = np.array([1.0, 2.0, 3.0, 1.0, 3.0, 2.0])
    judge = np.array([1.0, 2.0, 2.0, 1.0, 3.0, 3.0])
    reference = kref.alpha(
        reliability_data=np.vstack([human, judge]),
        level_of_measurement="interval",
    )
    r = judge_validation(human * scale, judge * scale, level="interval",
                         n_boot=0)
    assert r.agreement == pytest.approx(reference, rel=1e-9)


# --------------------------------------------------------------------------
# 0.7.0 wave 5. A summary says when the interval's tails hold fewer than one
# resample each (AUD-C8, INP-07 module side).
# --------------------------------------------------------------------------

THIN_TAILS_10 = (
    " 10 resamples leave fewer than one in each tail of a 95% interval, so "
    "the bounds sit at or near the most extreme resamples drawn and do not "
    "estimate a 95% interval. Use at least 40 resamples, and 1000 or more for "
    "anything you report."
)


def test_a_judge_interval_from_ten_resamples_says_its_tails_are_empty():
    rng = np.random.default_rng(3)
    human, judge = judge_and_human(60, 0.2, rng)
    thin = judge_validation(human, judge, n_boot=10, seed=1)
    enough = judge_validation(human, judge, n_boot=40, seed=1)
    assert thin.has_interval and enough.has_interval
    assert THIN_TAILS_10 in thin.summary()
    assert "fewer than one in each tail" not in enough.summary()


def test_judge_interval_matches_the_jackknife_one_on_a_large_sample():
    """A level check that does not depend on a coverage band (TESTS-1). The
    coverage test passes a 99% and a 90% interval. On 3,000 items the
    bootstrap interval should sit within a quarter of a standard error of
    alpha plus or minus 1.96 jackknife standard errors, with alpha written
    out from its definition in test_agreement.py. A 99% interval is 0.62
    standard errors off and a 90% one 0.32."""
    from scipy import stats as sp_stats
    from tests.test_agreement import two_rater_alpha_jackknife

    rng = np.random.default_rng(467)
    human, judge = judge_and_human(3000, 0.25, rng)
    estimate, se = two_rater_alpha_jackknife(human, judge)
    r = judge_validation(human, judge, n_boot=4000, seed=19)
    z = sp_stats.norm.ppf(0.975)
    assert r.agreement == pytest.approx(estimate, abs=1e-12)
    assert r.ci_low == pytest.approx(estimate - z * se, abs=0.25 * se)
    assert r.ci_high == pytest.approx(estimate + z * se, abs=0.25 * se)


# --------------------------------------------------------------------------
# 0.7.0 wave 5. A position check whose exact test cannot reject at any
# outcome says so, and its status says so (AUD-C7). Five of five judgements
# to position A gives p = 0.0625, so at 95% no outcome of five can clear a
# half, and the summary used to read like a test that ran and found nothing.
# --------------------------------------------------------------------------

def _one_way(n):
    return pd.DataFrame(
        [(i, f"x{i}", f"y{i}", f"x{i}") for i in range(n)],
        columns=["pair_id", "option_a", "option_b", "winner"],
    )


def _smallest_testable(confidence):
    """The fewest judgements at which n of n to one side rejects a half,
    from scipy's exact binomial test."""
    from scipy import stats as sp_stats

    n = 1
    while sp_stats.binomtest(n, n, 0.5).pvalue >= 1 - confidence:
        n += 1
    return n


@pytest.mark.parametrize("confidence", [0.9, 0.95, 0.99])
def test_the_position_check_knows_when_no_outcome_can_reject(confidence):
    need = _smallest_testable(confidence)
    short = position_bias(_one_way(need - 1), confidence=confidence)
    enough = position_bias(_one_way(need), confidence=confidence)
    assert short.status == "too_few_to_test"
    assert enough.status == "tested"
    assert not short.has_position_effect
    assert enough.has_position_effect


def test_five_of_five_says_the_check_could_not_test_position():
    r = position_bias(_one_way(5))
    assert r.status == "too_few_to_test"
    text = r.summary()
    assert (
        " At 5 judgements no outcome can clear 50% at 95%. If every one went "
        "to one position, the exact binomial test would give p=0.0625, and it "
        "needs at least 6 decisive judgements to reject a half. So this check "
        "could not test position. That does not mean the judge ignores "
        "position."
    ) in text
    assert "The interval includes 50%" not in text


def test_the_too_few_sentence_counts_one_judgement_in_the_singular():
    text = position_bias(_one_way(1)).summary()
    assert " At 1 judgement no outcome can clear 50% at 95%." in text


def test_few_flips_in_a_both_orders_study_cannot_test_direction():
    rows = []
    for i in range(10):
        a, b = f"x{i}", f"y{i}"
        if i < 3:
            # Flipped toward whatever was shown first.
            rows += [(i, a, b, a), (i, b, a, b)]
        else:
            rows += [(i, a, b, a), (i, b, a, a)]
    r = position_bias(pd.DataFrame(
        rows, columns=["pair_id", "option_a", "option_b", "winner"]
    ))
    assert r.design == "both_orders"
    assert (r.n_decisive, r.n_a_wins) == (3, 3)
    assert r.status == "too_few_to_test"
    assert (
        " At 3 flips no outcome can clear 50% at 95%. If every flip went to "
        "one position, the exact binomial test would give p=0.2500, and it "
        "needs at least 6 flips to reject a half. So this check could not "
        "test the direction of the flips. That does not mean the judge is "
        "free of position bias."
    ) in r.summary()


def test_position_statuses_for_nothing_scored_and_no_flips():
    ties = _one_way(4).assign(winner=None)
    assert position_bias(ties).status == "nothing_scored"
    rows = [(i, f"x{i}", f"y{i}", f"x{i}") for i in range(4)]
    rows += [(i, f"y{i}", f"x{i}", f"x{i}") for i in range(4)]
    steady = position_bias(pd.DataFrame(
        rows, columns=["pair_id", "option_a", "option_b", "winner"]
    ))
    assert steady.design == "both_orders"
    assert steady.status == "no_flips"


def test_a_hand_built_position_result_works_out_its_status():
    r = PositionBias(
        design="randomised", estimate=1.0, ci_low=0.478, ci_high=1.0,
        p_value=0.0625, position_a_rate=1.0, n_a_wins=5, n_decisive=5,
        consistency_rate=float("nan"), n_pairs=5, n_pairs_scored=5,
        n_judgements=5, n_both_orders=0, n_ties=0,
    )
    assert r.status == "too_few_to_test"


# --------------------------------------------------------------------------
# 0.7.0 wave 5. Comparison frames with pandas extension dtypes are read as
# plain values (INP-04). A categorical frame raised a raw TypeError.
# --------------------------------------------------------------------------

POSITION_FRAME = pd.DataFrame({
    "pair_id": [1, 1, 2, 2, 3, 3],
    "option_a": ["x", "y", "p", "q", "s", "t"],
    "option_b": ["y", "x", "q", "p", "t", "s"],
    "winner": ["x", "x", "p", None, "t", "t"],
})


@pytest.mark.parametrize("convert", [
    lambda f: f.astype("category"),
    lambda f: f.convert_dtypes(),
    lambda f: f.astype({"winner": "category"}),
], ids=["category", "convert_dtypes", "winner-only-category"])
def test_position_bias_reads_extension_dtypes_like_objects(convert):
    plain = position_bias(POSITION_FRAME)
    r = position_bias(convert(POSITION_FRAME))
    np.testing.assert_equal(dataclasses.astuple(r), dataclasses.astuple(plain))
    assert r.summary() == plain.summary()


def test_audit_reads_a_categorical_position_frame():
    from evalaudit import audit

    plain = audit(comparisons=POSITION_FRAME, config={"seed": 0})
    r = audit(comparisons=POSITION_FRAME.astype("category"), config={"seed": 0})
    assert [f.title for f in r.findings] == [f.title for f in plain.findings]


# --------------------------------------------------------------------------
# 0.7.0 wave 3b. LengthBias says each fit in plain sentences, with no
# label-colon form. The interval keeps its "95% CI:" form, which every
# result in the package uses.
# --------------------------------------------------------------------------

def _length_results():
    rng = np.random.default_rng(41)
    lengths = rng.integers(100, 900, size=(150, 2)).astype(float)
    lengths[lengths[:, 0] == lengths[:, 1], 1] += 1
    p = 1 / (1 + np.exp(-0.004 * (lengths[:, 0] - lengths[:, 1])))
    judge = (rng.random(150) < p).astype(int)
    human = np.where(rng.random(150) < 0.8, judge, 1 - judge)
    return (
        length_bias(judge, lengths),
        length_bias(judge, lengths, human_preferences=human),
    )


def test_length_summaries_have_no_label_colon_form():
    for r in _length_results():
        assert np.isfinite(r.coefficient)
        text = r.summary().replace("CI: ", "")
        assert ":" not in text, text


def test_the_preference_fit_reads_as_a_sentence():
    without, _ = _length_results()
    step = f"{without.sd_difference:.0f}"
    assert without.summary().startswith(
        f"In the judge preference model, {step} characters of extra length "
        f"multiplies the odds the judge picks that answer by "
    )


def test_the_disagreement_fit_reads_as_a_sentence():
    _, with_humans = _length_results()
    assert np.isfinite(with_humans.disagreement_coefficient)
    step = f"{with_humans.disagreement_sd_difference:.0f}"
    assert (
        f" In the disagreement model, judge-human disagreement is fitted "
        f"against the same length difference, oriented by what the humans "
        f"picked, and {step} characters multiplies the odds the judge breaks "
        f"with them by "
    ) in with_humans.summary()


# --------------------------------------------------------------------------
# 0.7.0. judge_validation and length_bias pair by position, so they refuse
# two pandas objects whose indexes hold a shared label at different
# positions, with the check compare_paired uses (INP-05, DOCS-1). Paired by
# position, a judge that matched the humans on every item scored alpha
# 0.042 once its Series was sorted by id.
# --------------------------------------------------------------------------

def _labelled_items():
    ids = [f"q{i}" for i in range(12)]
    labels = ["pass", "pass", "fail", "pass", "fail", "fail", "pass", "fail",
              "pass", "pass", "fail", "fail"]
    return pd.Series(labels, index=ids)


def test_judge_validation_refuses_labels_in_another_order():
    human = _labelled_items()
    judge = human.sort_index()
    assert list(judge.index) != list(human.index)
    with pytest.raises(ValueError) as refused:
        judge_validation(human, judge, n_boot=200, seed=0)
    message = str(refused.value)
    assert message.startswith(
        "human and judge must list the items in the same order, got two "
        "pandas Series whose indexes hold the same labels in a different "
        "order."
    )
    assert "judge.reindex(human.index)" in message
    aligned = judge_validation(human, judge.reindex(human.index), n_boot=200, seed=0)
    # Every label matches, so alpha is 1, as the krippendorff package says.
    reference = kref.alpha(
        reliability_data=[[0 if v == "fail" else 1 for v in human]] * 2,
        level_of_measurement="nominal",
    )
    assert aligned.agreement == pytest.approx(reference) == pytest.approx(1.0)


def test_judge_validation_refuses_slices_in_another_order():
    human = _labelled_items()
    slices = pd.Series(["easy", "hard"] * 6, index=human.index).sort_index()
    with pytest.raises(ValueError, match="human and slices must list the items"):
        judge_validation(human, human.copy(), slices=slices, n_boot=0)


def test_judge_validation_pairs_a_nullable_index_with_a_numpy_one():
    human = pd.Series([1, 0, 1, 1, 0, 1, 0, 0],
                      index=pd.Index(range(8), dtype="Int64"))
    judge = pd.Series([1, 0, 1, 0, 0, 1, 0, 1], index=pd.Index(range(8)))
    r = judge_validation(human, judge, n_boot=0)
    assert r.agreement == judge_validation(list(human), list(judge), n_boot=0).agreement


def _length_pairs():
    ids = [f"p{i}" for i in range(12)]
    prefs = pd.Series([1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1], index=ids)
    lengths = pd.DataFrame(
        {"a": np.arange(12) + 10, "b": np.full(12, 15)}, index=ids
    )
    return prefs, lengths


def test_length_bias_refuses_human_preferences_in_another_order():
    """Paired by position the same choices read as 6 disagreements."""
    prefs, lengths = _length_pairs()
    with pytest.raises(ValueError, match=(
        "preferences and human_preferences must list the items in the same "
        "order"
    )):
        length_bias(prefs, lengths.to_numpy(), human_preferences=prefs.sort_index())
    aligned = length_bias(prefs, lengths.to_numpy(), human_preferences=prefs)
    assert aligned.n_disagreements == 0


def test_length_bias_refuses_a_length_frame_in_another_order():
    prefs, lengths = _length_pairs()
    with pytest.raises(ValueError) as refused:
        length_bias(prefs, lengths.sort_index())
    message = str(refused.value)
    assert message.startswith(
        "preferences and lengths must list the items in the same order, got "
        "a pandas Series and a pandas DataFrame whose indexes"
    )
    assert (
        length_bias(prefs, lengths).summary()
        == length_bias(prefs, lengths.to_numpy()).summary()
    )


# --------------------------------------------------------------------------
# 0.7.0 wave 6. A judge alpha no resample can move sits where it sits
#
# A judge that inverts every label on 40 items carries the same two labels
# on each, so no interval is drawn. The summary said the data could not
# show that the judge clears the lines, and that this "does not mean it
# falls short of them", beside an accuracy of 0.0%. A value that cannot
# move and sits below a line sits below it, which is how audit reads it.
# --------------------------------------------------------------------------

JUDGE_LINES_TAIL = (
    " These lines were set for human coders, and how closely a judge has to "
    "agree depends on the decision it is used for. Calling judge_validation "
    "with a human_baseline measures the judge against a second human instead."
)
JUDGE_FIXED_BELOW_THE_FLOOR = (
    " The alpha itself sits below 0.667, the conventional floor for drawing "
    "any conclusion from coded data."
)


def _inverted(n=40):
    human = [i % 2 for i in range(n)]
    return human, [1 - h for h in human]


def test_a_judge_that_inverts_every_label_sits_below_the_floor():
    human, judge = _inverted()
    r = judge_validation(human, judge, n_boot=200, seed=0)
    # Every item holds one 0 and one 1, so observed disagreement is 1, and
    # pooled the 80 labels are half zeros. Alpha is 1 - 79 / 40.
    assert r.agreement == pytest.approx(1 - 79 / 40, abs=1e-12)
    assert r.agreement == pytest.approx(
        slow_alpha(to_long(np.array([human, judge], dtype=float)), "nominal"),
        abs=1e-12,
    )
    assert r.accuracy == 0.0
    assert r.identical_items is True
    assert r.summary() == (
        "Judge and human agree at alpha -0.975 (nominal, 40 items). "
        + JUDGE_NO_SPREAD + " Plain accuracy is 0.0%."
        + JUDGE_FIXED_BELOW_THE_FLOOR + JUDGE_LINES_TAIL
    )
    assert "does not mean it falls short" not in r.summary()


def test_with_no_interval_computed_the_judge_summary_says_why_alpha_cannot_move():
    human, judge = _inverted()
    r = judge_validation(human, judge, n_boot=0)
    assert r.identical_items is True
    assert r.summary() == (
        "Judge and human agree at alpha -0.975 (nominal, 40 items). No "
        "interval was computed, so nothing here is placed against sampling "
        "error. Plain accuracy is 0.0%. Every item carries the same two "
        "labels, whichever side gave which, so every resample would be the "
        "same data." + JUDGE_FIXED_BELOW_THE_FLOOR + JUDGE_LINES_TAIL
    )


@pytest.mark.parametrize("level", LEVELS)
def test_identical_judge_items_never_say_they_may_not_fall_short(level):
    r = judge_validation([1, 3] * 6, [3, 1] * 6, level=level, n_boot=100,
                         seed=1)
    assert r.identical_items is True
    assert r.agreement < 0.667
    assert "does not mean it falls short" not in r.summary()
    assert JUDGE_FIXED_BELOW_THE_FLOOR + JUDGE_LINES_TAIL in r.summary()


def _built_identical_judge(agreement):
    """By hand. judge_validation never returns identical items with an
    alpha at or above 0.667, since such items give a negative alpha."""
    return JudgeValidation(
        agreement=agreement,
        ci_low=float("nan"),
        ci_high=float("nan"),
        accuracy=0.85,
        n_items=10,
        n_dropped=0,
        level="nominal",
        by_slice=pd.DataFrame(),
        n_boot=1000,
        n_boot_usable=0,
        identical_items=True,
    )


def test_a_judge_alpha_that_cannot_move_between_the_lines_sits_below_the_bar():
    assert _built_identical_judge(0.7).summary() == (
        "Judge and human agree at alpha 0.700 (nominal, 10 items). "
        + JUDGE_NO_SPREAD + " Plain accuracy is 85.0%. The alpha itself sits "
        "below 0.800, the conventional bar for treating coded data as "
        "reliable. With no spread to measure, the data cannot show that the "
        "judge's agreement with the humans clears 0.667." + JUDGE_LINES_TAIL
    )


def test_a_judge_alpha_that_cannot_move_above_the_bar_shows_nothing_cleared():
    assert _built_identical_judge(0.9).summary().endswith(
        " Without an interval there is nothing to place the judge's "
        "agreement with the humans against the conventional lines at 0.667 "
        "and 0.800, so the data cannot show that it clears either. That does "
        "not mean it falls short of them." + JUDGE_LINES_TAIL
    )


# --------------------------------------------------------------------------
# 0.7.0. A required column given twice is refused, and messages print plain
# values (INP-10, INP-19)
#
# A second 'winner' column in position_bias raised "AttributeError:
# 'DataFrame' object has no attribute 'dtype'". Ids and labels read out of
# a frame are numpy scalars, and the messages printed them as numpy reprs,
# such as "pair np.int64(0) names 'b'".
# --------------------------------------------------------------------------

def _three_judgements():
    return pd.DataFrame({
        "pair_id": ["p1", "p2", "p3"],
        "option_a": ["x", "y", "x"],
        "option_b": ["y", "x", "y"],
        "winner": ["x", "x", "y"],
    })


@pytest.mark.parametrize("column", ["pair_id", "winner"])
def test_position_bias_refuses_a_required_column_given_twice(column):
    frame = _three_judgements()
    frame.insert(4, "extra", frame[column])
    frame.columns = [*frame.columns[:4], column]
    with pytest.raises(ValueError) as refused:
        position_bias(frame)
    assert str(refused.value) == (
        f"comparisons has 2 columns named {column!r}. Each required column "
        f"must appear once, since nothing here can tell which copy to read. "
        f"Drop or rename the extra one"
    )


def _numeric_baseline():
    """Two items, raters 7 and 8. Rater 8 rates item 1 twice."""
    return pd.DataFrame({
        "item_id": [0, 0, 1, 1, 1],
        "cluster_id": [0, 0, 1, 1, 1],
        "rater_id": [7, 8, 7, 8, 8],
        "rating": [1, 0, 1, 1, 0],
    })


def test_judge_validation_refuses_a_baseline_column_given_twice():
    frame = _numeric_baseline().iloc[:4]
    frame.insert(4, "extra", frame["rating"])
    frame.columns = [*frame.columns[:4], "rating"]
    with pytest.raises(ValueError) as refused:
        judge_validation([1, 0], [1, 1], item_ids=[0, 1],
                         human_baseline=frame, ties="drop", n_boot=0)
    assert str(refused.value) == (
        "human_baseline has 2 columns named 'rating'. Each required column "
        "must appear once, since nothing here can tell which copy to read. "
        "Drop or rename the extra one"
    )


def test_a_baseline_rater_named_twice_prints_plain_ids():
    with pytest.raises(ValueError) as refused:
        judge_validation([1, 0], [1, 1], item_ids=[0, 1],
                         human_baseline=_numeric_baseline(), ties="drop",
                         n_boot=0)
    assert str(refused.value) == (
        "human_baseline has duplicate rater/item pairs, starting with item 1 "
        "rated twice by 8. Two rows for one rater on one item count that "
        "rater twice. Keep one row per rater and item."
    )


def test_a_winner_not_on_offer_prints_plain_values():
    frame = pd.DataFrame({
        "pair_id": np.array([0, 1]),
        "option_a": pd.Series([np.str_("B"), np.str_("A")], dtype=object),
        "option_b": pd.Series([np.str_("C"), np.str_("B")], dtype=object),
        "winner": pd.Series([np.str_("b"), np.str_("A")], dtype=object),
    })
    with pytest.raises(ValueError) as refused:
        position_bias(frame)
    assert str(refused.value) == (
        "comparisons has a winner that was not on offer: pair 0 names 'b', "
        "which is neither 'B' nor 'C'. Leave winner empty to record a tie."
    )


def test_an_output_against_itself_prints_a_plain_pair_id():
    frame = pd.DataFrame({
        "pair_id": np.array([5, 6]),
        "option_a": ["x", "y"],
        "option_b": ["x", "x"],
        "winner": ["x", "x"],
    })
    with pytest.raises(ValueError) as refused:
        position_bias(frame)
    assert str(refused.value).startswith(
        "comparisons pits an output against itself on pair 5, where both "
        "sides are the same output."
    )


def test_mixed_slice_labels_print_plain_values():
    human = [1, 0, 1, 0]
    judge = [1, 0, 0, 0]
    with pytest.raises(ValueError) as refused:
        judge_validation(human, judge, n_boot=0, slices=[
            np.str_("a"), np.int64(1), np.str_("a"), np.int64(1),
        ])
    assert str(refused.value) == (
        "slices must be all text or all non-text labels, got 'a' and 1. Give "
        "every slice label as text."
    )


def test_a_length_that_is_not_a_number_prints_a_plain_value():
    lengths = pd.DataFrame({
        "a": pd.Series([np.str_("long"), 5, 6], dtype=object),
        "b": [5, 5, 5],
    })
    with pytest.raises(ValueError) as refused:
        length_bias([1, 0, 1], lengths)
    assert str(refused.value).startswith(
        "lengths must be numbers, got the string 'long' in row 0, column 0, "
        "counting from 0. "
    )


# --------------------------------------------------------------------------
# 0.7.0 wave 7. The order check runs on every pair of pandas inputs that
# pair by position, whatever type the first argument has. With human given
# as a list, judge and slices were never compared. A slices Series in
# another order then hid a slice where the judge missed every item. With
# preferences given as a list, lengths and human_preferences were never
# compared either.
# --------------------------------------------------------------------------

def _two_subjects():
    """The judge matches the humans on every math item and misses every
    code item, so a slice table built in the right order shows a math
    accuracy of 1 and a code accuracy of 0."""
    ids = [f"q{i:02d}" for i in range(40)]
    slices = pd.Series(["math"] * 20 + ["code"] * 20, index=ids)
    human = [1, 0] * 20
    judge = pd.Series(human, index=ids)
    judge.iloc[20:] = 1 - judge.iloc[20:]
    return human, judge, slices


def _first_mismatch(a: pd.Index, b: pd.Index) -> int:
    return next(i for i in range(len(a)) if a[i] != b[i])


def test_judge_and_slices_are_compared_when_human_is_a_list():
    human, judge, slices = _two_subjects()
    aligned = judge_validation(human, judge, slices=slices, n_boot=0)
    table = aligned.by_slice.set_index("slice")
    assert table.loc["math", "accuracy"] == 1.0
    assert table.loc["code", "accuracy"] == 0.0

    shuffled = slices.sample(frac=1, random_state=0)
    first = _first_mismatch(judge.index, shuffled.index)
    with pytest.raises(ValueError) as refused:
        judge_validation(human, judge, slices=shuffled, n_boot=0)
    message = str(refused.value)
    assert message.startswith(
        "judge and slices must list the items in the same order, got two "
        "pandas Series whose indexes hold the same labels in a different "
        "order."
    )
    assert (
        f"The first mismatch is at position {first}, with "
        f"{judge.index[first]!r} in judge and {shuffled.index[first]!r} in "
        f"slices."
    ) in message
    assert "slices.reindex(judge.index)" in message


def test_a_shuffled_judge_beside_slices_in_order_is_refused():
    human, judge, slices = _two_subjects()
    with pytest.raises(ValueError, match=(
        "^judge and slices must list the items in the same order"
    )):
        judge_validation(
            human, judge.sample(frac=1, random_state=0), slices=slices,
            n_boot=0,
        )


def test_human_on_a_default_index_does_not_stop_the_judge_slices_check():
    """A RangeIndex shares no label with the ids, so human pairs with
    either by position, and the other pair is still compared."""
    human, judge, slices = _two_subjects()
    with pytest.raises(ValueError, match="^judge and slices must list"):
        judge_validation(
            pd.Series(human), judge, slices=slices.iloc[::-1], n_boot=0
        )


@pytest.mark.parametrize("plain, shuffled, pair", [
    ("human", "slices", "judge and slices"),
    ("human", "judge", "judge and slices"),
    ("judge", "slices", "human and slices"),
    ("judge", "human", "human and slices"),
    ("slices", "judge", "human and judge"),
    ("slices", "human", "human and judge"),
])
def test_every_pair_of_pandas_label_inputs_is_compared(plain, shuffled, pair):
    human, judge, slices = _two_subjects()
    inputs = {
        "human": pd.Series(human, index=judge.index),
        "judge": judge,
        "slices": slices,
    }
    inputs[plain] = inputs[plain].tolist()
    inputs[shuffled] = inputs[shuffled].iloc[::-1]
    with pytest.raises(ValueError, match=(
        f"^{pair} must list the items in the same order, got two pandas "
        f"Series whose indexes hold the same labels in a different order."
    )):
        judge_validation(
            inputs["human"], inputs["judge"], slices=inputs["slices"],
            n_boot=0,
        )


def test_one_pandas_label_input_beside_lists_pairs_by_position():
    human, judge, slices = _two_subjects()
    shuffled = slices.sample(frac=1, random_state=0)
    as_series = judge_validation(
        human, judge.tolist(), slices=shuffled, n_boot=0
    )
    as_array = judge_validation(
        human, judge.tolist(), slices=shuffled.to_numpy(), n_boot=0
    )
    pd.testing.assert_frame_equal(as_series.by_slice, as_array.by_slice)


def _picks_by_id():
    ids = [f"p{i}" for i in range(12)]
    picks = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1]
    lengths = pd.DataFrame(
        {"a": np.arange(12) + 10, "b": np.full(12, 15)}, index=ids
    )
    humans = pd.Series([1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1], index=ids)
    return picks, lengths, humans


def test_lengths_and_human_preferences_are_compared_when_picks_are_a_list():
    picks, lengths, humans = _picks_by_id()
    aligned = length_bias(picks, lengths, human_preferences=humans)
    assert aligned.n_disagreements == sum(
        p != h for p, h in zip(picks, humans.tolist())
    ) == 4

    reversed_humans = humans.iloc[::-1]
    with pytest.raises(ValueError) as refused:
        length_bias(picks, lengths, human_preferences=reversed_humans)
    message = str(refused.value)
    assert message.startswith(
        "lengths and human_preferences must list the items in the same "
        "order, got a pandas DataFrame and a pandas Series whose indexes "
        "hold the same labels in a different order."
    )
    assert (
        "The first mismatch is at position 0, with 'p0' in lengths and "
        "'p11' in human_preferences."
    ) in message
    assert "human_preferences.reindex(lengths.index)" in message


def test_a_shuffled_length_frame_beside_human_picks_in_order_is_refused():
    picks, lengths, humans = _picks_by_id()
    with pytest.raises(ValueError, match=(
        "^lengths and human_preferences must list the items in the same order"
    )):
        length_bias(picks, lengths.iloc[::-1], human_preferences=humans)


def test_picks_as_a_series_keep_their_own_pair_name():
    picks, lengths, humans = _picks_by_id()
    picks = pd.Series(picks, index=humans.index)
    with pytest.raises(ValueError, match=(
        "^preferences and human_preferences must list the items in the same "
        "order"
    )):
        length_bias(
            picks, lengths.to_numpy(), human_preferences=humans.iloc[::-1]
        )


# The docstrings say how inputs pair, as compare_paired's does, and name
# every pair the order check compares.

@pytest.mark.parametrize("function, pairs", [
    (judge_validation, [
        "human with judge", "human with slices", "judge with slices",
    ]),
    (length_bias, [
        "preferences with lengths", "preferences with human_preferences",
        "lengths with human_preferences",
    ]),
], ids=["judge_validation", "length_bias"])
def test_the_docstring_says_items_pair_by_position(function, pairs):
    text = " ".join(function.__doc__.split())
    assert "pair by position" in text
    assert "A pandas index is never used to align them" in text
    assert "a shared label at different positions" in text
    for pair in pairs:
        assert pair in text


# --------------------------------------------------------------------------
# 0.7.0 wave 7. A label held in a 0-d array is the value it holds, and a
# masked entry of a numpy masked array is a missing label. Both raised
# "TypeError: len() of unsized object". On 0.6.0 a list of 0-d arrays gave
# alpha 0.604, and a masked entry was read as whatever value sat under
# the mask.
# --------------------------------------------------------------------------

H10 = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1]
J10 = [1, 0, 0, 1, 0, 1, 0, 1, 1, 1]


def test_labels_in_zero_dimensional_arrays_read_as_the_values_they_hold():
    r = judge_validation([np.array(v) for v in H10], J10, n_boot=0)
    reference = kref.alpha(
        reliability_data=[H10, J10], level_of_measurement="nominal"
    )
    assert r.agreement == pytest.approx(reference) == pytest.approx(0.604, abs=5e-4)
    assert r.n_items == 10
    assert r.n_dropped == 0
    words = judge_validation(
        [np.array(str(v)) for v in H10], [str(v) for v in J10], n_boot=0
    )
    assert words.agreement == pytest.approx(reference)


@pytest.mark.parametrize("hidden", [0, 1, 7])
def test_a_masked_label_is_set_aside_as_missing(hidden):
    values = list(H10)
    values[2] = hidden
    masked = np.ma.array(values, mask=[0, 0, 1] + [0] * 7)
    r = judge_validation(masked, J10, n_boot=0)
    # The krippendorff package reads NaN as a missing rating.
    reference = kref.alpha(
        reliability_data=[[np.nan if k == 2 else v for k, v in enumerate(H10)],
                          J10],
        level_of_measurement="nominal",
    )
    assert r.n_dropped == 1
    assert r.n_items == 9
    assert r.agreement == pytest.approx(reference)
    with_none = judge_validation(
        [None if k == 2 else v for k, v in enumerate(H10)], J10, n_boot=0
    )
    assert r.agreement == with_none.agreement


def test_a_masked_judge_label_and_a_masked_element_in_a_list_are_missing():
    as_array = judge_validation(
        H10, np.ma.array(J10, mask=[0] * 9 + [1]), n_boot=0
    )
    as_list = judge_validation(H10, J10[:9] + [np.ma.masked], n_boot=0)
    reference = kref.alpha(
        reliability_data=[H10, J10[:9] + [np.nan]],
        level_of_measurement="nominal",
    )
    for r in (as_array, as_list):
        assert r.n_dropped == 1
        assert r.agreement == pytest.approx(reference)


def test_masked_text_labels_are_missing_too():
    human = np.ma.array(np.array(["a", "b", "a", "b"] * 3, dtype=object),
                        mask=[1] + [0] * 11)
    judge = ["a", "b", "a", "a"] * 3
    r = judge_validation(human, judge, n_boot=0)
    assert r.n_dropped == 1
    assert r.n_items == 11


def test_a_masked_array_with_nothing_masked_reads_as_its_data():
    for mask in (False, [0] * 10):
        r = judge_validation(np.ma.array(H10, mask=mask), J10, n_boot=0)
        assert r.agreement == judge_validation(H10, J10, n_boot=0).agreement
        assert r.n_dropped == 0


def test_a_zero_dimensional_array_holding_a_list_is_still_refused_by_name():
    inner = np.empty((), dtype=object)
    inner[()] = [1, 0]
    with pytest.raises(ValueError) as refused:
        judge_validation([inner] + H10[1:], J10, n_boot=0)
    assert str(refused.value) == (
        f"human {ONE_LABEL} a list of length 2 at position 0. Give each item "
        f"one label"
    )


def test_a_one_dimensional_array_inside_the_labels_is_refused_by_name():
    with pytest.raises(ValueError) as refused:
        judge_validation(H10, J10[:3] + [np.array([1, 0])] + J10[4:], n_boot=0)
    assert str(refused.value) == (
        f"judge {ONE_LABEL} an ndarray of length 2 at position 3. Give each "
        f"item one label"
    )


def test_a_masked_slice_label_is_refused_as_missing():
    slices = np.ma.array(["x", "y"] * 5, mask=[0, 0, 0, 1] + [0] * 6)
    with pytest.raises(ValueError) as refused:
        judge_validation(H10, J10, slices=slices, n_boot=0)
    plain = [None if k == 3 else s for k, s in enumerate(["x", "y"] * 5)]
    with pytest.raises(ValueError) as with_none:
        judge_validation(H10, J10, slices=plain, n_boot=0)
    assert str(refused.value) == str(with_none.value)


def test_picks_in_zero_dimensional_arrays_read_as_the_picks_they_hold():
    lengths = [[100, 50], [80, 120], [200, 210], [90, 300], [150, 40],
               [60, 70], [100, 50], [80, 120], [200, 210], [90, 300]]
    plain = length_bias(H10, lengths, human_preferences=J10)
    wrapped = length_bias(
        [np.array(v) for v in H10], lengths,
        human_preferences=[np.array(v) for v in J10],
    )
    assert wrapped.summary() == plain.summary()
    assert wrapped.n_disagreements == sum(
        h != j for h, j in zip(H10, J10)
    ) == 2


def test_a_masked_pick_is_refused_as_missing():
    lengths = [[4, 5], [5, 5], [6, 5], [7, 3]]
    with pytest.raises(ValueError) as refused:
        length_bias(np.ma.array([1, 0, 1, 1], mask=[0, 1, 0, 0]), lengths)
    assert str(refused.value) == (
        "preferences must name a pick for every pair, got a missing value in "
        "row 1 counting from 0. Drop the pairs with no pick from every "
        "argument before calling this."
    )


# --------------------------------------------------------------------------
# 0.7.0 wave 7. A masked length is a missing length. np.asarray dropped the
# mask, so the value under it was fitted. On 30 pairs the odds ratio read
# 0.66 with 5.0 under the mask and 0.10 with 5000.0 there.
# --------------------------------------------------------------------------

def _thirty_pairs():
    rng = np.random.default_rng(1)
    lengths = rng.integers(50, 500, size=(30, 2)).astype(float)
    picks = (rng.random(30) < 0.5).astype(int)
    return picks, lengths


@pytest.mark.parametrize("hidden", [5.0, 5000.0, np.nan])
def test_a_masked_length_is_refused_as_missing(hidden):
    picks, lengths = _thirty_pairs()
    lengths[3, 1] = hidden
    mask = np.zeros(lengths.shape, dtype=bool)
    mask[3, 1] = True
    with pytest.raises(ValueError) as refused:
        length_bias(picks, np.ma.array(lengths, mask=mask))
    assert str(refused.value) == (
        "lengths must be finite, got nan in row 3 counting from 0. Drop each "
        "such pair from every argument, or give its length."
    )


def test_masked_lengths_in_several_rows_are_counted():
    picks, lengths = _thirty_pairs()
    mask = np.zeros(lengths.shape, dtype=bool)
    mask[[4, 9], [0, 1]] = True
    with pytest.raises(ValueError, match=re.escape(
        "lengths must be finite, got nan in 2 of 30 rows, the first in row 4 "
        "counting from 0."
    )):
        length_bias(picks, np.ma.array(lengths, mask=mask))


def test_a_masked_element_in_a_list_of_lengths_is_refused_as_missing():
    with pytest.raises(ValueError, match=re.escape(
        "lengths must be finite, got nan in row 1 counting from 0."
    )):
        length_bias([1, 0, 1], [[4, 5], [np.ma.masked, 5], [6, 5]])


def test_masked_lengths_with_nothing_masked_read_as_their_data():
    picks, lengths = _thirty_pairs()
    plain = length_bias(picks, lengths)
    for mask in (False, np.zeros(lengths.shape, dtype=bool)):
        assert (
            length_bias(picks, np.ma.array(lengths, mask=mask)).summary()
            == plain.summary()
        )


# --------------------------------------------------------------------------
# 0.7.0 wave 7. A bytearray or a memoryview is one value, as bytes is. On
# 0.6.0 each was read as its byte values, so bytearray(b"abca") was the
# four labels 97, 98, 99 and 97.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("kind", [bytes, bytearray, memoryview])
def test_byte_strings_of_every_kind_are_one_value(kind):
    with pytest.raises(ValueError) as refused:
        judge_validation(kind(b"abcabcabca"), list("abdabcabca"), n_boot=0)
    assert str(refused.value) == (
        f"human {ONE_LABEL} a single value of type {kind.__name__}. Pass a "
        f"list or array with one label for each item"
    )
    with pytest.raises(ValueError) as refused:
        length_bias(kind(b"\x01\x00\x01"), [[4, 5], [5, 5], [6, 5]])
    assert str(refused.value).startswith(
        f"preferences {ONE_LABEL} a single value of type {kind.__name__}."
    )


# --------------------------------------------------------------------------
# 0.7.0 wave 7. A missing value inside a MultiIndex label counts as the same
# label on both sides, as a missing label does in a flat index. A reversed
# MultiIndex holding NaN read as two indexes that share some labels, with
# the advice for a partial overlap.
# --------------------------------------------------------------------------

def test_a_reversed_multiindex_holding_nan_holds_the_same_labels():
    index = pd.MultiIndex.from_arrays([[np.nan, 1, 2, 3, 4, 5, 6, 7], [0] * 8])
    human = pd.Series([1, 0, 1, 1, 0, 1, 1, 0], index=index)
    judge = pd.Series([0, 0, 1, 0, 0, 1, 1, 1], index=index[::-1])
    with pytest.raises(ValueError) as refused:
        judge_validation(human, judge, n_boot=0)
    message = str(refused.value)
    assert message.startswith(
        "human and judge must list the items in the same order, got two "
        "pandas Series whose indexes hold the same labels in a different "
        "order."
    )
    assert "judge.reindex(human.index)" in message
    assert "intersection" not in message


def test_a_multiindex_with_nan_in_the_same_places_pairs_as_it_is():
    levels = [[np.nan, 1, 2, 3, 4, 5, 6, 7], ["a", None] * 4]
    human = pd.Series(H10[:8], index=pd.MultiIndex.from_arrays(levels))
    judge = pd.Series(J10[:8], index=pd.MultiIndex.from_arrays(levels))
    r = judge_validation(human, judge, n_boot=0)
    assert r.agreement == judge_validation(H10[:8], J10[:8], n_boot=0).agreement


# --------------------------------------------------------------------------
# 0.7.0. item_ids pairs by position with human, judge and slices, so the
# order check compares it with each of them. An item_ids Series taken from
# a copy of the frame in another order paired each judge label with the
# human ratings of some other item. On 60 items the judge-human alpha read
# 0.319 where the items lined up give 0.751, and the verdict said the judge
# agrees with a human less than a second human does.
# --------------------------------------------------------------------------

def _sixty_with_a_baseline():
    """Two human raters and a judge on 60 items, each right about 90% of
    the time. The frame is indexed by item id and keeps the id as a column.
    The baseline holds both humans' ratings, one row each."""
    rng = np.random.default_rng(5)
    n = 60
    ids = [f"q{i:02d}" for i in range(n)]
    truth = rng.integers(0, 2, n)
    first = np.where(rng.random(n) < 0.9, truth, 1 - truth)
    second = np.where(rng.random(n) < 0.9, truth, 1 - truth)
    judge = np.where(rng.random(n) < 0.9, truth, 1 - truth)
    baseline = pd.DataFrame({
        "item_id": np.repeat(ids, 2),
        "cluster_id": np.repeat(ids, 2),
        "rater_id": np.tile(["r1", "r2"], n),
        "rating": np.column_stack([first, second]).ravel(),
    })
    frame = pd.DataFrame(
        {"item_id": ids, "human": first, "judge": judge}
    ).set_index("item_id", drop=False)
    return frame, baseline, second


def _with_baseline(human, judge, item_ids, baseline, **kwargs):
    return judge_validation(
        human, judge, item_ids=item_ids, human_baseline=baseline,
        ties="category", seed=0, **kwargs,
    )


def test_item_ids_in_the_order_of_the_labels_give_the_baseline_alphas():
    frame, baseline, second = _sixty_with_a_baseline()
    r = _with_baseline(
        frame["human"], frame["judge"], frame["item_id"], baseline
    )
    # Judge-human pairs every human rating with the judge's label on the
    # same item, and human-human pairs the two raters.
    judge_per_rating = np.repeat(frame["judge"].to_numpy(), 2)
    judge_human = kref.alpha(
        reliability_data=[baseline["rating"].to_numpy(), judge_per_rating],
        level_of_measurement="nominal",
    )
    human_human = kref.alpha(
        reliability_data=[frame["human"].to_numpy(), second],
        level_of_measurement="nominal",
    )
    assert r.baseline_judge_human == pytest.approx(judge_human)
    assert judge_human == pytest.approx(0.751, abs=5e-4)
    assert r.baseline_human_human == pytest.approx(human_human)
    assert human_human == pytest.approx(0.702, abs=5e-4)
    # A list, or a Series whose index shares no label with the others,
    # pairs by position and gives the same result.
    for item_ids in (
        frame["item_id"].tolist(), frame["item_id"].reset_index(drop=True),
    ):
        again = _with_baseline(
            frame["human"], frame["judge"], item_ids, baseline
        )
        assert again.summary() == r.summary()


def test_item_ids_from_a_frame_in_another_order_are_refused():
    frame, baseline, _ = _sixty_with_a_baseline()
    other = frame.sample(frac=1, random_state=0)
    first = _first_mismatch(frame.index, other.index)
    with pytest.raises(ValueError) as refused:
        _with_baseline(
            frame["human"], frame["judge"], other["item_id"], baseline
        )
    message = str(refused.value)
    assert message.startswith(
        "human and item_ids must list the items in the same order, got two "
        "pandas Series whose indexes hold the same labels in a different "
        "order."
    )
    assert (
        f"The first mismatch is at position {first}, with "
        f"{frame.index[first]!r} in human and {other.index[first]!r} in "
        f"item_ids."
    ) in message
    assert "item_ids.reindex(human.index)" in message


@pytest.mark.parametrize("partner", ["human", "judge", "slices"])
def test_item_ids_are_compared_with_each_label_input(partner):
    """Only one label input is a Series, so no other pair can refuse."""
    frame, baseline, _ = _sixty_with_a_baseline()
    inputs = {
        "human": frame["human"].tolist(),
        "judge": frame["judge"].tolist(),
        "slices": ["easy", "hard"] * 30,
    }
    inputs[partner] = pd.Series(inputs[partner], index=frame.index)
    shuffled = frame["item_id"].sample(frac=1, random_state=1)
    with pytest.raises(ValueError, match=(
        f"^{partner} and item_ids must list the items in the same order, got "
        f"two pandas Series whose indexes hold the same labels in a different "
        f"order."
    )):
        _with_baseline(
            inputs["human"], inputs["judge"], shuffled, baseline,
            slices=inputs["slices"],
        )


def test_item_ids_sharing_some_labels_at_other_positions_are_refused():
    frame, baseline, _ = _sixty_with_a_baseline()
    item_ids = frame["item_id"].iloc[::-1].rename(
        index={"q59": "q99"}
    )
    with pytest.raises(ValueError, match=(
        "^human and item_ids must list the items in the same order, got two "
        "pandas Series whose indexes share labels but hold them at different "
        "positions."
    )):
        _with_baseline(frame["human"], frame["judge"], item_ids, baseline)


def test_the_docstring_names_the_item_ids_pairs():
    text = " ".join(judge_validation.__doc__.split())
    assert "item_ids with each of human, judge and slices" in text


# --------------------------------------------------------------------------
# 0.7.0. A row of lengths given as a masked array keeps its mask. np.asarray
# reads a list of masked rows as plain numbers, so the value under the mask
# was fitted with no notice. On 30 pairs the odds ratio read 0.66 with 5.0
# under the mask and 0.10 with 5000.0 there.
# --------------------------------------------------------------------------

import warnings  # noqa: E402


def _masked_rows(lengths, masked):
    """Each row of ``lengths`` as a 1-D masked array, with the cells named
    in ``masked`` as (row, column) masked."""
    masks = np.zeros(lengths.shape, dtype=bool)
    for row, column in masked:
        masks[row, column] = True
    return [np.ma.array(row, mask=mask) for row, mask in zip(lengths, masks)]


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize("hidden", [5.0, 5000.0])
def test_a_masked_cell_in_a_row_given_as_a_masked_array_is_refused(
    hidden, container
):
    picks, lengths = _thirty_pairs()
    lengths[3, 1] = hidden
    rows = container(_masked_rows(lengths, [(3, 1)]))
    with pytest.raises(ValueError) as refused:
        length_bias(picks, rows)
    assert str(refused.value) == (
        "lengths must be finite, got nan in row 3 counting from 0. Drop each "
        "such pair from every argument, or give its length."
    )


def test_masked_cells_in_several_masked_rows_are_counted():
    picks, lengths = _thirty_pairs()
    with pytest.raises(ValueError, match=re.escape(
        "lengths must be finite, got nan in 2 of 30 rows, the first in row 4 "
        "counting from 0."
    )):
        length_bias(picks, _masked_rows(lengths, [(4, 0), (9, 1)]))


def test_one_masked_row_among_plain_rows_is_refused():
    picks, lengths = _thirty_pairs()
    rows = [list(row) for row in lengths]
    rows[7] = np.ma.array(lengths[7], mask=[True, False])
    with pytest.raises(ValueError, match=re.escape(
        "lengths must be finite, got nan in row 7 counting from 0."
    )):
        length_bias(picks, rows)


def test_masked_rows_with_nothing_masked_read_as_their_data():
    picks, lengths = _thirty_pairs()
    plain = length_bias(picks, lengths).summary()
    assert length_bias(picks, _masked_rows(lengths, [])).summary() == plain
    rows = [np.ma.array(row) for row in lengths]
    assert length_bias(picks, rows).summary() == plain


@pytest.mark.parametrize("cell", [
    np.ma.masked, np.ma.array(5.0, mask=True),
], ids=["np.ma.masked", "masked 0-d array"])
def test_a_masked_cell_in_a_list_is_refused_with_no_warning(cell):
    """numpy turns a masked 0-d cell into NaN on its own, with a UserWarning
    about the conversion. The cell is read as missing before that, so the
    refusal comes with no warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match=re.escape(
            "lengths must be finite, got nan in row 1 counting from 0."
        )):
            length_bias([1, 0, 1], [[4, 5], [cell, 5], [6, 5]])
    assert [str(w.message) for w in caught] == []


# --------------------------------------------------------------------------
# 0.7.0. A numpy record, one value with named fields, is not one label.
# Held in a 0-d array it raised "TypeError: Iterator operand 1 dtype could
# not be cast", since its mask is a record too. A masked array of records
# raised "IndexError: arrays used as indices must be of integer (or
# boolean) type", and a bare record scalar raised "TypeError: unhashable
# type". An array of records was read as one tuple per item.
# --------------------------------------------------------------------------

RECORD = np.dtype([("a", int), ("b", float)])


def _in_a_0d_object_array(value):
    holder = np.empty((), dtype=object)
    holder[()] = value
    return holder


RECORD_ELEMENTS = {
    "0-d record array": lambda: np.zeros((), dtype=RECORD),
    "record scalar": lambda: np.zeros(2, dtype=RECORD)[0],
    "recarray scalar": lambda: np.rec.array([(1, 2.0)], dtype=RECORD)[0],
    "masked 0-d record": lambda: np.ma.array(
        np.zeros((), dtype=RECORD), mask=(True, False)
    ),
    "unmasked 0-d record": lambda: np.ma.array(
        np.zeros((), dtype=RECORD), mask=(False, False)
    ),
    "record in a 0-d object array": lambda: _in_a_0d_object_array(
        np.zeros((), dtype=RECORD)
    ),
}

RECORD_REFUSAL = (
    "{side} " + ONE_LABEL + " a numpy record with fields 'a' and 'b' at "
    "position {position}. Give each item one label"
)


@pytest.mark.parametrize("make", list(RECORD_ELEMENTS.values()),
                         ids=list(RECORD_ELEMENTS))
def test_a_record_inside_the_labels_is_refused_by_name(make):
    with pytest.raises(ValueError) as refused:
        judge_validation(H10[:4] + [make()] + H10[5:], J10, n_boot=0)
    assert str(refused.value) == RECORD_REFUSAL.format(
        side="human", position=4
    )
    with pytest.raises(ValueError) as refused:
        judge_validation(H10, J10, slices=[make()] + ["x"] * 9, n_boot=0)
    assert str(refused.value) == RECORD_REFUSAL.format(
        side="slices", position=0
    )
    with pytest.raises(ValueError) as refused:
        length_bias([1, 0, make()], [[4, 5], [5, 5], [6, 5]])
    assert str(refused.value) == RECORD_REFUSAL.format(
        side="preferences", position=2
    )


@pytest.mark.parametrize("level", ["nominal", "ordinal"])
def test_audit_refuses_a_record_among_the_judge_labels_by_name(level):
    from evalaudit import audit

    with pytest.raises(ValueError) as refused:
        audit(
            judge={"human": H10, "judge": [np.zeros((), dtype=RECORD)] + J10[1:]},
            config={"seed": 0, "level": level},
        )
    assert str(refused.value) == RECORD_REFUSAL.format(
        side="judge", position=0
    )


ARRAYS_OF_RECORDS = {
    "plain": lambda: np.zeros(10, dtype=RECORD),
    "recarray": lambda: np.rec.array(
        [(v, 0.0) for v in H10], dtype=RECORD
    ),
    "masked": lambda: np.ma.array(
        np.zeros(10, dtype=RECORD), mask=[(0, 0), (1, 0)] + [(0, 0)] * 8
    ),
    "masked with nothing masked": lambda: np.ma.array(
        np.zeros(10, dtype=RECORD)
    ),
}


@pytest.mark.parametrize("make", list(ARRAYS_OF_RECORDS.values()),
                         ids=list(ARRAYS_OF_RECORDS))
def test_an_array_of_records_is_refused_by_name(make):
    with pytest.raises(ValueError) as refused:
        judge_validation(make(), J10, n_boot=0)
    assert str(refused.value) == (
        f"human {ONE_LABEL} an array of records with fields 'a' and 'b'. Pass "
        f"the one field that holds the labels, such as human['a']"
    )
    with pytest.raises(ValueError) as refused:
        length_bias(make()[:3], [[4, 5], [5, 5], [6, 5]])
    assert str(refused.value).startswith(
        f"preferences {ONE_LABEL} an array of records with fields 'a' and 'b'."
    )


def test_one_field_of_an_array_of_records_reads_as_labels():
    records = np.rec.array([(v, 0.0) for v in H10], dtype=RECORD)
    assert (
        judge_validation(records["a"], J10, n_boot=0).summary()
        == judge_validation(H10, J10, n_boot=0).summary()
    )


@pytest.mark.parametrize("masked", [True, False])
def test_masked_lengths_held_as_records_are_refused_in_words(masked):
    """Lengths need plain numbers. A record array is refused, masked or
    not, with a ValueError and never an IndexError."""
    records = np.zeros(3, dtype=RECORD)
    if masked:
        records = np.ma.array(records, mask=[(1, 0), (0, 0), (0, 0)])
    with pytest.raises(ValueError, match="^lengths must"):
        length_bias([1, 0, 1], records)
    rows = [np.ma.array(np.zeros(2, dtype=RECORD), mask=[(1, 0), (0, 0)])] * 3
    with pytest.raises(ValueError, match="^lengths must"):
        length_bias([1, 0, 1], rows)


# --------------------------------------------------------------------------
# 0.7.0. item_ids given as a pandas Index holds the ids as its labels, so
# its values are compared with the index of each label input, as an
# item_ids Series is. item_ids=other.index, the index of a copy of the
# frame in another order, paired each judge label with the human ratings
# of some other item. On the 60 items above the judge-human alpha read
# 0.319 where the items lined up give 0.751, with no refusal.
# --------------------------------------------------------------------------

INDEX_IDS = {
    "index of the frame": lambda frame: frame.index,
    "pd.Index of the id column": lambda frame: pd.Index(frame["item_id"]),
}


@pytest.mark.parametrize("as_index", list(INDEX_IDS.values()),
                         ids=list(INDEX_IDS))
def test_item_ids_as_an_index_in_the_order_of_the_labels_pair_as_a_list(
    as_index
):
    frame, baseline, _ = _sixty_with_a_baseline()
    by_list = _with_baseline(
        frame["human"], frame["judge"], frame["item_id"].tolist(), baseline
    )
    r = _with_baseline(frame["human"], frame["judge"], as_index(frame),
                       baseline)
    assert r.summary() == by_list.summary()
    assert r.baseline_judge_human == pytest.approx(0.751, abs=5e-4)


@pytest.mark.parametrize("as_index", list(INDEX_IDS.values()),
                         ids=list(INDEX_IDS))
def test_item_ids_as_an_index_in_another_order_are_refused(as_index):
    frame, baseline, _ = _sixty_with_a_baseline()
    other = frame.sample(frac=1, random_state=0)
    first = _first_mismatch(frame.index, other.index)
    with pytest.raises(ValueError) as refused:
        _with_baseline(
            frame["human"], frame["judge"], as_index(other), baseline
        )
    assert str(refused.value) == (
        f"human and item_ids must list the items in the same order, got a "
        f"pandas Series and a pandas Index, and the index of human holds the "
        f"same labels as item_ids in a different order. evalaudit pairs "
        f"items by position and does not align them on the index, so these "
        f"would pair different items with each other. The first mismatch is "
        f"at position {first}, with {frame.index[first]!r} in human and "
        f"{other.index[first]!r} in item_ids. Pass the ids in the order of "
        f"human, such as human.index, or reorder human with "
        f"human.reindex(item_ids)"
    )


@pytest.mark.parametrize("partner", ["human", "judge", "slices"])
def test_item_ids_as_an_index_are_compared_with_each_label_input(partner):
    """Only one label input is a Series, so no other pair can refuse."""
    frame, baseline, _ = _sixty_with_a_baseline()
    inputs = {
        "human": frame["human"].tolist(),
        "judge": frame["judge"].tolist(),
        "slices": ["easy", "hard"] * 30,
    }
    inputs[partner] = pd.Series(inputs[partner], index=frame.index)
    shuffled = frame.index[np.random.default_rng(1).permutation(60)]
    with pytest.raises(ValueError, match=re.escape(
        f"{partner} and item_ids must list the items in the same order, got "
        f"a pandas Series and a pandas Index, and the index of {partner} "
        f"holds the same labels as item_ids in a different order."
    )):
        _with_baseline(
            inputs["human"], inputs["judge"], shuffled, baseline,
            slices=inputs["slices"],
        )


def test_item_ids_as_an_index_sharing_some_labels_are_refused():
    """The ids are all real, so the baseline checks pass. The human index
    holds q99 where the ids hold q59, and the ids run in reverse."""
    frame, baseline, _ = _sixty_with_a_baseline()
    human = frame["human"].rename(index={"q59": "q99"})
    with pytest.raises(ValueError) as refused:
        _with_baseline(
            human, frame["judge"].tolist(), frame.index[::-1], baseline
        )
    message = str(refused.value)
    assert message.startswith(
        "human and item_ids must list the items in the same order, got a "
        "pandas Series and a pandas Index, and the index of human shares "
        "labels with item_ids but holds them at different positions."
    )
    # Position 0 holds q00 in human, which item_ids holds at its end, and
    # q59 in item_ids.
    assert (
        "The first mismatch is at position 0, with 'q00' in human and 'q59' "
        "in item_ids."
    ) in message
    assert message.endswith(
        "Keep the items both hold and line them up, for example with shared "
        "= human.index.intersection(item_ids), then human.loc[shared] with "
        "shared as item_ids. If the index of human is not an item id, pass "
        "its values with .to_numpy()"
    )


def test_labels_given_as_a_pandas_index_pair_by_position_as_a_list_does():
    """An Index given as labels holds the labels themselves, which say
    nothing about which item sits where. Beside a Series with the default
    index, the labels 0 and 1 sit at other positions than the index labels
    0 and 1, and they still pair by position."""
    by_list = judge_validation(H10, J10, n_boot=0).summary()
    assert judge_validation(
        pd.Index(H10), pd.Series(J10), n_boot=0
    ).summary() == by_list
    assert judge_validation(
        pd.Series(H10), pd.Index(J10), n_boot=0
    ).summary() == by_list
    slices = [1, 0] * 5
    assert judge_validation(
        pd.Series(H10), pd.Series(J10), slices=pd.Index(slices), n_boot=0
    ).summary() == judge_validation(H10, J10, slices=slices,
                                    n_boot=0).summary()


def test_picks_given_as_a_pandas_index_pair_by_position_as_a_list_does():
    picks, lengths = _thirty_pairs()
    humans = 1 - picks
    by_list = length_bias(
        picks.tolist(), lengths, human_preferences=humans.tolist()
    ).summary()
    assert length_bias(
        pd.Index(picks), pd.DataFrame(lengths),
        human_preferences=pd.Series(humans),
    ).summary() == by_list
    assert length_bias(
        pd.Series(picks), pd.DataFrame(lengths),
        human_preferences=pd.Index(humans),
    ).summary() == by_list


# --------------------------------------------------------------------------
# 0.7.0. A record type with no fields, np.dtype([]), raised a raw
# "IndexError: list index out of range" from the refusal meant for it. A
# record with one field was said to have "fields".
# --------------------------------------------------------------------------

NO_FIELDS = np.dtype([])
ONE_FIELD = np.dtype([("a", int)])

NO_FIELD_ARRAYS = {
    "plain": lambda: np.zeros(10, dtype=NO_FIELDS),
    "masked": lambda: np.ma.array(np.zeros(10, dtype=NO_FIELDS)),
}


@pytest.mark.parametrize("make", list(NO_FIELD_ARRAYS.values()),
                         ids=list(NO_FIELD_ARRAYS))
def test_an_array_of_records_with_no_fields_is_refused_by_name(make):
    message = (
        f"{{side}} {ONE_LABEL} an array of records with no fields. It holds "
        f"no labels, so pass a list or array with one label for each item"
    )
    with pytest.raises(ValueError) as refused:
        judge_validation(make(), J10, n_boot=0)
    assert str(refused.value) == message.format(side="human")
    with pytest.raises(ValueError) as refused:
        length_bias(make()[:3], [[4, 5], [5, 5], [6, 5]])
    assert str(refused.value) == message.format(side="preferences")


NO_FIELD_ELEMENTS = {
    "0-d record array": lambda: np.zeros((), dtype=NO_FIELDS),
    "record scalar": lambda: np.zeros(2, dtype=NO_FIELDS)[0],
}


@pytest.mark.parametrize("make", list(NO_FIELD_ELEMENTS.values()),
                         ids=list(NO_FIELD_ELEMENTS))
def test_a_record_with_no_fields_inside_the_labels_is_refused_by_name(make):
    with pytest.raises(ValueError) as refused:
        judge_validation(H10, J10[:2] + [make()] + J10[3:], n_boot=0)
    assert str(refused.value) == (
        f"judge {ONE_LABEL} a numpy record with no fields at position 2. "
        f"Give each item one label"
    )


def test_audit_refuses_records_with_no_fields_by_name():
    from evalaudit import audit

    with pytest.raises(ValueError) as refused:
        audit(judge={"human": np.zeros(10, dtype=NO_FIELDS), "judge": J10},
              config={"seed": 0})
    assert str(refused.value) == (
        f"human {ONE_LABEL} an array of records with no fields. It holds no "
        f"labels, so pass a list or array with one label for each item"
    )


def test_a_record_with_one_field_names_that_field():
    with pytest.raises(ValueError) as refused:
        judge_validation(np.zeros(10, dtype=ONE_FIELD), J10, n_boot=0)
    assert str(refused.value) == (
        f"human {ONE_LABEL} an array of records with the field 'a'. Pass the "
        f"labels in that field, human['a']"
    )
    with pytest.raises(ValueError) as refused:
        judge_validation(H10, J10[:2] + [np.zeros((), dtype=ONE_FIELD)]
                         + J10[3:], n_boot=0)
    assert str(refused.value) == (
        f"judge {ONE_LABEL} a numpy record with the field 'a' at position 2. "
        f"Give each item one label"
    )


# --------------------------------------------------------------------------
# 0.7.0. A record among the lengths is not a length, masked or not. A
# masked record in a list of rows was turned into NaN by numpy, with
# "UserWarning: Warning: converting a masked element to nan.", and then
# refused as a missing length. Other record forms were refused with the
# record printed as a tuple or as an array repr.
# --------------------------------------------------------------------------

LENGTH_RECORD = np.dtype([("a", float), ("b", float)])

RECORD_CELLS = {
    "masked 0-d record, one field masked": lambda: np.ma.array(
        np.zeros((), dtype=LENGTH_RECORD), mask=(True, False)
    ),
    "masked 0-d record, nothing masked": lambda: np.ma.array(
        np.zeros((), dtype=LENGTH_RECORD), mask=(False, False)
    ),
    "masked 0-d record, every field masked": lambda: np.ma.array(
        np.zeros((), dtype=LENGTH_RECORD), mask=(True, True)
    ),
    "masked record from a masked array": lambda: np.ma.array(
        np.zeros(2, dtype=LENGTH_RECORD), mask=[(1, 0), (0, 0)]
    )[0],
    "0-d record array": lambda: np.zeros((), dtype=LENGTH_RECORD),
    "record scalar": lambda: np.zeros(2, dtype=LENGTH_RECORD)[0],
}


@pytest.mark.parametrize("make", list(RECORD_CELLS.values()),
                         ids=list(RECORD_CELLS))
def test_a_record_among_the_lengths_is_refused_in_words_with_no_warning(make):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError) as refused:
            length_bias([1, 0, 1], [[4, 5], [make(), 5], [6, 5]])
    assert str(refused.value) == (
        "lengths must be numbers, got a numpy record with fields 'a' and 'b' "
        "in row 1 counting from 0. Count the characters in each answer and "
        "pass the counts."
    )
    assert [str(w.message) for w in caught] == []


def test_a_record_with_no_fields_among_the_lengths_is_refused_in_words():
    with pytest.raises(ValueError) as refused:
        length_bias([1, 0, 1], [[4, 5], [5, 5], [6, np.zeros((), NO_FIELDS)]])
    assert str(refused.value) == (
        "lengths must be numbers, got a numpy record with no fields in row 2 "
        "counting from 0. Count the characters in each answer and pass the "
        "counts."
    )


LENGTH_RECORD_ARRAYS = {
    "plain (3, 2)": lambda: np.zeros((3, 2), dtype=LENGTH_RECORD),
    "masked (3, 2)": lambda: np.ma.array(
        np.zeros((3, 2), dtype=LENGTH_RECORD),
        mask=[[(1, 0), (0, 0)]] + [[(0, 0), (0, 0)]] * 2,
    ),
    "plain (3,)": lambda: np.zeros(3, dtype=LENGTH_RECORD),
}


@pytest.mark.parametrize("make", list(LENGTH_RECORD_ARRAYS.values()),
                         ids=list(LENGTH_RECORD_ARRAYS))
def test_lengths_held_in_an_array_of_records_are_refused_by_name(make):
    with pytest.raises(ValueError) as refused:
        length_bias([1, 0, 1], make())
    assert str(refused.value) == (
        "lengths must be numbers, got an array of records with fields 'a' and "
        "'b'. Pass the two lengths of each pair as plain numbers, in an "
        "(n, 2) array or a two-column frame."
    )


@pytest.mark.parametrize("masked", [True, False])
def test_a_row_of_lengths_held_as_records_is_refused_by_name(masked):
    row = np.zeros(2, dtype=LENGTH_RECORD)
    if masked:
        row = np.ma.array(row, mask=[(1, 0), (0, 0)])
    with pytest.raises(ValueError) as refused:
        length_bias([1, 0, 1], [[4, 5], [5, 5], row])
    assert str(refused.value) == (
        "lengths must be numbers, got an array of records with fields 'a' and "
        "'b' as row 2 counting from 0. Pass the two lengths of each pair as "
        "plain numbers, in an (n, 2) array or a two-column frame."
    )


# --------------------------------------------------------------------------
# 0.7.0. numpy stacks the rows of any sequence, a deque included, and drops
# the mask of each row as it goes. Only a list or a tuple of rows had its
# masks read, so in a deque the value under a mask was fitted. On 30 pairs
# the odds ratio read 0.66 with 5.0 under the mask and 0.10 with 5000.0
# there, with no refusal and no warning.
# --------------------------------------------------------------------------

import collections  # noqa: E402
import collections.abc  # noqa: E402


class _SequenceOfRows(collections.abc.Sequence):
    """Rows behind the Sequence interface."""

    def __init__(self, rows):
        self._rows = list(rows)

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, position):
        return self._rows[position]


class _LenAndGetitem:
    """Rows behind __len__ and __getitem__ alone, which numpy stacks too."""

    def __init__(self, rows):
        self._rows = list(rows)

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, position):
        return self._rows[position]


ROW_CONTAINERS = {
    "deque": collections.deque,
    "Sequence": _SequenceOfRows,
    "len and getitem": _LenAndGetitem,
}


@pytest.mark.parametrize("container", list(ROW_CONTAINERS.values()),
                         ids=list(ROW_CONTAINERS))
@pytest.mark.parametrize("hidden", [5.0, 5000.0])
def test_a_masked_row_in_any_sequence_of_rows_is_refused(hidden, container):
    picks, lengths = _thirty_pairs()
    lengths[3, 1] = hidden
    rows = container(_masked_rows(lengths, [(3, 1)]))
    with pytest.raises(ValueError) as refused:
        length_bias(picks, rows)
    assert str(refused.value) == (
        "lengths must be finite, got nan in row 3 counting from 0. Drop each "
        "such pair from every argument, or give its length."
    )


@pytest.mark.parametrize("container", list(ROW_CONTAINERS.values()),
                         ids=list(ROW_CONTAINERS))
def test_rows_in_any_sequence_with_nothing_masked_read_as_their_data(
    container
):
    picks, lengths = _thirty_pairs()
    plain = length_bias(picks, lengths).summary()
    rows = container(_masked_rows(lengths, []))
    assert length_bias(picks, rows).summary() == plain


def test_audit_refuses_a_masked_row_in_a_deque():
    from evalaudit import audit

    picks, lengths = _thirty_pairs()
    lengths[3, 1] = 5000.0
    rows = collections.deque(_masked_rows(lengths, [(3, 1)]))
    with pytest.raises(ValueError) as refused:
        audit(judge={"preferences": picks, "lengths": rows},
              config={"seed": 0})
    assert str(refused.value) == (
        "lengths must be finite, got nan in row 3 counting from 0. Drop each "
        "such pair from every argument, or give its length."
    )


def test_a_series_or_a_generator_of_rows_keeps_the_reading_it_had():
    """Only a container numpy stacks row by row is read again row by row.
    numpy reads a Series of rows as one column and a generator as one
    value, and both are still refused. The Series is refused for its shape
    and the generator by its type, since a shape of () sent the caller to
    look for a missing column."""
    picks, lengths = _thirty_pairs()
    rows = _masked_rows(lengths, [(3, 1)])
    with pytest.raises(ValueError) as refused:
        length_bias(picks, pd.Series(rows))
    assert str(refused.value) == (
        "lengths must have two columns, one per option, got shape (30,)"
    )
    with pytest.raises(ValueError) as refused:
        length_bias(picks, (row for row in rows))
    assert str(refused.value) == (
        "lengths must have two columns, one per option, got a generator. "
        "Pass a list with the two lengths of each pair, or an (n, 2) array."
    )


def test_the_docstrings_say_which_masks_of_lengths_are_read():
    from evalaudit.judge import _as_lengths

    for doc in (length_bias.__doc__, _as_lengths.__doc__):
        text = " ".join(doc.split())
        assert "a deque or another sequence of rows" in text


# --------------------------------------------------------------------------
# 0.7.0. item_ids given as a pandas Index is compared with the index of a
# label input only when that index holds labels. The index pandas gives a
# Series built without one, a RangeIndex from 0 in steps of 1 with no name,
# numbers the positions and names no item, so it is not compared. With ids
# 1 to 60, pd.Index(frame["item_id"]) beside frame["human"] from a frame
# with that index was refused as pairing different items, though the items
# lined up. 0.6.0 gave judge-human 0.751 against 0.702 for it.
# --------------------------------------------------------------------------

def _sixty_with_int_ids(first_id):
    """The sixty items above with int ids from first_id. The frame keeps
    the index pandas gives it, and the ids sit in a column."""
    frame, baseline, second = _sixty_with_a_baseline()
    ids = list(range(first_id, first_id + 60))
    as_int = dict(zip(frame["item_id"], ids))
    baseline = baseline.assign(
        item_id=baseline["item_id"].map(as_int),
        cluster_id=baseline["cluster_id"].map(as_int),
    )
    frame = pd.DataFrame({
        "item_id": ids,
        "human": frame["human"].to_numpy(),
        "judge": frame["judge"].to_numpy(),
    })
    return frame, baseline, second


INT_INDEX_IDS = {
    "pd.Index of the id column": lambda frame: pd.Index(frame["item_id"]),
    "index of the frame set on the ids": (
        lambda frame: frame.set_index("item_id").index
    ),
}


@pytest.mark.parametrize("as_index", list(INT_INDEX_IDS.values()),
                         ids=list(INT_INDEX_IDS))
def test_item_ids_as_an_index_beside_the_default_index_pair_as_a_list(
    as_index
):
    frame, baseline, second = _sixty_with_int_ids(1)
    assert isinstance(frame.index, pd.RangeIndex)
    slices = pd.Series(["easy", "hard"] * 30)
    by_list = _with_baseline(
        frame["human"], frame["judge"], frame["item_id"].tolist(), baseline,
        slices=slices,
    )
    r = _with_baseline(
        frame["human"], frame["judge"], as_index(frame), baseline,
        slices=slices,
    )
    assert r.summary() == by_list.summary()
    # The alphas worked out from the ratings directly, item by item.
    judge_per_rating = np.repeat(frame["judge"].to_numpy(), 2)
    judge_human = kref.alpha(
        reliability_data=[baseline["rating"].to_numpy(), judge_per_rating],
        level_of_measurement="nominal",
    )
    human_human = kref.alpha(
        reliability_data=[frame["human"].to_numpy(), second],
        level_of_measurement="nominal",
    )
    assert r.baseline_judge_human == pytest.approx(judge_human, abs=1e-9)
    assert r.baseline_human_human == pytest.approx(human_human, abs=1e-9)
    assert round(r.baseline_judge_human, 3) == 0.751
    assert round(r.baseline_human_human, 3) == 0.702


def test_item_ids_as_an_index_beside_the_default_index_are_not_compared():
    """The default index numbers positions, so ids in any order name the
    item at each position, as a list of them does."""
    frame, baseline, _ = _sixty_with_int_ids(1)
    shuffled = frame["item_id"].to_numpy()[
        np.random.default_rng(2).permutation(60)
    ]
    by_list = _with_baseline(
        frame["human"], frame["judge"], shuffled.tolist(), baseline
    )
    r = _with_baseline(
        frame["human"], frame["judge"], pd.Index(shuffled), baseline
    )
    assert r.summary() == by_list.summary()


RANGE_INDEXES_WITH_LABELS = {
    "ids from 1": lambda: pd.RangeIndex(1, 61),
    "ids from 0 set as the index": (
        lambda: pd.RangeIndex(0, 60, name="item_id")
    ),
    "ids from 0 in steps of 2": lambda: pd.RangeIndex(0, 120, 2),
}


@pytest.mark.parametrize("make", list(RANGE_INDEXES_WITH_LABELS.values()),
                         ids=list(RANGE_INDEXES_WITH_LABELS))
def test_item_ids_as_an_index_beside_a_range_index_of_ids_are_compared(make):
    """A RangeIndex that starts elsewhere, steps by more than 1 or has a
    name holds labels, such as the ids set_index puts there."""
    frame, baseline, _ = _sixty_with_int_ids(0)
    index = make()
    as_id = dict(zip(range(60), index))
    baseline = baseline.assign(
        item_id=baseline["item_id"].map(as_id),
        cluster_id=baseline["cluster_id"].map(as_id),
    )
    human = pd.Series(frame["human"].to_numpy(), index=index)
    shuffled = index[np.random.default_rng(2).permutation(60)]
    first = _first_mismatch(index, shuffled)
    with pytest.raises(ValueError) as refused:
        _with_baseline(human, frame["judge"].tolist(), shuffled, baseline)
    assert str(refused.value).startswith(
        f"human and item_ids must list the items in the same order, got a "
        f"pandas Series and a pandas Index, and the index of human holds the "
        f"same labels as item_ids in a different order. evalaudit pairs "
        f"items by position and does not align them on the index, so these "
        f"would pair different items with each other"
        f"{'' if index.name else ' if the index of human holds item ids'}. "
        f"The first mismatch is at position {first}, with "
        f"{int(index[first])!r} in human and {int(shuffled[first])!r} in "
        f"item_ids."
    )


def _sixty_by(order):
    """The sixty items with ids 1 to 60 and the frame put in another order
    by a column, so its index holds row numbers and no item id."""
    frame, baseline, _ = _sixty_with_int_ids(1)
    frame["x"] = np.random.default_rng(3).permutation(60)
    if order == "sorted by a column":
        return frame.sort_values("x"), baseline
    if order == "sorted and sorted back":
        return frame.sort_values("x").sort_index(), baseline
    kept = frame[frame["x"] >= 6]
    return kept, baseline[baseline["item_id"].isin(kept["item_id"])]


def test_an_integer_index_equal_to_the_default_one_is_not_compared():
    """Sorting a frame and sorting it back leaves an index of 0 to 59 that
    is no longer a RangeIndex. It numbers the positions as the default index
    does, so the ids pair by position, as a list of them does."""
    frame, baseline = _sixty_by("sorted and sorted back")
    assert not isinstance(frame.index, pd.RangeIndex)
    assert frame.index.equals(pd.RangeIndex(60))
    r = _with_baseline(
        frame["human"], frame["judge"], pd.Index(frame["item_id"]), baseline
    )
    assert round(r.baseline_judge_human, 3) == 0.751
    assert round(r.baseline_human_human, 3) == 0.702


@pytest.mark.parametrize(
    "make",
    [lambda: pd.Index(np.arange(60), name="item_id"),
     lambda: pd.Index([str(i) for i in range(60)]),
     lambda: pd.Index(np.arange(60) + 1)],
    ids=["named", "text", "from 1"],
)
def test_an_index_that_names_items_is_compared_even_in_order(make):
    """A name, text labels or another start each mark labels, so shuffled
    ids beside such an index are refused."""
    index = make()
    frame, baseline, _ = _sixty_with_int_ids(0)
    as_id = dict(zip(range(60), index))
    baseline = baseline.assign(
        item_id=baseline["item_id"].map(as_id),
        cluster_id=baseline["cluster_id"].map(as_id),
    )
    human = pd.Series(frame["human"].to_numpy(), index=index)
    shuffled = index[np.random.default_rng(2).permutation(60)]
    with pytest.raises(ValueError, match="in a different order"):
        _with_baseline(human, frame["judge"].tolist(), shuffled, baseline)


@pytest.mark.parametrize("order", ["sorted by a column", "filtered"])
def test_row_numbers_beside_an_index_of_ids_are_refused_as_maybe_row_numbers(
    order
):
    """The rows line up, and the index of human holds row numbers that
    overlap the ids 1 to 60. The check cannot tell row numbers from ids, so
    it refuses, says which of the two would be a mismatch, and leads with the
    call that is right for row numbers. That call gives the alphas of the
    lined up items."""
    frame, baseline = _sixty_by(order)
    ids = pd.Index(frame["item_id"])
    with pytest.raises(ValueError) as refused:
        _with_baseline(frame["human"], frame["judge"], ids, baseline)
    message = str(refused.value)
    assert (
        "so these would pair different items with each other if the index of "
        "human holds item ids. The first mismatch is at position "
    ) in message
    assert message.endswith(
        "If the index of human holds row numbers, as it does after a frame is "
        "sorted or filtered, it names no item, so pass the ids as a list with "
        "list(item_ids). If it holds item ids, keep the items both hold and "
        "line them up, for example with shared = "
        "human.index.intersection(item_ids), then human.loc[shared] with "
        "shared as item_ids"
    )
    followed = _with_baseline(
        frame["human"], frame["judge"], list(ids), baseline
    )
    plain = _with_baseline(
        frame["human"].tolist(), frame["judge"].tolist(), ids.tolist(),
        baseline,
    )
    assert followed.summary() == plain.summary()
    if order == "sorted by a column":
        assert round(followed.baseline_judge_human, 3) == 0.751


def test_row_numbers_holding_the_same_labels_as_the_ids_are_not_reindexed_first():
    """Ids 0 to 59 beside row numbers 0 to 59 in another order hold the same
    labels. Reindexing human on the ids would mispair rows that line up, so
    the list comes first in the advice here too."""
    frame, baseline, _ = _sixty_with_int_ids(0)
    order = np.random.default_rng(3).permutation(60)
    ids = frame["item_id"].to_numpy()[np.random.default_rng(4).permutation(60)]
    human = pd.Series(frame["human"].to_numpy(), index=order)
    with pytest.raises(ValueError) as refused:
        _with_baseline(human, frame["judge"].tolist(), pd.Index(ids), baseline)
    assert str(refused.value).endswith(
        "it names no item, so pass the ids as a list with list(item_ids). If "
        "it holds item ids, pass the ids in the order of human, such as "
        "human.index, or reorder human with human.reindex(item_ids)"
    )


def test_two_series_beside_the_default_index_are_still_compared():
    """Only an Index given as item_ids skips the default index. Two Series
    are compared by their indexes whatever those hold, item_ids among
    them."""
    frame, baseline, _ = _sixty_with_int_ids(1)
    order = np.random.default_rng(2).permutation(60)
    judge = pd.Series(frame["judge"].to_numpy()[order], index=order)
    with pytest.raises(ValueError, match=re.escape(
        "human and judge must list the items in the same order, got two "
        "pandas Series whose indexes hold the same labels in a different "
        "order."
    )):
        _with_baseline(
            frame["human"], judge, frame["item_id"].tolist(), baseline
        )
    item_ids = pd.Series(frame["item_id"].to_numpy()[order], index=order)
    with pytest.raises(ValueError, match=re.escape(
        "human and item_ids must list the items in the same order, got two "
        "pandas Series whose indexes hold the same labels in a different "
        "order."
    )):
        _with_baseline(frame["human"], frame["judge"], item_ids, baseline)


def test_the_docstring_says_when_an_index_of_ids_is_compared():
    text = " ".join(judge_validation.__doc__.split())
    assert (
        "unless that index is the one pandas gives a Series built without "
        "one, a RangeIndex from 0 in steps of 1 with no name"
    ) in text
    assert (
        "An unnamed integer index equal to it, such as the one sort_index "
        "leaves, is read the same way."
    ) in text
    assert (
        "Row numbers in another order, as a sorted or filtered frame holds, "
        "cannot be told from integer ids, so where they share labels with the "
        "ids the call is refused. Pass the ids as a list there, with "
        "list(item_ids)."
    ) in text


# --------------------------------------------------------------------------
# 0.7.0. A record held in an array of one element among the lengths is not
# a length either. A masked one was turned into NaN by numpy, with
# "UserWarning: Warning: converting a masked element to nan.", and refused
# as a missing length. An unmasked one, and an object array holding a
# record, were printed as a numpy repr.
# --------------------------------------------------------------------------

def _object_array_holding(value, shape):
    held = np.empty(shape, dtype=object)
    held[()] = value
    return held


RECORDS_IN_ONE_ELEMENT = {
    "masked one-element record array, one field masked": lambda: np.ma.array(
        np.zeros(1, dtype=LENGTH_RECORD), mask=[(1, 0)]
    ),
    "masked one-element record array, every field masked": lambda: np.ma.array(
        np.zeros(1, dtype=LENGTH_RECORD), mask=[(1, 1)]
    ),
    "masked one-element record array, nothing masked": lambda: np.ma.array(
        np.zeros(1, dtype=LENGTH_RECORD)
    ),
    "one-element record array": lambda: np.zeros(1, dtype=LENGTH_RECORD),
    "0-d object array holding a record": lambda: np.array(
        np.zeros(2, dtype=LENGTH_RECORD)[0], dtype=object
    ),
    "0-d object array holding a 0-d record array": lambda: _object_array_holding(
        np.zeros((), dtype=LENGTH_RECORD), ()
    ),
    "one-element object array holding a record": lambda: _object_array_holding(
        np.zeros(2, dtype=LENGTH_RECORD)[0], (1,)
    ),
}


@pytest.mark.parametrize("make", list(RECORDS_IN_ONE_ELEMENT.values()),
                         ids=list(RECORDS_IN_ONE_ELEMENT))
@pytest.mark.parametrize("rows", ["list", "object array"])
def test_a_record_held_in_one_element_among_the_lengths_is_refused_in_words(
    rows, make
):
    lengths = [[4, 5], [make(), 5], [6, 5]]
    if rows == "object array":
        cells = np.empty((3, 2), dtype=object)
        for i, row in enumerate(lengths):
            for j, cell in enumerate(row):
                cells[i, j] = cell
        lengths = cells
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError) as refused:
            length_bias([1, 0, 1], lengths)
    assert str(refused.value) == (
        "lengths must be numbers, got a numpy record with fields 'a' and 'b' "
        "in row 1 counting from 0. Count the characters in each answer and "
        "pass the counts."
    )
    assert [str(w.message) for w in caught] == []


def test_audit_refuses_a_record_held_in_one_element_among_the_lengths():
    from evalaudit import audit

    cell = np.ma.array(np.zeros(1, dtype=LENGTH_RECORD), mask=[(1, 0)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError) as refused:
            audit(judge={"preferences": [1, 0, 1],
                         "lengths": [[4, 5], [cell, 5], [6, 5]]},
                  config={"seed": 0})
    assert str(refused.value) == (
        "lengths must be numbers, got a numpy record with fields 'a' and 'b' "
        "in row 1 counting from 0. Count the characters in each answer and "
        "pass the counts."
    )
    assert [str(w.message) for w in caught] == []


def test_a_masked_one_element_length_is_missing_with_no_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError) as refused:
            length_bias(
                [1, 0, 1],
                [[4, 5], [np.ma.array([5.0], mask=[True]), 5], [6, 5]],
            )
    assert str(refused.value) == (
        "lengths must be finite, got nan in row 1 counting from 0. Drop each "
        "such pair from every argument, or give its length."
    )
    assert [str(w.message) for w in caught] == []


def test_a_one_element_length_with_nothing_masked_reads_as_its_value():
    plain = length_bias([1, 0, 1], [[4, 5], [5.0, 5], [6, 5]]).summary()
    held = [[4, 5], [np.ma.array([5.0]), 5], [6, 5]]
    assert length_bias([1, 0, 1], held).summary() == plain


def test_a_length_cell_that_holds_itself_is_refused_in_words():
    """numpy's cast to float followed such an array forever and ended the
    process with a stack overflow, on 0.6.0 too."""
    own = np.empty((), dtype=object)
    own[()] = own
    first = np.empty((), dtype=object)
    second = np.empty((), dtype=object)
    first[()] = second
    second[()] = first
    for cell in (own, first):
        with pytest.raises(ValueError, match=re.escape(
            "lengths must be numbers, got an array that holds itself in row 1 "
            "counting from 0."
        )):
            length_bias([1, 0, 1], [[4, 5], [cell, 5], [6, 5]])


def test_a_masked_length_inside_an_object_array_is_missing_with_no_warning():
    held = np.empty((), dtype=object)
    held[()] = np.ma.masked
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=re.escape(
            "lengths must be finite, got nan in row 1 counting from 0."
        )):
            length_bias([1, 0, 1], [[4, 5], [held, 5], [6, 5]])


# --------------------------------------------------------------------------
# 0.7.0 wave 11. The slice rule reads every row of by_slice.
#
# It used to read the first row only. The table sorts by alpha, so a handful
# of odd items with no interval sat on top and hid a 100-item slice where the
# judge was at chance, and a slice the judge got wrong on every item was lost
# because its interval is withheld.
# --------------------------------------------------------------------------

# Fewer items than this and a slice is called provisional. Written out here,
# so the rule cannot move without a test noticing.
SLICE_MINIMUM = 30


def _easy_and_hard():
    """300 items with 294 matches, and 100 with 50 matches.

    On 'hard' both sides used each label 100 times out of 200, so alpha is
    1 - 199 * 100 / (200 ** 2 - 2 * 100 ** 2) = 0.005.
    """
    easy_h = [0, 1] * 150
    easy_j = easy_h[:294] + [1 - x for x in easy_h[294:]]
    hard_h = [0, 1] * 50
    hard_j = hard_h[:50] + [1 - x for x in hard_h[50:]]
    return easy_h + hard_h, easy_j + hard_j, ["easy"] * 300 + ["hard"] * 100


def _with_slice(name, human, judge):
    h, j, s = _easy_and_hard()
    return h + human, j + judge, s + [name] * len(human)


@pytest.mark.parametrize("name, human, judge, figure", [
    ("flip", [0] * 5, [1] * 5, -0.8),
    ("flip", [0] * 2, [1] * 2, -0.5),
    ("tiny", [0, 1, 0, 1, 1], [1, 0, 1, 0, 1], None),
    # Two fails the judge missed. More than a tenth of the resamples hold
    # neither, so the slice has an alpha and no interval.
    ("rare", [1] * 18 + [0] * 2, [1] * 20, None),
], ids=["five-inverted", "two-inverted", "five-mixed", "rare-fails"])
def test_a_small_odd_slice_does_not_hide_a_failing_one(
    name, human, judge, figure
):
    h, j, s = _with_slice(name, human, judge)
    r = judge_validation(h, j, slices=s, seed=0)

    table = r.by_slice.set_index("slice")
    hard = table.loc["hard"]
    assert hard["agreement"] == pytest.approx(0.005, abs=1e-12)
    assert hard["ci_high"] < r.ci_low
    assert r.by_slice.iloc[0]["slice"] == name, "the odd slice sorts first"
    if figure is not None:
        assert table.loc[name, "agreement"] == pytest.approx(figure, abs=1e-12)

    assert r.slice_is_distinguishable is True
    assert r.worst_slice == "hard"
    text = r.summary()
    assert (
        f" Slice 'hard' agrees at 0.005 on 100 items, and its interval tops "
        f"out at {hard['ci_high']:.3f}, clear of the {r.ci_low:.3f} lower "
        f"bound on the overall figure."
    ) in text
    assert "No slice carries both" not in text
    assert REFUSES_A_SLICE not in text
    assert (
        f" Slice {name!r} has a lower figure, "
        f"{table.loc[name, 'agreement']:.3f} on {len(human)} items, and was "
        f"passed over because it holds fewer than 30 items."
    ) in text


@pytest.mark.parametrize("wrong", [40, 39])
def test_a_slice_the_judge_gets_wrong_on_every_item_is_named(wrong):
    """One right answer out of 40 leaves an interval and none leaves a fixed
    alpha. The second judge is worse, so it cannot read better."""
    h, j, s = _with_slice("safety", [0] * 40, [1] * wrong + [0] * (40 - wrong))
    # Without 'hard', so 'safety' is the only slice that fails.
    keep = [i for i, name in enumerate(s) if name != "hard"]
    h, j, s = ([x[i] for i in keep] for x in (h, j, s))
    r = judge_validation(h, j, slices=s, seed=0)

    row = r.by_slice.iloc[0]
    assert row["slice"] == "safety"
    assert bool(np.isnan(row["ci_high"])) is (wrong == 40)
    assert r.slice_is_distinguishable is True
    assert r.worst_slice == "safety"
    if wrong == 40:
        # Every item carries one of each label, so alpha is -1 + 1 / n.
        assert row["agreement"] == pytest.approx(-1 + 1 / 40, abs=1e-12)
        assert r.summary().endswith(
            f" Worst slice 'safety' agrees at -0.975 on 40 items, below the "
            f"{r.ci_low:.3f} lower bound on the overall figure. Every item in "
            f"it carries the same two labels, whichever side gave which, so "
            f"no resample can move that figure and it has no interval. The "
            f"headline number is carried by the rest of the data."
        )


def test_a_slice_inverted_both_ways_is_fixed_too():
    h, j, s = _with_slice("swap", [0, 1] * 50, [1, 0] * 50)
    r = judge_validation(h, j, slices=s, seed=0)
    assert r.worst_slice == "swap"
    assert r.by_slice.iloc[0]["agreement"] == pytest.approx(-0.99, abs=1e-12)
    assert " Slice 'hard' sits below that bound too, on 100 items." in (
        r.summary()
    )


@pytest.mark.parametrize("level", LEVELS)
def test_a_fixed_slice_is_read_at_every_level(level):
    h, j, s = _with_slice("flip", [0] * 35, [1] * 35)
    r = judge_validation(h, j, slices=s, level=level, seed=0)
    assert r.worst_slice == "flip"


@pytest.mark.parametrize("count, named", [(29, False), (30, True)])
@pytest.mark.parametrize("wrong_by", [0, 1], ids=["fixed", "interval"])
def test_a_slice_needs_thirty_items_to_be_named(count, named, wrong_by):
    rng = np.random.default_rng(5)
    human = rng.integers(0, 2, 400)
    judge = np.where(rng.random(400) < 0.97, human, 1 - human)
    h = list(human) + [0] * count
    j = list(judge) + [1] * (count - wrong_by) + [0] * wrong_by
    s = ["most"] * 400 + ["few"] * count
    r = judge_validation(h, j, slices=s, seed=0)

    row = r.by_slice.iloc[0]
    assert row["slice"] == "few" and int(row["n_items"]) == count
    assert r.slice_is_distinguishable is named
    assert r.worst_slice == ("few" if named else None)
    text = r.summary()
    assert (NAMES_A_SLICE in text) is named
    assert ("provisional" in text) is not named
    if not named:
        assert f" Slice 'few' agrees at {row['agreement']:.3f} on 29 items" in text
        assert text.endswith(
            " That slice holds only 29 items, fewer than the 30 a slice needs "
            "before it is named as the worst, so treat the gap as provisional "
            "and grade more of them before acting."
        )


# The sentences on tables built by hand, one row of each kind. The kinds are
# "interval", "fixed" (every item alike), "undefined" (an alpha whose
# resamples were mostly undefined) and "none" (no alpha).

def _slice_row(name, count, alpha, low=float("nan"), high=float("nan"),
               kind="interval"):
    note = {
        "interval": "", "undefined": "",
        "fixed": NOTE_SLICE_IDENTICAL, "none": NOTE_SLICE_NO_VARIANCE,
    }[kind]
    return {"slice": name, "n_items": count, "agreement": alpha,
            "ci_low": low, "ci_high": high, "accuracy": 0.5, "note": note}


def _slice_result(rows, low=0.6, high=0.8):
    table = pd.DataFrame(rows).sort_values(
        "agreement", na_position="last", kind="mergesort"
    ).reset_index(drop=True)
    return JudgeValidation(
        agreement=0.7, ci_low=low, ci_high=high, accuracy=0.85, n_items=1000,
        n_dropped=0, level="nominal", by_slice=table, n_boot=1000,
        n_boot_usable=1000,
    )


NAN = float("nan")
HEADLINE = " The headline number is carried by the rest of the data."
NOT_EQUAL_NOTE = (
    " That does not mean it does equally well on all of them."
)
TOP_NOTE = " Do not read the top of the table as a failure."


@pytest.mark.parametrize("rows, named, sentence", [
    # The ordinary case, worded as before.
    ([_slice_row("a", 60, 0.1, -0.1, 0.3), _slice_row("b", 60, 0.9, 0.8, 1.0)],
     "a",
     " Worst slice 'a' agrees at 0.100 on 60 items, and its interval tops out "
     "at 0.300, clear of the 0.600 lower bound on the overall figure."
     + HEADLINE),
    # Two slices of the same figure. The first in the table is named and is
    # not called the worst.
    ([_slice_row("a", 60, 0.1, -0.1, 0.3), _slice_row("b", 80, 0.1, -0.1, 0.2),
      _slice_row("c", 60, 0.9, 0.8, 1.0)],
     "a",
     " Slice 'a' agrees at 0.100 on 60 items, and its interval tops out at "
     "0.300, clear of the 0.600 lower bound on the overall figure."
     + HEADLINE + " Slice 'b' sits below that bound too, on 80 items."),
    # A tie with a slice whose own interval reaches the bound.
    ([_slice_row("wide", 31, 0.1, -0.5, 0.7), _slice_row("a", 60, 0.1, -0.1, 0.3)],
     "a",
     " Slice 'a' agrees at 0.100 on 60 items, and its interval tops out at "
     "0.300, clear of the 0.600 lower bound on the overall figure."
     + HEADLINE + " Slice 'wide' has the same figure on 31 items and was "
     "passed over because it has an interval that reaches that bound."),
    # Several passed over, each for its own reason.
    ([_slice_row("flip", 5, -0.8, kind="fixed"),
      _slice_row("rare", 40, -0.05, kind="undefined"),
      _slice_row("wide", 31, 0.05, -0.5, 0.7),
      _slice_row("a", 60, 0.1, -0.1, 0.3), _slice_row("flat", 40, NAN, kind="none")],
     "a",
     " Slice 'a' agrees at 0.100 on 60 items, and its interval tops out at "
     "0.300, clear of the 0.600 lower bound on the overall figure."
     + HEADLINE + " 3 slices with figures as low or lower were passed over, "
     "because each holds fewer than 30 items, has no interval or has an "
     "interval that reaches that bound."),
    # Three that count, and a thin one that sits below too. Changed in
    # 0.7.0. The summary left 'thin' out only because 'a' was counted.
    ([_slice_row("a", 60, 0.1, -0.1, 0.3), _slice_row("b", 60, 0.2, -0.1, 0.3),
      _slice_row("c", 60, 0.3, -0.1, 0.4), _slice_row("thin", 9, 0.4, 0.3, 0.5)],
     "a",
     " Worst slice 'a' agrees at 0.100 on 60 items, and its interval tops out "
     "at 0.300, clear of the 0.600 lower bound on the overall figure."
     + HEADLINE + " 2 other slices of at least 30 items sit below that bound "
     "too. Slice 'thin' sits below that bound as well on 9 items, fewer than "
     "the 30 a slice needs before it is named."),
    # Only thin ones count, and a larger slice with a lower figure does not.
    ([_slice_row("rare", 40, -0.9, kind="undefined"),
      _slice_row("flip", 5, -0.8, kind="fixed"),
      _slice_row("x", 10, 0.1, -0.1, 0.3), _slice_row("y", 10, 0.2, -0.1, 0.3),
      _slice_row("b", 60, 0.9, 0.8, 1.0)],
     None,
     " Slice 'flip' agrees at -0.800 on 5 items, below the 0.600 lower bound "
     "on the overall figure. Every item in it carries the same two labels, "
     "whichever side gave which, so no resample can move that figure and it "
     "has no interval. That slice holds only 5 items, fewer than the 30 a "
     "slice needs before it is named as the worst, so treat the gap as "
     "provisional and grade more of them before acting. 2 other slices of "
     "fewer than 30 items sit below that bound too. Slice 'rare' has a lower "
     "figure, -0.900 on 40 items, and was passed over because it has no "
     "interval."),
    # Nothing counts, and the lowest slice has no interval.
    ([_slice_row("rare", 20, -0.05, kind="undefined"),
      _slice_row("a", 60, 0.65, 0.5, 0.8), _slice_row("b", 60, 0.9, 0.82, 1.0)],
     None,
     " No slice can be placed below the 0.600 lower bound on the overall "
     "figure, so the data cannot show that the judge does worse on any one "
     "slice." + NOT_EQUAL_NOTE + " Slice 'rare' agrees at -0.050 on 20 items "
     "and has no interval to place it with." + TOP_NOTE),
    ([_slice_row("rare", 20, -0.05, kind="undefined"),
      _slice_row("rarer", 25, 0.05, kind="undefined"),
      _slice_row("a", 60, 0.65, 0.5, 0.8)],
     None,
     " No slice can be placed below the 0.600 lower bound on the overall "
     "figure, so the data cannot show that the judge does worse on any one "
     "slice." + NOT_EQUAL_NOTE + " 2 slices have a figure below that bound "
     "and no interval to place them with." + TOP_NOTE),
    # The lowest slice runs wholly above the overall interval, so the two do
    # not overlap.
    ([_slice_row("a", 60, 0.9, 0.85, 0.95), _slice_row("b", 60, 0.95, 0.9, 1.0)],
     None,
     " No slice can be placed below the 0.600 lower bound on the overall "
     "figure, so the data cannot show that the judge does worse on any one "
     "slice." + NOT_EQUAL_NOTE + TOP_NOTE),
    # No slice carries both, as before.
    ([_slice_row("rare", 20, -0.05, kind="undefined"),
      _slice_row("flat", 40, NAN, kind="none")],
     None, " " + REFUSES_FOR_NO_FIGURE + TOP_NOTE),
], ids=["plain", "tie", "tie-with-a-wide-one", "passed-over", "three-count",
        "only-thin", "lowest-undefined", "two-undefined", "wholly-above",
        "no-figure"])
def test_the_slice_sentence_is_about_the_slice_the_rule_picked(
    rows, named, sentence
):
    r = _slice_result(rows)
    assert r.worst_slice == named
    assert r.slice_is_distinguishable is (named is not None)
    assert r.summary().endswith(sentence), r.summary()


@pytest.mark.parametrize("top, named", [(0.6, False), (0.5999, True)])
def test_a_slice_interval_that_ends_on_the_bound_is_not_below_it(top, named):
    r = _slice_result([
        _slice_row("a", 60, 0.1, -0.1, top), _slice_row("b", 60, 0.9, 0.8, 1.0),
    ])
    assert r.slice_is_distinguishable is named
    assert (REFUSES_FOR_OVERLAP in r.summary()) is not named


def _with_string_notes(result, notes):
    """The same table with its notes in a nullable string column."""
    table = result.by_slice.assign(note=pd.array(notes, dtype="string"))
    return dataclasses.replace(result, by_slice=table)


def test_a_missing_note_in_a_string_column_reads_as_no_note():
    """A by_slice saved to CSV and read back with convert_dtypes holds its
    empty notes as <NA> in a string column, and the slice rule raised on
    it. Slice 'a' tops out at 0.3 on 60 items, below the 0.6 lower bound,
    so it is named, as it is with the notes as plain strings."""
    plain = _slice_result([
        _slice_row("a", 60, 0.1, -0.1, 0.3), _slice_row("b", 60, 0.9, 0.8, 1.0),
    ])
    r = _with_string_notes(plain, [pd.NA, pd.NA])
    assert r.worst_slice == "a"
    assert r.slice_is_distinguishable is True
    assert r.summary() == plain.summary()


@pytest.mark.parametrize("note, named", [
    (pd.NA, None), (NOTE_SLICE_IDENTICAL, "f"),
], ids=["missing", "every-item-alike"])
def test_a_string_note_column_keeps_the_fixed_reading(note, named):
    """Slice 'f' has alpha -0.5 on 40 items and no interval. With the note
    that every item is alike, that alpha is fixed and below the 0.6 bound,
    so 'f' is named. With no note it is passed over, and 'b' sits above."""
    built = _slice_result([
        _slice_row("f", 40, -0.5, kind="fixed"),
        _slice_row("b", 60, 0.9, 0.8, 1.0),
    ])
    r = _with_string_notes(built, [note, pd.NA])
    assert r.worst_slice == named
    assert r.slice_is_distinguishable is (named is not None)
    assert isinstance(r.summary(), str)


def test_an_undefined_slice_is_passed_over_whatever_its_size():
    """300 items and 2 fails the judge missed. No interval comes back, so
    nothing places the slice, and the larger failing one is still named."""
    h, j, s = _with_slice("rare", [1] * 298 + [0] * 2, [1] * 300)
    r = judge_validation(h, j, slices=s, seed=0)
    rare = r.by_slice.iloc[0]
    assert rare["slice"] == "rare" and np.isnan(rare["ci_high"])
    assert r.worst_slice == "hard"
    assert r.summary().endswith(
        f" Slice 'rare' has a lower figure, {rare['agreement']:.3f} on 300 "
        f"items, and was passed over because it has no interval."
    )


def test_a_fixed_slice_above_the_overall_bound_is_not_named():
    """The judge can be bad enough everywhere that a fixed slice does not
    stand out. The sentence does not say the slice sits below."""
    r = _slice_result([
        _slice_row("f", 40, -0.5, kind="fixed"),
        _slice_row("flat", 40, NAN, kind="none"),
    ], low=-0.6, high=-0.2)
    assert r.worst_slice is None
    assert r.summary().endswith(
        " No slice can be placed below the -0.600 lower bound on the overall "
        "figure, so the data cannot show that the judge does worse on any one "
        "slice." + NOT_EQUAL_NOTE + TOP_NOTE
    )


def test_a_table_built_by_hand_without_notes_still_reads():
    """0.6.0's rule read only the figures and the bounds, so a by_slice built
    by hand with no note column worked. It still does, and with no note a
    slice with no interval is passed over, since nothing says it is fixed."""
    rows = [
        _slice_row("f", 40, -0.5, kind="fixed"),
        _slice_row("a", 60, 0.1, -0.1, 0.3), _slice_row("b", 60, 0.9, 0.8, 1.0),
    ]
    r = _slice_result([
        {k: v for k, v in row.items() if k != "note"} for row in rows
    ])
    assert r.slice_is_distinguishable is True
    assert r.worst_slice == "a"
    assert r.summary().endswith(
        " Slice 'a' agrees at 0.100 on 60 items, and its interval tops out at "
        "0.300, clear of the 0.600 lower bound on the overall figure."
        + HEADLINE + " Slice 'f' has a lower figure, -0.500 on 40 items, and "
        "was passed over because it has no interval."
    )
    # With the note, the same slice is fixed and is the one named.
    assert _slice_result(rows).worst_slice == "f"


def test_the_slice_rule_needs_an_interval_on_the_overall_figure():
    h, j, s = _with_slice("flip", [0] * 35, [1] * 35)
    r = judge_validation(h, j, slices=s, n_boot=0)
    assert r.slice_is_distinguishable is False
    assert r.worst_slice is None
    assert REFUSES_FOR_NO_INTERVAL in r.summary()


def _brute_slice_rule(rows, low):
    """The rule in a plain loop. Returns the slice to name, or None, and the
    thin slice to call provisional, or None."""
    best = {True: None, False: None}
    for row in rows:
        if row["agreement"] != row["agreement"]:
            continue
        if row["ci_high"] == row["ci_high"]:
            counts = row["ci_high"] < low
        else:
            counts = (
                row["note"] == NOTE_SLICE_IDENTICAL and row["agreement"] < low
            )
        if not counts:
            continue
        big = row["n_items"] >= SLICE_MINIMUM
        if best[big] is None or row["agreement"] < best[big]["agreement"]:
            best[big] = row
    if best[True] is not None:
        return best[True], None
    return None, best[False]


def test_every_slice_sentence_is_true_on_random_tables():
    """Mixed tables, with each claim in the sentence checked against them."""
    rng = np.random.default_rng(1107)
    seen = set()
    for _ in range(3000):
        rows = []
        for k in range(int(rng.integers(2, 7))):
            kind = str(rng.choice(["interval", "fixed", "undefined", "none"],
                                  p=[0.55, 0.15, 0.2, 0.1]))
            count = int(rng.choice([2, 5, 12, 29, 30, 31, 80]))
            # One decimal, so ties are common.
            alpha = round(float(rng.uniform(-0.9, 1.0)), 1)
            low = high = NAN
            if kind == "fixed":
                alpha = -1 + 1 / count
            elif kind == "none":
                alpha = NAN
            elif kind == "interval":
                low = alpha - float(rng.uniform(0.05, 0.6))
                high = min(1.0, alpha + float(rng.uniform(0.05, 0.6)))
            rows.append(_slice_row(f"s{k}", count, alpha, low, high, kind))
        low = round(float(rng.uniform(-0.8, 0.8)), 2)
        r = _slice_result(rows, low=low, high=low + 0.15)
        table = list(r.by_slice.to_dict("records"))
        by_name = {row["slice"]: row for row in table}
        named, thin = _brute_slice_rule(table, low)
        alphas = [x["agreement"] for x in table if x["agreement"] == x["agreement"]]

        assert r.worst_slice == (named["slice"] if named else None)
        assert r.slice_is_distinguishable is (named is not None)
        text = r.summary()
        assert ("provisional" in text) is (thin is not None)
        assert (REFUSES_A_SLICE in text) is (named is None and thin is None)

        lead = named or thin
        if lead:
            opened = re.search(r"(Worst slice|Slice) '(s\d)' agrees at", text)
            assert opened.group(2) == lead["slice"]
            lowest = sorted(alphas)
            alone = len(lowest) == 1 or lowest[1] > lead["agreement"]
            assert (opened.group(1) == "Worst slice") is (
                named is not None and lowest[0] == lead["agreement"] and alone
            )
            seen.add(opened.group(1))
            assert ("no resample can move that figure" in text) is (
                lead["note"] == NOTE_SLICE_IDENTICAL
            )
        overlap = re.search(r"The lowest slice '(s\d)' runs up to", text)
        if overlap:
            row = by_name[overlap.group(1)]
            assert row["agreement"] == min(alphas)
            assert row["ci_high"] >= low and row["ci_low"] <= low + 0.15
            seen.add("overlap")
        if "No slice carries both" in text:
            assert all(
                row["ci_high"] != row["ci_high"]
                and row["note"] != NOTE_SLICE_IDENTICAL
                for row in table if row["agreement"] == row["agreement"]
            )
            seen.add("none")
        if "No slice can be placed below" in text:
            seen.add("universal")

        def counts(row):
            return _brute_slice_rule([row], low) != (None, None)

        also = [
            row for row in table
            if lead and row is not lead and row["slice"] != lead["slice"]
            and counts(row)
            and (row["n_items"] >= 30) == (lead["n_items"] >= 30)
        ]
        one = re.search(r"Slice '(s\d)' sits below that bound too, on (\d+)", text)
        many = re.search(r"(\d+) other slices of", text)
        assert bool(one) is (len(also) == 1)
        assert bool(many) is (len(also) > 1)
        if one:
            assert also[0]["slice"] == one.group(1)
            assert also[0]["n_items"] == int(one.group(2))
            seen.add("also-one")
        if many:
            assert int(many.group(1)) == len(also)
            seen.add("also-many")

        passed = [
            row for row in table
            if lead and row["slice"] != lead["slice"]
            and row["agreement"] <= lead["agreement"]
            and row["slice"] not in {x["slice"] for x in also}
        ]
        one = re.search(
            r"Slice '(s\d)' has (a lower|the same) figure.*? was passed over "
            r"because it ([^.]*)\.", text)
        many = re.search(
            r"(\d+) slices with figures as low or lower were passed over, "
            r"because each ([^.]*)\.", text)
        assert bool(one) is (len(passed) == 1)
        assert bool(many) is (len(passed) > 1)
        reasons = {
            "holds fewer than 30 items":
                lambda row: named is not None and row["n_items"] < 30,
            "has no interval": lambda row: row["ci_high"] != row["ci_high"],
            "has an interval that reaches that bound":
                lambda row: row["ci_high"] >= low,
        }
        if one:
            row = by_name[one.group(1)]
            assert row["slice"] == passed[0]["slice"]
            assert (one.group(2) == "a lower") is (
                row["agreement"] < lead["agreement"]
            )
            assert reasons[one.group(3)](row)
            seen.add("passed-one")
        if many:
            assert int(many.group(1)) == len(passed)
            given = [k for k in reasons if k in many.group(2)]
            assert given
            for row in passed:
                assert any(reasons[k](row) for k in given)
            seen.add("passed-many")
    assert seen == {
        "Worst slice", "Slice", "overlap", "none", "universal", "also-one",
        "also-many", "passed-one", "passed-many",
    }


def test_the_named_slice_does_not_depend_on_the_table_order():
    """by_slice stays editable, and the lowest is found by its figure."""
    h, j, s = _with_slice("swap", [0, 1] * 50, [1, 0] * 50)
    r = judge_validation(h, j, slices=s, seed=0)
    turned = dataclasses.replace(
        r, by_slice=r.by_slice.iloc[::-1].reset_index(drop=True)
    )
    assert turned.worst_slice == r.worst_slice == "swap"
    assert turned.summary() == r.summary()


# --------------------------------------------------------------------------
# 0.7.0 wave 11. Baseline ids of mixed types. Rater 7 entered as 7 in one
# file and '7' in the other passed the one-rating-per-rater check and agreed
# with itself, at human-human alpha 1.000.
# --------------------------------------------------------------------------

def _two_rater_baseline():
    return pd.DataFrame({
        "item_id": [0, 0, 1, 1, 2, 2, 3, 3],
        "cluster_id": [0, 0, 1, 1, 2, 2, 3, 3],
        "rater_id": [7, 8] * 4,
        "rating": ["x", "x", "y", "y", "x", "y", "y", "y"],
    })


@pytest.mark.parametrize("column, row, text, other", [
    ("rater_id", 1, "7", "7"),
    ("cluster_id", 3, "1", "0"),
    ("item_id", 3, "1", "0"),
])
def test_baseline_refuses_ids_of_mixed_types(column, row, text, other):
    frame = _two_rater_baseline()
    frame[column] = frame[column].astype(object)
    frame.loc[row, column] = text
    with pytest.raises(ValueError) as refused:
        judge_validation(
            ["x", "y", "x", "y"], ["x", "y", "y", "y"], item_ids=[0, 1, 2, 3],
            human_baseline=frame, ties="category", seed=0,
        )
    assert str(refused.value) == (
        f"human_baseline {column} must not mix strings with other types, got "
        f"{text!r} (str) and {other} (int). Convert the column to one type, "
        f"so that the same id cannot end up as two different ones."
    )


def test_baseline_refuses_item_ids_of_mixed_types():
    """item 1 and item '1' passed the check that each item is named once."""
    with pytest.raises(ValueError) as refused:
        judge_validation(
            ["x", "y", "x", "y", "x"], ["x", "y", "y", "y", "x"],
            item_ids=[0, 1, 2, 3, "1"],
            human_baseline=_two_rater_baseline(), ties="category", seed=0,
        )
    assert str(refused.value) == (
        "item_ids must not mix strings with other types, got '1' (str) and 0 "
        "(int). Convert the ids to one type, so that the same id cannot end "
        "up as two different ones."
    )


def test_baseline_ids_of_one_kind_run():
    """Text ids throughout, and whole numbers beside floats, as before."""
    frame = _two_rater_baseline()
    labels = (["x", "y", "x", "y"], ["x", "y", "y", "y"])
    plain = judge_validation(
        *labels, item_ids=[0, 1, 2, 3], human_baseline=frame,
        ties="category", seed=0,
    )
    as_text = frame.assign(
        **{c: frame[c].astype(str) for c in ("item_id", "cluster_id", "rater_id")}
    )
    texts = judge_validation(
        *labels, item_ids=["0", "1", "2", "3"], human_baseline=as_text,
        ties="category", seed=0,
    )
    floats = frame.assign(cluster_id=pd.Series(
        [0, 0.0, 1, 1.0, 2, 2, 3, 3], dtype=object
    ))
    numbers_mixed = judge_validation(
        *labels, item_ids=[0, 1, 2, 3], human_baseline=floats,
        ties="category", seed=0,
    )
    assert texts.summary() == plain.summary() == numbers_mixed.summary()


# --------------------------------------------------------------------------
# 0.7.0 wave 11. The baseline bootstrap draws in blocks.
# --------------------------------------------------------------------------

def _clustered_baseline(n_items, n_clusters, seed, labels=("x", "y", "z")):
    """Three humans and a judge, items in clusters of unequal size."""
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, len(labels), n_items)

    def noisy(rate):
        miss = rng.random(n_items) < rate
        return np.where(miss, rng.integers(0, len(labels), n_items), truth)

    judge = noisy(0.2)
    raters = [noisy(0.15) for _ in range(3)]
    cluster = rng.integers(0, n_clusters, n_items)
    names = np.array(labels, dtype=object)
    frame = pd.DataFrame({
        "item_id": np.tile(np.arange(n_items), 3),
        "cluster_id": np.tile(cluster, 3),
        "rater_id": np.repeat(["r1", "r2", "r3"], n_items),
        "rating": names[np.concatenate(raters)],
    })
    return names[raters[0]], names[judge], frame


def _full_matrix_interval(judge, frame, n_boot, seed, confidence=0.95):
    """The interval from one index matrix over clusters, with each alpha
    from its definition on the rows of every draw."""
    codes, _ = pd.factorize(frame["cluster_id"])
    n_clusters = int(codes.max()) + 1
    idx = np.random.default_rng(seed).integers(
        0, n_clusters, size=(n_boot, n_clusters)
    )
    values, rating = np.unique(
        frame["rating"].to_numpy().astype(str), return_inverse=True
    )
    items = frame["item_id"].to_numpy()
    judge_code = np.searchsorted(values, judge.astype(str))[items]

    def alpha(pairs_a, pairs_b, weight, n_ratings):
        # Ordered pairs within a unit, each weighted by 1 / (m - 1).
        table = np.zeros((values.size, values.size))
        np.add.at(table, (pairs_a, pairs_b), weight)
        marginal = table.sum(axis=1)
        n = marginal.sum()
        assert n == pytest.approx(n_ratings)
        observed = table.sum() - np.trace(table)
        expected = (n ** 2 - (marginal ** 2).sum()) / (n - 1)
        return 1 - observed / expected

    by_cluster = [np.flatnonzero(codes == c) for c in range(n_clusters)]
    out = []
    for draw in idx:
        rows = np.concatenate([by_cluster[c] for c in draw])
        # Judge against each human label, two ratings to a unit.
        h, j = rating[rows], judge_code[rows]
        judge_human = alpha(np.r_[h, j], np.r_[j, h], 1.0, 2 * rows.size)
        # Three humans to an item. Rows of an item sit n_items apart.
        firsts = [by_cluster[c][by_cluster[c] < judge.size] for c in draw]
        first = np.concatenate(firsts)
        three = np.stack([rating[first + k * judge.size] for k in range(3)])
        a = np.concatenate([three[p] for p in (0, 0, 1, 1, 2, 2)])
        b = np.concatenate([three[p] for p in (1, 2, 0, 2, 0, 1)])
        human_human = alpha(a, b, 0.5, 3 * first.size)
        out.append(judge_human - human_human)
    tail = 100 * (1 - confidence) / 2
    return np.percentile(out, [tail, 100 - tail])


@pytest.mark.parametrize("budget", [None, 1, 1000, 12345])
def test_the_baseline_interval_is_the_same_in_any_block_size(
    budget, monkeypatch
):
    import evalaudit.judge as judge_module

    if budget is not None:
        monkeypatch.setattr(judge_module, "_BLOCK_BUDGET", budget)
    human, judge, frame = _clustered_baseline(90, 40, seed=3)
    r = judge_validation(
        human, judge, item_ids=np.arange(90), human_baseline=frame,
        ties="category", n_boot=300, seed=17,
    )
    low, high = _full_matrix_interval(judge, frame, 300, seed=17)
    assert r.baseline_ci_low == pytest.approx(low, abs=1e-12)
    assert r.baseline_ci_high == pytest.approx(high, abs=1e-12)
    assert r.baseline_n_boot_usable == 300


def test_the_baseline_bootstrap_holds_memory_within_its_budget():
    """One index matrix of every resample took 31 bytes for each cluster and
    resample, so 4,000 clusters and 2,000 resamples peaked near 245 MB."""
    import tracemalloc

    n = 4000
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 2, n)
    sides = [np.where(rng.random(n) < 0.9, truth, 1 - truth) for _ in range(3)]
    frame = pd.DataFrame({
        "item_id": np.r_[np.arange(n), np.arange(n)],
        "cluster_id": np.r_[np.arange(n), np.arange(n)],
        "rater_id": ["x"] * n + ["y"] * n,
        "rating": np.r_[sides[0], sides[1]],
    })

    def peak(**baseline):
        tracemalloc.start()
        try:
            judge_validation(sides[0], sides[2], n_boot=2000, seed=0, **baseline)
            return tracemalloc.get_traced_memory()[1] / 2 ** 20
        finally:
            tracemalloc.stop()

    without = peak()
    with_one = peak(item_ids=np.arange(n), human_baseline=frame, ties="category")
    assert with_one < without + 40
    assert with_one < 110


# --------------------------------------------------------------------------
# 0.7.0 wave 11. The docs give the rate at which a uniform judge gets a slice
# named. The figures come from the table recorded in the study script.
# --------------------------------------------------------------------------

def _slice_study_rows():
    text = (
        Path(__file__).resolve().parents[1] / "examples"
        / "slice_naming_study.py"
    ).read_text(encoding="utf-8")
    rows = {}
    for line in text.splitlines():
        m = re.match(
            r"\s+(0\.\d\d)\s+(0\.\d\d)\s+(\d+)\s+(\d+) \| (\S+)\s+(\S+)", line
        )
        if m:
            key = (float(m[1]), float(m[2]), int(m[3]), int(m[4]))
            rows[key] = (float(m[5]), float(m[6]))
    assert len(rows) == 19
    return rows


def test_the_slice_docs_give_the_measured_naming_rates():
    rows = _slice_study_rows()
    doc = JudgeValidation.slice_is_distinguishable.__doc__
    for slices, items in ((5, 30), (10, 30), (20, 30), (40, 30), (10, 50)):
        low, high = (
            100 * rows[(accuracy, 0.5, slices, items)][0]
            for accuracy in (0.85, 0.95)
        )
        assert re.search(
            rf"^\s+{slices}\s+{items}\s+{low:.1f}%\s+{high:.1f}%$", doc, re.M
        ), (slices, items)
    flat = " ".join(doc.split())
    for phrase in (
        f"{100 * rows[(0.85, 0.2, 10, 30)][0]:.1f}% of evals at 10 slices of 30",
        f"and {100 * rows[(0.85, 0.2, 40, 30)][0]:.1f}% at 40.",
        f"With 100 items in each of 40 slices the rate was "
        f"{100 * rows[(0.85, 0.5, 40, 100)][0]:.1f}%.",
        "examples/slice_naming_study.py",
    ):
        assert phrase in flat, phrase
    # The sentence on where the rate passes 5%, checked against every row.
    above = {
        (accuracy, slices) for (accuracy, ones, slices, items), (named, _)
        in rows.items() if ones == 0.5 and items == 30 and named > 0.05
    }
    assert above == {(0.85, 20), (0.85, 40), (0.95, 40)}
    assert (
        "That is above 5% at 20 slices with the 85% judge, and at 40 slices "
        "with either one."
    ) in flat


def test_the_slice_docs_give_the_measured_provisional_rates():
    """A slice under 30 items is never named, and the summary calls it
    provisional instead. That happens by chance far more often, and the docs
    say how often, from the thin rows of the same study."""
    rows = _slice_study_rows()
    flat = " ".join(JudgeValidation.slice_is_distinguishable.__doc__.split())
    thin = [
        100 * rows[(0.85, 0.5, slices, items)][1]
        for slices, items in ((10, 20), (20, 10), (40, 5))
    ]
    assert (
        f"Thin slices are called provisional by chance far more often. With "
        f"the 85% judge one was in {thin[0]:.1f}% of evals at 10 slices of 20 "
        f"items, {thin[1]:.1f}% at 20 slices of 10 and {thin[2]:.1f}% at 40 "
        f"slices of 5."
    ) in flat
    # No row of 30 items or more has a thin slice to call provisional.
    assert all(
        provisional == 0 for (_, _, _, items), (_, provisional) in rows.items()
        if items >= 30
    )
    # The advice on when to check a named slice covers the lopsided row at
    # 10 slices, which is above 5%.
    assert rows[(0.85, 0.2, 10, 30)][0] > 0.05
    assert "when there are 10 or more, check a named slice" in flat


# --------------------------------------------------------------------------
# 0.7.0. Labels given as float32 or float16 are read as stored, the way
# score_ci reads scores, and keep their type from every storage. A narrow
# label and a wider number are one label when the wider number stored in
# the narrow type gives the narrow label. float32 label arrays used to be
# widened, so 0.7 read as 0.69999999 and missed a float64 0.7, while a
# list of np.float32 was read at float32 precision. The two storages
# disagreed.
# --------------------------------------------------------------------------

_NARROW_LABELS = {
    "array": lambda v, kind: np.asarray(v, dtype=kind),
    "Series": lambda v, kind: pd.Series(np.asarray(v, dtype=kind)),
    "categorical Series": lambda v, kind: pd.Series(
        np.asarray(v, dtype=kind)
    ).astype("category"),
    "list of scalars": lambda v, kind: list(np.asarray(v, dtype=kind)),
    "masked array": lambda v, kind: np.ma.MaskedArray(np.asarray(v, dtype=kind)),
    "0-d arrays": lambda v, kind: [np.array(x) for x in np.asarray(v, dtype=kind)],
}


def _judge_figures(r):
    return (r.agreement, r.ci_low, r.ci_high, r.accuracy, r.n_items,
            r.n_shared_labels)


def _same_figures(r, expected):
    # assert_equal counts NaN in the same place as equal.
    np.testing.assert_equal(_judge_figures(r), _judge_figures(expected))


@pytest.mark.parametrize("level", ["nominal", "ordinal", "interval"])
@pytest.mark.parametrize("store", list(_NARROW_LABELS) + ["Float32 Series"])
@pytest.mark.parametrize("kind", [np.float32, np.float16])
def test_narrow_tenths_match_the_judges_float64_tenths(kind, store, level):
    """Human labels in tenths come as float32 or float16 and the judge's as
    float64. Each judge tenth stored in the narrow type gives the human's
    narrow tenth, so the two are one label, from every storage. At the
    nominal and ordinal levels the result is the one two float64 inputs
    give. At the interval level distances are read between stored values,
    so it is the one two inputs give with both in the narrow type."""
    if store == "Float32 Series" and kind is np.float16:
        pytest.skip("pandas has no Float16 dtype")
    if store == "categorical Series" and kind is np.float16:
        pytest.skip("pandas has no float16 categories")
    rng = np.random.default_rng(6)
    human = rng.integers(1, 8, 60) / 10
    judge = np.where(rng.random(60) < 0.75, human, rng.integers(1, 8, 60) / 10)
    assert set(judge.tolist()) <= set(human.tolist())
    if level == "interval":
        wide = (human.astype(kind).astype(float), judge.astype(kind).astype(float))
    else:
        wide = (human, judge)
    expected = judge_validation(*wide, level=level, seed=0, n_boot=200)
    if store == "Float32 Series":
        given = pd.Series(human, dtype="Float32")
    else:
        given = _NARROW_LABELS[store](human, kind)
    r = judge_validation(given, judge, level=level, seed=0, n_boot=200)
    _same_figures(r, expected)
    reference = kref.alpha(reliability_data=np.vstack(wide),
                           level_of_measurement=level)
    assert r.agreement == pytest.approx(reference, abs=1e-12)


@pytest.mark.parametrize("level", ["nominal", "ordinal", "interval"])
def test_float32_labels_read_alike_from_an_array_and_a_list(level):
    """float32 0.7 and the next float32 above it are two stored values, so
    two labels, from an array and from a list of np.float32 alike, and one
    item in 40 disagrees. At the ordinal and interval levels they used to
    be widened and read as two labels from an array, and read at 4 float32
    ulps and merged into one from a list, so accuracy was 0.975 against
    1.0. The figures are the ones the stored values give as float64
    numbers, and here the ones the decimals they print as give, since one
    label out of 80 differs and alpha does not depend on by how much."""
    seven = np.float32(0.7)
    above = np.nextafter(seven, np.float32(1))
    human = np.full(40, seven)
    judge = human.copy()
    judge[0] = above
    from_arrays = judge_validation(human, judge, level=level, seed=0, n_boot=200)
    from_lists = judge_validation(list(human), list(judge), level=level, seed=0,
                                  n_boot=200)
    _same_figures(from_arrays, from_lists)
    assert from_arrays.accuracy == 39 / 40
    wide = judge_validation(human.astype(float), judge.astype(float),
                            level=level, seed=0, n_boot=200)
    _same_figures(from_arrays, wide)
    decimals = judge_validation(
        [0.7] * 40, [0.70000005] + [0.7] * 39, level=level, seed=0, n_boot=200,
    )
    _same_figures(from_arrays, decimals)


@pytest.mark.parametrize("kind", [np.float32, np.float16])
def test_a_narrow_human_baseline_matches_the_judges_float64_labels(kind):
    """The baseline frame's ratings are read as the judge's labels are, so
    the judge's float64 0.1 stored in the narrow type gives the frame's
    0.1, and the two are one label. The labels first and second are coded
    0.1 and 0.2. Every figure, the headline and the baseline, is the one
    float64 labels give, since the baseline is nominal."""
    frame, judge_labels = judge_a_little_ahead_in_every_cluster()
    code = {"first": 0.1, "second": 0.2}
    frame = frame.assign(rating=frame["rating"].map(code).astype(float))
    judge_labels = judge_labels.map(code).astype(float)
    expected = validate_with_baseline(frame, judge_labels, ties="category")
    narrow = frame.assign(rating=frame["rating"].astype(kind))
    assert not np.array_equal(narrow["rating"].to_numpy(dtype=float),
                              frame["rating"].to_numpy())
    result = validate_with_baseline(narrow, judge_labels, ties="category")
    np.testing.assert_equal(every_figure(result), every_figure(expected))


# --------------------------------------------------------------------------
# 0.7.0. The rule for float32 and float16 labels worked through the cases
# that broke the rules before it.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("level", ["nominal", "ordinal", "interval"])
@pytest.mark.parametrize("kind", [np.float16, np.float32])
def test_narrow_labels_beside_their_float64_copy_agree_on_every_item(kind, level):
    """The judge's labels are the human's float16 or float32 labels widened
    to float64, the same stored numbers. Each pair is one label, so
    accuracy and alpha are 1, as for the float64 copy beside itself.
    Reading the narrow side as the decimals it prints as gave accuracy 0
    at the nominal level."""
    human = np.random.default_rng(0).choice([0.1, 0.2, 0.3, 0.7], 60).astype(kind)
    copy = human.astype(float)
    r = judge_validation(human, copy, level=level, seed=0, n_boot=100)
    expected = judge_validation(copy, copy, level=level, seed=0, n_boot=100)
    _same_figures(r, expected)
    assert r.accuracy == 1.0
    assert r.agreement == 1.0
    _same_figures(judge_validation(list(human), list(copy), level=level,
                                   seed=0, n_boot=100), expected)


@pytest.mark.parametrize("level", ["nominal", "ordinal", "interval"])
@pytest.mark.parametrize("kind", [np.float16, np.float32])
def test_narrow_labels_read_alike_from_an_array_and_a_list(kind, level):
    """Every storage of the same narrow labels gives the same figures, an
    array, a list of numpy values and a list mixed with plain floats that
    the narrow type stores as the same values."""
    rng = np.random.default_rng(7)
    tenths = rng.integers(1, 8, 50) / 10
    judge = np.where(rng.random(50) < 0.7, tenths, rng.integers(1, 8, 50) / 10)
    human = tenths.astype(kind)
    from_array = judge_validation(human, judge, level=level, seed=0, n_boot=100)
    _same_figures(judge_validation(list(human), list(judge), level=level,
                                   seed=0, n_boot=100), from_array)
    mixed = [human[i] if i % 2 else float(tenths[i]) for i in range(50)]
    _same_figures(judge_validation(mixed, judge, level=level, seed=0,
                                   n_boot=100), from_array)


@pytest.mark.parametrize("given", ["array.array", "memoryview"])
def test_a_buffer_of_float32_labels_is_read_as_float32(given):
    """array.array('f') and a memoryview of a float32 array carry their type
    through the buffer protocol. Read value by value, each label came out
    as a Python float, 0.699999988 for 0.7, which missed the judge's
    float32 0.7 given in a list."""
    import array

    labels = np.random.default_rng(3).choice([0.1, 0.3, 0.7], 40).astype(np.float32)
    held = (array.array("f", labels.tolist()) if given == "array.array"
            else memoryview(labels))
    for level in ("nominal", "interval"):
        r = judge_validation(held, list(labels), level=level, seed=0, n_boot=100)
        assert r.accuracy == 1.0
        _same_figures(r, judge_validation(labels, labels, level=level, seed=0,
                                          n_boot=100))
        _same_figures(judge_validation(held, labels.astype(float), level=level,
                                       seed=0, n_boot=100), r)


def test_a_baseline_column_of_0d_arrays_is_read_as_the_values_they_hold():
    """rater_agreement reads a rating held in a 0-d array as the value it
    holds, and so does the human baseline now. It refused the column."""
    n = 8
    truth = np.array([0.1, 0.2, 0.3, 0.1, 0.2, 0.3, 0.1, 0.2])
    rows = [(f"q{i}", f"c{i // 2}", r, truth[i]) for i in range(n)
            for r in ("h1", "h2")]
    base = pd.DataFrame(rows, columns=["item_id", "cluster_id", "rater_id",
                                       "rating"])
    ids = [f"q{i}" for i in range(n)]
    expected = judge_validation(truth, truth, item_ids=ids, human_baseline=base,
                                ties="category", seed=0, n_boot=50)
    for wrap in (lambda v: np.array(v), lambda v: np.array(np.float32(v))):
        held = base.assign(rating=pd.Series([wrap(v) for v in base["rating"]],
                                            dtype=object))
        r = judge_validation(truth, truth, item_ids=ids, human_baseline=held,
                             ties="category", seed=0, n_boot=50)
        np.testing.assert_equal(every_figure(r), every_figure(expected))


# --------------------------------------------------------------------------
# 0.7.0 round 6. The refusal for labels that mix strings with other values
# printed a string held in a 0-d array as np.str_('a') (str_), in
# judge_validation's human and judge and in a human_baseline rating column.
# It prints the plain Python value and type, as for a plain string.
# --------------------------------------------------------------------------

_MIXED_TAIL = (
    "Convert them to one type first, because a string and a number that "
    "look alike cannot be matched without guessing."
)


@pytest.mark.parametrize("held", [np.array, np.str_, str],
                         ids=["0-d array", "numpy string", "plain string"])
@pytest.mark.parametrize("side", ["human", "judge"])
def test_a_mixed_label_refusal_prints_the_plain_string(side, held):
    text = [held("a"), 0.2, 0.1, 0.2]
    numbers = [0.1, 0.2, 0.1, 0.2]
    human, judge = (text, numbers) if side == "human" else (numbers, text)
    with pytest.raises(ValueError) as refused:
        judge_validation(human, judge, seed=0, n_boot=50)
    assert str(refused.value) == (
        f"{side} must not mix strings with other values at level='nominal', "
        f"got 'a' (str) and 0.2 (float). {_MIXED_TAIL}"
    )


@pytest.mark.parametrize("held", [np.array, np.str_, str],
                         ids=["0-d array", "numpy string", "plain string"])
def test_a_text_baseline_refusal_prints_the_plain_string(held):
    """A baseline whose ratings are text beside numeric judge labels."""
    truth = [0.1, 0.2, 0.3, 0.1, 0.2, 0.3, 0.1, 0.2]
    rows = [(f"q{i}", f"c{i // 2}", r, held(str(truth[i])))
            for i in range(8) for r in ("h1", "h2")]
    base = pd.DataFrame(rows, columns=["item_id", "cluster_id", "rater_id",
                                       "rating"])
    base["rating"] = pd.Series(list(base["rating"]), dtype=object)
    with pytest.raises(ValueError) as refused:
        judge_validation(truth, truth, item_ids=[f"q{i}" for i in range(8)],
                         human_baseline=base, ties="category", seed=0,
                         n_boot=50)
    assert str(refused.value) == (
        f"rating must not mix strings with other values at level='nominal', "
        f"got '0.1' (str) and 0.1 (float). {_MIXED_TAIL}"
    )


# --------------------------------------------------------------------------
# 0.7.0 round 6. A wider number is the same label as a float32 label when it
# stored as float32 gives that label. Two float64 labels that both store as
# one float32 label are one label when that float32 label is among the
# labels a figure reads, and two labels when it is not. A slice's figures
# read the slice's labels. Expected figures are counted by hand and come
# from krippendorff on labels merged by hand.
# --------------------------------------------------------------------------

_CAST = float(np.float32(0.1))  # 0.10000000149011612, a float64


@pytest.mark.parametrize("extra, matches, merged", [
    (None, 4, False),
    ((np.float32(0.1), 0.1), 6, True),
    ((0.1, 0.1), 5, False),
], ids=["no float32", "float32 0.1", "float64 0.1"])
def test_two_float64_labels_are_one_beside_a_float32_label(extra, matches,
                                                           merged):
    human = [_CAST, 0.2, 0.3, 0.2, 0.3, 0.2]
    judge = [0.1, 0.2, 0.3, 0.3, 0.3, 0.2]
    if extra is not None:
        human.append(extra[0])
        judge.append(extra[1])
    # Merged, every label that stores as the float32 0.1 is 0.1.
    by_hand = [0.1 if merged and float(v) == _CAST else float(v) for v in human]
    r = judge_validation(human, judge, seed=0, n_boot=50)
    assert r.accuracy == pytest.approx(matches / len(human), abs=1e-12)
    reference = kref.alpha(reliability_data=np.array([by_hand, judge],
                                                     dtype=float),
                           level_of_measurement="nominal")
    assert r.agreement == pytest.approx(reference, abs=1e-12)


def test_a_slice_looks_for_the_float32_label_within_the_slice():
    """The float32 0.1 sits in slice y. The headline reads it, so _CAST and
    0.1 are one label there and item 0 matches. Slice x does not, so item 0
    is a miss there."""
    human = [_CAST, 0.2, 0.3, 0.2, 0.3, 0.2, np.float32(0.1), 0.2, 0.3, 0.2]
    judge = [0.1, 0.2, 0.3, 0.3, 0.3, 0.2, 0.1, 0.2, 0.3, 0.2]
    slices = ["x"] * 6 + ["y"] * 4
    r = judge_validation(human, judge, slices=slices, seed=0, n_boot=50)
    assert r.accuracy == pytest.approx(9 / 10, abs=1e-12)
    merged = [0.1, 0.2, 0.3, 0.2, 0.3, 0.2, 0.1, 0.2, 0.3, 0.2]
    assert r.agreement == pytest.approx(kref.alpha(
        reliability_data=np.array([merged, judge]),
        level_of_measurement="nominal",
    ), abs=1e-12)
    x = r.by_slice.set_index("slice").loc["x"]
    assert x["accuracy"] == pytest.approx(4 / 6, abs=1e-12)
    assert x["agreement"] == pytest.approx(kref.alpha(
        reliability_data=np.array([[_CAST] + merged[1:6], judge[:6]]),
        level_of_measurement="nominal",
    ), abs=1e-12)


def test_the_judge_docstring_states_the_cross_type_label_rule():
    doc = " ".join(judge_validation.__doc__.split())
    assert "0.10000000149011612 beside a float32 0.1" in doc
    assert "within the slice" in doc


# --------------------------------------------------------------------------
# 0.7.0 round 6. length_bias read a length given as bytes as a number, so
# b'11111' became 11111.0, as on 0.6.0. Bytes are refused with the row.
# --------------------------------------------------------------------------

def _length_rows():
    rng = np.random.default_rng(0)
    lengths = rng.integers(100, 400, size=(40, 2)).astype(float)
    picks = (lengths[:, 0] > lengths[:, 1]).astype(int)
    picks[:5] = 1 - picks[:5]
    return picks, [list(row) for row in lengths]


_BYTES_TAIL = (
    "Bytes are never read as numbers. Count the characters in each answer "
    "and pass the counts."
)


@pytest.mark.parametrize("cell", [
    b"11111", bytearray(b"11111"), np.bytes_(b"11111"), memoryview(b"11111"),
    np.array(b"11111"), np.array(b"11111", dtype=object),
    np.array([b"11111"]),
], ids=["bytes", "bytearray", "numpy bytes", "memoryview", "0-d array",
        "0-d object array", "one-element array"])
def test_a_length_given_as_bytes_is_refused(cell):
    picks, rows = _length_rows()
    rows[3][0] = cell
    with pytest.raises(ValueError) as refused:
        length_bias(picks, rows)
    assert str(refused.value) == (
        f"lengths must be numbers, got the bytes b'11111' in row 3 counting "
        f"from 0. {_BYTES_TAIL}"
    )


def test_lengths_given_as_bytes_are_refused_from_an_array_and_a_frame():
    picks, rows = _length_rows()
    as_bytes = np.array([[str(int(v)).encode() for v in row] for row in rows])
    assert as_bytes.dtype.kind == "S"
    first = as_bytes[0, 0].item()
    expected = (
        f"lengths must be numbers, got the bytes {first!r} in 40 of 40 rows, "
        f"the first in row 0 counting from 0. {_BYTES_TAIL}"
    )
    for given in (as_bytes, pd.DataFrame(as_bytes.astype(object),
                                         columns=["a", "b"])):
        with pytest.raises(ValueError) as refused:
            length_bias(picks, given)
        assert str(refused.value) == expected
    # The same counts as numbers are read as before.
    assert length_bias(picks, as_bytes.astype(float)).n == 40
    doc = " ".join(length_bias.__doc__.split())
    assert "A length given as bytes is refused, b'11111' included" in doc


def test_an_answer_given_as_bytes_is_quoted_briefly_as_bytes():
    text = b"The patient said " + b"more " * 2000
    with pytest.raises(ValueError) as refused:
        length_bias([1, 0], [[400, 380], [text, 420]])
    message = str(refused.value)
    assert message.startswith(
        "lengths must be numbers, got the bytes b'The patient said "
    )
    assert message.endswith(f"... in row 1 counting from 0. {_BYTES_TAIL}")
    assert len(message) < 200


# --------------------------------------------------------------------------
# 0.7.0 round 7. A numpy void holds raw bytes, and numpy reads
# np.void(b'11111') as 11111.0, as float() does. So length_bias fitted it
# as a length, as on 0.6.0. score_ci refuses such a value. length_bias now
# refuses it as bytes, as it refuses b'11111', and so a memoryview of a
# numpy array of bytes or of voids.
# --------------------------------------------------------------------------

def test_a_length_given_as_a_numpy_void_is_refused_as_score_ci_refuses_it():
    from evalaudit import score_ci

    cell = np.void(b"11111")
    # Why it has to be refused by name. numpy's cast reads it as a number.
    assert np.array([cell, 1.0], dtype=object).astype(float)[0] == 11111.0
    with pytest.raises(ValueError, match="got a value of type void"):
        score_ci([np.void(b"11"), 1.0, 2.0, 3.0], method="t")
    picks, rows = _length_rows()
    rows[3][0] = cell
    with pytest.raises(ValueError) as refused:
        length_bias(picks, rows)
    assert str(refused.value) == (
        f"lengths must be numbers, got the bytes b'11111' in row 3 counting "
        f"from 0. {_BYTES_TAIL}"
    )
    doc = " ".join(length_bias.__doc__.split())
    assert "a numpy void" in doc


@pytest.mark.parametrize("cell", [
    np.array(b"11111", dtype="V5"), np.array([b"11111"], dtype="V5"),
    np.array(np.void(b"11111"), dtype=object),
    memoryview(np.array([b"11111"])), memoryview(np.array(b"11111")),
    memoryview(np.array([b"11111"], dtype="V5")),
    memoryview(np.array(b"11111", dtype="V5")),
], ids=["0-d void array", "one-element void array",
        "0-d object array holding a void", "memoryview of a bytes array",
        "memoryview of a 0-d bytes array", "memoryview of a void array",
        "memoryview of a 0-d void array"])
def test_a_length_held_as_void_or_in_a_view_of_bytes_is_refused(cell):
    picks, rows = _length_rows()
    rows[3][0] = cell
    with pytest.raises(ValueError) as refused:
        length_bias(picks, rows)
    assert str(refused.value) == (
        f"lengths must be numbers, got the bytes b'11111' in row 3 counting "
        f"from 0. {_BYTES_TAIL}"
    )


def test_voids_in_several_rows_are_counted_and_numbers_still_read():
    picks, rows = _length_rows()
    for row in (5, 17, 30):
        rows[row][1] = np.void(str(int(rows[row][1])).encode())
    first = str(int(_length_rows()[1][5][1])).encode()
    with pytest.raises(ValueError) as refused:
        length_bias(picks, rows)
    assert str(refused.value) == (
        f"lengths must be numbers, got the bytes {first!r} in 3 of 40 rows, "
        f"the first in row 5 counting from 0. {_BYTES_TAIL}"
    )
    # A void with no bytes that read as a number is refused the same way,
    # where it used to get the generic message.
    picks, rows = _length_rows()
    rows[0][0] = np.void(5)
    with pytest.raises(ValueError) as refused:
        length_bias(picks, rows)
    assert str(refused.value) == (
        "lengths must be numbers, got the bytes b'\\x00\\x00\\x00\\x00\\x00' "
        f"in row 0 counting from 0. {_BYTES_TAIL}"
    )
    # Plain numbers read as before.
    picks, rows = _length_rows()
    assert length_bias(picks, rows).n == 40


# --------------------------------------------------------------------------
# 0.7.0 round 8. length_bias read a string that spells a number, such as
# '11111' or np.str_('11111'), as that number, as 0.6.0 did. score_ci
# refuses strings, and lengths now follow it. The refusal names the row and
# the column. A memoryview of numbers was refused with a message that
# printed a memory address, and one whose raw bytes spell digits was read as
# those digits. Python's float() reads any value that has no __float__ and
# exposes a buffer as the text its raw bytes spell, so such a value is now
# refused by its type, with the row. No length refusal prints a memory
# address or a default object repr.
# --------------------------------------------------------------------------

import array  # noqa: E402
import ctypes  # noqa: E402

_STRING_TAIL = (
    "Strings are never read as lengths, '1' included. Pass the counts as "
    "numbers."
)
_KIND_TAIL = "Count the characters in each answer and pass the counts."


def _string_refusal(text, where):
    return (
        f"lengths must be numbers, got the string {text!r} {where}. "
        f"{_STRING_TAIL}"
    )


def _kind_refusal(kind, where):
    return (
        f"lengths must be numbers, got a value of type {kind} {where}. "
        f"{_KIND_TAIL}"
    )


def _length_refusal(picks, lengths):
    with pytest.raises(ValueError) as refused:
        length_bias(picks, lengths)
    return str(refused.value)


def _held_in_object(value):
    """``value`` inside a 0-d object array."""
    held = np.empty((), dtype=object)
    held[()] = value
    return held


_STRING_CELLS = {
    "str": "11111",
    "numpy str": np.str_("11111"),
    "0-d array": np.array("11111"),
    "one-element array": np.array(["11111"]),
    "one-element 2-D array": np.array([["11111"]]),
    "0-d object array": _held_in_object("11111"),
    "one-element object array": np.array(["11111"], dtype=object),
    "0-d object array holding numpy str": _held_in_object(np.str_("11111")),
    "nested object arrays": _held_in_object(
        _held_in_object(np.array("11111"))
    ),
    "masked 0-d array, not masked": np.ma.array("11111", mask=False),
}


@pytest.mark.parametrize("cell", list(_STRING_CELLS.values()),
                         ids=list(_STRING_CELLS))
@pytest.mark.parametrize("row, column", [(3, 0), (7, 1)])
def test_a_length_given_as_a_numeric_string_is_refused_with_row_and_column(
    cell, row, column
):
    from evalaudit import score_ci

    # Why. score_ci never reads a string as a score.
    with pytest.raises(ValueError, match="Strings are never read as scores"):
        score_ci(["11", 1.0, 2.0, 3.0], method="t")
    picks, rows = _length_rows()
    rows[row][column] = cell
    expected = _string_refusal(
        "11111", f"in row {row}, column {column}, counting from 0"
    )
    assert _length_refusal(picks, rows) == expected
    assert _length_refusal(picks, [tuple(r) for r in rows]) == expected
    assert _length_refusal(picks, np.array(rows, dtype=object)) == expected
    assert _length_refusal(
        picks, pd.DataFrame(np.array(rows, dtype=object), columns=["a", "b"])
    ) == expected


@pytest.mark.parametrize("text", [
    "", "nan", " 12 ", "inf", "-5", "1e3", "long", "0", "١٢",
])
def test_every_string_is_refused_as_a_string_whatever_it_spells(text):
    """'nan' used to be refused as missing, '-5' as negative, and ' 12 '
    and Arabic-Indic digits were read as 12. Each is a string."""
    picks, rows = _length_rows()
    rows[3][0] = text
    assert _length_refusal(picks, rows) == _string_refusal(
        text, "in row 3, column 0, counting from 0"
    )


def _counts_as_text(rows):
    return np.array([[str(int(v)) for v in row] for row in rows])


def test_lengths_given_wholly_as_strings_are_refused_in_every_container():
    picks, rows = _length_rows()
    text = _counts_as_text(rows)
    assert text.dtype.kind == "U"
    expected = _string_refusal(
        str(text[0, 0]),
        "in 40 of 40 rows, the first in row 0, columns 0 and 1, counting "
        "from 0",
    )
    frame = pd.DataFrame(text, columns=["a", "b"])
    containers = {
        "array": text,
        "object array": text.astype(object),
        "masked array": np.ma.array(text, mask=np.zeros(text.shape, bool)),
        "list of lists": text.tolist(),
        "list of tuples": [tuple(row) for row in text.tolist()],
        "list of array rows": list(text),
        "numpy str cells": [[np.str_(v) for v in row] for row in text],
        "frame": frame,
        "object frame": frame.astype(object),
        "string dtype frame": frame.astype(pd.StringDtype("python")),
        "categorical frame": frame.astype("category"),
        "memoryview of the array": memoryview(text),
    }
    for name, given in containers.items():
        assert _length_refusal(picks, given) == expected, name
    # The same counts as numbers are read as before.
    assert length_bias(picks, text.astype(float)).n == 40


def test_a_string_column_beside_a_number_column_is_named():
    picks, rows = _length_rows()
    numbers = np.array(rows)
    frame = pd.DataFrame({
        "a": numbers[:, 0],
        "b": pd.array([str(int(v)) for v in numbers[:, 1]], dtype="string"),
    })
    assert _length_refusal(picks, frame) == _string_refusal(
        str(int(numbers[0, 1])),
        "in 40 of 40 rows, the first in row 0, column 1, counting from 0",
    )
    mixed = pd.DataFrame(numbers, columns=["a", "b"]).astype(object)
    mixed.loc[7, "b"] = np.str_("11111")
    mixed.loc[20, "a"] = "300"
    assert _length_refusal(picks, mixed) == _string_refusal(
        "11111", "in 2 of 40 rows, the first in row 7, column 1, counting "
        "from 0"
    )


def test_a_row_given_as_strings_is_refused_with_its_row():
    picks, rows = _length_rows()
    rows[3] = np.array(["11111", "200"])
    assert _length_refusal(picks, rows) == _string_refusal(
        "11111", "in row 3, columns 0 and 1, counting from 0"
    )
    picks, rows = _length_rows()
    rows[3] = pd.Series(["11111", 200], dtype=object)
    assert _length_refusal(picks, rows) == _string_refusal(
        "11111", "in row 3, column 0, counting from 0"
    )


def test_an_answer_text_as_a_length_is_refused_as_a_string_and_cut():
    text = "The patient said " + "more " * 2000
    message = _length_refusal([1, 0], [[400, 380], [text, 420]])
    assert message.startswith(
        "lengths must be numbers, got the string 'The patient said "
    )
    assert message.endswith(
        f"...' in row 1, column 0, counting from 0. {_STRING_TAIL}"
    )
    assert len(message) < 200


def test_a_generator_of_rows_holding_a_string_is_refused_before_reading():
    """A generator of rows is refused as a whole, so no value in it is read
    as a length, a string included."""
    picks, rows = _length_rows()
    rows[3][0] = "11111"
    for given in ((row for row in rows), map(list, rows)):
        message = _length_refusal(picks, given)
        assert message.startswith(
            "lengths must have two columns, one per option, got a"
        )


def test_audit_passes_the_string_refusal_on():
    from evalaudit import audit

    picks, rows = _length_rows()
    rows[3][0] = np.str_("11111")
    with pytest.raises(ValueError) as refused:
        audit(judge={"preferences": picks, "lengths": rows},
              config={"seed": 0})
    assert str(refused.value) == _string_refusal(
        "11111", "in row 3, column 0, counting from 0"
    )


def test_the_length_docstring_says_strings_are_refused():
    doc = " ".join(length_bias.__doc__.split())
    assert "A length given as a string is refused, '11111' included" in doc
    assert "A memoryview of numbers is refused" in doc


def _digits_in_raw_bytes():
    """An int32 whose four raw bytes spell '1234'. float() reads a value
    with no __float__ that exposes a buffer as the text of its bytes."""
    value = int.from_bytes(b"1234", "little")
    assert float(memoryview(np.array([value], dtype="<i4"))) == 1234.0
    return value


_VIEW_CELLS = {
    "float64": memoryview(np.array([11111.0])),
    "0-d float64": memoryview(np.array(11111.0)),
    "big-endian int32": memoryview(np.array([11111], dtype=">i4")),
    "bool": memoryview(np.array([True])),
    "unicode": memoryview(np.array(["11111"])),
    "array.array": memoryview(array.array("d", [11111.0])),
    "raw bytes that spell digits": memoryview(
        np.array([int.from_bytes(b"1234", "little")], dtype="<i4")
    ),
    "inside an object array": _held_in_object(
        memoryview(np.array([11111.0]))
    ),
}


@pytest.mark.parametrize("cell", list(_VIEW_CELLS.values()),
                         ids=list(_VIEW_CELLS))
@pytest.mark.parametrize("row, column", [(3, 0), (7, 1)])
def test_a_length_given_as_a_memoryview_of_numbers_is_refused_by_kind(
    cell, row, column
):
    _digits_in_raw_bytes()
    picks, rows = _length_rows()
    rows[row][column] = cell
    expected = _kind_refusal("memoryview", f"in row {row} counting from 0")
    for given in (rows, np.array(rows, dtype=object),
                  pd.DataFrame(np.array(rows, dtype=object))):
        message = _length_refusal(picks, given)
        assert message == expected
        assert "0x" not in message


@pytest.mark.parametrize("cell, kind", [
    (array.array("i", [int.from_bytes(b"1234", "little")]), "array"),
    (array.array("d", [11111.0]), "array"),
    (ctypes.c_int32(int.from_bytes(b"1234", "little")),
     type(ctypes.c_int32()).__name__),
    (ctypes.c_double(122.0), "c_double"),
], ids=["int array.array", "float array.array", "ctypes int", "ctypes float"])
def test_a_length_read_through_its_raw_bytes_is_refused_by_kind(cell, kind):
    picks, rows = _length_rows()
    rows[3][0] = cell
    assert _length_refusal(picks, rows) == _kind_refusal(
        kind, "in row 3 counting from 0"
    )


@pytest.mark.parametrize("cell", [
    array.array("B", b"11111"), array.array("b", b"11111"),
    (ctypes.c_char * 5)(*b"11111"),
], ids=["unsigned array.array", "signed array.array", "ctypes chars"])
def test_bytes_held_in_another_buffer_are_refused_as_bytes(cell):
    picks, rows = _length_rows()
    rows[3][0] = cell
    assert _length_refusal(picks, rows) == (
        f"lengths must be numbers, got the bytes b'11111' in row 3 counting "
        f"from 0. {_BYTES_TAIL}"
    )


def test_memoryviews_in_several_rows_are_counted():
    picks, rows = _length_rows()
    for row in (5, 17, 30):
        rows[row][1] = memoryview(np.array([rows[row][1]]))
    assert _length_refusal(picks, rows) == _kind_refusal(
        "memoryview", "in 3 of 40 rows, the first in row 5 counting from 0"
    )


class _NoRepr:
    """A class that keeps object's repr, which prints a memory address."""


@pytest.mark.parametrize("cell, kind", [
    (object(), "object"), (_NoRepr(), "_NoRepr"), (lambda: 1, "function"),
    ((x for x in [1]), "generator"), ([object()], "list"),
    ({"a": object()}, "dict"), (pd.Series([122.0]), "Series"),
    (np.array([[1, 2], [3, 4]]), "ndarray"),
], ids=["object", "class without repr", "function", "generator",
        "list holding an object", "dict holding an object",
        "one-element Series", "2-D array"])
def test_a_length_refusal_never_prints_a_memory_address(cell, kind):
    """A value whose repr holds a memory address, or runs over more than
    one line, is named by its type, with the row."""
    picks, rows = _length_rows()
    rows[3][0] = cell
    message = _length_refusal(picks, rows)
    assert message == _kind_refusal(kind, "in row 3 counting from 0")
    assert "0x" not in message
    assert "\n" not in message


def test_values_named_by_type_in_several_rows_are_counted():
    picks, rows = _length_rows()
    rows[4][0] = object()
    rows[9][1] = object()
    # A tuple further down prints as it is, and is not counted with them.
    rows[12][0] = (1, 2)
    assert _length_refusal(picks, rows) == _kind_refusal(
        "object", "in 2 of 40 rows, the first in row 4 counting from 0"
    )


def test_lengths_given_as_one_memoryview_of_numbers_read_as_the_array():
    """0.6.0 read a 2-D memoryview of an array of numbers as that array. The
    0.7.0 reader listed its rows to look for masks, which a memoryview of
    more than one dimension cannot do."""
    picks, rows = _length_rows()
    numbers = np.array(rows)
    expected = length_bias(picks, numbers)
    for given in (numbers, numbers.astype(np.int64),
                  numbers.astype(np.float32)):
        r = length_bias(picks, memoryview(np.ascontiguousarray(given)))
        assert r.summary() == expected.summary()
        assert r.coefficient == expected.coefficient
        assert (r.ci_low, r.ci_high) == (expected.ci_low, expected.ci_high)
        assert r.p_value == expected.p_value
    as_bytes = np.array([[str(int(v)).encode() for v in row] for row in rows])
    assert _length_refusal(picks, memoryview(as_bytes)) == (
        f"lengths must be numbers, got the bytes {as_bytes[0, 0].item()!r} "
        f"in 40 of 40 rows, the first in row 0 counting from 0. "
        f"{_BYTES_TAIL}"
    )


@pytest.mark.parametrize("make", [
    lambda: "11111", lambda: b"11111", lambda: np.void(b"11111"),
    lambda: memoryview(np.array([11111.0])), lambda: object(),
    lambda: np.array((11111.0,), dtype=[("x", "f8")])[()],
    lambda: array.array("d", [1.0]), lambda: [object()],
    lambda: pd.Series([1.0, 2.0]), lambda: (1, 2), lambda: 1 + 2j,
    lambda: frozenset({object()}),
], ids=["str", "bytes", "void", "memoryview", "object", "record",
        "array.array", "list", "Series", "tuple", "complex", "frozenset"])
@pytest.mark.parametrize("row, column", [(0, 0), (39, 1)])
def test_no_length_refusal_prints_an_address_or_a_default_repr(
    make, row, column
):
    picks, rows = _length_rows()
    rows[row][column] = make()
    for given in (rows, np.array(rows, dtype=object),
                  pd.DataFrame(np.array(rows, dtype=object))):
        message = _length_refusal(picks, given)
        assert not re.search(r"0x[0-9A-Fa-f]{4,}", message), message
        assert " object at " not in message
        assert "\n" not in message


@pytest.mark.parametrize("huge", [10**400, -(10**400)], ids=["huge", "-huge"])
def test_a_length_too_large_for_a_float_is_refused_as_not_finite(huge):
    """0.6.0 and earlier 0.7.0 code raised "OverflowError: int too large to
    convert to float". A length past the largest float is refused as an
    infinite one is, with the row."""
    from fractions import Fraction

    for value in (huge, Fraction(huge)):
        picks, rows = _length_rows()
        rows[6][1] = value
        assert _length_refusal(picks, rows) == (
            "lengths must be finite, got a number too large for a float in "
            "row 6 counting from 0. Drop each such pair from every argument, "
            "or give its length."
        )


def test_a_huge_length_does_not_hide_an_unreadable_one():
    """A value named by its type ahead of a number too large for a float is
    refused by its type. The number does not stop the search for it."""
    picks, rows = _length_rows()
    rows[2][0] = object()
    rows[3][0] = 10**400
    assert _length_refusal(picks, rows) == _kind_refusal(
        "object", "in row 2 counting from 0"
    )
    picks, rows = _length_rows()
    rows[2][0] = 10**400
    rows[3][0] = object()
    assert _length_refusal(picks, rows).startswith(
        "lengths must be finite, got a number too large for a float in row 2 "
    )


# --------------------------------------------------------------------------
# 0.7.0 round 8, continued. numpy's variable-width strings, StringDType,
# have kind "T" where fixed-width ones have "U". A 0-d one was still read as
# the number it spells, and a one-element one was refused with its repr in
# place of the string. A value whose repr is in angle brackets, such as
# <class 'int'>, was quoted as it prints. A repr that fails raised its own
# error from inside the refusal, and an address printed without " at " was
# quoted.
# --------------------------------------------------------------------------

# numpy before 2.0 has no StringDType. The package supports numpy 1.22, so
# the cells are built inside the tests, which are skipped there.
_needs_variable_width = pytest.mark.skipif(
    not hasattr(getattr(np, "dtypes", None), "StringDType"),
    reason="numpy before 2.0 has no StringDType",
)


def _variable_width(value):
    return np.array(value, dtype=np.dtypes.StringDType())


_VARIABLE_WIDTH_CELLS = {
    "0-d": lambda: _variable_width("11111"),
    "one-element": lambda: _variable_width(["11111"]),
    "one-element 2-D": lambda: _variable_width([["11111"]]),
    "0-d inside an object array": lambda: _held_in_object(
        _variable_width("11111")
    ),
}


@_needs_variable_width
@pytest.mark.parametrize("make", list(_VARIABLE_WIDTH_CELLS.values()),
                         ids=list(_VARIABLE_WIDTH_CELLS))
@pytest.mark.parametrize("row, column", [(3, 0), (7, 1)])
def test_a_length_given_as_a_variable_width_numpy_string_is_refused(
    make, row, column
):
    cell = make()
    assert np.asarray(cell).dtype.kind in ("T", "O")
    picks, rows = _length_rows()
    rows[row][column] = cell
    expected = _string_refusal(
        "11111", f"in row {row}, column {column}, counting from 0"
    )
    assert _length_refusal(picks, rows) == expected
    assert _length_refusal(picks, np.array(rows, dtype=object)) == expected
    frame = pd.DataFrame(np.array(_length_rows()[1]), columns=["a", "b"])
    frame = frame.astype(object)
    frame.iloc[row, column] = cell
    assert _length_refusal(picks, frame) == expected


@_needs_variable_width
def test_lengths_given_wholly_as_variable_width_strings_are_refused():
    picks, rows = _length_rows()
    text = _variable_width(_counts_as_text(rows))
    assert text.dtype.kind == "T"
    expected = _string_refusal(
        str(text[0, 0]),
        "in 40 of 40 rows, the first in row 0, columns 0 and 1, counting "
        "from 0",
    )
    for given in (text, list(text), pd.DataFrame(text)):
        assert _length_refusal(picks, given) == expected


class _BrokenRepr:
    """A class whose repr raises."""

    def __repr__(self):
        raise RuntimeError("no repr here")


class _BareAddressRepr:
    """A class whose repr prints its address with no " at " before it."""

    def __repr__(self):
        return f"<_BareAddressRepr 0x{id(self):016X}>"


@pytest.mark.parametrize("cell, kind", [
    (int, "type"), (math, "module"), (len, "builtin_function_or_method"),
    (_BrokenRepr(), "_BrokenRepr"), (_BareAddressRepr(), "_BareAddressRepr"),
], ids=["a class", "a module", "a built-in function", "a repr that fails",
        "an address without at"])
@pytest.mark.parametrize("row, column", [(3, 0), (7, 1)])
def test_a_length_with_no_plain_repr_is_named_by_its_type(
    cell, kind, row, column
):
    """A repr in angle brackets is Python's default for a value that has no
    written form, and says no more than the type does."""
    picks, rows = _length_rows()
    rows[row][column] = cell
    expected = _kind_refusal(kind, f"in row {row} counting from 0")
    for given in (rows, np.array(rows, dtype=object),
                  pd.DataFrame(np.array(rows, dtype=object))):
        message = _length_refusal(picks, given)
        assert message == expected
        assert not re.search(r"0x[0-9A-Fa-f]{4,}", message)
        assert "<" not in message


# --------------------------------------------------------------------------
# 0.7.0. The spellings of a pick that length_bias takes. 'A' and 'B' are
# read in either case, with spaces around them ignored, as 0.6.0 read them.
# Nothing pinned that, so a change that stopped either one went unseen.
# --------------------------------------------------------------------------

_SPELLED_PICKS = [True, False, True, True, False, True, False, False, True,
                  False]
_SPELLED_LENGTHS = [[90, 40], [30, 80], [70, 60], [20, 55], [45, 85],
                    [95, 25], [65, 50], [15, 75], [88, 33], [52, 58]]


@pytest.mark.parametrize("first, second", [
    ("A", "B"), ("a", "b"), ("a", "B"), ("A", "b"),
    (" A", "B"), ("A ", "B"), ("A", " B "), ("\tA\n", "B"),
    (" a", "b "), (np.str_("a"), np.str_(" B")),
], ids=["as-documented", "lower", "lower-a", "lower-b", "space-before",
        "space-after", "spaces-around-b", "tab-and-newline",
        "lower-and-spaces", "numpy"])
@pytest.mark.parametrize("wrap", [list, np.array, pd.Series],
                         ids=["list", "array", "series"])
def test_a_and_b_picks_are_read_in_either_case_with_spaces_ignored(
    first, second, wrap
):
    picks = wrap([first if chose_a else second for chose_a in _SPELLED_PICKS])
    human = [chose_a != (k in (2, 6)) for k, chose_a in enumerate(_SPELLED_PICKS)]
    spelled_human = wrap([first if chose_a else second for chose_a in human])
    expected = length_bias(_SPELLED_PICKS, _SPELLED_LENGTHS, human)
    r = length_bias(picks, _SPELLED_LENGTHS, spelled_human)
    # Every pick but those at rows 3 and 6 goes to the longer answer,
    # counted by hand.
    assert r.longer_rate == 0.8
    assert r.n_disagreements == 2
    assert dataclasses.astuple(r) == pytest.approx(
        dataclasses.astuple(expected), nan_ok=True
    )


def test_one_column_can_hold_every_spelling_of_a_pick():
    spelled = [" a", "b", "A", "a ", "B ", "A", " B", "b", " A ", "B"]
    r = length_bias(spelled, _SPELLED_LENGTHS)
    assert r.longer_rate == 0.8
    assert r.n == 10


@pytest.mark.parametrize("bad", ["", " ", "AB", "A B", "A.", "option A", "C"])
def test_a_pick_that_is_neither_letter_is_refused(bad):
    picks = ["A", "B"] * 4 + ["A", bad]
    with pytest.raises(ValueError, match="must take exactly two values"):
        length_bias(picks, _SPELLED_LENGTHS)


def test_the_docstring_says_how_a_letter_pick_is_read():
    doc = " ".join(length_bias.__doc__.split())
    assert (
        "The letters are read in either case and with spaces around them "
        "ignored, so ``\"a\"`` and ``\" A\"`` are ``\"A\"``."
    ) in doc


# --------------------------------------------------------------------------
# 0.7.0. A slice with a figure below the overall interval and no interval of
# its own is in the slice sentence whatever the other slices do. It was said
# only when no slice could be placed below and the lowest slice was not one
# whose interval reaches the overall one. A second slice took it out.
# --------------------------------------------------------------------------

UNPLACED_ONE = (
    " Slice 'u' agrees at 0.300 on 40 items and has no interval to place it "
    "with."
)
# What sits beside 'u', which has a figure of 0.3 and no interval, against an
# overall interval of 0.6 to 0.8.
BESIDE_UNPLACED = {
    "nothing-below": [_slice_row("b", 60, 0.9, 0.85, 1.0)],
    "counted": [_slice_row("a", 60, 0.1, -0.1, 0.3)],
    "thin": [_slice_row("t", 20, 0.1, -0.1, 0.3)],
    "counted-and-thin": [
        _slice_row("a", 60, 0.1, -0.1, 0.3), _slice_row("t", 20, 0.2, 0.0, 0.4),
    ],
    "fixed": [_slice_row("f", 40, -0.975, kind="fixed")],
    "fixed-thin": [_slice_row("f", 5, -0.8, kind="fixed")],
    "lowest-overlaps": [_slice_row("w", 60, 0.2, -0.1, 0.7)],
    "lowest-undefined-too": [
        _slice_row("a", 60, 0.1, -0.1, 0.3),
        _slice_row("lower", 40, 0.05, kind="undefined"),
    ],
    "no-other-figure": [_slice_row("flat", 40, NAN, kind="none")],
}


@pytest.mark.parametrize("beside", BESIDE_UNPLACED.values(),
                         ids=list(BESIDE_UNPLACED))
def test_what_is_said_of_a_slice_with_no_interval_never_depends_on_another(
    beside
):
    r = _slice_result([_slice_row("u", 40, 0.3, kind="undefined"), *beside])
    assert r.summary().count(UNPLACED_ONE) == 1
    # The note on a slice at or above the bound stays out, whoever is below.
    above = _slice_result([_slice_row("u", 40, 0.6, kind="undefined"), *beside])
    assert "no interval to place" not in above.summary()


def test_the_slice_sentences_with_an_unplaced_slice_read_in_full():
    u = _slice_row("u", 40, 0.3, kind="undefined")
    v = _slice_row("v", 12, 0.4, kind="undefined")
    a = _slice_row("a", 60, 0.1, -0.1, 0.3)
    named = (
        " agrees at 0.100 on 60 items, and its interval tops out at 0.300, "
        "clear of the 0.600 lower bound on the overall figure." + HEADLINE
    )
    assert _slice_result([a, u]).summary().endswith(
        " Worst slice 'a'" + named + UNPLACED_ONE
    )
    two = (
        " slices have a figure below that bound and no interval to place "
        "them with."
    )
    assert _slice_result([a, u, v]).summary().endswith(
        " Worst slice 'a'" + named + " 2" + two
    )
    # A slice with a figure as low is counted as passed over, so the count
    # after it is of the others.
    low = _slice_row("low", 50, -0.2, kind="undefined")
    passed = (
        " Slice 'low' has a lower figure, -0.200 on 50 items, and was passed "
        "over because it has no interval."
    )
    assert _slice_result([a, low]).summary().endswith(
        " Slice 'a'" + named + passed
    )
    assert _slice_result([a, low, u]).summary().endswith(
        " Slice 'a'" + named + passed + UNPLACED_ONE
    )
    assert _slice_result([a, low, u, v]).summary().endswith(
        " Slice 'a'" + named + passed + " 2 other" + two
    )
    # The lowest slice reaches the overall interval.
    wide = _slice_row("w", 60, 0.2, -0.1, 0.7)
    overlap = (
        " The lowest slice 'w' runs up to 0.700 against a lower bound of "
        "0.600 " + REFUSES_FOR_OVERLAP + " Something is always last."
    )
    assert _slice_result([wide, u]).summary().endswith(
        overlap + UNPLACED_ONE + TOP_NOTE
    )
    assert _slice_result([wide, u, v]).summary().endswith(
        overlap + " 2" + two + TOP_NOTE
    )
    # No slice carries an interval, so no sentence before this one gives the
    # bound.
    assert _slice_result([u, v]).summary().endswith(
        " 2 slices have a figure below the 0.600 lower bound on the overall "
        "figure and no interval to place them with. " + REFUSES_FOR_NO_FIGURE
        + TOP_NOTE
    )


def test_an_unplaced_figure_never_prints_as_the_bound_it_sits_below():
    """0.59996 prints as 0.600 at three places, which is where the overall
    lower bound prints."""
    r = _slice_result([
        _slice_row("a", 60, 0.1, -0.1, 0.3),
        _slice_row("u", 40, 0.59996, kind="undefined"),
    ])
    assert (
        " Slice 'u' agrees at 0.59996 on 40 items and has no interval to "
        "place it with."
    ) in r.summary()
    assert "clear of the 0.600 lower bound" in r.summary()
    # With no slice below, the bound prints apart from the figure too.
    r = _slice_result([
        _slice_row("u", 40, 0.59996, kind="undefined"),
        _slice_row("b", 60, 0.9, 0.85, 1.0),
    ], low=0.60004)
    assert "No slice can be placed below the 0.60004 lower bound" in r.summary()
    assert " Slice 'u' agrees at 0.59996 on 40 items and" in r.summary()


@pytest.mark.parametrize("beside", [
    [], [("A", 60, 40)], [("T", 20, 16)], [("C", 600, 60)],
    [("C", 600, 60), ("T", 20, 16)],
], ids=["alone", "counted", "thin", "clears", "clears-and-thin"])
def test_a_slice_whose_resamples_were_undefined_stays_in_the_summary(beside):
    """Slice 'U' holds 40 items. The humans failed 2 and the judge passed all
    40, so its alpha is -0.013 and more than a tenth of its resamples hold
    neither fail. Which other slice sits below made it vanish."""
    human = [0] * 2 + [1] * 38 + [i % 2 for i in range(3000)]
    judge = [1] * 40 + [i % 2 for i in range(3000)]
    slices = ["U"] * 40 + ["rest"] * 3000
    for name, n, wrong in beside:
        labels = [i % 2 for i in range(n)]
        human += labels
        judge += [1 - x if i < wrong else x for i, x in enumerate(labels)]
        slices += [name] * n
    r = judge_validation(human, judge, slices=slices, seed=0)
    u = r.by_slice.set_index("slice").loc["U"]
    # 2 mismatches in 40 items, and 2 zeros in 80 labels.
    assert u["agreement"] == pytest.approx(
        1 - (2 / 40) / (2 * 2 * 78 / (80 * 79)), abs=1e-12
    )
    assert np.isnan(u["ci_high"]) and u["note"] == ""
    said = {
        # Slice 'C' is named and has a higher figure than 'U'.
        ("C",): " Slice 'U' has a lower figure, -0.013 on 40 items, and was "
                "passed over because it has no interval.",
        ("C", "T"): " 2 slices with figures as low or lower were passed over, "
                    "because each holds fewer than 30 items or has no "
                    "interval.",
    }.get(
        tuple(name for name, _, _ in beside),
        " Slice 'U' agrees at -0.013 on 40 items and has no interval to place "
        "it with.",
    )
    assert r.summary().count(said) == 1
    assert r.summary().count("no interval") == 1


def test_every_unplaced_slice_is_counted_once_on_random_tables():
    """By hand from the table. The slices with a figure below the overall
    lower bound, no interval and no note, against what the summary names or
    counts."""
    rng = np.random.default_rng(2108)
    seen = set()
    for _ in range(3000):
        rows = []
        for k in range(int(rng.integers(2, 8))):
            kind = str(rng.choice(["interval", "fixed", "undefined", "none"],
                                  p=[0.4, 0.1, 0.4, 0.1]))
            count = int(rng.choice([2, 5, 12, 29, 30, 31, 80]))
            alpha = round(float(rng.uniform(-0.9, 1.0)), 1)
            low = high = NAN
            if kind == "fixed":
                alpha = -1 + 1 / count
            elif kind == "none":
                alpha = NAN
            elif kind == "interval":
                low = alpha - float(rng.uniform(0.05, 0.6))
                high = min(1.0, alpha + float(rng.uniform(0.05, 0.6)))
            rows.append(_slice_row(f"s{k}", count, alpha, low, high, kind))
        low = round(float(rng.uniform(-0.8, 0.8)), 2)
        r = _slice_result(rows, low=low, high=low + 0.15)
        text = r.summary()
        unplaced = {
            row["slice"]: row for row in rows
            if row["ci_high"] != row["ci_high"] and row["note"] == ""
            and row["agreement"] < low
        }
        named, thin = _brute_slice_rule(
            list(r.by_slice.to_dict("records")), low
        )
        lead = named or thin
        as_low = {
            name for name, row in unplaced.items()
            if lead and row["agreement"] <= lead["agreement"]
        }
        aside = set(unplaced) - as_low
        one = re.findall(
            r"Slice '(s\d)' agrees at (-?[\d.]+) on (\d+) items and has no "
            r"interval to place it with\.", text)
        many = re.findall(
            r"(\d+) (other )?slices have a figure below (?:that bound|the "
            r"-?[\d.]+ lower bound on the overall figure) and no interval to "
            r"place them with\.", text)
        assert len(one) == (len(aside) == 1) and len(many) == (len(aside) > 1)
        if one:
            row = unplaced[one[0][0]]
            assert one[0][0] in aside
            assert float(one[0][1]) == pytest.approx(row["agreement"], abs=5e-4)
            assert int(one[0][2]) == row["n_items"]
            seen.add("one")
        if many:
            assert int(many[0][0]) == len(aside)
            assert bool(many[0][1]) is bool(as_low)
            seen.add("many" + many[0][1])
        for name in as_low:
            # Passed over for a slice of 30 items or more, a thin one is said
            # to be thin, which is reason enough.
            thin_too = named and unplaced[name]["n_items"] < 30
            assert (
                "holds fewer than 30 items" if thin_too else "has no interval"
            ) in re.search(
                r"passed over,? because (?:it|each) ([^.]*)\.", text
            ).group(1)
            seen.add("as-low")
        if aside:
            seen.add(
                "named" if named else "thin" if thin
                else "overlap" if "runs up to" in text
                else "none" if "No slice carries both" in text else "universal"
            )
    assert seen == {
        "one", "many", "manyother ", "as-low", "named", "thin", "overlap",
        "none", "universal",
    }


def test_the_docstrings_say_what_becomes_of_a_slice_with_no_interval():
    rule = " ".join(JudgeValidation.slice_is_distinguishable.__doc__.split())
    assert (
        "A slice with no interval for any other reason is passed over. When "
        "its figure is under the bound the summary names it, or counts it "
        "beside others like it, whichever slices sit below."
    ) in rule


# ==========================================================================
# 0.7.0. Two worked-out figures that round to one figure at three places are
# printed to the place where they part. One was printed as the other plus the
# gap between them cut to two figures, so its digits past the gap were the
# other figure's own.
# ==========================================================================

def _parted(x, y):
    """x and y as text at the fewest places past three that part them."""
    from decimal import ROUND_HALF_EVEN, Decimal

    a, b = Decimal(repr(float(x))), Decimal(repr(float(y)))
    for places in range(4, 25):
        step = Decimal(1).scaleb(-places)
        shown = [str(v.quantize(step, ROUND_HALF_EVEN)) for v in (a, b)]
        if shown[0] != shown[1]:
            return tuple(shown)
    raise AssertionError((x, y))


@pytest.mark.parametrize("wrong, rest_wrong, top, low", [
    (76, 48, "0.7895", "0.7900"), (84, 56, "0.7635", "0.7643"),
])
def test_a_slice_top_and_the_bound_it_clears_print_to_the_place_they_part(
        wrong, rest_wrong, top, low):
    """600 items in 'A' with 76 wrong and 800 in 'rest' with 48 wrong. The
    summary said the interval of 'A' tops out at 0.7895377905079782. It is
    0.7895419866239771, and the bound is 0.7900177905079782."""
    human, judge, slices = [], [], []
    for name, n, k in (("A", 600, wrong), ("rest", 800, rest_wrong)):
        labels = [i % 2 for i in range(n)]
        human += labels
        judge += [1 - h if i < k else h for i, h in enumerate(labels)]
        slices += [name] * n
    r = judge_validation(human, judge, slices=slices, seed=0, n_boot=200)
    row = r.by_slice.iloc[0]
    assert row["slice"] == r.worst_slice == "A"
    assert f"{row['ci_high']:.3f}" == f"{r.ci_low:.3f}"
    assert _parted(row["ci_high"], r.ci_low) == (top, low)
    assert (
        f"and its interval tops out at {top}, clear of the {low} lower bound "
        f"on the overall figure."
    ) in r.summary()


NEAR_PAIRS = [
    (0.7895419866239771, 0.7900177905079782),
    (0.60012345678, 0.60015432109),
    (0.7123456789012345, 0.7123456789012399),
    (0.4999512345, 0.50004987654),
]


@pytest.mark.parametrize("low, high", NEAR_PAIRS)
def test_every_pair_of_near_figures_in_the_summary_parts(low, high):
    """By hand. The two figures sit beside each other in the sentence on a
    slice below the bound, on one read as fixed, on the lowest slice when it
    overlaps, and on the human baseline."""
    lower, higher = _parted(low, high)
    above = _slice_row("b", 60, 0.95, 0.92, 1.0)
    below = _slice_result([_slice_row("a", 60, 0.1, -0.1, low), above],
                          low=high, high=0.9).summary()
    assert (
        f"tops out at {lower}, clear of the {higher} lower bound on the "
        f"overall figure."
    ) in below
    fixed = _slice_result([_slice_row("a", 60, low, kind="fixed"), above],
                          low=high, high=0.9).summary()
    assert (
        f"Worst slice 'a' agrees at {lower} on 60 items, below the {higher} "
        f"lower bound on the overall figure."
    ) in fixed
    overlap = _slice_result([_slice_row("a", 60, 0.1, -0.1, high), above],
                            low=low, high=0.9).summary()
    assert (
        f"runs up to {higher} against a lower bound of {lower} on the overall "
        f"figure."
    ) in overlap
    baseline = dataclasses.replace(
        _slice_result([above]), ties="category", baseline_judge_human=low,
        baseline_human_human=high, baseline_difference=low - high,
        baseline_n_items=100, baseline_n_clusters=100,
    ).summary()
    assert (
        f"agrees with the human labels at alpha {lower} and the humans agree "
        f"with each other at alpha {higher}."
    ) in baseline


@pytest.mark.parametrize("beside", ["below", "overlap", "neither"])
def test_the_bound_parts_from_the_figure_of_a_slice_it_cannot_place(beside):
    """By hand. Slice 'u' has no interval and a figure of 0.60012 under a
    bound of 0.60045. It printed as 0.6001 beside a bound of 0.600."""
    low, figure = 0.6004512345, 0.6001212345
    shown, bound = _parted(figure, low)
    rows = {
        "below": [_slice_row("a", 60, 0.1, -0.1, 0.3)],
        "overlap": [_slice_row("a", 60, 0.55, 0.4, 0.7)],
        "neither": [],
    }[beside]
    text = _slice_result(
        [_slice_row("u", 40, figure, kind="undefined"),
         _slice_row("b", 60, 0.95, 0.92, 1.0)] + rows, low=low, high=0.9,
    ).summary()
    said = {
        "below": f"tops out at 0.300, clear of the {bound} lower bound",
        "overlap": f"runs up to 0.700 against a lower bound of {bound} on",
        "neither": f"placed below the {bound} lower bound",
    }[beside]
    assert said in text
    assert (
        f" Slice 'u' agrees at {shown} on 40 items and has no interval to "
        f"place it with."
    ) in text


def test_a_lower_figure_never_prints_above_the_one_it_is_lower_than():
    """By hand. 'a' agrees at 0.80348 and the wide slice at 0.80312. The
    summary gave 'a' as 0.803 and the lower figure as 0.80312."""
    text = _slice_result([
        _slice_row("a", 60, 0.8034812345, 0.7, 0.85),
        _slice_row("wide", 31, 0.8031212345, 0.5, 0.95),
        _slice_row("b", 600, 0.98, 0.96, 1.0),
    ], low=0.9, high=0.95).summary()
    assert "Slice 'a' agrees at 0.8035 on 60 items" in text
    assert "Slice 'wide' has a lower figure, 0.8031 on 31 items" in text


def test_a_figure_beside_a_worked_out_one_carries_its_own_digits():
    """4,000 seeded pairs, each within a hair of the other. Every figure is
    its value rounded at the places it prints. The two keep their order and
    print to the same places, and one place fewer would not part them."""
    from decimal import ROUND_HALF_EVEN, Decimal

    from evalaudit._types import _agree

    rng = np.random.default_rng(20)
    parted = 0
    for _ in range(4000):
        x = float(rng.uniform(-0.9, 0.99))
        y = x + float(rng.choice([-1, 1]) * 10 ** rng.uniform(-12, -3.3))
        if x == y or min(abs(x), abs(y)) < 0.01:
            continue
        shown = _agree(x, (y,)), _agree(y, (x,))
        a, b = map(Decimal, shown)
        places = -a.as_tuple().exponent
        assert places == -b.as_tuple().exponent, (x, y, shown)
        for value, figure in ((x, a), (y, b)):
            assert figure == Decimal(repr(value)).quantize(
                Decimal(1).scaleb(-places), ROUND_HALF_EVEN
            ), (x, y, shown)
        assert (a < b) is (x < y) and a != b, (x, y, shown)
        if places > 3:
            assert shown == _parted(x, y)
            parted += 1
    assert parted > 2000


@pytest.mark.parametrize("value, lines, shown", [
    # A line with few digits prints as before, as the line and the gap.
    (0.66704, (0.667,), "0.66704"),
    (0.66696, (0.667,), "0.66696"),
    (0.66712345, (0.667,), "0.66712"),
    (0.6668, (0.667, 0.8), "0.6668"),
    (-0.00004, (), "-0.00004"),
    (0.99981234, (), "0.99981"),
    (0.667, (0.667,), "0.667"),
    # Near two lines at once, it keeps off both. 0.6669995 printed as 0.667
    # beside a line of 0.6668.
    (0.6669995, (0.6668, 0.667), "0.6669995"),
    (0.6669995, (0.667, 0.6668), "0.6669995"),
    # A short value beside a long line keeps the three places it prints at.
    (0.79, (0.7904123456,), "0.790"),
    (0.7900001, (0.7904123456,), "0.7900"),
])
def test_a_figure_beside_a_line_keeps_off_every_line(value, lines, shown):
    from evalaudit._types import _agree

    assert _agree(value, lines) == shown


def test_a_figure_the_summary_calls_the_same_prints_at_three_places():
    """By hand. The figure of 'wide' is two ulps under the 0.8012345678 of
    'a'. That is rounding, so the summary says the two are the same, and
    neither prints the digits that part them."""
    alpha = 0.8012345678
    near = alpha - 2 * float(np.spacing(alpha))
    assert near < alpha
    text = _slice_result([
        _slice_row("a", 60, alpha, 0.7, 0.85),
        _slice_row("wide", 31, near, 0.5, 0.95),
        _slice_row("b", 600, 0.98, 0.96, 1.0),
    ], low=0.9, high=0.95).summary()
    assert " Slice 'a' agrees at 0.801 on 60 items, and its interval" in text
    assert " Slice 'wide' has the same figure on 31 items and was" in text


def test_a_top_on_the_bound_prints_as_the_bound_does():
    """By hand. Slice 'a' tops out on the bound of 0.6004512345, and slice
    'u' has a figure a hair under it. The bound prints to the place where it
    parts from 'u', and the top is the same figure."""
    low, figure = 0.6004512345, 0.6001212345
    text = _slice_result([
        _slice_row("a", 60, 0.55, 0.4, low),
        _slice_row("u", 40, figure, kind="undefined"),
        _slice_row("b", 60, 0.95, 0.92, 1.0),
    ], low=low, high=0.9).summary()
    assert "runs up to 0.6005 against a lower bound of 0.6005 on" in text
    assert " Slice 'u' agrees at 0.6001 on 40 items" in text


def test_the_bound_keeps_three_places_beside_slices_that_are_only_counted():
    """By hand. Two slices sit a hair under the bound with no interval. The
    summary counts them and prints no figure of theirs."""
    rows = [_slice_row(name, 40, figure, kind="undefined")
            for name, figure in (("u", 0.6001212345), ("v", 0.6002212345))]
    text = _slice_result(
        rows + [_slice_row("a", 60, 0.1, -0.1, 0.3),
                _slice_row("b", 60, 0.95, 0.92, 1.0)],
        low=0.6004512345, high=0.9,
    ).summary()
    assert "tops out at 0.300, clear of the 0.600 lower bound" in text
    assert " 2 slices have a figure below that bound" in text


@pytest.mark.parametrize("x, near, shown, beside", [
    (0.6, 0.59996, "0.600", "0.59996"),
    (0.6, 0.5999999982, "0.600", "0.5999999982"),
    (0.79, 0.78954199, "0.790", "0.78954"),
    (0.61, 0.6100321456, "0.610", "0.610032"),
    (-0.25, -0.25004, "-0.250", "-0.25004"),
])
def test_a_figure_exact_at_three_places_gets_no_more_beside_a_near_one(
        x, near, shown, beside):
    """The near figure carries the digits that part the two. An exact 0.61
    printed as 0.61000 beside 0.610032, and an exact 0.6 as 0.6."""
    from evalaudit._types import _agree
    assert _agree(x, (near,)) == shown
    assert _agree(near, (x,)) == beside
