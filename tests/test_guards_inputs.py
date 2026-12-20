"""Guards on how evalaudit reads its inputs, added in 0.7.0.

Each test covers a case the other test files leave open. The expected values
come from the data as written, from the same data given as plain lists, or
from the krippendorff package. Refusals are checked by what they name, such
as the two arguments and the position. The full sentences are pinned in the
test files of each module.
"""

import re
import warnings

import krippendorff as kref
import numpy as np
import pandas as pd
import pytest

from evalaudit import (
    bradley_terry,
    cohens_kappa,
    compare_paired,
    fleiss_kappa,
    judge_validation,
    length_bias,
    rater_agreement,
)


# --------------------------------------------------------------------------
# A pandas Index given as labels, scores or picks holds values. Only item_ids
# names items, so only item_ids is compared with the other side's index.
#
# The tests beside this in test_judge.py give the other side the default
# index, which is never compared. Here it holds item numbers from 1, and the
# values 0 and 1 in the Index overlap the item number 1.
# --------------------------------------------------------------------------

FIRST = [1, 0, 1, 1, 0, 1, 0, 0, 1, 0]
SECOND = [1, 0, 1, 0, 0, 1, 1, 0, 1, 0]


def _numbered_from_one(values):
    return pd.Series(values, index=range(1, len(values) + 1))


def test_labels_given_as_an_index_are_not_read_as_item_ids():
    r = judge_validation(
        _numbered_from_one(FIRST), pd.Index(SECOND), n_boot=0
    )
    reference = kref.alpha(
        reliability_data=[FIRST, SECOND], level_of_measurement="nominal"
    )
    assert r.agreement == pytest.approx(reference, abs=1e-9)
    # Eight of the ten positions hold the same label.
    assert r.accuracy == pytest.approx(0.8)


def test_slices_given_as_an_index_are_not_read_as_item_ids():
    slices = [1, 2] * 5
    r = judge_validation(
        _numbered_from_one(FIRST), _numbered_from_one(SECOND),
        slices=pd.Index(slices), n_boot=0,
    )
    accuracy = dict(zip(r.by_slice["slice"], r.by_slice["accuracy"]))
    # The two misses are at positions 3 and 6, one in each slice of five.
    assert accuracy == {1: pytest.approx(0.8), 2: pytest.approx(0.8)}


def test_ratings_and_scores_given_as_an_index_are_not_read_as_item_ids():
    kappa = cohens_kappa(
        _numbered_from_one(FIRST), pd.Index(SECOND), n_boot=20, seed=0
    )
    # Both raters use each label five times, so chance agreement is a half.
    assert kappa.p_observed == pytest.approx(0.8)
    assert kappa.kappa == pytest.approx((0.8 - 0.5) / (1 - 0.5))
    table = compare_paired(_numbered_from_one(FIRST), pd.Index(SECOND))
    assert table.n_discordant == 2


def test_picks_given_as_an_index_are_not_read_as_item_ids():
    lengths = pd.DataFrame(
        {"a": [30, 12, 25, 40, 18, 22, 9, 33, 27, 15], "b": [20] * 10},
        index=range(1, 11),
    )
    r = length_bias(
        _numbered_from_one(FIRST), lengths, human_preferences=pd.Index(SECOND)
    )
    assert (r.n, r.n_disagreements) == (10, 2)


# --------------------------------------------------------------------------
# Indexes that repeat a label.
# --------------------------------------------------------------------------

def _refusal_of(a, b):
    with pytest.raises(ValueError) as refused:
        compare_paired(a, b)
    return str(refused.value)


def test_indexes_that_repeat_different_labels_do_not_hold_the_same_labels():
    """One index holds x twice and the other holds y twice. No reordering
    turns one into the other, so the refusal must not say the labels are the
    same or tell the caller to sort both."""
    twice_x = pd.Series([1, 0, 1], index=["x", "x", "y"])
    twice_y = pd.Series([0, 0, 1], index=["x", "y", "y"])
    assert sorted(twice_x.index) != sorted(twice_y.index)
    for first, second in ((twice_x, twice_y), (twice_y, twice_x)):
        message = _refusal_of(first, second)
        assert "position 1" in message
        assert "same labels" not in message
        assert "sort_index" not in message


def test_a_label_repeated_on_one_side_only_is_found_on_either_side():
    """The second index holds x where the first holds y, and x is also at
    position 0 of both. The answer cannot depend on which side repeats."""
    plain = pd.Series([1, 0, 1], index=["x", "y", "z"])
    repeats = pd.Series([0, 0, 1], index=["x", "x", "z"])
    for first, second in ((plain, repeats), (repeats, plain)):
        assert "position 1" in _refusal_of(first, second)


# --------------------------------------------------------------------------
# A length wrapped in more than one object array.
# --------------------------------------------------------------------------

def _wrapped(value, times):
    """``value`` inside ``times`` object arrays, one inside the other."""
    for _ in range(times):
        outer = np.empty((), dtype=object)
        outer[()] = value
        value = outer
    return value


PICKS = [1, 0, 1, 0, 1, 0]


def _lengths_with(cell):
    return [[40, 5], [cell, 5], [6, 50], [70, 3], [8, 9], [4, 12]]


@pytest.mark.parametrize("times", [1, 2, 3])
def test_a_length_inside_nested_object_arrays_reads_as_its_value(times):
    plain = length_bias(PICKS, _lengths_with(7))
    r = length_bias(PICKS, _lengths_with(_wrapped(7, times)))
    differences = [35, 2, -44, 67, -1, -8]
    assert r.sd_difference == pytest.approx(np.std(differences, ddof=1))
    assert np.isfinite(r.coefficient)
    assert r.summary() == plain.summary()


@pytest.mark.parametrize("times", [1, 2, 3])
def test_a_masked_length_inside_nested_object_arrays_is_missing(times):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=re.escape("got nan in row 1")):
            length_bias(PICKS, _lengths_with(_wrapped(np.ma.masked, times)))


# --------------------------------------------------------------------------
# A bad seed is refused even when the call draws no resample. The docstrings
# say "whether or not a bootstrap runs".
# --------------------------------------------------------------------------

def _ratings():
    return pd.DataFrame(
        [(item, rater, (item + (rater == "r1" and item == 3)) % 2)
         for item in range(8) for rater in ("r0", "r1")],
        columns=["item_id", "rater_id", "rating"],
    )


def _games():
    return pd.DataFrame(
        [(item, "x", "y", "xyy"[item % 3]) for item in range(9)],
        columns=["item_id", "model_a", "model_b", "winner"],
    )


CALLS_THAT_DRAW_NOTHING = {
    "rater_agreement": lambda s: rater_agreement(
        _ratings(), bootstrap_ci=False, seed=s
    ),
    "judge_validation": lambda s: judge_validation(
        FIRST, SECOND, n_boot=0, seed=s
    ),
    "bradley_terry": lambda s: bradley_terry(_games(), n_boot=0, seed=s),
    # One rating pattern, so every resample would be the same data.
    "cohens_kappa": lambda s: cohens_kappa(["a"] * 6, ["b"] * 6, seed=s),
    "fleiss_kappa": lambda s: fleiss_kappa(
        _ratings().assign(rating="a"), seed=s
    ),
}


@pytest.mark.parametrize("seed", [-1, 1.5, True, "0"], ids=repr)
@pytest.mark.parametrize("name", sorted(CALLS_THAT_DRAW_NOTHING))
def test_a_bad_seed_is_refused_when_nothing_is_drawn(name, seed):
    call = CALLS_THAT_DRAW_NOTHING[name]
    assert call(0) is not None
    with pytest.raises(ValueError, match="^seed must be None or"):
        call(seed)


# --------------------------------------------------------------------------
# Kappa on a scale nobody varied. Every rating is one category, so chance
# agreement is total and kappa is 0 / 0. That is undefined, and it is not
# perfect agreement.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("rating", ["a", 1, 0.1, True], ids=repr)
@pytest.mark.parametrize("n_items", [1, 7])
@pytest.mark.parametrize("method", ["cohen", "fleiss"])
def test_kappa_on_one_category_is_undefined(method, n_items, rating):
    if method == "cohen":
        k = cohens_kappa([rating] * n_items, [rating] * n_items, seed=0)
    else:
        k = fleiss_kappa(
            pd.DataFrame(
                [(item, rater, rating) for item in range(n_items)
                 for rater in range(3)],
                columns=["item_id", "rater_id", "rating"],
            ),
            seed=0,
        )
    assert k.n_categories == 1
    assert (k.p_observed, k.p_expected) == (1.0, 1.0)
    assert np.isnan(k.kappa)
    assert np.isnan(k.ci_low) and np.isnan(k.ci_high)
    assert "undefined" in k.summary()


# --------------------------------------------------------------------------
# In the both-orders design a judgement is paired with the earliest
# judgement of the same pair in the other order. A pair judged twice in one
# order and then once in the other is scored on its first and third rows,
# and the second row is a repeat.
# --------------------------------------------------------------------------

from evalaudit import audit, position_bias  # noqa: E402


def test_a_reverse_is_paired_with_the_earliest_row_of_the_other_order():
    rows = [
        # X in front twice, then Y in front once. The first row and the
        # third name X, so the pair is consistent. The second row names Y
        # and is a repeat.
        ("p1", "X", "Y", "X"),
        ("p1", "X", "Y", "Y"),
        ("p1", "Y", "X", "X"),
        # Three pairs judged once each way, each consistent.
        ("p2", "U", "V", "U"), ("p2", "V", "U", "U"),
        ("p3", "S", "T", "T"), ("p3", "T", "S", "T"),
        ("p4", "Q", "R", "Q"), ("p4", "R", "Q", "Q"),
    ]
    frame = pd.DataFrame(
        rows, columns=["pair_id", "option_a", "option_b", "winner"]
    )
    r = position_bias(frame)
    assert r.design == "both_orders"
    assert r.n_pairs_scored == 4
    # Every scored couple names one output twice.
    assert r.consistency_rate == 1.0
    assert r.n_decisive == 0
    assert r.n_repeats == 1


# --------------------------------------------------------------------------
# length_bias measures the gaps from a point where the two kinds of pick
# overlap. One more pair far out on the side its pick already explains adds
# nothing to the likelihood near the fit, so the slope and its profile
# bounds stay those of the other pairs. Measured from the smallest gap, the
# gaps near the overlap merged under rounding.
# --------------------------------------------------------------------------

def _profile_fit(x, y, confidence=0.95):
    """Slope by statsmodels, and profile likelihood bounds by scipy root
    finding on the log likelihood with the intercept refitted at each
    slope."""
    import statsmodels.api as sm
    from scipy import optimize, special, stats

    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    best = sm.Logit(y, sm.add_constant(x)).fit(disp=0)

    def loglik(a, b):
        eta = a + b * x
        return float(np.sum(y * eta - np.logaddexp(0.0, eta)))

    def profile(b):
        a = optimize.brentq(
            lambda a: float(np.sum(special.expit(a + b * x) - y)),
            -60.0, 60.0, xtol=1e-14,
        )
        return loglik(a, b)

    top = loglik(*best.params)
    limit = stats.chi2.ppf(confidence, 1)
    slope, se = float(best.params[1]), float(best.bse[1])

    def excess(b):
        return 2 * (top - profile(b)) - limit

    low = optimize.brentq(excess, slope - 10 * se, slope, xtol=1e-14)
    high = optimize.brentq(excess, slope, slope + 10 * se, xtol=1e-14)
    return slope, low, high


@pytest.mark.parametrize("far", [1e9, 1e12, 1e15])
def test_a_pair_far_out_on_its_own_side_leaves_the_slope_alone(far):
    rng = np.random.default_rng(5)
    gaps = rng.integers(-60, 61, 40).astype(float)
    picks = (rng.random(40) < 1 / (1 + np.exp(-0.05 * gaps))).astype(int)
    slope, low, high = _profile_fit(gaps, picks)
    # Answer B is far longer on the extra pair, and the judge picked B.
    lengths = np.vstack([
        np.column_stack([1000 + gaps, np.full(40, 1000.0)]), [0.0, far],
    ])
    r = length_bias(np.append(picks, 0), lengths)
    assert r.coefficient == pytest.approx(slope, rel=1e-6)
    assert r.ci_low == pytest.approx(low, rel=1e-6)
    assert r.ci_high == pytest.approx(high, rel=1e-6)


# --------------------------------------------------------------------------
# The likelihood ratio p-value and the profile interval of length_bias agree
# about zero at every level. Right at the level, rounding in the search for
# a bound must not put zero outside the interval while the p-value does not
# reject. The gap of the first pair runs through the floats just below the
# value where the p-value meets 0.05.
# --------------------------------------------------------------------------

def test_the_interval_and_the_p_value_agree_about_zero_at_the_level():
    import statsmodels.api as sm

    rng = np.random.default_rng(3)
    gaps = rng.normal(0, 50, 30)
    picks = (rng.random(30) < 1 / (1 + np.exp(-0.01 * gaps))).astype(int)
    # The likelihood ratio p-value is 0.05 at this gap of the first pair.
    at_level = 241.24138154383866
    gaps[0] = at_level
    fit = sm.Logit(picks.astype(float), sm.add_constant(gaps)).fit(disp=0)
    assert fit.llr_pvalue == pytest.approx(0.05, abs=1e-8)
    step = np.spacing(at_level)
    for k in range(-280, -110):
        gaps[0] = at_level + k * step
        lengths = np.column_stack([1000 + gaps, np.full(30, 1000.0)])
        r = length_bias(picks, lengths)
        excludes_zero = r.ci_low > 0 or r.ci_high < 0
        assert excludes_zero == (r.p_value < 0.05), (k, r.p_value, r.ci_low)


# --------------------------------------------------------------------------
# Labels of different widths. A wider value that casts to a float16 label
# present is that label, and the narrowest type is matched first, so it is
# not moved on to a float32 label as well. A float32 0.1 casts to the
# float16 0.1, so every 0.1 here is one label.
# --------------------------------------------------------------------------

def test_a_wider_label_matched_to_float16_stays_with_it():
    human = [np.float16(0.1)] * 3 + [
        np.float32(0.1), np.float16(0.1), np.float32(0.1),
    ]
    judge = [0.1, 0.1, 0.1, 0.1, 0.2, 0.2]
    r = judge_validation(human, judge, n_boot=0)
    # The first four items carry 0.1 on both sides.
    assert r.accuracy == pytest.approx(4 / 6)


def test_a_wider_value_too_large_for_float16_is_not_its_infinity():
    # 1e6 overflows float16. Overflow is not rounding, so 1e6 and the
    # float16 infinity stay two labels and two of the four items disagree.
    first = np.array([np.inf, 1, np.inf, 1], dtype=np.float16)
    r = cohens_kappa(first, [1e6, 1.0, 1e6, 1.0], n_boot=200, seed=0)
    assert r.p_observed == pytest.approx(0.5)
    assert r.n_categories == 3


@pytest.mark.parametrize("numbers", [
    [1, 0, 1, 1], np.array([1, 0, 1, 1], dtype=np.float32),
], ids=["int", "float32"])
def test_booleans_beside_numbers_are_refused_at_nominal(numbers):
    with pytest.raises(ValueError, match="must not mix booleans with numbers"):
        cohens_kappa([True, False, True, False], numbers, n_boot=200, seed=0)


# --------------------------------------------------------------------------
# audit reads each system name as given, after NFKC, and after case folding
# on top of that. Case folding turns the sharp s into "ss", so a name that
# reads as "System Bravo" once folded has its names printed in place of the
# summary's letters, as "System Bravo" does.
# --------------------------------------------------------------------------

_SCORES_HIGH = [1] * 34 + [0] * 6
_SCORES_LOW = [0] * 30 + [1] * 10


@pytest.mark.parametrize("second", [
    "System Bravo", "\u00dfystem Bravo", "\u1e9eystem Bravo",
], ids=["plain", "sharp-s", "capital-sharp-s"])
def test_a_name_that_holds_system_b_once_case_folded_is_printed(second):
    assert "system b" in second.casefold()
    first = "control"
    report = audit(scores={first: _SCORES_HIGH, second: _SCORES_LOW},
                   config={"seed": 0, "paired": True})
    found = [f for f in report.findings if f.check == "compare"]
    assert len(found) == 1
    assert "In the summary that follows" not in found[0].detail
    assert f" {first} is higher by this measure." in found[0].detail


# --------------------------------------------------------------------------
# A resampled alpha within rounding of zero is zero. Two raters rate 40
# items 0.7, except that r1 gives 0.70000005 on three of them. A resample
# that draws R of those three items, counted with repeats, has alpha
# 1 - 79 / (80 - R) in exact arithmetic. That is 0 at R = 1 and below 0 for
# more, and R = 0 leaves no disagreement to measure. About one usable
# resample in seven has R = 1, so the upper end of the 95% interval is 0.
# --------------------------------------------------------------------------

def test_the_upper_end_of_alpha_at_zero_up_to_rounding_is_zero():
    rows = [(i, r, 0.7) for i in range(40) for r in ("r1", "r2")]
    for item in range(3):
        rows[2 * item] = (item, "r1", 0.70000005)
    frame = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    r = rater_agreement(frame, level="interval", seed=0, n_boot=500)
    assert r.alpha == pytest.approx(1 - 79 / 77, abs=1e-12)
    assert r.has_interval
    assert r.ci_high == 0.0


# --------------------------------------------------------------------------
# A refusal quotes a value that is not a string as it prints, cut to 40
# characters with the last three of them dots. The room a string's quote
# marks would take is allowed on top, so a value that prints in 41 or 42
# characters is quoted whole.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("rating, quoted", [
    ([1, 22, 333, 4444, 55555, 666666, 777777],
     "[1, 22, 333, 4444, 55555, 666666, 777777]."),
    ([1, 22, 333, 4444, 55555, 666666, 7777777],
     "[1, 22, 333, 4444, 55555, 666666, 7777777]."),
    ([1, 22, 333, 4444, 55555, 666666, 77777777],
     "[1, 22, 333, 4444, 55555, 666666, 777..."),
], ids=["41 characters", "42 characters", "43 characters"])
def test_a_list_rating_is_cut_only_past_42_characters(rating, quoted):
    frame = pd.DataFrame({
        "item_id": [0, 0, 1, 1], "rater_id": ["a", "b", "a", "b"],
        "rating": [list(rating) for _ in range(4)],
    })
    with pytest.raises(ValueError) as refused:
        rater_agreement(frame, seed=0)
    assert str(refused.value) == (
        "rating must hold ratings that can be compared and counted, such as "
        "strings or numbers, got a list in 4 of 4 rows, the first "
        f"{quoted} Convert each rating to a string or a tuple first."
    )
