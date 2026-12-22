"""Guards on how evalaudit reads its inputs, added in 0.7.0.

Each test covers a case the other test files leave open. The expected values
come from the data as written, from the same data given as plain lists, or
from the krippendorff package. Refusals are checked by what they name, such
as the two arguments and the position. The full sentences are pinned in the
test files of each module.
"""

import copy
import dataclasses
import datetime
import math
import pickle
import re
import warnings
from decimal import Decimal

import krippendorff as kref
import numpy as np
import pandas as pd
import pytest

import evalaudit
from evalaudit import (
    audit,
    bradley_terry,
    cohens_kappa,
    compare_independent,
    compare_paired,
    detectable_effect,
    fleiss_kappa,
    judge_validation,
    length_bias,
    min_sample_size,
    position_bias,
    rater_agreement,
    score_ci,
    to_elo,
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


# --------------------------------------------------------------------------
# True equals 1 in Python and False equals 0, so an id of one kind beside an
# id of the other could be read as one id. Every place that takes ids or
# names refuses the mix. The columns of bradley_terry, position_bias and a
# human baseline that point at each other are checked together too.
# --------------------------------------------------------------------------

_WHY_NOT_BOTH = (
    "to one type, because True and 1 are equal in Python, and so are False "
    "and 0, so two different {0}s could be read as one."
)


def _comparisons(n=24, **columns):
    frame = pd.DataFrame({
        "item_id": [k % 12 for k in range(n)], "model_a": ["x"] * n,
        "model_b": ["y"] * n, "winner": ["x" if k % 3 else "y" for k in range(n)],
    }).astype(object)
    return frame.assign(**{
        name: pd.Series(cells, dtype=object) for name, cells in columns.items()
    })


def test_bradley_terry_refuses_item_ids_that_mix_booleans_and_numbers():
    ids = [True, 1] + list(range(2, 12))
    with pytest.raises(ValueError) as refused:
        bradley_terry(_comparisons(item_id=ids * 2), n_boot=0)
    assert str(refused.value) == (
        "item_id must not mix booleans with numbers, got True (bool) and 1 "
        "(int). Convert the column " + _WHY_NOT_BOTH.format("id")
    )
    # A missing item id is no id, and is handled as before.
    fine = bradley_terry(
        _comparisons(item_id=[None, 1] * 12), n_boot=0
    )
    assert fine.n_missing_item_ids == 12


@pytest.mark.parametrize("winner, shown", [
    ([True, 0], "True (bool) and 1 (int)"),
    ([True, False, None, "tie"], "True (bool) and 1 (int)"),
], ids=["mixed", "booleans"])
def test_bradley_terry_refuses_a_boolean_winner_beside_numbered_models(
    winner, shown
):
    """A winner of True, meant as "model_a won", was read as model 1."""
    n = 24
    frame = _comparisons(
        model_a=[1, 0] * 12, model_b=[0, 1] * 12,
        winner=(winner * n)[:n],
    )
    with pytest.raises(ValueError) as refused:
        bradley_terry(frame, n_boot=0)
    assert str(refused.value) == (
        f"model_a, model_b and winner must not mix booleans with numbers, "
        f"got {shown}. Convert the three columns "
        + _WHY_NOT_BOTH.format("model")
    )
    numbered = bradley_terry(
        frame.assign(winner=[1, 0, None, "tie"] * 6), n_boot=0
    )
    assert numbered.n_models == 2


@pytest.mark.parametrize("names, reference, shown", [
    ([1, 0], True, "True (bool) and 0 (int)"),
    ([True, False], 1, "False (bool) and 1 (int)"),
], ids=["boolean", "number"])
def test_bradley_terry_refuses_a_reference_of_the_other_kind(
    names, reference, shown
):
    """reference=True pinned the model named 1 at zero."""
    frame = _comparisons(
        model_a=names[:1] * 24, model_b=names[1:] * 24,
        winner=(names + names[:1]) * 8,
    )
    with pytest.raises(ValueError) as refused:
        bradley_terry(frame, n_boot=0, reference=reference)
    assert str(refused.value) == (
        f"reference and the model names must not mix booleans with numbers, "
        f"got {shown}. Convert both " + _WHY_NOT_BOTH.format("model")
    )
    r = bradley_terry(frame, n_boot=0, reference=names[0])
    assert r.reference is names[0]


def _judged(**columns):
    frame = pd.DataFrame({
        "pair_id": range(12), "option_a": ["x"] * 12, "option_b": ["y"] * 12,
        "winner": ["x"] * 7 + ["y"] * 5,
    }).astype(object)
    return frame.assign(**{
        name: pd.Series(cells, dtype=object) for name, cells in columns.items()
    })


@pytest.mark.parametrize("columns, name, what, noun, shown", [
    ({"pair_id": [True, 1] + list(range(2, 12))},
     "pair_id", "the column", "id", "True (bool) and 1 (int)"),
    ({"option_a": [True, 1] * 6, "option_b": [2] * 12, "winner": [2] * 12},
     "option_a and option_b", "both columns and the winner column", "output",
     "True (bool) and 1 (int)"),
    ({"option_a": [1] * 12, "option_b": [0] * 12,
      "winner": [True, False] * 6},
     "option_a, option_b and winner", "the three columns", "output",
     "True (bool) and 1 (int)"),
    ({"option_a": [True] * 12, "option_b": [False] * 12,
      "winner": [1, 0, None] * 4},
     "option_a, option_b and winner", "the three columns", "output",
     "True (bool) and 1 (int)"),
], ids=["pair-id", "options", "boolean-winner", "numbered-winner"])
def test_position_bias_refuses_booleans_beside_numbers(
    columns, name, what, noun, shown
):
    with pytest.raises(ValueError) as refused:
        position_bias(_judged(**columns))
    assert str(refused.value) == (
        f"{name} must not mix booleans with numbers, got {shown}. Convert "
        f"{what} " + _WHY_NOT_BOTH.format(noun)
    )


def test_position_bias_still_takes_boolean_options_with_a_boolean_winner():
    r = position_bias(_judged(
        option_a=[True] * 12, option_b=[False] * 12,
        winner=[True] * 7 + [False] * 4 + [None],
    ))
    assert (r.n_a_wins, r.n_decisive, r.n_ties) == (7, 11, 1)


def _baseline_frame(**columns):
    frame = pd.DataFrame({
        "item_id": np.repeat(range(4), 2), "cluster_id": np.repeat(range(4), 2),
        "rater_id": ["r0", "r1"] * 4,
        "rating": ["x", "x", "y", "x", "x", "x", "y", "y"],
    }).astype(object)
    return frame.assign(**{
        name: pd.Series(cells, dtype=object) for name, cells in columns.items()
    })


def _against_baseline(frame, item_ids):
    return judge_validation(
        ["x", "y", "x", "y"], ["x", "y", "y", "y"], item_ids=item_ids,
        human_baseline=frame, ties="category", n_boot=20, seed=0,
    )


@pytest.mark.parametrize("columns, item_ids, name, what", [
    ({"item_id": [True, 1, 2, 2, 3, 3, 4, 4]}, [1, 2, 3, 4],
     "human_baseline item_id", "the column"),
    ({"cluster_id": [True, True, 1, 1, 2, 2, 3, 3]}, [0, 1, 2, 3],
     "human_baseline cluster_id", "the column"),
    ({"rater_id": [True, 2, 1, 2, True, 2, 1, 2]}, [0, 1, 2, 3],
     "human_baseline rater_id", "the column"),
    ({"item_id": [1, 1, 2, 2, 3, 3, 4, 4]}, [True, 1, 2, 3],
     "item_ids", "the ids"),
    ({"item_id": [1, 1, 2, 2, 3, 3, 4, 4]}, [2, 3, 4, True],
     "item_ids", "the ids"),
], ids=["item", "cluster", "rater", "item-ids", "item-ids-apart"])
def test_a_baseline_refuses_ids_that_mix_booleans_and_numbers(
    columns, item_ids, name, what
):
    with pytest.raises(ValueError) as refused:
        _against_baseline(_baseline_frame(**columns), item_ids)
    message = str(refused.value)
    assert message.startswith(
        f"{name} must not mix booleans with numbers, got True (bool) and "
    )
    assert message.endswith(f"Convert {what} " + _WHY_NOT_BOTH.format("id"))


@pytest.mark.parametrize("in_frame, item_ids, shown", [
    ([True, True, False, False], [1, 0, 2, 3], "True (bool) and 1 (int)"),
    ([1, 1, 0, 0], [True, False], "True (bool) and 1 (int)"),
], ids=["booleans-in-the-frame", "booleans-in-item-ids"])
def test_item_ids_and_baseline_items_of_two_kinds_are_refused(
    in_frame, item_ids, shown
):
    """Neither side mixes the two, and True still found item 1."""
    n = len(item_ids)
    frame = _baseline_frame().iloc[:4].assign(
        item_id=pd.Series(in_frame, dtype=object)
    )
    with pytest.raises(ValueError) as refused:
        judge_validation(
            ["x", "y", "x", "y"][:n], ["x", "y", "y", "y"][:n],
            item_ids=item_ids, human_baseline=frame, ties="category",
            n_boot=20, seed=0,
        )
    assert str(refused.value) == (
        f"item_ids and human_baseline item_id must not mix booleans with "
        f"numbers, got {shown}. Convert both " + _WHY_NOT_BOTH.format("id")
    )


def test_slices_that_differ_only_in_true_and_one_inside_a_tuple_are_refused():
    slices = [("hard", True)] * 6 + [("hard", 1)] * 6
    with pytest.raises(ValueError, match=re.escape(
        "slices must not mix booleans and numbers, got ('hard', True) and "
        "('hard', 1)."
    )):
        judge_validation(["x", "y"] * 6, ["x", "x", "y"] * 4, slices=slices,
                         n_boot=0)


# --------------------------------------------------------------------------
# One rule for comparing results. Two results of one class are equal when
# every field holds the same figures. NaN beside NaN is the same figure, and
# a table compares cell by cell. == always answers True or False, and equal
# results hash alike.
#
# On 0.6.0 a result that held NaN was unequal to its own pickle, and == on a
# result that held a table raised "The truth value of a DataFrame is
# ambiguous".
# --------------------------------------------------------------------------

_ZERO_ONE = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1] * 4
_OTHER = [1, 0, 0, 1, 0, 1, 1, 0, 0, 1] * 4
_SCORES = [0.1, 0.4, 0.35, 0.8, 0.65, 0.2, 0.9, 0.55, 0.7, 0.05]


def _rated(raters=("r0", "r1", "r2")):
    rng = np.random.default_rng(7)
    rows = [(f"i{i}", who, int(rng.integers(0, 3)))
            for i in range(20) for who in raters]
    return pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])


def _played():
    rng = np.random.default_rng(8)
    rows = []
    for item in range(40):
        a, b = [("m1", "m2"), ("m2", "m3"), ("m3", "m1")][item % 3]
        rows.append((f"q{item}", a, b, [a, b, "tie"][rng.integers(0, 3)]))
    return pd.DataFrame(rows, columns=["item_id", "model_a", "model_b", "winner"])


def _never_met():
    return pd.DataFrame(
        [("q1", "a", "b", "a"), ("q2", "a", "b", "b"), ("q3", "c", "d", "c"),
         ("q4", "c", "d", "d")],
        columns=["item_id", "model_a", "model_b", "winner"],
    )


# Every public function, on data that fills its tables, on data that leaves
# NaN in its fields, or on both.
_MAKES = {
    "score": lambda: score_ci(_ZERO_ONE),
    "score-bootstrap": lambda: score_ci(_SCORES, n_boot=50, seed=0),
    "paired": lambda: compare_paired(_ZERO_ONE, _OTHER),
    "paired-all-tied": lambda: compare_paired(
        _SCORES, _SCORES, method="wilcoxon"),
    "independent": lambda: compare_independent(_ZERO_ONE, _OTHER[:30]),
    "agreement": lambda: rater_agreement(_rated(), n_boot=50, seed=0),
    "agreement-no-interval": lambda: rater_agreement(
        _rated(), bootstrap_ci=False),
    "agreement-undefined": lambda: rater_agreement(
        _rated().assign(rating=1), n_boot=50, seed=0),
    "cohen": lambda: cohens_kappa(_ZERO_ONE, _OTHER, n_boot=50, seed=0),
    "cohen-one-pattern": lambda: cohens_kappa(["a"] * 10, ["b"] * 10, seed=0),
    "cohen-undefined": lambda: cohens_kappa(["a"] * 10, ["a"] * 10, seed=0),
    "fleiss": lambda: fleiss_kappa(_rated(), n_boot=50, seed=0),
    "judge": lambda: judge_validation(
        _ZERO_ONE, _OTHER, slices=["x"] * 30 + ["y"] * 10, n_boot=50, seed=0),
    "judge-no-interval": lambda: judge_validation(_ZERO_ONE, _OTHER, n_boot=0),
    "judge-baseline": lambda: judge_validation(
        ["x", "y", "x", "y"], ["x", "y", "y", "y"], item_ids=range(4),
        human_baseline=_baseline_frame(), ties="category", n_boot=20, seed=0),
    "position": lambda: position_bias(_judged()),
    "position-all-ties": lambda: position_bias(_judged(winner=[None] * 12)),
    "length": lambda: length_bias(
        _ZERO_ONE, [[90, 40], [30, 80], [70, 60], [20, 55], [45, 45]] * 8,
        _OTHER),
    "length-separated": lambda: length_bias(
        ["A", "B"] * 5, [[90, 40], [30, 80]] * 5),
    "models": lambda: bradley_terry(_played(), n_boot=50, seed=0),
    "models-elo": lambda: to_elo(bradley_terry(_played(), n_boot=50, seed=0)),
    "models-never-met": lambda: bradley_terry(_never_met(), n_boot=0),
    "effect": lambda: detectable_effect(500, baseline=0.3),
    "effect-unattainable": lambda: detectable_effect(4, baseline=0.3),
    "size": lambda: min_sample_size(0.1, baseline=0.3),
    "report": lambda: audit(
        scores={"new": _ZERO_ONE, "old": _OTHER}, ratings=_rated(),
        judge={"human": _ZERO_ONE, "judge": _OTHER},
        config={"seed": 0, "n_boot": 50}),
    "report-empty-checks": lambda: audit(
        scores={"new": _ZERO_ONE}, config={"seed": 0}),
}
_MADE = {name: make() for name, make in _MAKES.items()}


def _parts(result):
    """The result, and every result inside it."""
    yield result
    if isinstance(result, evalaudit.AuditReport):
        yield result.config
        for part in result.findings + result.not_run:
            yield from _parts(part)
    if isinstance(result, evalaudit.Finding) and result.result is not None:
        yield from _parts(result.result)


_ONE_OF_EACH = {}
for _result in _MADE.values():
    for _part in _parts(_result):
        _ONE_OF_EACH.setdefault(type(_part), _part)


def test_the_results_below_cover_every_public_result_class():
    classes = {
        value for name, value in vars(evalaudit).items()
        if name in evalaudit.__all__ and dataclasses.is_dataclass(value)
    }
    assert classes == set(_ONE_OF_EACH)
    assert len(classes) == 13


@pytest.mark.parametrize("name", list(_MAKES))
def test_the_same_figures_compare_equal_and_hash_alike(name):
    r = _MADE[name]
    same = {
        "the same call again": _MAKES[name](),
        "a pickle": pickle.loads(pickle.dumps(r)),
        "a deep copy": copy.deepcopy(r),
        "a shallow copy": copy.copy(r),
        "replace with no change": dataclasses.replace(r),
    }
    for how, other in same.items():
        assert (r == other) is True, how
        assert (other == r) is True, how
        assert (r != other) is False, how
        assert hash(r) == hash(other), how
    assert len({r, *same.values()}) == 1


@pytest.mark.parametrize("name", list(_MAKES))
def test_a_result_with_any_other_figure_is_unequal(name):
    """Each field in turn, and each result inside a report, takes a value it
    did not hold."""
    for part in _parts(_MADE[name]):
        for field in dataclasses.fields(part):
            held = getattr(part, field.name)
            nothing = held is None or (
                isinstance(held, float) and math.isnan(held)
            )
            for other in (None, float("nan"), -12345.5, "something else"):
                if nothing and repr(other) == repr(held):
                    continue
                changed = dataclasses.replace(part, **{field.name: other})
                if getattr(changed, field.name) is held:
                    continue  # PositionBias works a missing status out
                assert (part == changed) is False, (field.name, other)
                assert (changed == part) is False, (field.name, other)
                assert (part != changed) is True, (field.name, other)


def _table_fields(result):
    return [f.name for f in dataclasses.fields(result)
            if isinstance(getattr(result, f.name), pd.DataFrame)]


def _edited_tables(table):
    """The table with one thing about it changed, one at a time."""
    yield "a row fewer", table.iloc[:-1]
    yield "a column fewer", table.iloc[:, :-1]
    yield "rows in another order", table.iloc[::-1]
    yield "a renamed column", table.set_axis(
        ["renamed", *table.columns[1:]], axis=1)
    yield "a renamed row", table.set_axis(["renamed", *table.index[1:]], axis=0)
    for k in range(table.shape[1]):
        for value in (np.nan, -12345.5, "something else"):
            edited = table.astype(object).copy()
            if pd.isna(edited.iloc[0, k]) and value != value:
                continue
            edited.iloc[0, k] = value
            yield f"cell 0 of column {k} set to {value}", edited


@pytest.mark.parametrize("name", [
    n for n, r in _MADE.items()
    if any(len(getattr(p, f)) > 1 for p in _parts(r) for f in _table_fields(p))
])
def test_a_table_with_any_other_content_makes_a_result_unequal(name):
    checked = 0
    for part in _parts(_MADE[name]):
        for field in _table_fields(part):
            table = getattr(part, field)
            if len(table) < 2:
                continue
            for what, edited in _edited_tables(table):
                changed = dataclasses.replace(part, **{field: edited})
                assert (part == changed) is False, (field, what)
                assert (changed == part) is False, (field, what)
                checked += 1
            # The cells decide, whatever type a column stores them as.
            stored = dataclasses.replace(part, **{field: table.astype(object)})
            assert (part == stored) is True, field
            assert hash(part) == hash(stored), field
    assert checked


def test_a_nan_in_one_result_and_a_number_or_none_in_the_other_is_a_difference():
    r = _MADE["cohen-one-pattern"]
    assert math.isnan(r.ci_low)
    assert r != dataclasses.replace(r, ci_low=0.0)
    assert r != dataclasses.replace(r, ci_low=None)
    assert r == dataclasses.replace(r, ci_low=np.float32("nan"))
    assert hash(r) == hash(dataclasses.replace(r, ci_low=np.float32("nan")))


@pytest.mark.parametrize("cls", list(_ONE_OF_EACH), ids=lambda c: c.__name__)
def test_a_result_is_unequal_to_anything_of_another_class(cls):
    r = _ONE_OF_EACH[cls]
    strangers = [None, 0, float("nan"), "text", (), np.arange(3),
                 pd.DataFrame({"a": [1, 2]})]
    strangers += [v for c, v in _ONE_OF_EACH.items() if c is not cls]
    for other in strangers:
        if isinstance(other, (np.ndarray, pd.DataFrame)):
            continue  # numpy and pandas answer for these cell by cell
        assert (r == other) is False
        assert (r != other) is True
        assert r not in [other]


class _RefusesToCompare:
    __hash__ = None

    def __eq__(self, other):
        raise RuntimeError("no comparison here")


@pytest.mark.parametrize("first, second, same", [
    (np.array([1.0, np.nan]), np.array([1.0, np.nan]), True),
    (np.array([1.0, np.nan]), np.array([1.0, 2.0]), False),
    (np.arange(4), np.arange(4).reshape(2, 2), False),
    (np.arange(3), np.arange(4), False),
    (np.arange(3), [0, 1, 2], False),
    (np.arange(3), 5, False),
    (pd.Series([1, None]), pd.Series([1, None]), True),
    (pd.Series([1, 2]), pd.Series([1, 2], index=[5, 6]), False),
    (pd.Series([1, 2]), np.array([1, 2]), False),
    (pd.Series([1, pd.NA], dtype="Int64"), pd.Series([1.0, np.nan]), True),
    (pd.DataFrame({"a": [(1, np.nan)]}), pd.DataFrame({"a": [(1, np.nan)]}),
     True),
    (pd.DataFrame({"a": [2 ** 53]}), pd.DataFrame({"a": [2 ** 53 + 1]}), False),
    (pd.DataFrame({"a": [2.0 ** 53]}), pd.DataFrame({"a": [2 ** 53 + 1]}),
     False),
    ([1, float("nan")], [1, float("nan")], True),
    ([1, 2], (1, 2), False),
    (pd.NA, pd.NA, True),
    (pd.NA, 1, False),
    (_RefusesToCompare(), _RefusesToCompare(), False),
], ids=["arrays", "arrays-apart", "shapes", "lengths", "array-and-list",
        "array-and-number", "series", "series-index", "series-and-array",
        "nullable", "tuple-cells", "big-integers", "big-integer-and-float",
        "lists", "list-and-tuple", "pd-na", "pd-na-and-number",
        "raises-when-compared"])
def test_comparing_results_never_raises_whatever_a_finding_holds(
    first, second, same
):
    a, b = (evalaudit.Finding("compare", "info", "t", "d", result=held)
            for held in (first, second))
    assert (a == b) is same
    assert (b == a) is same
    assert a == a
    assert isinstance(hash(a), int)
    if same:
        assert hash(a) == hash(b)


def test_equal_figures_of_two_number_types_hash_alike():
    plain = evalaudit.ScoreCI(0.5, 0.25, 0.75, 10, "wilson", True)
    numpy_held = evalaudit.ScoreCI(
        np.float32(0.5), np.float64(0.25), np.float16(0.75), np.int64(10),
        np.str_("wilson"), np.True_,
    )
    assert plain == numpy_held
    assert hash(plain) == hash(numpy_held)
    # The float32 nearest 0.1 is another number, 0.10000000149.
    near = dataclasses.replace(plain, estimate=0.1)
    narrow = dataclasses.replace(plain, estimate=np.float32(0.1))
    assert near != narrow


def test_editing_a_table_in_place_changes_equality_and_not_the_hash():
    r, untouched = _MAKES["agreement"](), _MAKES["agreement"]()
    before = hash(r)
    r.item_disagreement.iloc[0, r.item_disagreement.columns.get_loc(
        "disagreement")] = 9.0
    assert r != untouched
    assert hash(r) == before == hash(untouched)
    r.item_disagreement.iloc[0] = untouched.item_disagreement.iloc[0]
    assert r == untouched


@pytest.mark.parametrize("cls", list(_ONE_OF_EACH), ids=lambda c: c.__name__)
def test_the_result_classes_are_still_plain_frozen_dataclasses(cls):
    r = _ONE_OF_EACH[cls]
    names = [f.name for f in dataclasses.fields(cls)]
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(r, names[0], 1)
    assert repr(r).startswith(f"{cls.__name__}({names[0]}=")
    assert list(dataclasses.asdict(r)) == names
    assert vars(r).keys() == set(names)
    assert not hasattr(r, "__slots__")


def test_the_comparison_rule_is_documented():
    doc = " ".join(evalaudit.ScoreCI.__eq__.__doc__.split())
    assert "NaN beside NaN is the same figure" in doc
    assert "cell by cell" in doc
    hashing = " ".join(evalaudit.ScoreCI.__hash__.__doc__.split())
    assert "leaves out" in hashing
    for cls in (evalaudit.AgreementResult, evalaudit.JudgeValidation,
                evalaudit.BTResult):
        assert "``==`` compares the" in " ".join(cls.__doc__.split())


def test_a_finding_that_holds_a_list_inside_itself_still_compares():
    loops = []
    for _ in range(2):
        held = [1]
        held.append(held)
        loops.append(evalaudit.Finding("compare", "info", "t", "d", result=held))
    assert (loops[0] == loops[1]) is False
    assert loops[0] == loops[0]
    assert hash(loops[0]) == hash(loops[1])


def test_a_private_record_of_slice_rows_compares_too():
    rows = _MADE["judge"]._slice_rows()
    assert rows == _MADE["judge"]._slice_rows()
    assert rows != dataclasses.replace(rows, alpha=rows.alpha + 1)


# numpy reads one second as equal to 1 and a numpy day as equal to the
# Python date, and hashes neither the same way.
_AWKWARD_VALUES = [
    True, 0, 1, 1.0, 0.5, float("nan"), complex(1), Decimal("0.5"),
    np.int64(1), np.float32(0.5), np.float64("nan"), np.bool_(True),
    np.longdouble(0.5), "a", np.str_("a"), b"a", None, pd.NA, pd.NaT,
    datetime.date(2026, 1, 1), datetime.datetime(2026, 1, 1),
    pd.Timestamp("2026-01-01"), np.datetime64("2026-01-01"),
    np.datetime64("2026-01-01", "s"), np.datetime64("NaT", "s"),
    datetime.timedelta(seconds=1), pd.Timedelta("1s"),
    np.timedelta64(1, "s"), np.timedelta64(1000, "ms"),
    np.timedelta64(0, "s"),
    (1, float("nan")), (True, np.nan), (np.datetime64("2026-01-01"),),
    (datetime.date(2026, 1, 1),), [1, 2], ([1],), {"a": 1},
    {"a": float("nan")}, {"b": 1}, frozenset([1]), np.array(1),
    np.array([1, 2]), np.array([[1, "a"]], dtype=object),
    np.array([1, "a"], dtype=object), pd.array([1, None], dtype="Int64"),
    pd.Categorical(["a", None]), pd.Series([1, 2]), pd.Index([1, 2]),
]


@pytest.mark.parametrize("first", range(len(_AWKWARD_VALUES)))
def test_equal_results_hash_alike_whatever_they_hold(first):
    def holding(value):
        return evalaudit.Finding("compare", "info", "t", "d", result=value)

    held = _AWKWARD_VALUES[first]
    mine = holding(held)
    assert mine == holding(pickle.loads(pickle.dumps(held)))
    for other in map(holding, _AWKWARD_VALUES):
        same = mine == other
        assert type(same) is bool
        assert same is (other == mine), other
        if same:
            assert hash(mine) == hash(other), other


@pytest.mark.parametrize("first, second", [
    (np.timedelta64(1, "s"), 1),
    (np.datetime64("2026-01-01"), datetime.date(2026, 1, 1)),
    (pd.array([1, None], dtype="Int64"), 1),
    (pd.array([1, None], dtype="Int64"), pd.array([1, 2], dtype="Int64")),
    (np.array([[1, "a"]], dtype=object), np.array([1, "a"], dtype=object)),
    ({"a": float("nan")}, {"a": 1.0}),
    ({"a": 1}, {"b": 1}),
    ({"a": 1}, {"a": 1, "b": 2}),
], ids=["second-and-one", "numpy-day-and-date", "nullable-array-and-one",
        "nullable-arrays", "object-shapes", "dict-values", "dict-keys",
        "dict-sizes"])
def test_two_different_things_in_a_result_are_a_difference(first, second):
    a, b = (evalaudit.Finding("compare", "info", "t", "d", result=held)
            for held in (first, second))
    assert (a == b) is False
    assert (b == a) is False


@pytest.mark.parametrize("name", ["Tie", " tie", "TIE "])
def test_a_model_called_tie_is_refused_in_any_spelling_a_tie_is_read_in(name):
    frame = pd.DataFrame({
        "item_id": [0, 1, 2], "model_a": name, "model_b": "y",
        "winner": ["y", "y", "y"],
    })
    with pytest.raises(ValueError, match=re.escape(
        f"a model is called {name!r}, and 'tie' is how this reads a tie"
    )):
        bradley_terry(frame, n_boot=0)


def test_a_mix_inside_tuple_item_ids_is_named_after_item_ids():
    """The baseline holds one kind, so its column is not the one to name."""
    ids = [("q", 1), ("q", True), ("q", 2), ("q", 3)]
    cells = np.empty(8, dtype=object)
    cells[:] = [("q", k) for k in (0, 0, 5, 5, 2, 2, 3, 3)]
    frame = _baseline_frame().iloc[:8].assign(item_id=cells)
    with pytest.raises(ValueError, match=re.escape(
        "item_ids must not mix booleans with numbers, got ('q', True) "
        "(tuple) and ('q', 1) (tuple). Convert the ids to one type"
    )) as refused:
        judge_validation(
            ["x", "y", "x", "y"], ["x", "y", "y", "y"], item_ids=ids,
            human_baseline=frame, ties="category", n_boot=20, seed=0,
        )
    assert str(refused.value).startswith("item_ids must not mix")
