"""Every public function that takes a confidence level refuses one outside (0, 1).

Four functions checked it and three did not. At confidence=1.5 those three
returned NaN bounds, bounds clipped to -100% and 100%, or an error from
inside numpy, depending on the method, and the signed-rank interval in
compare_paired returned an ordinary-looking interval under a "150% CI"
label. Now all seven say the same sentence, which is the one bradley_terry
already used, copied out here by hand so a change to it anywhere shows up.

position_bias and length_bias printed "95% CI" with no way to ask for
another level. They take ``confidence`` from 0.7.0 and are listed here too.
So are cohens_kappa and fleiss_kappa, which gained an interval in 0.7.0.

The list of functions is checked against the package rather than trusted.
A new public function that takes ``confidence`` fails the first test until
it is added here, which is how the three that had no check went unnoticed.
"""

import inspect
import math
import re
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

import evalaudit


def ratings():
    return pd.DataFrame({
        "item_id": ["a", "a", "b", "b", "c", "c"],
        "rater_id": ["r1", "r2", "r1", "r2", "r1", "r2"],
        "rating": [1, 1, 0, 1, 0, 0],
    })


def comparisons():
    return pd.DataFrame({
        "item_id": ["q1", "q2", "q3"],
        "model_a": ["x", "y", "x"],
        "model_b": ["y", "x", "y"],
        "winner": ["x", "x", "y"],
    })


def judgements():
    """One judgement per pair, as position_bias reads them."""
    return pd.DataFrame({
        "pair_id": ["p1", "p2", "p3"],
        "option_a": ["x", "y", "x"],
        "option_b": ["y", "x", "y"],
        "winner": ["x", "x", "y"],
    })


# One valid call per function, with the level swapped in. audit takes the
# level through its config rather than its signature, so it is listed by hand.
CALLS = {
    "score_ci": lambda c: evalaudit.score_ci([1, 0, 1, 1], confidence=c),
    "compare_paired": lambda c: evalaudit.compare_paired(
        [1, 0, 1, 1], [0, 0, 1, 0], confidence=c
    ),
    "compare_independent": lambda c: evalaudit.compare_independent(
        [1, 0, 1, 1], [0, 0, 1], confidence=c
    ),
    "rater_agreement": lambda c: evalaudit.rater_agreement(
        ratings(), confidence=c, bootstrap_ci=False
    ),
    "judge_validation": lambda c: evalaudit.judge_validation(
        [0, 1, 1, 0], [0, 1, 0, 0], confidence=c, n_boot=0
    ),
    "bradley_terry": lambda c: evalaudit.bradley_terry(
        comparisons(), confidence=c, n_boot=0
    ),
    "position_bias": lambda c: evalaudit.position_bias(
        judgements(), confidence=c
    ),
    # Three pairs whose fit exists, so the profile likelihood interval is
    # computed.
    "length_bias": lambda c: evalaudit.length_bias(
        [1, 0, 1], [[4, 5], [5, 5], [6, 5]], confidence=c
    ),
    "cohens_kappa": lambda c: evalaudit.cohens_kappa(
        [1, 0, 1, 1, 0, 0], [1, 0, 0, 1, 0, 1], confidence=c, n_boot=50,
        seed=1,
    ),
    "fleiss_kappa": lambda c: evalaudit.fleiss_kappa(
        ratings(), confidence=c, n_boot=50, seed=1
    ),
    # audit refuses fewer resamples than leave one in each tail, which is
    # 2000 at 99.9%. Its default of 1000 covers levels up to 99.8%.
    "audit": lambda c: evalaudit.audit(
        scores=[1, 0, 1, 1], config={"confidence": c, "n_boot": 2000}
    ),
}

# Zero and one are the two a check written as 0 <= c <= 1 lets through.
BAD_LEVELS = [0.0, 1.0, 1.5, -0.2, math.nan]


def refusal(level):
    return re.escape(f"confidence must be in (0, 1), got {level}")


def test_every_public_function_taking_confidence_is_listed():
    taking = {
        name for name in evalaudit.__all__
        if inspect.isfunction(getattr(evalaudit, name))
        and "confidence" in inspect.signature(getattr(evalaudit, name)).parameters
    }
    assert taking == set(CALLS) - {"audit"}


@pytest.mark.parametrize("level", BAD_LEVELS, ids=str)
@pytest.mark.parametrize("name", sorted(CALLS))
def test_a_level_outside_the_unit_interval_is_refused(name, level):
    with pytest.raises(ValueError, match=refusal(level)):
        CALLS[name](level)


@pytest.mark.parametrize("name", sorted(CALLS))
def test_levels_just_inside_the_unit_interval_still_run(name):
    for level in (0.5, 0.999):
        assert CALLS[name](level) is not None


# The refusal has to come before the method is chosen. These data are 0/1,
# so a check placed after dispatch would meet the t or wilcoxon refusal first
# and the caller would be told about the wrong mistake.
METHOD_CALLS = [
    ("score_ci", m, lambda c, m=m: evalaudit.score_ci(
        [1, 0, 1, 1], method=m, confidence=c))
    for m in ("auto", "wilson", "bootstrap", "t")
] + [
    ("compare_paired", m, lambda c, m=m: evalaudit.compare_paired(
        [1, 0, 1, 1], [0, 0, 1, 0], method=m, confidence=c))
    for m in ("auto", "mcnemar", "bootstrap", "wilcoxon")
] + [
    ("compare_independent", m, lambda c, m=m: evalaudit.compare_independent(
        [1, 0, 1, 1], [0, 0, 1], method=m, confidence=c))
    for m in ("auto", "score", "bootstrap", "t")
]


@pytest.mark.parametrize(
    "name, method, call", METHOD_CALLS,
    ids=[f"{name}-{method}" for name, method, _ in METHOD_CALLS],
)
def test_the_refusal_comes_before_the_method_is_chosen(name, method, call):
    with pytest.raises(ValueError, match=refusal(1.5)):
        call(1.5)


# --------------------------------------------------------------------------
# 0.7.0. A level or a seed of the wrong kind gets the same sentence from
# every function (INP-10, INP-19)
#
# score_ci and the two compare functions refused confidence="0.95" in words.
# The other seven compared the string with 0 and raised "TypeError: '<' not
# supported between instances of 'int' and 'str'". They handed seed=-1 to
# numpy, which raised "expected non-negative integer", raised a SeedSequence
# TypeError for seed=1.5, and took seed=True as seed 1. position_bias
# ignored every seed. The sentences are copied out here by hand.
# --------------------------------------------------------------------------

MODULE_CALLS = sorted(set(CALLS) - {"audit"})


@pytest.mark.parametrize("level", ["0.95", b"0.95", None, [0.95]], ids=repr)
@pytest.mark.parametrize("name", MODULE_CALLS)
def test_a_level_that_is_not_a_number_is_refused_in_words(name, level):
    with pytest.raises(ValueError) as refused:
        CALLS[name](level)
    assert str(refused.value) == (
        f"confidence must be in (0, 1), got {level!r}, which is not a "
        f"number. Pass the level as a number, such as 0.95"
    )


@pytest.mark.parametrize("name", MODULE_CALLS)
def test_a_float32_level_reads_as_the_decimal_it_was_written_as(name):
    """np.float32(0.9) is 0.89999997615814208984375 as a float64, and the
    summaries printed '89.99999761581421% CI'. Each function now reads it as
    0.9, the decimal float32 itself prints, so the result is the one 0.9
    gives."""
    plain = CALLS[name](0.9)
    for level in (np.float32(0.9), np.float16(0.9)):
        r = CALLS[name](level)
        assert type(r.confidence) is float
        assert r.confidence == 0.9
        assert r.summary() == plain.summary()
        assert "89.99" not in r.summary()


def seed_calls():
    return {
        "score_ci": lambda s: evalaudit.score_ci([0.2, 0.5, 0.9, 0.4], seed=s),
        "compare_paired": lambda s: evalaudit.compare_paired(
            [0.9, 0.1, 0.4, 0.7, 0.3, 0.8], [0.5, 0.2, 0.6, 0.4, 0.1, 0.9],
            seed=s,
        ),
        "compare_independent": lambda s: evalaudit.compare_independent(
            [0.9, 0.1, 0.4, 0.7], [0.5, 0.2, 0.6, 0.4], seed=s
        ),
        "rater_agreement": lambda s: evalaudit.rater_agreement(
            ratings(), n_boot=50, seed=s
        ),
        "judge_validation": lambda s: evalaudit.judge_validation(
            [0, 1, 1, 0, 1, 0], [0, 1, 0, 0, 1, 1], n_boot=50, seed=s
        ),
        "bradley_terry": lambda s: evalaudit.bradley_terry(
            comparisons(), n_boot=20, seed=s
        ),
        "position_bias": lambda s: evalaudit.position_bias(
            judgements(), seed=s
        ),
        "cohens_kappa": lambda s: evalaudit.cohens_kappa(
            [1, 0, 1, 1, 0, 0], [1, 0, 0, 1, 0, 1], n_boot=50, seed=s
        ),
        "fleiss_kappa": lambda s: evalaudit.fleiss_kappa(
            ratings(), n_boot=50, seed=s
        ),
    }


def test_every_public_function_taking_a_seed_is_listed():
    taking = {
        name for name in evalaudit.__all__
        if inspect.isfunction(getattr(evalaudit, name))
        and "seed" in inspect.signature(getattr(evalaudit, name)).parameters
    }
    assert taking == set(seed_calls())


# Each bad seed with the way the message prints it. A numpy scalar prints
# as the plain number it holds.
BAD_SEEDS = [
    (-1, "-1"), (1.5, "1.5"), (True, "True"), ("1", "'1'"),
    ([1, 2], "[1, 2]"), (np.int64(-2), "-2"), (np.bool_(False), "False"),
]


@pytest.mark.parametrize("seed, shown", BAD_SEEDS, ids=[s for _, s in BAD_SEEDS])
@pytest.mark.parametrize("name", sorted(seed_calls()))
def test_a_seed_that_is_not_a_whole_number_is_refused_in_words(name, seed, shown):
    with pytest.raises(ValueError) as refused:
        seed_calls()[name](seed)
    assert str(refused.value) == (
        f"seed must be None or a non-negative whole number, got {shown}. "
        f"Pass an int such as 0 for results that reproduce, or None for "
        f"fresh resamples on every run"
    )


@pytest.mark.parametrize("name", sorted(seed_calls()))
def test_every_kind_of_good_seed_still_runs(name):
    for seed in (None, 0, 7, np.int64(3), 2 ** 40, np.random.SeedSequence(5),
                 np.random.default_rng(5)):
        assert seed_calls()[name](seed) is not None


# --------------------------------------------------------------------------
# 0.7.0 wave 7. A level of any accepted number type is read as the plain
# float it equals. Fraction(19, 20) passed the check and reached numpy and
# scipy as a Fraction, which raised "TypeError: ufunc 'ndtri' not supported
# for the input types" or the same for 'isnan', in every function but
# judge_validation. It did on 0.6.0 too.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(CALLS))
def test_a_fraction_level_gives_the_result_its_float_gives(name):
    plain = CALLS[name](0.95)
    r = CALLS[name](Fraction(19, 20))
    assert r.summary() == plain.summary()
    if name != "audit":
        assert type(r.confidence) is float
        assert r.confidence == 0.95


@pytest.mark.parametrize("level", [
    Fraction(9, 10), Decimal("0.9"), np.float64(0.9), np.longdouble("0.9"),
], ids=["Fraction", "Decimal", "float64", "longdouble"])
@pytest.mark.parametrize("name", MODULE_CALLS)
def test_every_accepted_level_comes_back_as_a_plain_float(name, level):
    plain = CALLS[name](0.9)
    r = CALLS[name](level)
    assert type(r.confidence) is float
    assert r.confidence == 0.9
    assert r.summary() == plain.summary()


def test_the_shared_check_returns_a_plain_float_for_every_number_type():
    from evalaudit._types import _check_confidence
    for level, expected in [
        (0.95, 0.95), (np.float64(0.95), 0.95), (np.float32(0.95), 0.95),
        (np.float16(0.95), 0.95), (Fraction(19, 20), 0.95),
        (Decimal("0.95"), 0.95), (np.longdouble("0.95"), 0.95),
    ]:
        checked = _check_confidence(level)
        assert type(checked) is float, type(level)
        assert checked == expected, type(level)


@pytest.mark.parametrize("level, shown", [
    (Fraction(3, 2), "1.5"),
    (Fraction(-1, 5), "-0.2"),
    (Fraction(10 ** 400, 3), "inf"),
    # Strictly below 1, but no float lies between it and 1.
    (Fraction(10 ** 20 - 1, 10 ** 20), "1.0"),
    (Decimal("0.99999999999999999999"), "1.0"),
    (Decimal("NaN"), "nan"),
    (Decimal("sNaN"), "nan"),
    (Decimal("-Infinity"), "-inf"),
], ids=repr)
def test_a_level_out_of_range_as_a_float_is_refused_in_words(level, shown):
    with pytest.raises(ValueError) as refused:
        evalaudit.score_ci([1, 0, 1, 1], confidence=level)
    assert str(refused.value) == f"confidence must be in (0, 1), got {shown}"


# --------------------------------------------------------------------------
# 0.7.0. A Python int or float out of range prints as given, except an int
# too large for a float, which prints as the inf it is read as. A 400-digit
# number would not help anyone read the message.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("level, shown", [
    (2, "2"),
    (-3, "-3"),
    (0, "0"),
    (True, "True"),
    (1.5, "1.5"),
    (10 ** 400, "inf"),
    (-(10 ** 400), "-inf"),
], ids=["2", "-3", "0", "True", "1.5", "10**400", "-10**400"])
def test_a_plain_int_or_float_out_of_range_prints_as_the_docstring_says(
    level, shown
):
    with pytest.raises(ValueError) as refused:
        evalaudit.score_ci([1, 0, 1, 1], confidence=level)
    assert str(refused.value) == f"confidence must be in (0, 1), got {shown}"


def test_the_confidence_docstring_says_a_huge_int_prints_as_inf():
    from evalaudit._types import _check_confidence

    text = " ".join(_check_confidence.__doc__.split())
    assert "too large for a float prints as inf" in text


# --------------------------------------------------------------------------
# 0.7.0. A float32 or float16 level is read as the decimal its own type
# prints. Its nearest plain float is the value it holds, which for
# np.float32(0.9) is 0.8999999761581421, so "a numpy float is read as the
# nearest float" was wrong for those two widths.
# --------------------------------------------------------------------------

def test_only_wider_numbers_are_read_as_the_nearest_float():
    from evalaudit._types import _check_confidence

    assert float(np.float32(0.9)) == 0.8999999761581421
    assert _check_confidence(np.float32(0.9)) == 0.9
    assert _check_confidence(np.float16(0.9)) == 0.9
    for level, nearest in [
        (Fraction(1, 3), 0.3333333333333333),
        (Fraction(19, 20), 0.95),
        (Decimal("0.9"), 0.9),
        (np.float64(0.9), 0.9),
    ]:
        assert _check_confidence(level) == nearest, repr(level)


def test_the_confidence_docstring_says_which_floats_are_read_as_the_nearest():
    from evalaudit._types import _check_confidence

    text = " ".join(_check_confidence.__doc__.split())
    assert "a numpy float is read as the nearest float" not in text
    assert (
        "A Fraction, a Decimal, or a numpy float of another width, such as "
        "float64, is read as the nearest float."
    ) in text
