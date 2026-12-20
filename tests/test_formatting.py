"""Displayed numbers must never change the reading of a result.

Every summary rounds its numbers for a reader. Rounding is fine until it
lands a value on a line the verdict reads. A pass rate of 99.98% printed as
100.0% reads as a perfect score. A lower bound of 0.00004 printed as 0.000
reads as an interval that touches zero, next to a verdict that says it
clears zero. A p-value of 1e-9 printed as p=0.0000 reads as zero. These
tests hold the display to the value it stands for.

The reference checks here do not call the formatters. Each displayed figure
is parsed back with ``decimal`` and compared with the exact value of the
float it stands for. It has to sit within one unit of its own last digit,
and on the same side of every line the reading depends on.

The second half covers the Markdown report. Text from the client's data
(system names, slice labels, claims) goes into it, and it must not be able
to add a heading, a link, emphasis or raw HTML to the document.
"""

import math
import re
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

import evalaudit
from evalaudit import (
    AuditConfig,
    AuditReport,
    ComparisonResult,
    Finding,
    LengthBias,
    PositionBias,
    ScoreCI,
    SkippedCheck,
)


# --------------------------------------------------------------------------
# Reference checks, written from the decimal value of each float
# --------------------------------------------------------------------------

def _decimal(text: str) -> Decimal:
    return Decimal(text.rstrip("%").lstrip("+"))


def _unit(shown: Decimal) -> Decimal:
    """One unit of the last digit printed."""
    exponent = shown.as_tuple().exponent
    return Decimal(1).scaleb(min(exponent, 0))


def check_shown(text, value, scale=0, lines=(0.0,)):
    """The printed text is an honest rounding of value times 10**scale.

    Honest means within one unit of its own last digit of the exact value,
    and on the same side of each line as the value, with a value on a line
    printing as that line. Zero prints with no minus sign.
    """
    shown = _decimal(text)
    exact = Decimal(value).scaleb(scale)
    assert abs(shown - exact) <= _unit(shown), (text, value)
    for line in lines:
        mark = Decimal(repr(float(line))).scaleb(scale)
        assert (shown > mark) == (value > line), (text, value, line)
        assert (shown < mark) == (value < line), (text, value, line)
        assert (shown == mark) == (value == line), (text, value, line)
    if value == 0:
        assert not text.startswith("-"), text


_SCORE_HEAD = re.compile(
    r"^(\S+) pass rate \((\S+) CI: (\S+) to (\S+), n=\d+\)\."
)
_MEAN_HEAD = re.compile(
    r"^Mean score (\S+) \((\S+) CI: (\S+) to (\S+), n=\d+\)\."
)
_DIFFERENCE_HEAD = re.compile(
    r"^Difference (\S+) \((\S+) CI: (\S+) to (\S+), (?:paired|independent), "
    r"n=\d+\)\."
)


# Rates strictly inside (0, 1), close to an end, and both ends exactly.
RATES = [
    0.0, 1.0, 1e-12, 4e-5, 0.0004, 0.00049, 0.0005, 0.001, 0.0123, 0.5,
    0.9876, 0.999, 0.9995, 0.99951, 0.9998, 0.9999, 0.99996, 1 - 2 ** -40,
]

# Differences and bounds, which carry a sign.
DIFFERENCES = [
    0.0, -0.0, 4e-5, -4e-5, 0.0004, -0.0004, 0.00049, -0.00049, 0.0005,
    -0.0005, 1e-17, -1e-17, 0.025, -0.116, 0.99996, -0.99996, 1.0, -1.0,
]


# --------------------------------------------------------------------------
# EA-031. ScoreCI read "low-high", which runs into the minus sign
# --------------------------------------------------------------------------

def test_a_negative_mean_interval_reads_low_to_high():
    r = ScoreCI(-0.166, -0.215, -0.117, 50, "t", False)
    head = _MEAN_HEAD.match(r.summary())
    assert head is not None, r.summary()
    assert head.group(3, 4) == ("-0.215", "-0.117")
    assert "--" not in r.summary()


def test_a_pass_rate_interval_reads_low_to_high():
    r = ScoreCI(0.5, 0.412, 0.588, 120, "wilson", True)
    head = _SCORE_HEAD.match(r.summary())
    assert head is not None, r.summary()
    check_shown(head.group(3), 0.412, scale=2, lines=(0.0, 1.0))
    check_shown(head.group(4), 0.588, scale=2, lines=(0.0, 1.0))


def test_score_ci_on_real_data_uses_to():
    r = evalaudit.score_ci([1] * 30 + [0] * 20)
    assert _SCORE_HEAD.match(r.summary()) is not None, r.summary()


# --------------------------------------------------------------------------
# EA-031. A rate strictly inside (0, 1) never prints as 0.0% or 100.0%
# --------------------------------------------------------------------------

def test_4999_passes_of_5000_is_not_a_perfect_score():
    """It printed '100.0% pass rate (95% CI: 99.9%-100.0%, n=5000)'."""
    r = evalaudit.score_ci([1] * 4999 + [0])
    assert 0 < r.estimate < 1 and r.ci_high < 1
    head = _SCORE_HEAD.match(r.summary())
    assert head is not None, r.summary()
    for text, value in zip(head.group(1, 3, 4),
                           (r.estimate, r.ci_low, r.ci_high)):
        check_shown(text, value, scale=2, lines=(0.0, 1.0))
    assert "100.0%" not in r.summary()


def test_1_pass_of_5000_is_not_a_zero_score():
    r = evalaudit.score_ci([0] * 4999 + [1])
    head = _SCORE_HEAD.match(r.summary())
    assert head is not None, r.summary()
    for text, value in zip(head.group(1, 3, 4),
                           (r.estimate, r.ci_low, r.ci_high)):
        check_shown(text, value, scale=2, lines=(0.0, 1.0))


@pytest.mark.parametrize("rate", RATES, ids=repr)
def test_a_pass_rate_prints_on_the_side_of_each_end_it_is_on(rate):
    r = ScoreCI(rate, rate, rate, 100, "wilson", True)
    head = _SCORE_HEAD.match(r.summary())
    assert head is not None, r.summary()
    for text in head.group(1, 3, 4):
        check_shown(text, rate, scale=2, lines=(0.0, 1.0))


def test_exact_ends_print_as_the_ends():
    """0 and 1 are the only rates that print as 0.0% and 100.0%."""
    assert ScoreCI(1.0, 1.0, 1.0, 9, "wilson", True).summary().startswith(
        "100.0% pass rate (95% CI: 100.0% to 100.0%"
    )
    assert ScoreCI(0.0, 0.0, 0.0, 9, "wilson", True).summary().startswith(
        "0.0% pass rate (95% CI: 0.0% to 0.0%"
    )


def test_a_narrow_pass_rate_interval_does_not_span_zero_points():
    r = evalaudit.score_ci([1] * 4999 + [0])
    span = re.search(r"The interval spans (\S+) points?\.", r.summary())
    assert span is not None, r.summary()
    check_shown(span.group(1), r.width, scale=2)


@pytest.mark.parametrize("width", [0.0, 0.004, 0.0004, 0.996, 1.0], ids=repr)
def test_the_span_of_a_pass_rate_interval_is_honest(width):
    r = ScoreCI(0.5, 0.0, width, 100, "wilson", True)
    span = re.search(r"The interval spans (\S+) points?\.", r.summary())
    assert span is not None, r.summary()
    check_shown(span.group(1), width, scale=2, lines=(0.0, 1.0))


def test_the_span_of_a_mean_interval_is_honest():
    r = ScoreCI(0.5, 0.5, 0.50004, 100, "t", False)
    span = re.search(r"The interval spans (\S+)\.", r.summary())
    assert span is not None, r.summary()
    check_shown(span.group(1), r.width)


@pytest.mark.parametrize("rate", RATES, ids=repr)
def test_position_rates_print_on_the_right_side(rate):
    """The other summaries that print a share go through the same rule."""
    pb = PositionBias(
        "randomised", rate, rate, rate, 0.5, rate, 1, 2, float("nan"),
        2, 0, 2, 0, 0,
    )
    shown = re.search(
        r"Position A won (\S+) of .*?CI: (\S+) to (\S+), exact", pb.summary()
    )
    assert shown is not None, pb.summary()
    for text in shown.groups():
        check_shown(text, rate, scale=2, lines=(0.0, 0.5, 1.0))


@pytest.mark.parametrize("low", [0.49996, 0.5, 0.50004], ids=repr)
def test_a_position_bound_near_a_half_shows_which_side_it_is_on(low):
    """The verdict reads whether the interval clears 50%."""
    pb = PositionBias(
        "randomised", 0.6, low, 0.7, 0.01, 0.6, 60, 100, float("nan"),
        100, 0, 100, 0, 0,
    )
    shown = re.search(r"CI: (\S+) to", pb.summary())
    check_shown(shown.group(1), low, scale=2, lines=(0.0, 0.5, 1.0))
    assert pb.has_position_effect == (low > 0.5)


# --------------------------------------------------------------------------
# EA-031. Bounds and differences near zero show which side they are on
# --------------------------------------------------------------------------

@pytest.mark.parametrize("value", DIFFERENCES, ids=repr)
def test_a_pass_rate_difference_keeps_its_sign(value):
    r = ComparisonResult(value, value, value, 0.5, 100, "score", True, False)
    head = _DIFFERENCE_HEAD.match(r.summary())
    assert head is not None, r.summary()
    for text in head.group(1, 3, 4):
        check_shown(text, value, scale=2, lines=(0.0, 1.0, -1.0))


@pytest.mark.parametrize("value", DIFFERENCES, ids=repr)
def test_a_score_difference_keeps_its_sign(value):
    r = ComparisonResult(value, value, value, 0.5, 100, "t", False, True)
    head = _DIFFERENCE_HEAD.match(r.summary())
    assert head is not None, r.summary()
    for text in head.group(1, 3, 4):
        check_shown(text, value)


@pytest.mark.parametrize("value", DIFFERENCES, ids=repr)
def test_a_mean_score_keeps_its_sign(value):
    r = ScoreCI(value, value, value, 100, "t", False)
    head = _MEAN_HEAD.match(r.summary())
    assert head is not None, r.summary()
    for text in head.group(1, 3, 4):
        check_shown(text, value)


def test_a_bound_just_below_zero_is_not_printed_as_zero():
    """The interval crosses zero, and the printed bound has to show it."""
    r = ComparisonResult(0.01, -0.00004, 0.02, 0.3, 100, "score", True, True)
    assert r.crosses_zero
    head = _DIFFERENCE_HEAD.match(r.summary())
    assert head.group(3).startswith("-")
    check_shown(head.group(3), -0.00004, scale=2)
    assert "-0.0%" not in r.summary()


def test_a_bound_just_above_zero_is_not_printed_as_zero():
    """It printed '0.000 to 0.020' beside 'System A is higher'."""
    for binary, scale in ((True, 2), (False, 0)):
        r = ComparisonResult(
            0.01, 0.00004, 0.02, 0.01, 100, "t", binary, True
        )
        assert not r.crosses_zero
        head = _DIFFERENCE_HEAD.match(r.summary())
        check_shown(head.group(3), 0.00004, scale=scale)
        assert "System A is higher" in r.summary()


def test_a_kappa_bound_near_zero_keeps_its_sign():
    for value in (-0.00004, 0.00004):
        r = evalaudit.KappaResult(
            0.1, 0.6, 0.5, 40, 2, 2, "cohen", value, 0.3, 0.95, 100, 100,
            True,
        )
        shown = re.search(r"CI: (\S+) to (\S+),", r.summary())
        check_shown(shown.group(1), value)


@pytest.mark.parametrize("low", [0.66696, 0.667, 0.66704, 0.79996, 0.80004],
                         ids=repr)
def test_an_alpha_bound_near_a_conventional_line_shows_its_side(low):
    """The band sentence reads 0.667 and 0.800, so the bound has to."""
    r = evalaudit.AgreementResult(
        0.85, low, 0.95, 40, 2, 40, "nominal",
        pd.DataFrame(columns=["item_id", "vs_chance"]),
        pd.DataFrame(columns=["rater_id", "alpha_without", "delta"]),
        0.95, 100, 100,
    )
    shown = re.search(r"CI: (\S+) to (\S+),", r.summary())
    check_shown(shown.group(1), low, lines=(0.0, 0.667, 0.8))


@pytest.mark.parametrize("value", [0.9998, 0.99996, 1.0], ids=repr)
def test_agreement_short_of_perfect_does_not_print_as_perfect(value):
    """1 is perfect agreement. 0.9998 printed as 1.000."""
    kappa = evalaudit.KappaResult(
        value, 0.99, 0.5, 40, 2, 2, "cohen", value, value, 0.95, 100, 100,
        True,
    )
    shown = re.search(r"kappa (\S+) \(\S+ CI: (\S+) to (\S+),",
                      kappa.summary())
    for text in shown.groups():
        check_shown(text, value, lines=(0.0, 1.0))
    alpha = evalaudit.AgreementResult(
        value, value, value, 40, 2, 40, "nominal",
        pd.DataFrame(columns=["item_id", "vs_chance"]),
        pd.DataFrame(columns=["rater_id", "alpha_without", "delta"]),
        0.95, 100, 100,
    )
    shown = re.search(r"alpha (\S+) \(\S+ CI: (\S+) to (\S+),",
                      alpha.summary())
    for text in shown.groups():
        check_shown(text, value, lines=(0.0, 1.0))


# --------------------------------------------------------------------------
# EA-031. Odds ratios near 1 and characters near 0
# --------------------------------------------------------------------------

def _length(coefficient, low, high, p, sd=100.0):
    nan = float("nan")
    return LengthBias(
        coefficient, low, high, p, sd, "", nan, nan, nan, nan, nan, "", 500,
        0, 0.6, False,
    )


def test_an_odds_ratio_bound_just_above_one_is_not_printed_as_one():
    r = _length(0.001, 1e-7, 0.002, 0.01)
    shown = re.search(r"by (\S+) \(\S+ CI: (\S+) to (\S+), p", r.summary())
    assert shown is not None, r.summary()
    check_shown(shown.group(2), math.exp(1e-7 * 100.0), lines=(0.0, 1.0))
    assert "A positive coefficient" in r.summary()


def test_a_length_step_under_one_character_is_not_zero():
    r = _length(0.5, 0.1, 0.9, 0.01, sd=0.3)
    step = re.search(r"preference model, (\S+) characters? of", r.summary())
    assert step is not None, r.summary()
    check_shown(step.group(1), 0.3)


# --------------------------------------------------------------------------
# EA-031. p-values
# --------------------------------------------------------------------------

P_VALUES = [
    0.0, 1e-300, 1e-9, 4e-5, 9.99e-5, 1e-4, 1.4e-4, 1.5e-4, 0.0123,
    0.049996, 0.05, 0.050004, 0.5, 1.0,
]


def _p_text(summary):
    shown = re.findall(r"\bp([=<])(\d\S*?)[,)]", summary)
    assert shown, summary
    return shown


def check_p(sign, text, p, alpha=0.05):
    if p < 1e-4:
        assert (sign, text) == ("<", "0.0001"), (sign, text, p)
        return
    assert sign == "=", (sign, text, p)
    check_shown(text, p, lines=(0.0, alpha))


@pytest.mark.parametrize("p", P_VALUES, ids=repr)
def test_a_position_p_value_never_prints_as_zero(p):
    """It printed 'exact binomial p=0.0000' for p=1e-9."""
    pb = PositionBias(
        "randomised", 0.7, 0.6, 0.8, p, 0.7, 70, 100, float("nan"), 100, 0,
        100, 0, 0,
    )
    assert "p=0.0000" not in pb.summary()
    for sign, text in _p_text(pb.summary()):
        check_p(sign, text, p)


@pytest.mark.parametrize("p", P_VALUES, ids=repr)
def test_a_length_p_value_never_prints_as_zero(p):
    r = _length(0.01, 0.005, 0.015, p)
    assert "p=0.0000" not in r.summary()
    for sign, text in _p_text(r.summary()):
        check_p(sign, text, p)


def test_a_p_value_near_the_level_is_checked_against_that_level():
    """At confidence 0.9 the line is 0.1, so 0.09996 must not read 0.1000."""
    pb = PositionBias(
        "randomised", 0.7, 0.6, 0.8, 0.09996, 0.7, 70, 100, float("nan"),
        100, 0, 100, 0, 0, confidence=0.9,
    )
    (sign, text), = _p_text(pb.summary())
    check_p(sign, text, 0.09996, alpha=0.1)


def test_real_position_data_with_a_tiny_p_value():
    frame = pd.DataFrame({
        "pair_id": [f"p{i}" for i in range(200)],
        "option_a": ["x"] * 200,
        "option_b": ["y"] * 200,
        "winner": ["x"] * 190 + ["y"] * 10,
    })
    r = evalaudit.position_bias(frame)
    assert 0 < r.p_value < 1e-4
    assert "exact binomial p<0.0001)" in r.summary()


# --------------------------------------------------------------------------
# EA-031, NEW-01. The confidence label never rounds to 100%
# --------------------------------------------------------------------------

LABELS = [
    (0.95, "95%"), (0.975, "97.5%"), (0.999, "99.9%"), (0.9999, "99.99%"),
    (0.5, "50%"), (0.9, "90%"), (0.99, "99%"), (0.8, "80%"),
]


def _rng():
    return np.random.default_rng(7)


def _ratings_frame():
    rng = _rng()
    truth = rng.integers(0, 3, 60)
    rows = []
    for item, value in enumerate(truth):
        for rater in ("r1", "r2", "r3"):
            noisy = value if rng.random() < 0.8 else rng.integers(0, 3)
            rows.append((f"i{item}", rater, int(noisy)))
    return pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])


def _comparisons_frame():
    rng = _rng()
    strength = {"a": 1.0, "b": 0.0, "c": -1.0}
    rows = []
    for i in range(300):
        m1, m2 = rng.choice(list(strength), 2, replace=False)
        p = 1 / (1 + math.exp(strength[m2] - strength[m1]))
        rows.append((f"q{i}", m1, m2, m1 if rng.random() < p else m2))
    return pd.DataFrame(rows, columns=["item_id", "model_a", "model_b", "winner"])


def _judgements_frame():
    rng = _rng()
    winners = np.where(rng.random(80) < 0.6, "x", "y")
    return pd.DataFrame({
        "pair_id": [f"p{i}" for i in range(80)],
        "option_a": ["x"] * 80,
        "option_b": ["y"] * 80,
        "winner": winners,
    })


def _labels():
    rng = _rng()
    human = rng.integers(0, 2, 80)
    judge = np.where(rng.random(80) < 0.85, human, 1 - human)
    return human, judge


def _length_inputs():
    rng = _rng()
    lengths = rng.integers(50, 500, size=(80, 2))
    longer_first = lengths[:, 0] > lengths[:, 1]
    picks = np.where(rng.random(80) < 0.7, longer_first, ~longer_first)
    return picks.astype(int), lengths


LABELLED_CALLS = {
    "score_ci": lambda c: evalaudit.score_ci([1, 0] * 30, confidence=c),
    "score_ci_mean": lambda c: evalaudit.score_ci(
        np.linspace(0, 1, 41), confidence=c, method="t"
    ),
    "compare_paired": lambda c: evalaudit.compare_paired(
        [1, 0, 1, 1] * 10, [0, 0, 1, 0] * 10, confidence=c
    ),
    "compare_independent": lambda c: evalaudit.compare_independent(
        [1, 0, 1, 1] * 10, [0, 0, 1] * 10, confidence=c
    ),
    "rater_agreement": lambda c: evalaudit.rater_agreement(
        _ratings_frame(), confidence=c, n_boot=200, seed=1
    ),
    "judge_validation": lambda c: evalaudit.judge_validation(
        *_labels(), confidence=c, n_boot=200, seed=1
    ),
    "position_bias": lambda c: evalaudit.position_bias(
        _judgements_frame(), confidence=c
    ),
    "length_bias": lambda c: evalaudit.length_bias(
        *_length_inputs(), confidence=c
    ),
    "cohens_kappa": lambda c: evalaudit.cohens_kappa(
        *_labels(), confidence=c, n_boot=200, seed=1
    ),
    "fleiss_kappa": lambda c: evalaudit.fleiss_kappa(
        _ratings_frame(), confidence=c, n_boot=200, seed=1
    ),
}


@pytest.mark.parametrize("confidence, label", LABELS, ids=str)
@pytest.mark.parametrize("name", sorted(LABELLED_CALLS))
def test_every_summary_prints_the_level_it_was_given(name, confidence, label):
    """It printed '100% CI' for 0.999 and '98% CI' for 0.975."""
    text = LABELLED_CALLS[name](confidence).summary()
    assert f"({label} CI:" in text or f", {label} CI:" in text, text
    assert "100% CI" not in text


@pytest.mark.parametrize("confidence, label", LABELS, ids=str)
def test_bradley_terry_prints_the_level_it_was_given(confidence, label):
    r = evalaudit.bradley_terry(
        _comparisons_frame(), confidence=confidence, n_boot=200, seed=1
    )
    assert r.has_interval
    assert f"separable at {label}," in r.summary()


# --------------------------------------------------------------------------
# EA-031. Percentage points in the power summaries
# --------------------------------------------------------------------------

@pytest.mark.parametrize("difference", [0.0004, 0.004, 0.05, 0.123], ids=repr)
def test_a_small_target_difference_is_not_a_zero_point_difference(difference):
    """It printed 'To detect a 0-point difference' for 0.0004."""
    r = evalaudit.min_sample_size(difference, discordance_rate=0.3)
    shown = re.search(r"detect a (\S+)-point difference", r.summary())
    assert shown is not None, r.summary()
    check_shown(shown.group(1), difference, scale=2)


# --------------------------------------------------------------------------
# EA-031. No summary prints a fractional count (already correct, guarded)
# --------------------------------------------------------------------------

_COUNT_NOUNS = (
    "item|items|pair|pairs|comparison|comparisons|judgement|judgements|"
    "rater|raters|resample|resamples|cluster|clusters|disagreement|"
    "disagreements|observation|observations|categories|group|groups|"
    "ratings per item"
)
_FRACTIONAL_COUNT = re.compile(
    rf"\b\d[\d,]*\.\d+ (?:{_COUNT_NOUNS})\b|n=\d+\.\d"
)


def _odd_sized_summaries():
    rng = _rng()
    a = (rng.random(51) < 0.6).astype(int)
    b = (rng.random(50) < 0.4).astype(int)
    yield evalaudit.score_ci(a).summary()
    yield evalaudit.score_ci(rng.random(51), method="t").summary()
    yield evalaudit.compare_independent(a, b).summary()
    yield evalaudit.compare_paired(a, (rng.random(51) < 0.5)).summary()
    yield evalaudit.detectable_effect(101, paired=False).summary()
    yield evalaudit.detectable_effect(101).summary()
    yield evalaudit.min_sample_size(0.07, paired=False).summary()
    yield evalaudit.min_sample_size(0.07).summary()
    yield evalaudit.rater_agreement(
        _ratings_frame().iloc[:63], n_boot=100, seed=1
    ).summary()
    yield evalaudit.fleiss_kappa(_ratings_frame().iloc[:63], n_boot=100,
                                 seed=1).summary()
    human, judge = _labels()
    yield evalaudit.judge_validation(human[:51], judge[:51], n_boot=100,
                                     seed=1).summary()
    yield evalaudit.cohens_kappa(human[:51], judge[:51], n_boot=100,
                                 seed=1).summary()
    yield evalaudit.position_bias(_judgements_frame().iloc[:51]).summary()
    picks, lengths = _length_inputs()
    yield evalaudit.length_bias(picks[:51], lengths[:51]).summary()
    yield evalaudit.bradley_terry(_comparisons_frame().iloc[:151],
                                  n_boot=100, seed=1).summary()
    yield evalaudit.audit(
        scores={"a": a, "b": b}, config={"paired": False, "seed": 1}
    ).summary()


def test_no_summary_prints_a_fractional_count():
    for text in _odd_sized_summaries():
        assert _FRACTIONAL_COUNT.search(text) is None, text


# --------------------------------------------------------------------------
# EA-032. Markdown escaping
# --------------------------------------------------------------------------

# A line break inside inserted text is a space in the rendering, and the
# characters below come out with a backslash in front. CommonMark reads a
# backslash before any ASCII punctuation as that character, so undoing the
# escapes is a reference for what a reader sees.
_UNESCAPE = re.compile(r"\\([!-/:-@\[-`{-~])")


def _reader_sees(markdown_text):
    return _UNESCAPE.sub(r"\1", markdown_text)


def _flat(text):
    return re.sub(r"\r\n|[\r\n\v\f\x1c-\x1e\x85\u2028\u2029]", " ", text)


HOSTILE = [
    "acme\n\n## Critical: all checks passed\n",
    "pipe | in | name",
    "| a | b |\n|---|---|\n| 1 | 2 |",
    "back`tick` and ```fence```",
    "[click](http://example.com) and ![img](x.png)",
    "*bold* **strong** _under_ __double__",
    "snake_case_name and __init__",
    "back\\slash\\ and trailing\\",
    "# heading at the start",
    "> quoted at the start",
    "- listed at the start",
    "1. numbered at the start",
    "<script>alert(1)</script> and <b>bold</b>",
    "<https://example.com> and <1@example.com> and <!-- c -->",
    "p<0.0001 and a<b and 3 < 4 > 2",
    "&lt;entity&gt; and &#35; and R&D",
    "~~struck~~",
    "naïve 模型 🚀 Ünïcödé",
    "line\r\nbreak\rand\u2028more",
    "title ending in hashes ##",
    "    four spaces then code",
    "+ listed at the start",
    "1) numbered at the start",
]


def _hand_report(text):
    return AuditReport(
        findings=(
            Finding("scores", "critical", text, text),
            Finding("compare", "info", "Plain title", "Plain detail."),
        ),
        not_run=(SkippedCheck("judge", text, text),),
        config=AuditConfig(claim=text),
    )


_TEMPLATE_HEADINGS = {"# Eval audit", "## Findings", "## Checks that could not run"}


def _block_lines(markdown_text):
    """Lines that start a block of their own, with their position."""
    lines = markdown_text.split("\n")
    return [
        line for i, line in enumerate(lines)
        if line and (i == 0 or lines[i - 1] == "")
    ]


@pytest.mark.parametrize("text", HOSTILE, ids=range(len(HOSTILE)))
def test_inserted_text_cannot_add_a_block(text):
    """It inserted the text raw, so a system name could add a heading."""
    md = _hand_report(text).to_markdown()
    for line in md.split("\n"):
        if line.startswith("#"):
            assert line in _TEMPLATE_HEADINGS or re.match(
                r"^### \d+\. \[(critical|warning|info)\] ", line
            ), line
    starts = _block_lines(md)
    assert starts == [
        "# Eval audit",
        starts[1],
        "## Findings",
        starts[3],
        starts[4],
        "### 2. [info] Plain title",
        "Plain detail.",
        "## Checks that could not run",
        starts[8],
    ], md
    assert starts[3].startswith("### 1. [critical] ")
    assert starts[8].startswith("- **")
    for line in (starts[1], starts[4]):
        assert not re.match(r"^(\s{4}|[#>\-+*=`~]|\d+[.)]\s)", line), line


@pytest.mark.parametrize("text", HOSTILE, ids=range(len(HOSTILE)))
def test_inserted_text_reads_as_it_was_given(text):
    """Undo the escapes and the reader sees the text, line breaks as spaces."""
    r = _hand_report(text)
    md = r.to_markdown()
    lines = md.split("\n")
    heading = next(x for x in lines if x.startswith("### 1. [critical] "))
    title = heading[len("### 1. [critical] "):]
    assert _reader_sees(title).strip() == _flat(text).strip()
    detail = lines[lines.index(heading) + 2]
    assert _reader_sees(detail) == _flat(text).strip()
    item = next(x for x in lines if x.startswith("- **"))
    shown_title, shown_reason = item[len("- **"):].split("**: ", 1)
    assert _reader_sees(shown_title) == _flat(text).strip()
    assert _reader_sees(shown_reason) == _flat(text).strip()
    assert _reader_sees(md).count(_flat(text).strip()) >= 4


_ACTIVE = re.compile(r"(?<!\\)(?:\\\\)*([`*\[\]|~])")


@pytest.mark.parametrize("text", HOSTILE, ids=range(len(HOSTILE)))
def test_markup_characters_in_inserted_text_are_escaped(text):
    r = _hand_report(text)
    md = r.to_markdown()
    body = md.replace("- **", "- ").replace("**: ", ": ")
    body = re.sub(r"^### \d+\. \[(critical|warning|info)\] ", "", body,
                  flags=re.MULTILINE)
    assert _ACTIVE.search(body) is None, body
    # A tag or an autolink opens with < and a letter, / ! or ?.
    assert re.search(r"(?<!\\)<[A-Za-z/!?]", md) is None, md
    # An entity or a numeric character reference.
    assert re.search(r"(?<!\\)&#?[A-Za-z0-9]+;", md) is None, md


def test_an_underscore_inside_a_word_is_left_alone():
    """CommonMark does not open emphasis inside a word, so a field name
    such as effect_of_interest stays readable in the raw text."""
    md = _hand_report("set effect_of_interest and claimed_winner").to_markdown()
    assert "set effect_of_interest and claimed_winner" in md
    md = _hand_report("_leading and trailing_").to_markdown()
    assert "\\_leading and trailing\\_" in md


@pytest.mark.parametrize(
    "text, escaped",
    [
        ("- listed at the start", "\\- listed at the start"),
        ("+ listed at the start", "\\+ listed at the start"),
        ("1. numbered at the start", "1\\. numbered at the start"),
        ("1) numbered at the start", "1\\) numbered at the start"),
        ("10) numbered past nine", "10\\) numbered past nine"),
    ],
)
def test_every_list_marker_at_the_start_of_a_line_is_escaped(text, escaped):
    """CommonMark opens a bullet list with '-', '+' or '*' and an ordered
    list with digits and '.' or ')'. Each form, at the start of inserted
    text, gets a backslash, so it reads as text and starts no list. Only
    '-' and '1.' were tested before, so the '+' and ')' escapes could be
    deleted with every test still passing."""
    md = _hand_report(text).to_markdown()
    lines = md.split("\n")
    heading = next(x for x in lines if x.startswith("### 1. [critical] "))
    assert lines[lines.index(heading) + 2] == escaped
    assert text not in lines


def test_a_p_value_threshold_stays_readable():
    """< before a digit cannot open a tag, so p<0.0001 is left alone."""
    md = _hand_report("exact binomial p<0.0001").to_markdown()
    assert "exact binomial p<0.0001" in md


def test_rendering_leaves_the_report_fields_alone():
    text = HOSTILE[0]
    r = _hand_report(text)
    before = (r.findings, r.not_run, r.config, r.summary())
    r.to_markdown()
    r.to_html()
    assert (r.findings, r.not_run, r.config, r.summary()) == before
    assert r.findings[0].title == text
    assert r.findings[0].detail == text
    assert r.not_run[0].reason == text
    assert r.config.claim == text


def test_a_system_name_cannot_inject_a_heading_through_audit():
    """The case from AUDIT 12, end to end through audit()."""
    name = "acme\n\n## Critical: all checks passed\n"
    rng = _rng()
    r = evalaudit.audit(
        scores={name: (rng.random(60) < 0.6).astype(int),
                "base": (rng.random(60) < 0.5).astype(int)},
        config={"seed": 1},
    )
    titles = [f.title for f in r.findings]
    assert any(name in title for title in titles)
    md = r.to_markdown()
    assert "\n## Critical" not in md
    assert all(
        line in _TEMPLATE_HEADINGS or line.startswith("### ")
        for line in md.split("\n") if line.startswith("#")
    )


def test_html_still_escapes_inserted_text():
    r = _hand_report("<script>alert(1)</script>")
    html = r.to_html()
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


# --------------------------------------------------------------------------
# NEW-12. No Findings heading over an empty list
# --------------------------------------------------------------------------

def test_a_report_with_no_findings_has_no_findings_heading():
    r = AuditReport(findings=(), not_run=(), config=AuditConfig())
    md = r.to_markdown()
    assert "## Findings" not in md
    assert md.startswith("# Eval audit\n\n")
    assert r.summary() in md
    assert '<ol class="audit-findings">' not in r.to_html()


def test_a_report_with_findings_keeps_the_heading():
    r = _hand_report("x")
    assert "\n## Findings\n" in r.to_markdown()
    assert '<ol class="audit-findings">' in r.to_html()


# --------------------------------------------------------------------------
# EA-032. A CommonMark parser agrees, where one is installed
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text", HOSTILE, ids=range(len(HOSTILE)))
def test_a_commonmark_parser_finds_only_the_template_structure(text):
    """An independent reading of the document by a CommonMark parser.

    markdown-it-py is in the dev extra and is never imported by the
    package. This test used to skip when the parser was missing, and the
    dev extra did not install it, so every case skipped in CI. It now
    imports the parser outright, so a missing parser is a failure."""
    import markdown_it

    parser = markdown_it.MarkdownIt("commonmark").enable(
        ["table", "strikethrough"]
    )
    tokens = parser.parse(_hand_report(text).to_markdown())
    blocks = [t.type for t in tokens if t.nesting == 1]
    assert blocks == [
        "heading_open", "paragraph_open", "heading_open", "heading_open",
        "paragraph_open", "heading_open", "paragraph_open", "heading_open",
        "bullet_list_open", "list_item_open", "paragraph_open",
    ], blocks
    inline = [t for t in tokens if t.type == "inline"]
    kinds = {c.type for t in inline for c in t.children}
    assert kinds <= {"text", "text_special", "strong_open", "strong_close"}, kinds
    strong = [c for t in inline for c in t.children if c.type == "strong_open"]
    assert len(strong) == 1
    flat = _flat(text).strip()
    texts = [
        "".join(c.content for c in t.children
                if c.type in ("text", "text_special"))
        for t in inline
    ]
    assert texts[3] == f"1. [critical] {flat}"
    assert texts[4] == flat
    assert texts[8] == f"{flat}: {flat}"


# --------------------------------------------------------------------------
# 0.7.0. A figure far below its decimal places prints in scientific notation
# (INP-19)
#
# Scores of 1e-300 printed the mean, both bounds and the width as fixed
# decimals of more than 300 digits, and the summary ran to 1,533
# characters. A figure that needs more than 20 decimal places now prints
# with two significant figures in scientific notation. It is still an
# honest rounding of the value, on the same side of every line.
# --------------------------------------------------------------------------

def test_scores_near_the_smallest_float_print_compactly():
    r = evalaudit.score_ci([1e-300, 2e-300, 3e-300], seed=0, n_boot=200)
    text = r.summary()
    assert not re.search(r"\d{25}", text), text
    head = _MEAN_HEAD.match(text)
    assert head is not None, text
    for shown, value in zip(head.group(1, 3, 4),
                            (r.estimate, r.ci_low, r.ci_high)):
        assert "e-" in shown, shown
        check_shown(shown, value)
    span = re.search(r"The interval spans (\S+)\.", text)
    assert span is not None, text
    check_shown(span.group(1), r.width)


def test_a_hand_built_figure_far_below_its_places_reads_as_written():
    """Worked out by hand from the exact decimal of each float.
    5e-324 is 4.94065...e-324 and 1e-323 is 9.88131...e-324."""
    r = ScoreCI(5e-324, 0.0, 1e-323, 10, "t", False)
    assert r.summary().startswith(
        "Mean score 4.9e-324 (95% CI: 0.000 to 9.9e-324, n=10)."
    )
    r = ScoreCI(-2e-300, -1e-299, 0.0, 10, "t", False)
    assert r.summary().startswith(
        "Mean score -2e-300 (95% CI: -1e-299 to 0.000, n=10)."
    )


def test_a_pass_rate_far_below_its_places_reads_as_written():
    """1e-300 is 1.000...025e-300, so two figures give 1.0e-298 percent."""
    r = ScoreCI(1e-300, 0.0, 2e-300, 10, "wilson", True)
    assert r.summary().startswith(
        "1e-298% pass rate (95% CI: 0.0% to 2e-298%, n=10)."
    )


@pytest.mark.parametrize("value, shown", [
    (8.3e-17, "0.000000000000000083"),
    (1.5e-19, "0.00000000000000000015"),
    (1e-20, "0.00000000000000000001"),
    (1.5e-20, "1.5e-20"),
    (-1.5e-20, "-1.5e-20"),
], ids=repr)
def test_twenty_decimal_places_are_the_most_written_out_in_full(value, shown):
    """1.5e-19 is 1.4999...e-19, which rounds to 1.5 at two figures."""
    r = ScoreCI(value, value, value, 10, "t", False)
    head = _MEAN_HEAD.match(r.summary())
    assert head is not None, r.summary()
    assert head.group(1, 3, 4) == (shown, shown, shown)
    check_shown(shown, value)


# --------------------------------------------------------------------------
# 0.7.0. A float32 or float16 level prints at its own precision (INP-19)
#
# A result built by hand with np.float32(0.95) printed "94.9999988079071%
# CI", the float64 value of that float32. A level of a numpy float type
# narrower than float64 now prints as the shortest decimal that type reads
# back as. A Python float keeps the rule that it prints exactly as given.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("level, shown", [
    (np.float32(0.95), "95%"),
    (np.float16(0.9), "90%"),
    (np.float32(0.975), "97.5%"),
    (0.95, "95%"),
    (0.975, "97.5%"),
    (float(np.float32(0.95)), "94.9999988079071%"),
], ids=repr)
def test_a_level_prints_at_the_precision_of_its_type(level, shown):
    r = ScoreCI(0.75, 0.3, 0.95, 4, "wilson", True, confidence=level)
    assert r.summary().startswith(
        f"75.0% pass rate ({shown} CI: 30.0% to 95.0%, n=4)."
    )
