"""Tests for evalaudit.audit.

Written before the implementation. Make these pass.

The statistics under this module are already tested. What is tested here is
the wrapper: which checks fire on which data, how the findings are ranked,
what the prose says, and what the report does when the data for a check was
never supplied.

Three properties matter more than the rest.

Ranking. A report is read from the top. Severity comes first, so a critical
finding from power sits above an info finding from scores no matter which
module ran first. Inside one severity the order is CHECK_ORDER, which is
fixed and documented, and the sort is stable so equal keys keep the order
they were produced in.

Prose. Every finding's detail carries the underlying result's own
``summary()`` verbatim. That is the anti-drift rule. If audit wrote its own
sentences about the numbers they would age out of step with the modules that
compute them.

Absence. A check that could not run is reported as a check that could not
run, with the reason, and never as a finding. An audit of scores alone must
not produce a sentence about raters.

Every fixture here was confirmed against the module that scores it, so a
fixture named "poor" really does land below the threshold.
"""

import copy
import dataclasses
import decimal
import fractions
import importlib
import itertools
import math
import re

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

from evalaudit import (
    AgreementResult,
    AuditConfig,
    AuditReport,
    ComparisonResult,
    Finding,
    JudgeValidation,
    LengthBias,
    PositionBias,
    PowerResult,
    ScoreCI,
    SkippedCheck,
    audit,
    length_bias,
)
from evalaudit.audit import (
    CHECK_ORDER,
    CHECK_TITLES,
    SEVERITY_ORDER,
    _compare_finding,
    _detail,
    _ranked,
)


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------

def _scores(n, k, seed):
    """n items, k of them passed, shuffled."""
    x = np.zeros(n, dtype=int)
    x[:k] = 1
    np.random.default_rng(seed).shuffle(x)
    return x


@pytest.fixture
def undecided_scores():
    """A 5-point margin on 120 items. The interval crosses zero."""
    return {"new": _scores(120, 66, 7), "old": _scores(120, 60, 8)}


@pytest.fixture
def decided_scores():
    """A 20-point margin on 300 items.

    The interval clears zero and the eval was large enough to find a margin
    this size with room to spare. The smallest difference it could have
    detected is 12.0 points against the 20.0 it reports, so the clean case
    built on this is comfortably clean rather than clean by a hair.
    """
    return {"new": _scores(300, 200, 3), "old": _scores(300, 140, 4)}


@pytest.fixture
def ratings_no_overlap():
    """Sixty items, one rater each. Agreement was never measurable."""
    rng = np.random.default_rng(5)
    return pd.DataFrame([
        {"item_id": f"i{i}", "rater_id": f"r{i % 3}",
         "rating": int(rng.integers(0, 2))}
        for i in range(60)
    ])


@pytest.fixture
def ratings_good():
    """Three raters, 80 items, 4% noise. Alpha lands near 0.82."""
    rng = np.random.default_rng(11)
    rows = []
    for i in range(80):
        truth = int(rng.integers(0, 2))
        for r in ("r1", "r2", "r3"):
            v = truth if rng.random() > 0.04 else 1 - truth
            rows.append({"item_id": f"i{i}", "rater_id": r, "rating": v})
    return pd.DataFrame(rows)


@pytest.fixture
def ratings_poor():
    """Three raters grading at random. Alpha lands near zero."""
    rng = np.random.default_rng(12)
    rows = []
    for i in range(80):
        for r in ("r1", "r2", "r3"):
            rows.append({"item_id": f"i{i}", "rater_id": r,
                         "rating": int(rng.integers(0, 2))})
    return pd.DataFrame(rows)


@pytest.fixture
def judge_slice_failure():
    """Alpha 0.68 overall, and the close calls come apart at zero."""
    rng = np.random.default_rng(11)
    n_easy, n_hard = 240, 80
    human_easy = rng.integers(0, 2, n_easy)
    judge_easy = human_easy.copy()
    flip = rng.random(n_easy) < 0.04
    judge_easy[flip] = 1 - judge_easy[flip]
    human_hard = rng.integers(0, 2, n_hard)
    judge_hard = rng.integers(0, 2, n_hard)
    return {
        "human": np.concatenate([human_easy, human_hard]),
        "judge": np.concatenate([judge_easy, judge_hard]),
        "slices": np.array(["clear"] * n_easy + ["close call"] * n_hard),
    }


@pytest.fixture
def judge_mediocre():
    """Alpha near 0.58 overall, no slices supplied."""
    rng = np.random.default_rng(21)
    human = rng.integers(0, 2, 200)
    judge = human.copy()
    flip = rng.random(200) < 0.25
    judge[flip] = 1 - judge[flip]
    return {"human": human, "judge": judge}


@pytest.fixture
def judge_good():
    """Alpha near 0.87 overall."""
    rng = np.random.default_rng(22)
    human = rng.integers(0, 2, 200)
    judge = human.copy()
    flip = rng.random(200) < 0.05
    judge[flip] = 1 - judge[flip]
    return {"human": human, "judge": judge}


@pytest.fixture
def comparisons_biased():
    """Position A wins 70 of 100. The interval clears a half."""
    return pd.DataFrame([
        {"pair_id": f"p{i}", "option_a": "alpha", "option_b": "beta",
         "winner": "alpha" if i < 70 else "beta"}
        for i in range(100)
    ])


@pytest.fixture
def comparisons_clean():
    """Position A wins half the time."""
    return pd.DataFrame([
        {"pair_id": f"p{i}", "option_a": "alpha", "option_b": "beta",
         "winner": "alpha" if i % 2 == 0 else "beta"}
        for i in range(100)
    ])


@pytest.fixture
def length_biased():
    """The judge goes for the longer answer and the humans do not."""
    rng = np.random.default_rng(5)
    n = 300
    len_a = rng.normal(800, 200, n)
    len_b = rng.normal(800, 200, n)
    d = (len_a - len_b) / 200.0
    pref = (rng.random(n) < 1 / (1 + np.exp(-1.5 * d))).astype(int)
    human = (rng.random(n) < 0.5).astype(int)
    return {
        "preferences": pref,
        "lengths": np.column_stack([len_a, len_b]),
        "human_preferences": human,
    }


@pytest.fixture
def length_biased_short():
    """The judge goes for the shorter answer and the humans do not.

    The mirror image of ``length_biased``. Built with the sign of the logit
    flipped, so both fits land clearly below zero rather than clearly above,
    and every sentence the audit writes about this judge has to point the
    other way. The suite had no fixture like this, which is how the
    long-answer wording survived on data that contradicts it.
    """
    rng = np.random.default_rng(5)
    n = 400
    len_a = rng.normal(800, 200, n)
    len_b = rng.normal(800, 200, n)
    d = (len_a - len_b) / 200.0
    pref = (rng.random(n) < 1 / (1 + np.exp(1.5 * d))).astype(int)
    human = (rng.random(n) < 0.5).astype(int)
    return {
        "preferences": pref,
        "lengths": np.column_stack([len_a, len_b]),
        "human_preferences": human,
    }


@pytest.fixture
def length_fits_disagree_in_sign():
    """The two fits point opposite ways, so only one of them can decide.

    ``length_biased`` makes both fits strongly positive and
    ``length_biased_short`` makes both strongly negative, so neither pins
    which fit the verdict reads. Deleting the human branch of
    ``_deciding_fit`` passes the whole suite against those two. This is the
    fixture that separates them.

    The construction leans on the two fits measuring different things. Let
    p(m) be the chance the judge takes the longer answer at length gap m.
    The preference fit asks whether p(m) sits above a half, which is a
    question about level. On a corpus where the humans took the longer
    answer every time, the disagreement fit reduces to regressing "the
    judge took the shorter one" on minus the gap, which asks whether p(m)
    rises or falls with m, a question about trend. Level and trend are free
    of each other, so they can point opposite ways.

    The judge here prefers the longer answer at every gap, 0.90 at no gap
    falling to 0.57 at three standard deviations, never below a half. It
    likes long answers throughout, its enthusiasm flattens as the gap
    widens, and the pairs it breaks with the humans on are the wide-gap
    ones, where it breaks toward the shorter answer.

    Read the limits before reusing this. The fixture needs the humans to
    pick the longer answer on 100% of pairs, and it is pinned there rather
    than merely happening to land there. At 95% the disagreement interval
    crosses zero on three of eight seeds and the fixture stops separating
    anything. So this is a corner of the space and not a typical corpus.
    What makes the corner worth testing is that it is the confound
    length_bias's own docstring is about, length and human-judged quality
    coinciding exactly.
    """
    rng = np.random.default_rng(11)
    n = 800
    len_a = rng.normal(800, 220, n)
    len_b = rng.normal(800, 220, n)
    gap = np.abs(len_a - len_b) / 220.0
    a_is_long = len_a > len_b

    p_long = 0.56 + (0.95 - 0.56) / (1 + np.exp(2.0 * (gap - 1.0)))
    judge_long = rng.random(n) < p_long

    return {
        "preferences": np.where(a_is_long, judge_long, ~judge_long).astype(int),
        "lengths": np.column_stack([len_a, len_b]),
        "human_preferences": a_is_long.astype(int),
    }


@pytest.fixture
def length_fits_disagree_toward_long():
    """The mirror of ``length_fits_disagree_in_sign``, signs swapped.

    The preference fit lands clearly negative and the disagreement fit
    clearly positive, so the verdict reads long while the judge's raw
    preference reads short. Without this the long-verdict half of the
    disagreeing lead would ship untested, which is the defect this fixture
    family exists to close.

    Same corner as its mirror, and the same limit. The humans take the
    shorter answer on 100% of pairs, and the fixture is pinned there.
    """
    rng = np.random.default_rng(11)
    n = 800
    len_a = rng.normal(800, 220, n)
    len_b = rng.normal(800, 220, n)
    gap = np.abs(len_a - len_b) / 220.0
    a_is_long = len_a > len_b

    p_short = 0.56 + (0.95 - 0.56) / (1 + np.exp(2.0 * (gap - 1.0)))
    judge_short = rng.random(n) < p_short

    return {
        "preferences": np.where(a_is_long, ~judge_short, judge_short).astype(int),
        "lengths": np.column_stack([len_a, len_b]),
        "human_preferences": (~a_is_long).astype(int),
    }


@pytest.fixture
def length_clean():
    """The judge picks at random with respect to length."""
    rng = np.random.default_rng(31)
    n = 300
    len_a = rng.normal(800, 200, n)
    len_b = rng.normal(800, 200, n)
    return {
        "preferences": (rng.random(n) < 0.5).astype(int),
        "lengths": np.column_stack([len_a, len_b]),
    }


def _by_check(report, check):
    """The findings a given check produced, in report order."""
    return [f for f in report.findings if f.check == check]


def _one(report, check):
    found = _by_check(report, check)
    assert len(found) == 1, f"expected one {check} finding, got {len(found)}"
    return found[0]


def _skipped(report):
    return {s.check for s in report.not_run}


def _reason(report, check):
    return next(s.reason for s in report.not_run if s.check == check)


# --------------------------------------------------------------------------
# Shape of the report
# --------------------------------------------------------------------------

def test_returns_an_audit_report(undecided_scores):
    r = audit(scores=undecided_scores, config={"seed": 1})
    assert isinstance(r, AuditReport)
    assert all(isinstance(f, Finding) for f in r.findings)
    assert all(isinstance(s, SkippedCheck) for s in r.not_run)


def test_report_and_finding_are_frozen(undecided_scores):
    r = audit(scores=undecided_scores, config={"seed": 1})
    with pytest.raises(Exception):
        r.findings = ()
    with pytest.raises(Exception):
        r.findings[0].severity = "info"


def test_every_severity_is_one_of_three(undecided_scores, ratings_poor,
                                        judge_slice_failure,
                                        comparisons_biased, length_biased):
    r = audit(
        scores=undecided_scores,
        ratings=ratings_poor,
        comparisons=comparisons_biased,
        judge={**judge_slice_failure, **length_biased},
        config={"seed": 1},
    )
    assert len(r.findings) > 0
    assert {f.severity for f in r.findings} <= set(SEVERITY_ORDER)


def test_severity_counts_always_carry_all_three_keys(undecided_scores):
    r = audit(scores=undecided_scores, config={"seed": 1})
    assert set(r.severity_counts) == set(SEVERITY_ORDER)
    assert sum(r.severity_counts.values()) == len(r.findings)


def test_severity_counts_match_the_findings(undecided_scores, ratings_poor,
                                            comparisons_biased):
    r = audit(scores=undecided_scores, ratings=ratings_poor,
              comparisons=comparisons_biased, config={"seed": 1})
    for severity in SEVERITY_ORDER:
        expected = sum(1 for f in r.findings if f.severity == severity)
        assert r.severity_counts[severity] == expected


def test_every_check_id_is_in_the_documented_order():
    assert set(CHECK_TITLES) == set(CHECK_ORDER)
    assert len(CHECK_ORDER) == len(set(CHECK_ORDER))


def test_no_finding_carries_a_check_outside_the_documented_order(
    undecided_scores, ratings_poor, judge_slice_failure, comparisons_biased,
    length_biased
):
    r = audit(
        scores=undecided_scores,
        ratings=ratings_poor,
        comparisons=comparisons_biased,
        judge={**judge_slice_failure, **length_biased},
        config={"seed": 1},
    )
    assert {f.check for f in r.findings} <= set(CHECK_ORDER)
    assert {s.check for s in r.not_run} <= set(CHECK_ORDER)


def test_a_check_is_either_a_finding_or_a_skip_and_never_both(
    undecided_scores, ratings_good
):
    r = audit(scores=undecided_scores, ratings=ratings_good,
              config={"seed": 1})
    assert {f.check for f in r.findings}.isdisjoint(_skipped(r))


def test_every_check_is_accounted_for(undecided_scores, ratings_good,
                                      judge_good, comparisons_clean,
                                      length_clean):
    """No check disappears quietly. It runs or it is listed as skipped."""
    r = audit(
        scores=undecided_scores,
        ratings=ratings_good,
        comparisons=comparisons_clean,
        judge={**judge_good, **length_clean},
        config={"seed": 1},
    )
    assert {f.check for f in r.findings} | _skipped(r) == set(CHECK_ORDER)


# --------------------------------------------------------------------------
# Check 1. No overlapping items, so agreement was never measurable
# --------------------------------------------------------------------------

def test_no_overlapping_items_is_critical(ratings_no_overlap):
    r = audit(ratings=ratings_no_overlap, config={"seed": 1})
    f = _one(r, "agreement")
    assert f.severity == "critical"
    assert isinstance(f.result, AgreementResult)
    assert f.result.n_overlapping_items == 0


def test_no_overlapping_items_reuses_the_agreement_summary(ratings_no_overlap):
    r = audit(ratings=ratings_no_overlap, config={"seed": 1})
    f = _one(r, "agreement")
    assert f.result.summary() in f.detail


def test_low_alpha_is_a_warning_not_a_critical(ratings_poor):
    r = audit(ratings=ratings_poor, config={"seed": 1})
    f = _one(r, "agreement")
    assert f.severity == "warning"
    assert f.result.alpha < 0.67


def test_healthy_alpha_is_info(ratings_good):
    r = audit(ratings=ratings_good, config={"seed": 1})
    f = _one(r, "agreement")
    assert f.severity == "info"
    assert f.result.alpha >= 0.67


def test_agreement_threshold_is_configurable(ratings_good):
    r = audit(ratings=ratings_good,
              config={"seed": 1, "agreement_threshold": 0.9})
    assert _one(r, "agreement").severity == "warning"


# --------------------------------------------------------------------------
# Check 2. The headline margin's interval crosses zero
# --------------------------------------------------------------------------

def test_margin_crossing_zero_is_critical_when_a_direction_is_claimed(
    undecided_scores
):
    r = audit(scores=undecided_scores, config={"seed": 1})
    f = _one(r, "compare")
    assert f.severity == "critical"
    assert isinstance(f.result, ComparisonResult)
    assert f.result.crosses_zero


def test_margin_crossing_zero_is_a_warning_when_no_direction_is_claimed(
    undecided_scores
):
    r = audit(scores=undecided_scores,
              config={"seed": 1, "claims_direction": False})
    assert _one(r, "compare").severity == "warning"


def test_margin_clear_of_zero_is_info(decided_scores):
    r = audit(scores=decided_scores, config={"seed": 1})
    f = _one(r, "compare")
    assert f.severity == "info"
    assert not f.result.crosses_zero


@pytest.mark.parametrize("winner_first", [True, False])
def test_claimed_winner_losing_decisively_is_critical(winner_first):
    scores = {"new": [0] * 80 + [1] * 20,
              "old": [0] * 20 + [1] * 80}
    if not winner_first:
        scores = dict(reversed(list(scores.items())))
    r = audit(scores=scores, config={
        "claim": "new is better than old", "claimed_winner": "new",
        "paired": False, "effect_of_interest": 0.1, "seed": 0,
    })
    f = _one(r, "compare")
    # The claimed winner loses. Supplied first, the margin is new minus old
    # and the whole interval sits below zero. Supplied second, above it.
    assert (f.result.ci_high < 0, f.result.ci_low > 0) == (
        winner_first, not winner_first
    )
    assert f.severity == "critical"
    assert f.title == "The headline margin contradicts the claimed winner"
    # Changed in 0.7.0 wave 3b (E2E-12 d). The comparison summary calls the
    # higher system "System A" or "System B", so the lead now says once
    # which name each letter stands for.
    letters = (
        f"In the summary that follows, System A is {list(scores)[0]} and "
        f"System B is {list(scores)[1]}. "
    )
    assert f.detail == (
        "The claim names new as the winner, but the interval supports old "
        "over new. " + letters + f.result.summary() +
        " Do not report new as better than old from this data. Report the "
        "opposite direction with its interval, or revisit the claim and the "
        "evaluation design."
    )
    assert r.summary() == (
        "Claim under audit: new is better than old. 1 critical finding, "
        "0 warnings and 3 for context. On the critical finding this data "
        "cannot support the conclusion as stated. The interval on the margin "
        "shows new behind, against the claim. 4 checks could not run for "
        "lack of data. They are listed at the end."
    )


def test_claimed_winner_losing_with_interval_crossing_zero_is_unresolved():
    r = audit(scores={"new": _scores(120, 60, 8),
                      "old": _scores(120, 66, 7)}, config={
        "claim": "new is better than old", "claimed_winner": "new",
        "paired": True, "seed": 0,
    })
    f = _one(r, "compare")
    assert f.result.difference < 0
    assert f.result.crosses_zero
    assert f.severity == "critical"
    assert f.title == "The headline margin does not exclude zero"
    # Changed in 0.7.0 wave 3b (E2E-12 l). With a claimed winner the lead
    # now says which side of zero the point estimate puts it on.
    assert f.detail == (
        "This is the margin between new and old, which is the number the "
        "claim rests on. The point estimate puts new, the claimed winner, "
        "behind. " + f.result.summary() +
        " Do not report a direction from this data. Either run enough more "
        "items to close the interval, or state the result as unresolved."
    )
    assert r.summary() == (
        "Claim under audit: new is better than old. 1 critical finding, "
        "1 warning and 2 for context. On the critical finding this data "
        "cannot support the conclusion as stated. That does not mean the "
        "conclusion is wrong. 4 checks could not run for lack of data. "
        "They are listed at the end."
    )


def test_free_text_claim_without_a_winner_does_not_get_a_clean_verdict():
    r = audit(scores={"new": [0] * 80 + [1] * 20,
                      "old": [0] * 20 + [1] * 80}, config={
        "claim": "new is better than old", "paired": False,
        "effect_of_interest": 0.1, "seed": 0,
    })
    f = _one(r, "compare")
    assert f.severity == "warning"
    assert f.title == "The claimed direction was not checked"
    # Changed in 0.7.0 wave 3b (E2E-12 d). The letters are named once.
    assert f.detail == (
        "The margin excludes zero, but the free-text claim does not specify "
        "a winner the audit can check. In the summary that follows, System A "
        "is new and System B is old. " + f.result.summary() +
        " Set claimed_winner to the system the claim says is better. The "
        "claim text is displayed as supplied and is not interpreted."
    )
    assert r.summary() == (
        "Claim under audit: new is better than old. No critical findings. "
        "1 warning and 3 for context. The claimed direction was not checked, "
        "so this report cannot say whether the margin supports the claim. "
        "Set claimed_winner to the system the claim says is better. "
        "4 checks could not run for lack of data. They are listed at the end."
    )


@pytest.mark.parametrize("winner_first", [True, False])
def test_claimed_winner_winning_decisively_is_info(winner_first):
    scores = {"new": [0] * 20 + [1] * 80,
              "old": [0] * 80 + [1] * 20}
    if not winner_first:
        scores = dict(reversed(list(scores.items())))
    r = audit(scores=scores, config={"claimed_winner": "new",
                                    "paired": False, "seed": 0})
    f = _one(r, "compare")
    # The claimed winner wins. Supplied first, the whole interval sits above
    # zero. Supplied second, below it.
    assert (f.result.ci_low > 0, f.result.ci_high < 0) == (
        winner_first, not winner_first
    )
    first, second = scores
    assert f.severity == "info"
    # Re-pinned in 0.7.0 (EA-001). The title said only that the margin
    # clears zero, which a reader could not tell from the unclaimed case. A
    # claimed winner the interval puts ahead now gets its own title and a
    # lead naming the claim.
    assert f.title == "The headline margin supports the claimed winner"
    # Changed in 0.7.0 wave 3b (E2E-12 d). The letters are named once.
    assert f.detail == (
        f"The claim names new as the winner, and the interval on the margin "
        f"between {first} and {second} puts new ahead. In the summary that "
        f"follows, System A is {first} and System B is {second}. "
        + f.result.summary()
        + " Report the interval alongside the difference. The end of the "
        "interval nearer zero is the smallest margin this data supports."
    )


def test_claimed_winner_matches_integer_system_names():
    """System names become strings, so the claimed winner is read as one.

    The config keeps the integer the caller passed.
    """
    r = audit(scores={1: [0] * 80 + [1] * 20, 2: [0] * 20 + [1] * 80},
              config={"claim": "1 is better than 2", "claimed_winner": 1,
                      "paired": False, "seed": 0})
    assert r.config.claimed_winner == 1
    f = _one(r, "compare")
    assert f.result.ci_high < 0
    assert f.severity == "critical"
    assert f.title == "The headline margin contradicts the claimed winner"
    # Changed in 0.7.0 wave 3b (E2E-12 d). The letters are named once.
    assert f.detail == (
        "The claim names 1 as the winner, but the interval supports 2 over "
        "1. In the summary that follows, System A is 1 and System B is 2. "
        + f.result.summary() +
        " Do not report 1 as better than 2 from this data. Report the "
        "opposite direction with its interval, or revisit the claim and the "
        "evaluation design."
    )


@pytest.mark.parametrize("scores, config, message", [
    ({"a": [0, 1], "b": [1, 0]}, {"claimed_winner": "c"},
     "claimed_winner must name one of the two score systems, 'a' or 'b', "
     "got 'c'"),
    ({1: [0, 1], 2: [1, 0]}, {"claimed_winner": 3},
     "claimed_winner must name one of the two score systems, '1' or '2', "
     "got 3"),
    ({"a": [0, 1]}, {"claimed_winner": "a"},
     "claimed_winner needs exactly two score systems, got 1"),
    (None, {"claimed_winner": "a"},
     "claimed_winner needs exactly two score systems, got 0"),
    ({"a": [0, 1], "b": [1, 0]},
     {"claimed_winner": "a", "claims_direction": False},
     "claimed_winner requires claims_direction=True"),
])
def test_claimed_winner_refuses_an_uncheckable_target(scores, config, message):
    with pytest.raises(ValueError) as exc:
        audit(scores=scores, config=config)
    assert str(exc.value) == message


CONTRADICTS = "The headline margin contradicts the claimed winner"
NOT_EXCLUDED = "The headline margin does not exclude zero"


@pytest.mark.parametrize("bound, at, title", [
    ("ci_high", -0.001, CONTRADICTS),
    ("ci_high", 0.0, NOT_EXCLUDED),
    ("ci_high", 0.001, NOT_EXCLUDED),
    ("ci_low", 0.001, CONTRADICTS),
    ("ci_low", 0.0, NOT_EXCLUDED),
    ("ci_low", -0.001, NOT_EXCLUDED),
], ids=[
    "high_below_zero", "high_at_zero", "high_above_zero",
    "low_above_zero", "low_at_zero", "low_below_zero",
])
def test_the_contradiction_starts_only_past_zero(bound, at, title):
    """An interval that ends exactly at zero does not exclude it.

    crosses_zero reads ci_low <= 0.0 <= ci_high. The cases at zero pin each
    <=, and the cases either side show where the contradiction begins. The
    claimed winner loses in every case. Supplied first it loses below zero,
    so ci_high is the bound nearer zero. Supplied second it loses above
    zero, so ci_low is.
    """
    if bound == "ci_high":
        ci_low, ci_high, claimed_winner = -0.1, at, "new"
    else:
        ci_low, ci_high, claimed_winner = at, 0.1, "old"
    # Changed in 0.7.0 (EA-015). The p-value was 0.05 in every
    # case, which at 95% rejects in float arithmetic beside intervals that
    # include zero. The borderline rule now reads that pair as borderline,
    # so the p-value is set to agree with the interval, and the test keeps
    # testing where the contradiction begins.
    comparison = ComparisonResult(
        difference=(ci_low + ci_high) / 2, ci_low=ci_low, ci_high=ci_high,
        p_value=0.01 if title == CONTRADICTS else 0.5, n=100,
        method="bootstrap", binary=True, paired=False,
    )
    cfg = AuditConfig(claims_direction=True, claimed_winner=claimed_winner)
    f = _compare_finding(comparison, dict.fromkeys(["new", "old"]), cfg)
    assert getattr(f.result, bound) == at
    assert f.severity == "critical"
    assert f.title == title


def test_claim_text_without_a_winner_on_a_margin_that_includes_zero(
    undecided_scores
):
    r = audit(scores=undecided_scores,
              config={"claim": "new is better than old", "seed": 1})
    f = _one(r, "compare")
    assert f.result.crosses_zero
    assert f.severity == "critical"
    assert f.title == "The headline margin does not exclude zero"
    # Changed in 0.7.0 wave 3b (E2E-04). The pairing here was
    # inferred from equal length, and the summary now says so.
    assert r.summary() == (
        "Claim under audit: new is better than old. 1 critical finding, "
        "1 warning and 2 for context. On the critical finding this data "
        "cannot support the conclusion as stated. That does not mean the "
        "conclusion is wrong. " + PAIRING_SUMMARY + " 4 checks could not "
        "run for lack of data. They are listed at the end."
    )


def test_claim_text_with_no_direction_claimed_clears_zero_as_info(
    decided_scores
):
    r = audit(scores=decided_scores, config={
        "claim": "new is better than old", "claims_direction": False,
        "seed": 1,
    })
    f = _one(r, "compare")
    assert not f.result.crosses_zero
    assert f.severity == "info"
    assert f.title == "The headline margin clears zero"
    # Changed in 0.7.0 wave 3b (E2E-04). The pairing here was
    # inferred from equal length, and the summary now says so.
    assert r.summary() == (
        "Claim under audit: new is better than old. No critical findings. "
        "1 warning and 3 for context. The checks that ran did not find a "
        "problem that leaves the conclusion unsupported. That does not mean "
        "the eval is sound. Report the result with what the warning says "
        "attached. " + PAIRING_SUMMARY + " 4 checks could not run for lack "
        "of data. They are listed at the end."
    )


def test_claim_text_with_a_winner_that_wins_clears_zero_as_info():
    r = audit(scores={"new": [0] * 20 + [1] * 80,
                      "old": [0] * 80 + [1] * 20}, config={
        "claim": "new is better than old", "claimed_winner": "new",
        "paired": False, "effect_of_interest": 0.1, "seed": 0,
    })
    f = _one(r, "compare")
    assert f.result.ci_low > 0
    assert f.severity == "info"
    # Re-pinned in 0.7.0 (EA-001). A supported claimed winner has its own
    # title, and the summary says the margin puts it ahead.
    assert f.title == "The headline margin supports the claimed winner"
    assert r.summary() == (
        "Claim under audit: new is better than old. No critical findings "
        "and no warnings. The 3 checks that ran did not find a problem in "
        "what they could test. That does not mean the eval is sound. The "
        "interval on the margin puts new ahead, as the claim says. "
        "4 checks could not run for lack of data. They are listed at the end."
    )


# New scores 20% and old 80%, under claim text that names no winner. The
# margin excludes zero, so the compare finding is the not-checked warning.
NEW_LOSES = {"new": [0] * 80 + [1] * 20, "old": [0] * 20 + [1] * 80}
CLAIM_WITHOUT_WINNER = {
    "claim": "new is better than old", "paired": False,
    "effect_of_interest": 0.1, "seed": 0,
}


def test_the_unchecked_direction_beside_one_other_warning(
    comparisons_biased
):
    r = audit(scores=NEW_LOSES, comparisons=comparisons_biased,
              config=CLAIM_WITHOUT_WINNER)
    warned = [f.check for f in r.findings if f.severity == "warning"]
    assert warned == ["compare", "position"]
    assert _one(r, "compare").title == "The claimed direction was not checked"
    assert r.summary() == (
        "Claim under audit: new is better than old. No critical findings. "
        "2 warnings and 3 for context. The claimed direction was not "
        "checked, so this report cannot say whether the margin supports the "
        "claim. Set claimed_winner to the system the claim says is better. "
        "Once the direction is checked, report the result with what the "
        "other warning says attached. 3 checks could not run for lack of "
        "data. They are listed at the end."
    )


def test_the_unchecked_direction_beside_two_other_warnings(
    comparisons_biased, ratings_poor
):
    r = audit(scores=NEW_LOSES, comparisons=comparisons_biased,
              ratings=ratings_poor, config=CLAIM_WITHOUT_WINNER)
    warned = [f.check for f in r.findings if f.severity == "warning"]
    assert warned == ["compare", "agreement", "position"]
    assert _one(r, "compare").title == "The claimed direction was not checked"
    assert r.summary() == (
        "Claim under audit: new is better than old. No critical findings. "
        "3 warnings and 3 for context. Rater agreement sits wholly below the "
        "conventional floor of 0.667, so the scores from these raters do not "
        "support firm conclusions. The claimed direction was not "
        "checked, so this report cannot say whether the margin supports the "
        "claim. Set claimed_winner to the system the claim says is better. "
        "Once the direction is checked, report the result with what the "
        "other warnings say attached. 2 checks could not run for lack of "
        "data. They are listed at the end."
    )


def test_the_critical_verdict_also_says_the_direction_was_not_checked(
    ratings_no_overlap
):
    r = audit(scores=NEW_LOSES, ratings=ratings_no_overlap,
              config=CLAIM_WITHOUT_WINNER)
    flagged = [(f.check, f.severity) for f in r.findings
               if f.severity != "info"]
    assert flagged == [("agreement", "critical"), ("compare", "warning")]
    assert _one(r, "compare").title == "The claimed direction was not checked"
    assert r.summary() == (
        "Claim under audit: new is better than old. 1 critical finding, "
        "1 warning and 3 for context. On the critical finding this data "
        "cannot support the conclusion as stated. That does not mean the "
        "conclusion is wrong. The claimed direction was not checked either. "
        "Set claimed_winner to the system the claim says is better. 1 check "
        "had data and could not give an answer. Its finding says why. 3 checks "
        "could not run for lack of data. They are listed at the end."
    )


def test_a_claimed_winner_that_wins_beside_another_critical_keeps_the_verdict(
    ratings_no_overlap
):
    r = audit(scores={"new": [0] * 20 + [1] * 80,
                      "old": [0] * 80 + [1] * 20},
              ratings=ratings_no_overlap, config={
        "claim": "new is better than old", "claimed_winner": "new",
        "paired": False, "effect_of_interest": 0.1, "seed": 0,
    })
    compare, agreement = _one(r, "compare"), _one(r, "agreement")
    assert compare.result.ci_low > 0
    assert agreement.result.n_overlapping_items == 0
    assert compare.severity == "info"
    # Re-pinned in 0.7.0 (EA-001). The verdict below is unchanged.
    assert compare.title == "The headline margin supports the claimed winner"
    assert agreement.severity == "critical"
    assert r.summary() == (
        "Claim under audit: new is better than old. 1 critical finding, "
        "0 warnings and 4 for context. On the critical finding this data "
        "cannot support the conclusion as stated. That does not mean the "
        "conclusion is wrong. 1 check had data and could not give an answer. "
        "Its finding says why. 3 checks could not run for lack of data. "
        "They are listed at the end."
    )


def test_audit_config_by_position_keeps_the_0_6_0_fields():
    """claimed_winner is the last field, so a 0.6.0 positional call lands.

    These are the 0.6.0 fields in their 0.6.0 order, each set away from its
    default and from its neighbours, so a shifted field shows.
    """
    fields_0_6_0 = {
        "claim": "new is better than old",
        "claims_direction": False,
        "effect_of_interest": 0.1,
        "confidence": 0.9,
        "level": "ordinal",
        "agreement_threshold": 0.7,
        "judge_threshold": 0.75,
        "power": 0.85,
        "alpha": 0.01,
        "paired": True,
        "discordance_rate": 0.3,
        "n_boot": 500,
        "seed": 7,
    }
    cfg = AuditConfig(*fields_0_6_0.values())
    assert {name: getattr(cfg, name) for name in fields_0_6_0} == fields_0_6_0
    assert cfg.claimed_winner is None


def test_compare_reuses_the_comparison_summary(undecided_scores):
    r = audit(scores=undecided_scores, config={"seed": 1})
    f = _one(r, "compare")
    assert f.result.summary() in f.detail


def test_two_equal_length_systems_are_read_as_paired(undecided_scores):
    r = audit(scores=undecided_scores, config={"seed": 1})
    assert _one(r, "compare").result.paired is True


def test_pairing_is_stated_when_it_was_inferred(undecided_scores):
    """An inferred pairing is an assumption, so the detail has to say so."""
    r = audit(scores=undecided_scores, config={"seed": 1})
    assert "paired=False" in _one(r, "compare").detail


def test_pairing_is_not_restated_when_it_was_given(undecided_scores):
    r = audit(scores=undecided_scores, config={"seed": 1, "paired": True})
    assert "paired=False" not in _one(r, "compare").detail


def test_unequal_lengths_are_read_as_independent():
    scores = {"new": _scores(120, 66, 7), "old": _scores(90, 40, 8)}
    r = audit(scores=scores, config={"seed": 1})
    assert _one(r, "compare").result.paired is False


def test_config_can_force_an_independent_comparison(undecided_scores):
    r = audit(scores=undecided_scores, config={"seed": 1, "paired": False})
    assert _one(r, "compare").result.paired is False


def test_difference_runs_first_system_minus_second(decided_scores):
    r = audit(scores=decided_scores, config={"seed": 1})
    assert _one(r, "compare").result.difference == pytest.approx(0.2)


# --------------------------------------------------------------------------
# Check 3. The sample could not have detected the effect at issue
# --------------------------------------------------------------------------

def test_underpowered_eval_is_critical(undecided_scores):
    """Critical needs a stated effect. Without one the audit does not know
    what size matters, and the finding is a warning on the design's reach."""
    r = audit(scores=undecided_scores,
              config={"seed": 1, "effect_of_interest": 0.05})
    f = _one(r, "power")
    assert f.severity == "critical"
    assert isinstance(f.result, PowerResult)
    assert f.result.difference > abs(_one(r, "compare").result.difference)


def test_power_reuses_the_power_summary(undecided_scores):
    r = audit(scores=undecided_scores, config={"seed": 1})
    f = _one(r, "power")
    assert f.result.summary() in f.detail


def test_without_a_stated_effect_the_margin_is_not_the_effect_at_issue(
    undecided_scores
):
    """This test used to pin the old rule, that with no stated effect the
    observed 5-point margin became the effect at issue. Power computed on an
    observed effect is a function of the p-value, so the audit no longer
    does that. It reports the design's reach and says nothing about the
    margin."""
    f = _one(audit(scores=undecided_scores, config={"seed": 1}), "power")
    assert "5.0 points" not in f.detail
    # 0.7.0 prints effects as "5 points" (EA-017), so the old spelling alone
    # would no longer catch the observed margin named as the effect.
    assert re.search(r"(?<![\d.])5 points", f.detail) is None
    assert "The effect at issue" not in f.detail


def test_stated_effect_of_interest_overrides_the_observed_margin(
    decided_scores, undecided_scores
):
    """Only a stated effect is ever the effect at issue.

    Without one, both sets of scores get the warning on the design's reach,
    whatever the margin did. This test used to expect info on the decided
    scores and critical on the undecided ones, both sized on the observed
    margin.

    With one, the decided margin clears zero, so power cannot challenge it.
    The undecided margin's interval includes zero, and a stated 50-point
    effect sits inside the eval's reach.
    """
    plain = audit(scores=decided_scores, config={"seed": 1})
    assert _one(plain, "power").severity == "warning"

    stated = audit(scores=decided_scores,
                   config={"seed": 1, "effect_of_interest": 0.05})
    assert _one(stated, "power").severity == "info"
    # Re-pinned in 0.7.0 (EA-017). Effects print the way the power summary
    # prints its differences, so "5 points" rather than "5.0 points".
    assert "The effect at issue is 5 points," in _one(stated, "power").detail

    null_plain = audit(scores=undecided_scores, config={"seed": 1})
    assert _one(null_plain, "power").severity == "warning"
    null_stated = audit(scores=undecided_scores,
                        config={"seed": 1, "effect_of_interest": 0.5})
    assert _one(null_stated, "power").severity == "info"
    assert "The effect at issue is 50 points," in (
        _one(null_stated, "power").detail
    )


def test_power_uses_the_observed_discordance_rate(undecided_scores):
    """The rate is in the data, so nothing here is allowed to assume it."""
    a, b = undecided_scores["new"], undecided_scores["old"]
    f = _one(audit(scores=undecided_scores, config={"seed": 1}), "power")
    assert f.result.discordance_assumed is False
    assert f.result.discordance_rate == pytest.approx(np.mean(a != b))


def test_power_runs_on_one_system_when_an_effect_is_stated():
    r = audit(scores={"only": _scores(80, 40, 2)},
              config={"seed": 1, "effect_of_interest": 0.05})
    f = _one(r, "power")
    assert f.severity == "critical"
    assert f.result.n == 80


def test_power_cannot_run_without_an_effect_at_issue():
    """One system and no stated effect leaves no comparison to report the
    reach of. The reason used to offer the observed margin as a stand-in."""
    r = audit(scores={"only": _scores(80, 40, 2)}, config={"seed": 1})
    assert "power" in _skipped(r)
    assert _reason(r, "power") == (
        "No effect of interest was stated and there is no comparison whose "
        "reach could be reported. Pass effect_of_interest in the config, or "
        "scores for two systems."
    )
    assert "observed margin" not in _reason(r, "power")


def test_a_zero_margin_gets_the_reach_like_any_other_margin():
    """The margin no longer names the effect, so a margin of exactly zero is
    no different from any other. This used to be skipped, on the ground
    that a zero margin names no effect to size against."""
    scores = {"new": _scores(100, 50, 2), "old": _scores(100, 50, 3)}
    r = audit(scores=scores, config={"seed": 1})
    assert _one(r, "compare").result.difference == 0
    f = _one(r, "power")
    assert f.severity == "warning"
    assert f.title == REACH_TITLE
    assert "effect_of_interest" in f.detail


# --------------------------------------------------------------------------
# Check 4. Judge against humans
# --------------------------------------------------------------------------

def test_a_failing_slice_is_critical(judge_slice_failure):
    r = audit(judge=judge_slice_failure, config={"seed": 3})
    f = _one(r, "judge")
    assert f.severity == "critical"
    assert isinstance(f.result, JudgeValidation)
    assert f.result.slice_is_distinguishable


def test_a_failing_slice_outranks_a_healthy_headline(judge_slice_failure):
    """The headline here clears the threshold. The slice is the finding."""
    f = _one(audit(judge=judge_slice_failure, config={"seed": 3}), "judge")
    assert f.result.agreement >= 0.67
    assert f.severity == "critical"


def test_low_overall_agreement_is_a_warning(judge_mediocre):
    f = _one(audit(judge=judge_mediocre, config={"seed": 3}), "judge")
    assert f.severity == "warning"
    assert f.result.agreement < 0.67
    assert f.result.slice_is_distinguishable is False


def test_healthy_judge_is_info(judge_good):
    r = audit(judge=judge_good, config={"seed": 3})
    assert _one(r, "judge").severity == "info"


def test_judge_threshold_is_configurable(judge_good):
    r = audit(judge=judge_good, config={"seed": 3, "judge_threshold": 0.95})
    assert _one(r, "judge").severity == "warning"


def test_judge_reuses_the_validation_summary(judge_slice_failure):
    f = _one(audit(judge=judge_slice_failure, config={"seed": 3}), "judge")
    assert f.result.summary() in f.detail


# --------------------------------------------------------------------------
# Check 5. Position and length bias
# --------------------------------------------------------------------------

def test_position_bias_is_a_warning(comparisons_biased):
    f = _one(audit(comparisons=comparisons_biased, config={"seed": 1}),
             "position")
    assert f.severity == "warning"
    assert isinstance(f.result, PositionBias)
    assert f.result.has_position_effect


def test_no_position_effect_is_info(comparisons_clean):
    f = _one(audit(comparisons=comparisons_clean, config={"seed": 1}),
             "position")
    assert f.severity == "info"
    assert not f.result.has_position_effect


def test_position_reuses_its_summary(comparisons_biased):
    f = _one(audit(comparisons=comparisons_biased, config={"seed": 1}),
             "position")
    assert f.result.summary() in f.detail


def test_length_bias_is_a_warning(judge_good, length_biased):
    r = audit(judge={**judge_good, **length_biased}, config={"seed": 1})
    f = _one(r, "length")
    assert f.severity == "warning"
    assert isinstance(f.result, LengthBias)


def test_the_fixture_really_is_a_short_preferring_judge(length_biased_short):
    """Guard the guard.

    Every assertion below is worthless if the fit does not actually land
    below zero, so pin that separately from the prose it drives.
    """
    r = length_bias(
        length_biased_short["preferences"],
        length_biased_short["lengths"],
        human_preferences=length_biased_short["human_preferences"],
    )
    assert r.ci_high < 0, f"preference interval is {(r.ci_low, r.ci_high)}"
    assert r.disagreement_ci_high < 0, (
        f"disagreement interval is "
        f"{(r.disagreement_ci_low, r.disagreement_ci_high)}"
    )


def test_a_short_preferring_judge_is_not_called_a_long_preferring_one(
    judge_good, length_biased_short
):
    """The title, the lead and the caveat all follow the sign of the fit.

    A judge that reaches for the terser answer is still a finding, and it is
    still a warning. What it is not is a judge pulled toward length, and the
    report must not say so while printing a coefficient that says otherwise.

    The three strings are written out here rather than imported, so that
    rewording the report fails this test and the new wording gets read.
    """
    r = audit(judge={**judge_good, **length_biased_short}, config={"seed": 1})
    f = _one(r, "length")

    assert f.severity == "warning"
    # Changed in 0.7.0 wave 3b (E2E-05). The fits measure association, so
    # the title says so and names the fit that decided it. The lead no
    # longer says the judge ranks the terser system "whatever it says".
    assert f.title == (
        "The judge's departures from the humans are associated with shorter "
        "answers"
    )
    assert (
        "On the pairs where the judge breaks with the humans, it tends to "
        "break toward the shorter answer. A judge like that can rank the "
        "terser system higher for its brevity alone, and it can do that "
        "while agreeing with humans on most pairs."
    ) in f.detail
    assert (
        "A negative coefficient is harder to explain away than a positive "
        "one. Length can track quality, so a preference for long answers "
        "may be reading real content. Brevity rarely tracks quality in the "
        "same way, so a preference for short answers usually points at the "
        "judge."
    ) in f.detail

    # The two remaining directional sentences. The advice tells the reader
    # what to go and look at, and the disagreement verdict says which way
    # the judge left the humans. Both pointed at length regardless of sign.
    assert (
        "Check whether the winning system is simply the shorter one."
    ) in f.detail
    assert (
        "The judge departs from the humans in the direction of brevity."
    ) in f.detail

    assert "pulled by how long" not in f.title
    assert "rewards length ranks the wordier system" not in f.detail
    assert "A positive coefficient here is not bias on its own" not in f.detail
    assert "simply the longer one" not in f.detail
    assert "departs from the humans in the direction of length" not in f.detail


def test_a_long_preferring_judge_keeps_the_long_answer_wording(
    judge_good, length_biased
):
    """The positive branch is unchanged, and the two do not collapse.

    A fix that pointed every finding at brevity would pass the test above
    and be no better than the bug.
    """
    f = _one(
        audit(judge={**judge_good, **length_biased}, config={"seed": 1}),
        "length",
    )
    assert f.severity == "warning"
    # Changed in 0.7.0 wave 3b (E2E-05). The title says association and
    # names the fit that decided it. The humans here are drawn at random,
    # so the judge broke with them on 155 of 300 pairs. The lead no longer
    # says it agreed with them on most pairs, and asks about a swap.
    assert f.title == (
        "The judge's departures from the humans are associated with longer "
        "answers"
    )
    assert (
        "On the pairs where the judge breaks with the humans, it tends to "
        "break toward the longer answer. A judge like that can rank the "
        "wordier system higher for its length alone. The judge broke with "
        "the humans on 155 of 300 pairs, more than half."
    ) in f.detail
    assert (
        "A positive coefficient here is not bias on its own, because "
        "longer answers may simply be better."
    ) in f.detail
    assert (
        "Check whether the winning system is simply the longer one."
    ) in f.detail
    assert (
        "The judge departs from the humans in the direction of length."
    ) in f.detail
    assert "toward shorter answers" not in f.title
    assert "rewards brevity" not in f.detail
    assert "simply the shorter one" not in f.detail
    assert "direction of brevity" not in f.detail


def test_the_two_fits_really_do_disagree_in_sign(length_fits_disagree_in_sign):
    """Guard the guard.

    The test below says nothing unless the fixture actually splits the two
    fits, and the split is delicate enough to be worth pinning separately.
    """
    r = length_bias(
        length_fits_disagree_in_sign["preferences"],
        length_fits_disagree_in_sign["lengths"],
        human_preferences=length_fits_disagree_in_sign["human_preferences"],
    )
    assert r.coefficient > 0, f"preference coefficient is {r.coefficient}"
    assert r.ci_low > 0, f"preference interval is {(r.ci_low, r.ci_high)}"
    assert r.disagreement_ci_high < 0, (
        f"disagreement interval is "
        f"{(r.disagreement_ci_low, r.disagreement_ci_high)}"
    )


def test_the_verdict_follows_the_disagreement_fit_when_the_two_disagree(
    judge_good, length_fits_disagree_in_sign
):
    """The sharper fit decides the direction, not the louder one.

    On this fixture the preference fit says long and the disagreement fit
    says short. The disagreement fit is the one that holds the human
    verdict fixed, so it is the one the finding is written from. Reading
    the preference fit instead would point every sentence the other way.

    This is the assertion that deleting the human branch of _deciding_fit
    fails. The two fixtures either side of it pass with that branch gone.
    """
    f = _one(
        audit(
            judge={**judge_good, **length_fits_disagree_in_sign},
            config={"seed": 1},
        ),
        "length",
    )

    assert f.severity == "warning"
    # Changed in 0.7.0 wave 3b (E2E-05). Association title.
    assert f.title == (
        "The judge's departures from the humans are associated with shorter "
        "answers"
    )
    assert "Check whether the winning system is simply the shorter one." in f.detail
    assert "Check whether the winning system is simply the longer one." not in f.detail

    # The lead on this fixture is the disagreeing one, not the plain
    # brevity lead. That is asserted in
    # test_the_lead_says_two_models_disagree_before_the_numbers_arrive.
    assert "Two models run here and they point opposite ways." in f.detail


# The lead that runs when the two fits point opposite ways. Written out
# here rather than imported, so rewording it fails these tests.
DISAGREEING_LEAD_SHORT = (
    "Two models run here and they point opposite ways. The judge picks the "
    "longer answer more often, and on the pairs where it breaks with the "
    "humans it breaks toward the shorter one. The verdict below runs on the "
    "second, which is the sharper of the two."
)
DISAGREEING_LEAD_LONG = (
    "Two models run here and they point opposite ways. The judge picks the "
    "shorter answer more often, and on the pairs where it breaks with the "
    "humans it breaks toward the longer one. The verdict below runs on the "
    "second, which is the sharper of the two."
)


def test_the_lead_says_two_models_disagree_before_the_numbers_arrive(
    judge_good, length_fits_disagree_in_sign
):
    """The disagreeing lead runs, in the form that matches the split.

    Why the bridge belongs in the lead. On this fixture the title reads
    short while the odds ratio and the long-answer rate read long, and
    every one of those is correct. A reader who is told nothing until the
    end meets the contradiction first and the explanation second. So the
    warning is the lead rather than another caveat behind the numbers.

    Four assertions carry that. The title reads short. The short-verdict
    lead is present. The long-verdict lead is absent, so the two forms
    cannot collapse into whichever one the fixture happens to reach. And
    the plain brevity lead is gone, so the disagreeing lead replaced it
    rather than stacking in front of it.

    Where the lead lands in the paragraph is not checked here. That is a
    property of _detail rather than of this finding, and it is pinned by
    test_detail_puts_the_lead_first_and_the_action_last.
    """
    f = _one(
        audit(
            judge={**judge_good, **length_fits_disagree_in_sign},
            config={"seed": 1},
        ),
        "length",
    )
    # Changed in 0.7.0 wave 3b (E2E-05). Association title, and the plain
    # lead it must not stack on is reworded to match.
    assert f.title == (
        "The judge's departures from the humans are associated with shorter "
        "answers"
    )
    assert DISAGREEING_LEAD_SHORT in f.detail
    assert DISAGREEING_LEAD_LONG not in f.detail

    # And it replaces the plain lead rather than stacking on top of it.
    assert "A judge like that can rank the terser system" not in f.detail


def test_the_mirror_fits_really_do_disagree_in_sign(
    length_fits_disagree_toward_long
):
    """Guard the guard, the other way round.

    Its sibling fixture has one of these and this one did not. Without it a
    mirror fixture that quietly stopped splitting the two fits would fail
    the test below on a lead assertion, which says nothing about why.
    """
    r = length_bias(
        length_fits_disagree_toward_long["preferences"],
        length_fits_disagree_toward_long["lengths"],
        human_preferences=length_fits_disagree_toward_long["human_preferences"],
    )
    assert r.coefficient < 0, f"preference coefficient is {r.coefficient}"
    assert r.ci_high < 0, f"preference interval is {(r.ci_low, r.ci_high)}"
    assert r.disagreement_ci_low > 0, (
        f"disagreement interval is "
        f"{(r.disagreement_ci_low, r.disagreement_ci_high)}"
    )


def test_the_disagreeing_lead_mirrors_when_the_verdict_reads_long(
    judge_good, length_fits_disagree_toward_long
):
    """Same case with the signs swapped, so neither half ships untested."""
    f = _one(
        audit(
            judge={**judge_good, **length_fits_disagree_toward_long},
            config={"seed": 1},
        ),
        "length",
    )
    assert f.severity == "warning"
    # Changed in 0.7.0 wave 3b (E2E-05). Association title, and the plain
    # lead it must not stack on is reworded to match.
    assert f.title == (
        "The judge's departures from the humans are associated with longer "
        "answers"
    )
    assert DISAGREEING_LEAD_LONG in f.detail
    assert DISAGREEING_LEAD_SHORT not in f.detail
    assert "A judge like that can rank the wordier system" not in f.detail


@pytest.mark.parametrize(
    "fixture_name", ["length_biased", "length_biased_short"]
)
def test_agreeing_fits_keep_the_plain_lead(judge_good, fixture_name, request):
    """When the two fits agree there is nothing to warn the reader about.

    The disagreeing lead costs the reader a sentence and buys nothing here,
    and a lead that always says "two models point opposite ways" would be
    false on most data.
    """
    length_fixture = request.getfixturevalue(fixture_name)
    f = _one(
        audit(judge={**judge_good, **length_fixture}, config={"seed": 1}),
        "length",
    )
    assert DISAGREEING_LEAD_SHORT not in f.detail
    assert DISAGREEING_LEAD_LONG not in f.detail
    assert "Two models run here and they point opposite ways" not in f.detail


def test_length_bias_reads_the_disagreement_fit_when_humans_are_there(
    judge_good, length_biased
):
    """The sharper of the two numbers is the one the verdict runs on."""
    r = audit(judge={**judge_good, **length_biased}, config={"seed": 1})
    f = _one(r, "length")
    assert f.result.has_human
    assert f.result.disagreement_ci_low > 0


def test_no_length_effect_is_info(length_clean):
    f = _one(audit(judge=length_clean, config={"seed": 1}), "length")
    assert f.severity == "info"
    assert f.result.ci_low < 0 < f.result.ci_high


def test_a_judge_that_never_disagrees_is_not_flagged(length_clean):
    """No disagreements means no second fit, and a NaN is not a finding.

    Changed in 0.7.0 wave 3b (E2E-05). This was info, which read as the
    judge cleared of a length association. With no disagreement the check
    on the judge's own association has no pair to read, so it is a warning
    that could not give an answer. It is still not a length flag.
    """
    judge = dict(length_clean)
    judge["human_preferences"] = judge["preferences"]
    f = _one(audit(judge=judge, config={"seed": 1}), "length")
    coefficient = f.result.disagreement_coefficient
    assert coefficient != coefficient  # NaN
    assert f.severity == "warning"
    assert f.answered is False
    assert f.decided_by is None
    assert f.title == NEVER_DISAGREES_TITLE
    assert "associated with" not in f.title


def test_length_reuses_its_summary(judge_good, length_biased):
    r = audit(judge={**judge_good, **length_biased}, config={"seed": 1})
    assert _one(r, "length").result.summary() in _one(r, "length").detail


# --------------------------------------------------------------------------
# Ranking. The part that decides whether the report is worth reading.
# --------------------------------------------------------------------------

# The two tests below used to run on decided_scores with a stated five-point
# effect, where power came back critical over a margin that clears zero. That
# is the defect the power section above pins, so they run on a margin whose
# interval includes zero. No direction is claimed, which keeps compare at a
# warning rather than a second critical that would sort ahead of power. The
# effect is stated, since without one power is a warning on the design's
# reach and never critical.

def test_a_critical_from_power_outranks_an_info_from_scores(undecided_scores):
    r = audit(scores=undecided_scores,
              config={"seed": 1, "claims_direction": False,
                      "effect_of_interest": 0.05})
    assert r.findings[0].check == "power"
    assert r.findings[0].severity == "critical"
    positions = [i for i, f in enumerate(r.findings) if f.check == "scores"]
    assert min(positions) > 0
    assert all(r.findings[i].severity == "info" for i in positions)


def test_severity_beats_check_order(undecided_scores):
    """compare precedes power in CHECK_ORDER. Severity still comes first."""
    r = audit(scores=undecided_scores,
              config={"seed": 1, "claims_direction": False,
                      "effect_of_interest": 0.05})
    checks = [f.check for f in r.findings]
    assert checks.index("power") < checks.index("compare")
    assert _one(r, "compare").severity == "warning"


def test_findings_are_sorted_by_severity(undecided_scores, ratings_poor,
                                         comparisons_biased, judge_good,
                                         length_biased):
    r = audit(
        scores=undecided_scores,
        ratings=ratings_poor,
        comparisons=comparisons_biased,
        judge={**judge_good, **length_biased},
        config={"seed": 1},
    )
    ranks = [SEVERITY_ORDER.index(f.severity) for f in r.findings]
    assert ranks == sorted(ranks)
    assert set(ranks) == {0, 1, 2}


def test_within_a_severity_the_order_is_check_order(ratings_poor,
                                                    comparisons_biased,
                                                    judge_good, length_biased):
    r = audit(
        ratings=ratings_poor,
        comparisons=comparisons_biased,
        judge={**judge_good, **length_biased},
        config={"seed": 1},
    )
    warnings = [f.check for f in r.findings if f.severity == "warning"]
    assert warnings == ["agreement", "position", "length"]


def test_ranking_is_documented_and_independent_of_production_order():
    findings = [
        Finding(check="scores", severity="info", title="s", detail="d"),
        Finding(check="length", severity="warning", title="l", detail="d"),
        Finding(check="power", severity="critical", title="p", detail="d"),
        Finding(check="agreement", severity="warning", title="a", detail="d"),
        Finding(check="compare", severity="info", title="c", detail="d"),
    ]
    order = [f.check for f in _ranked(findings)]
    assert order == ["power", "agreement", "length", "compare", "scores"]
    assert [f.check for f in _ranked(findings[::-1])] == order


def test_ranking_is_stable_within_a_check():
    """Two systems' score intervals keep the order they were supplied in."""
    findings = [
        Finding(check="scores", severity="info", title="new", detail="d"),
        Finding(check="scores", severity="info", title="old", detail="d"),
    ]
    assert [f.title for f in _ranked(findings)] == ["new", "old"]
    assert [f.title for f in _ranked(findings[::-1])] == ["old", "new"]


def test_score_findings_follow_the_order_the_systems_were_supplied_in(
    undecided_scores
):
    r = audit(scores=undecided_scores, config={"seed": 1})
    titles = [f.title for f in _by_check(r, "scores")]
    assert len(titles) == 2
    assert "new" in titles[0]
    assert "old" in titles[1]


def test_worst_severity_is_the_top_of_the_report(undecided_scores,
                                                 ratings_good):
    r = audit(scores=undecided_scores, ratings=ratings_good,
              config={"seed": 1})
    assert r.worst_severity == "critical"
    assert r.findings[0].severity == "critical"


def test_worst_severity_of_a_clean_report_is_info(ratings_good):
    r = audit(ratings=ratings_good, config={"seed": 1})
    assert r.worst_severity == "info"


# --------------------------------------------------------------------------
# Prose
# --------------------------------------------------------------------------

def test_every_finding_carries_the_result_summary_verbatim(
    undecided_scores, ratings_poor, judge_slice_failure, comparisons_biased,
    length_biased
):
    """The anti-drift rule. Audit never restates a number in its own words."""
    r = audit(
        scores=undecided_scores,
        ratings=ratings_poor,
        comparisons=comparisons_biased,
        judge={**judge_slice_failure, **length_biased},
        config={"seed": 1},
    )
    assert len(r.findings) >= 7
    for f in r.findings:
        assert f.result is not None
        assert f.result.summary() in f.detail


class _StubResult:
    """A result that carries nothing but a recognisable summary.

    No fixture, no arithmetic, no digits. The ordering contract is a
    property of _detail alone, so the test should not be able to fail
    because a coefficient moved.
    """

    def summary(self) -> str:
        return "MIDDLE"


def test_detail_puts_the_lead_first_and_the_action_last():
    """Lead, then the module's own summary, then what to do about it.

    The order is the contract. Every finding in the report is built by
    handing this function a sentence that frames the numbers, and framing
    only works before the reader meets them. The length finding leans on
    this hardest. When the two fits sign differently the lead is the only
    thing standing between a title and an odds ratio that point opposite
    ways, and it is worth nothing if it arrives after them.
    """
    text = _detail("LEAD", _StubResult(), "ACTION")

    assert "LEAD" in text
    assert "MIDDLE" in text
    assert "ACTION" in text
    assert text.index("LEAD") < text.index("MIDDLE") < text.index("ACTION")


def test_detail_says_more_than_the_summary_alone(undecided_scores):
    """What was measured, what it means for the claim, what to do."""
    r = audit(scores=undecided_scores, config={"seed": 1})
    for f in r.findings:
        assert len(f.detail) > len(f.result.summary())


def test_titles_are_short_and_present(undecided_scores, ratings_poor):
    r = audit(scores=undecided_scores, ratings=ratings_poor,
              config={"seed": 1})
    for f in r.findings:
        assert f.title.strip()
        assert len(f.title) < 90
        assert "\n" not in f.title


def test_no_em_dashes_in_the_prose(undecided_scores, ratings_poor,
                                   comparisons_biased):
    r = audit(scores=undecided_scores, ratings=ratings_poor,
              comparisons=comparisons_biased, config={"seed": 1})
    for f in r.findings:
        assert "—" not in f.title
        assert "—" not in f.detail
    for skipped in r.not_run:
        assert "—" not in skipped.reason
    assert "—" not in r.summary()


def test_report_summary_leads_with_the_critical_count(undecided_scores):
    r = audit(scores=undecided_scores, config={"seed": 1})
    assert r.severity_counts["critical"] >= 1
    assert "critical" in r.summary()


def test_report_summary_of_a_clean_report_does_not_claim_a_critical(
    ratings_good
):
    r = audit(ratings=ratings_good, config={"seed": 1})
    assert r.severity_counts["critical"] == 0
    assert "no critical" in r.summary().lower()


def test_report_summary_counts_the_checks_that_could_not_run(ratings_good):
    r = audit(ratings=ratings_good, config={"seed": 1})
    assert len(r.not_run) == 6
    assert "6" in r.summary()


def test_the_claim_is_carried_into_the_report(undecided_scores):
    r = audit(scores=undecided_scores,
              config={"seed": 1, "claim": "the new model is better"})
    assert "the new model is better" in r.summary()
    assert "the new model is better" in r.to_markdown()


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

def test_markdown_carries_every_finding(undecided_scores, ratings_poor,
                                        comparisons_biased):
    r = audit(scores=undecided_scores, ratings=ratings_poor,
              comparisons=comparisons_biased, config={"seed": 1})
    md = r.to_markdown()
    for f in r.findings:
        assert f.title in md
        assert f.detail in md
        assert f.severity in md.lower()


def test_markdown_orders_findings_the_way_the_report_does(undecided_scores,
                                                          ratings_poor):
    r = audit(scores=undecided_scores, ratings=ratings_poor,
              config={"seed": 1})
    md = r.to_markdown()
    positions = [md.index(f.title) for f in r.findings]
    assert positions == sorted(positions)


def test_html_carries_every_finding(undecided_scores, ratings_poor):
    r = audit(scores=undecided_scores, ratings=ratings_poor,
              config={"seed": 1})
    html = r.to_html()
    assert html.strip().startswith("<")
    for f in r.findings:
        assert f.title in html


def test_html_escapes_the_data_it_was_given():
    """System names come from the client. They are not markup."""
    r = audit(scores={"<script>x</script>": _scores(40, 20, 1)},
              config={"seed": 1})
    html = r.to_html()
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_both_renderings_list_the_checks_that_could_not_run(ratings_good):
    r = audit(ratings=ratings_good, config={"seed": 1})
    md, html = r.to_markdown(), r.to_html()
    assert len(r.not_run) > 0
    for skipped in r.not_run:
        assert skipped.title in md
        assert skipped.reason in md
        assert skipped.reason in html


def test_a_full_report_has_nothing_to_say_about_missing_data(
    undecided_scores, ratings_good, judge_good, comparisons_clean,
    length_clean
):
    r = audit(
        scores=undecided_scores,
        ratings=ratings_good,
        comparisons=comparisons_clean,
        judge={**judge_good, **length_clean},
        config={"seed": 1},
    )
    assert r.not_run == ()
    assert "could not run" not in r.to_markdown().lower()


# --------------------------------------------------------------------------
# Absent data. No check may be invented and none may be passed over quietly.
# --------------------------------------------------------------------------

def test_scores_alone_runs_only_what_scores_supports(undecided_scores):
    r = audit(scores=undecided_scores, config={"seed": 1})
    assert {f.check for f in r.findings} == {"scores", "compare", "power"}
    assert _skipped(r) == {"agreement", "judge", "position", "length"}


def test_one_system_alone_runs_only_the_score_intervals():
    r = audit(scores={"only": _scores(60, 30, 1)}, config={"seed": 1})
    assert {f.check for f in r.findings} == {"scores"}
    assert _skipped(r) == {"compare", "power", "agreement", "judge",
                           "position", "length"}


def test_scores_alone_says_nothing_about_raters_or_judges(undecided_scores):
    r = audit(scores=undecided_scores, config={"seed": 1})
    prose = " ".join(f.title + " " + f.detail for f in r.findings).lower()
    for word in ("rater", "grader", "judge", "alpha", "position"):
        assert word not in prose


def test_every_skipped_check_says_why_and_names_the_input(undecided_scores):
    r = audit(scores=undecided_scores, config={"seed": 1})
    assert "ratings" in _reason(r, "agreement")
    assert "judge" in _reason(r, "judge")
    assert "comparisons" in _reason(r, "position")
    assert "lengths" in _reason(r, "length")
    for skipped in r.not_run:
        assert skipped.reason.strip()
        assert skipped.reason.endswith(".")


def test_skipped_checks_carry_the_documented_titles(undecided_scores):
    r = audit(scores=undecided_scores, config={"seed": 1})
    for skipped in r.not_run:
        assert skipped.title == CHECK_TITLES[skipped.check]


def test_skipped_checks_follow_check_order(undecided_scores):
    r = audit(scores=undecided_scores, config={"seed": 1})
    ranks = [CHECK_ORDER.index(s.check) for s in r.not_run]
    assert ranks == sorted(ranks)


def test_skipped_checks_sort_rather_than_arrive_in_order(ratings_good):
    """The scores check runs first and is reported last, so the sort has
    work to do here. Production order and CHECK_ORDER disagree."""
    r = audit(ratings=ratings_good, config={"seed": 1})
    assert [s.check for s in r.not_run] == [
        "compare", "power", "judge", "position", "length", "scores",
    ]


def test_ratings_alone_runs_only_agreement(ratings_good):
    r = audit(ratings=ratings_good, config={"seed": 1})
    assert {f.check for f in r.findings} == {"agreement"}
    assert "scores" in _skipped(r)


def test_judge_labels_without_lengths_skip_the_length_check(judge_good):
    r = audit(judge=judge_good, config={"seed": 1})
    assert {f.check for f in r.findings} == {"judge"}
    assert "length" in _skipped(r)


def test_lengths_without_labels_skip_the_validation_check(length_clean):
    r = audit(judge=length_clean, config={"seed": 1})
    assert {f.check for f in r.findings} == {"length"}
    assert "human" in _reason(r, "judge")


def test_comparisons_alone_runs_only_position_bias(comparisons_biased):
    r = audit(comparisons=comparisons_biased, config={"seed": 1})
    assert {f.check for f in r.findings} == {"position"}


# --------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------

def test_audit_with_no_data_at_all_is_an_error():
    with pytest.raises(ValueError, match="at least one"):
        audit()


def test_an_empty_score_mapping_is_an_error():
    with pytest.raises(ValueError, match="at least one"):
        audit(scores={})


def test_a_bare_sequence_of_scores_is_one_system():
    r = audit(scores=[1, 0, 1, 1, 0, 1, 1, 1, 0, 1], config={"seed": 1})
    f = _one(r, "scores")
    assert isinstance(f.result, ScoreCI)
    assert f.result.n == 10


def test_three_systems_report_intervals_and_skip_the_comparison():
    scores = {
        "a": _scores(60, 30, 1),
        "b": _scores(60, 33, 2),
        "c": _scores(60, 36, 3),
    }
    r = audit(scores=scores, config={"seed": 1})
    assert len(_by_check(r, "scores")) == 3
    assert "compare" in _skipped(r)
    assert "two" in _reason(r, "compare")


def test_config_accepts_a_dataclass(undecided_scores):
    from_dict = audit(scores=undecided_scores, config={"seed": 1})
    from_object = audit(scores=undecided_scores, config=AuditConfig(seed=1))
    assert from_dict.to_markdown() == from_object.to_markdown()


def test_config_defaults_when_omitted(undecided_scores):
    r = audit(scores=undecided_scores)
    assert isinstance(r.config, AuditConfig)
    assert r.config.confidence == 0.95
    assert r.config.claims_direction is True


def test_unknown_config_key_names_the_valid_ones(undecided_scores):
    with pytest.raises(ValueError, match="confidence"):
        audit(scores=undecided_scores, config={"confidance": 0.9})


def test_unknown_judge_key_is_an_error(judge_good):
    with pytest.raises(ValueError, match="human"):
        audit(judge={**judge_good, "humann": [1, 0]})


def test_audit_refuses_a_human_baseline_in_the_judge_mapping(judge_good):
    """The judge summary without a baseline ends by pointing at
    judge_validation with a human_baseline. It names judge_validation
    because audit refuses this key, and audit carries that summary in its
    judge findings. If audit ever accepts human_baseline, that sentence needs
    another look."""
    baseline = pd.DataFrame({
        "item_id": ["i0", "i0"],
        "cluster_id": ["c0", "c0"],
        "rater_id": ["h0", "h1"],
        "rating": [1, 1],
    })
    with pytest.raises(ValueError) as refused:
        audit(judge={**judge_good, "human_baseline": baseline})
    assert str(refused.value) == (
        "unknown judge keys ['human_baseline']. Valid keys are ['human', "
        "'judge', 'slices', 'preferences', 'lengths', 'human_preferences']"
    )


def test_bad_confidence_is_an_error(undecided_scores):
    with pytest.raises(ValueError, match="confidence"):
        audit(scores=undecided_scores, config={"confidence": 1.5})


def test_bad_effect_of_interest_is_an_error(undecided_scores):
    with pytest.raises(ValueError, match="effect_of_interest"):
        audit(scores=undecided_scores, config={"effect_of_interest": 0.0})


def test_confidence_reaches_every_interval(undecided_scores, ratings_good):
    r = audit(scores=undecided_scores, ratings=ratings_good,
              config={"seed": 1, "confidence": 0.9})
    assert _one(r, "compare").result.confidence == 0.9
    assert _one(r, "agreement").result.confidence == 0.9
    assert _by_check(r, "scores")[0].result.confidence == 0.9


def test_the_same_seed_gives_the_same_report(undecided_scores, ratings_good,
                                             judge_slice_failure):
    kwargs = dict(scores=undecided_scores, ratings=ratings_good,
                  judge=judge_slice_failure, config={"seed": 4})
    assert audit(**kwargs).to_markdown() == audit(**kwargs).to_markdown()


# --------------------------------------------------------------------------
# The clean case. A report that only knows how to find fault gets discounted,
# so an eval with nothing wrong has to come back saying so, in a document
# still worth sending.
# --------------------------------------------------------------------------

@pytest.fixture
def clean_inputs(decided_scores, ratings_good, judge_good, comparisons_clean,
                 length_clean):
    """Every one of the seven checks runs, and every one of them passes.

    The effect is stated. Without one the power check is a warning on the
    design's reach, so no report of two systems comes back clean.
    """
    return dict(
        scores=decided_scores,
        ratings=ratings_good,
        comparisons=comparisons_clean,
        judge={**judge_good, **length_clean},
        config={"seed": 1, "effect_of_interest": 0.2},
    )


def test_a_clean_eval_produces_a_report_of_nothing_but_context(clean_inputs):
    r = audit(**clean_inputs)
    assert r.not_run == ()
    assert {f.check for f in r.findings} == set(CHECK_ORDER)
    assert [f.severity for f in r.findings] == ["info"] * len(r.findings)
    assert r.severity_counts == {"critical": 0, "warning": 0, "info": 8}
    assert r.worst_severity == "info"


def test_a_clean_report_does_not_manufacture_a_warning(clean_inputs):
    """Each check that fires on the dirty fixtures stays quiet here."""
    r = audit(**clean_inputs)
    for check in CHECK_ORDER:
        for f in _by_check(r, check):
            assert f.severity == "info", f"{check} invented a {f.severity}"


# The verdict on a report with no criticals and no warnings. Written out so
# rewording fails and gets read. It used to say every check "came back clean,
# so the eval holds up on everything this report could test". A report with
# nothing to flag has failed to find a problem in what it could test. It has
# not shown the eval is sound. It also counted findings as checks, so two
# score intervals made one check read as two.
CLEAN_VERDICT_SEVEN = (
    "No critical findings and no warnings. The 7 checks that ran did not find "
    "a problem in what they could test. That does not mean the eval is sound."
)


def test_a_clean_report_says_the_eval_holds_up(clean_inputs):
    """Re-pinned to the new verdict. The name is kept so the history of the
    assertion stays readable. Eight findings come from seven checks here."""
    r = audit(**clean_inputs)
    assert len(r.findings) == 8
    summary = r.summary()
    text = summary.lower()
    assert "no critical" in text
    assert "no warnings" in text
    assert CLEAN_VERDICT_SEVEN in summary
    assert "every check ran" in text
    assert "holds up" not in text
    assert "came back clean" not in text


def test_the_clean_verdict_counts_checks_rather_than_findings(
    established_underpowered
):
    """Four findings from three checks, since scores gives one per system."""
    r = audit(scores=established_underpowered,
              config={"seed": 1, "effect_of_interest": 0.05})
    assert len(r.findings) == 4
    assert len({f.check for f in r.findings}) == 3
    assert (
        "No critical findings and no warnings. The 3 checks that ran did not "
        "find a problem in what they could test. That does not mean the eval "
        "is sound."
    ) in r.summary()


def test_the_clean_verdict_with_one_check(ratings_good):
    r = audit(ratings=ratings_good, config={"seed": 1})
    assert (
        "No critical findings and no warnings. The one check that ran did not "
        "find a problem in what it could test. That does not mean the eval is "
        "sound."
    ) in r.summary()


def test_a_report_where_nothing_ran_does_not_count_a_check():
    """Slices alone pass the input check and support no check at all."""
    r = audit(judge={"slices": ["a", "b"]}, config={"seed": 1})
    assert r.findings == ()
    assert r.summary().startswith(
        "No check could run, so this report has tested nothing."
    )
    assert "checks that ran" not in r.summary()


def test_a_clean_report_is_still_a_document_worth_sending(clean_inputs):
    r = audit(**clean_inputs)
    md = r.to_markdown()
    assert "could not run" not in md.lower()
    assert md.startswith("# ")
    assert r.summary() in md
    for f in r.findings:
        assert f.title in md
        assert f.detail in md
        assert f.result.summary() in md
    assert len(md) > 1500


def test_a_clean_report_still_names_what_it_measured(clean_inputs):
    """The numbers are the value of a clean report. They stay in it."""
    r = audit(**clean_inputs)
    assert _one(r, "compare").result.crosses_zero is False
    assert _one(r, "power").result.difference <= abs(
        _one(r, "compare").result.difference
    )
    assert _one(r, "agreement").result.alpha >= 0.67
    assert _one(r, "judge").result.agreement >= 0.67
    assert not _one(r, "position").result.has_position_effect
    assert len(_by_check(r, "scores")) == 2


# --------------------------------------------------------------------------
# Power on a margin the comparison already established
#
# The smallest difference an eval reaches at 80% power is a design figure.
# Once a margin has been observed and its interval clears zero, a figure
# computed before the first item was graded cannot overturn it. These pin
# both branches and the two ways the branch can go wrong: firing critical
# whatever the comparison found, and reading the point estimate instead of
# the interval.
# --------------------------------------------------------------------------

ESTABLISHED_POWER_TITLE = (
    "The margin is established, and a tighter estimate would take more items"
)
ESTABLISHED_POWER_ACTION = (
    "Nothing here weakens the result. Power is a design figure, and it has no "
    "bearing on a margin whose interval already clears zero."
)
# Re-pinned. The title said the eval "could not have detected the effect at
# issue", which reads a design short of 80% power as one that could not find
# the effect at all. The action said no conclusion could be drawn "in either
# direction" without reading the margin's interval, which on some data rules
# the effect out one way or both.
NULL_POWER_TITLE = "This eval had under 80% power for the effect at issue"
NULL_POWER_ACTION = (
    "The interval on the margin runs past an effect this size in both "
    "directions, so the data cannot show an effect this size and cannot rule "
    "one out."
)


def _paired(first_only, second_only, both, n):
    """Paired 0/1 scores with the discordant counts set exactly."""
    a = np.zeros(n, dtype=int)
    b = np.zeros(n, dtype=int)
    a[:first_only] = 1
    b[first_only:first_only + second_only] = 1
    start = first_only + second_only
    a[start:start + both] = 1
    b[start:start + both] = 1
    return a, b


@pytest.fixture
def established_underpowered():
    """400 paired items, 42 pass only for new and 22 only for old.

    The margin is 5.0 points with a 95% interval of 1.1 to 9.0, so it clears
    zero. The smallest difference the design reaches at 80% power is 5.6
    points, above the margin it found. That gap is what used to put a
    critical finding over an established result.
    """
    a, b = _paired(42, 22, 200, 400)
    return {"new": a, "old": b}


@pytest.fixture
def established_the_other_way(established_underpowered):
    """The same margin with old ahead, so the difference is negative."""
    return {
        "new": established_underpowered["old"],
        "old": established_underpowered["new"],
    }


def test_the_fixture_clears_zero_below_the_design_reach(
    established_underpowered
):
    """Guard the guard. Both halves of the conflict have to be present."""
    r = audit(scores=established_underpowered, config={"seed": 1})
    margin = _one(r, "compare").result
    power = _one(r, "power").result
    assert margin.difference == pytest.approx(0.05)
    assert round(margin.ci_low, 3) == 0.011
    assert round(margin.ci_high, 3) == 0.090
    assert power.attainable
    assert round(power.difference, 3) == 0.056
    assert power.difference > margin.difference


# The tests below used the observed margin as the effect at issue. They run
# on the same effect stated in the config, since only a stated effect is ever
# the effect at issue now.
STATED_FIVE = {"seed": 1, "effect_of_interest": 0.05}


def test_power_does_not_challenge_a_margin_that_clears_zero(
    established_underpowered
):
    f = _one(audit(scores=established_underpowered, config=STATED_FIVE),
             "power")
    assert f.severity == "info"
    assert f.title == ESTABLISHED_POWER_TITLE
    assert ESTABLISHED_POWER_ACTION in f.detail
    assert f.result.summary() in f.detail
    assert NULL_POWER_ACTION not in f.detail
    assert "out of reach" not in f.detail


def test_the_verdict_is_not_driven_by_power_on_an_established_margin(
    established_underpowered
):
    r = audit(scores=established_underpowered, config=STATED_FIVE)
    assert r.severity_counts["critical"] == 0
    assert r.worst_severity == "info"
    assert "does not hold as stated" not in r.summary()


def test_the_branch_reads_the_interval_rather_than_the_sign(
    established_the_other_way
):
    """Old ahead by the same margin. A branch on the sign of the point
    estimate would put this back in critical."""
    r = audit(scores=established_the_other_way, config=STATED_FIVE)
    assert _one(r, "compare").result.ci_high < 0
    f = _one(r, "power")
    assert f.severity == "info"
    assert f.title == ESTABLISHED_POWER_TITLE


def test_the_null_case_keeps_the_critical_power_finding(undecided_scores):
    """A margin whose interval includes zero is what power is for.

    The point estimate here is not zero, so a branch on the point estimate
    would move this out of critical.
    """
    r = audit(scores=undecided_scores, config=STATED_FIVE)
    margin = _one(r, "compare").result
    assert margin.crosses_zero
    assert margin.difference != 0
    f = _one(r, "power")
    assert f.severity == "critical"
    assert f.title == NULL_POWER_TITLE
    assert NULL_POWER_ACTION in f.detail
    assert ESTABLISHED_POWER_ACTION not in f.detail


def test_an_established_margin_the_design_could_not_reach_stays_established():
    """Twenty items, six discordant pairs, all six for new.

    At a 30% discordance rate no difference reaches 80% power on twenty
    items, so the design had no reach at all. The margin still clears zero,
    and nothing in the finding may say the eval could not have found it.
    """
    a, b = _paired(6, 0, 8, 20)
    r = audit(scores={"new": a, "old": b},
              config={"seed": 1, "effect_of_interest": 0.30})
    assert _one(r, "compare").result.ci_low > 0
    f = _one(r, "power")
    assert f.result.attainable is False
    assert f.severity == "info"
    assert f.title == ESTABLISHED_POWER_TITLE
    assert "could not have found anything" not in f.detail
    assert r.severity_counts["critical"] == 0


def test_the_docstring_says_which_case_each_power_branch_is_for():
    doc = " ".join(audit.__doc__.split())
    assert "When the margin's interval includes zero" in doc
    assert "When the interval clears zero" in doc


# --------------------------------------------------------------------------
# The score intervals do not rule on differences
# --------------------------------------------------------------------------

SCORE_POINTS_AT_THE_DIFFERENCE = (
    "To compare this score with another, read the interval on the difference, "
    "which compare_paired and compare_independent report. Two score "
    "intervals that overlap do not show the systems are level."
)


def test_score_intervals_do_not_rule_on_the_margin(established_underpowered):
    """Each score interval spans about 10 points and the paired comparison
    resolves a 5-point margin. A score sentence telling the reader to treat
    differences under 10 points as unresolved contradicted the finding
    above it in the same report."""
    r = audit(scores=established_underpowered, config={"seed": 1})
    margin = _one(r, "compare").result
    assert not margin.crosses_zero
    for f in _by_check(r, "scores"):
        assert f.result.width > abs(margin.difference)
        assert "treat differences smaller" not in f.detail
        assert SCORE_POINTS_AT_THE_DIFFERENCE in f.detail


# --------------------------------------------------------------------------
# Titles and actions over results short of their threshold
# --------------------------------------------------------------------------

def test_the_position_title_says_what_was_not_shown(comparisons_clean):
    f = _one(audit(comparisons=comparisons_clean, config={"seed": 1}),
             "position")
    assert f.title == (
        "The data cannot show a position effect in the pairwise judgements"
    )


def test_the_length_title_says_what_was_not_shown(length_clean):
    f = _one(audit(judge=length_clean, config={"seed": 1}), "length")
    assert f.title == "The data cannot show a length effect in the judge's choices"


@pytest.mark.parametrize(
    "fixture_name", ["established_underpowered", "established_the_other_way"]
)
def test_the_compare_action_names_the_bound_nearer_zero(fixture_name, request):
    """With old ahead the lower bound is -9.0%, the far end of the interval.
    The end nearer zero is the smallest margin the data supports, whichever
    way the margin runs."""
    scores = request.getfixturevalue(fixture_name)
    f = _one(audit(scores=scores, config={"seed": 1}), "compare")
    assert not f.result.crosses_zero
    assert (
        "The end of the interval nearer zero is the smallest margin this data "
        "supports."
    ) in f.detail
    assert "lower bound" not in f.detail


def test_the_compare_lead_says_the_interval_excludes_zero(decided_scores):
    """The lead on a margin that clears zero, written out so that rewording
    it fails here and gets read. It used to say the margin "survives the
    fit"."""
    f = _one(audit(scores=decided_scores, config={"seed": 1}), "compare")
    assert not f.result.crosses_zero
    assert f.detail.startswith(
        "This is the margin between new and old, and its interval excludes "
        "zero. "
    )


# --------------------------------------------------------------------------
# An undefined alpha is not a threshold failure
# --------------------------------------------------------------------------

AGREEMENT_UNDEFINED_TITLE = "Rater agreement is undefined on this data"
JUDGE_UNDEFINED_TITLE = "Judge-human agreement is undefined on this data"
NO_ALPHA_TO_HOLD = "and this data gives no alpha to hold against it."


@pytest.fixture
def ratings_unanimous():
    """Ten items graded twice, every rating the same. No denominator."""
    return pd.DataFrame({
        "item_id": [f"i{i}" for i in range(10) for _ in range(2)],
        "rater_id": ["r1", "r2"] * 10,
        "rating": [1] * 20,
    })


@pytest.fixture
def ratings_one_overlap():
    """One item graded twice and split, three graded once."""
    return pd.DataFrame({
        "item_id": ["i0", "i0", "i1", "i2", "i3"],
        "rater_id": ["r1", "r2", "r1", "r1", "r1"],
        "rating": [1, 0, 1, 0, 1],
    })


@pytest.mark.parametrize(
    "fixture_name", ["ratings_unanimous", "ratings_one_overlap"]
)
def test_an_undefined_alpha_is_not_called_a_threshold_failure(
    fixture_name, request
):
    ratings = request.getfixturevalue(fixture_name)
    f = _one(audit(ratings=ratings, config={"seed": 1}), "agreement")
    assert f.result.alpha != f.result.alpha  # NaN
    assert f.result.n_overlapping_items > 0
    assert f.severity == "warning"
    assert f.title == AGREEMENT_UNDEFINED_TITLE
    assert NO_ALPHA_TO_HOLD in f.detail
    assert f.result.summary() in f.detail
    assert "reproduce less well" not in f.detail
    assert "the cases the graders split on" not in f.detail


def test_a_defined_low_alpha_keeps_the_threshold_title(ratings_poor):
    f = _one(audit(ratings=ratings_poor, config={"seed": 1}), "agreement")
    assert f.result.ci_high < 0.667
    assert f.title == "Rater agreement is below the working threshold"
    assert NO_ALPHA_TO_HOLD not in f.detail


def test_an_undefined_judge_agreement_is_not_called_a_threshold_failure():
    r = audit(judge={"human": ["y"] * 10, "judge": ["y"] * 10},
              config={"seed": 1})
    f = _one(r, "judge")
    assert f.result.agreement != f.result.agreement  # NaN
    assert f.severity == "warning"
    assert f.title == JUDGE_UNDEFINED_TITLE
    assert NO_ALPHA_TO_HOLD in f.detail
    assert f.result.summary() in f.detail
    assert "tracks them less closely" not in f.detail


def test_the_undefined_judge_finding_carries_no_band_sentence():
    """The judge findings carry the judge's summary word for word, and every
    band sentence ends by saying what the lines were set for. An undefined
    alpha has no band sentence, so this finding is the one judge finding
    without those lines. One item remains once the unlabelled one is set
    aside."""
    r = audit(judge={"human": ["a", "b"], "judge": ["b", None]},
              config={"seed": 1})
    f = _one(r, "judge")
    assert f.result.n_items == 1
    assert f.result.agreement != f.result.agreement  # NaN
    assert f.title == JUDGE_UNDEFINED_TITLE
    assert f.detail == (
        "The report holds the judge to 0.667, and this data gives no alpha to "
        "hold against it. Judge and human agreement is undefined (nominal, 1 "
        "item). One item cannot carry a reliability estimate, so there is no "
        "number to report and no interval around it. Label more items and run "
        "this again. Plain accuracy is 0.0%. 1 item was set aside because one "
        "side had no label. Until there is an alpha, the eval has not shown "
        "that the judge tracks the humans. Label more items by hand and run "
        "this again. If every compared label came out the same, check that "
        "the rubric leaves the judge and the humans room to differ."
    )


def test_the_undefined_judge_finding_names_one_label_used_throughout():
    """Every label the same on both sides. The finding carries the judge's
    summary, which said the cause was a rubric with one label in it."""
    r = audit(judge={"human": ["y"] * 10, "judge": ["y"] * 10},
              config={"seed": 1})
    f = _one(r, "judge")
    assert f.result.n_items == 10
    assert f.result.agreement != f.result.agreement  # NaN
    assert f.title == JUDGE_UNDEFINED_TITLE
    assert f.detail == (
        "The report holds the judge to 0.667, and this data gives no alpha to "
        "hold against it. Judge and human agreement is undefined (nominal, 10 "
        "items). Every label that could be compared was identical, so there "
        "is no disagreement to divide by. This comes from both sides using "
        "one label throughout. It is not perfect agreement. Plain accuracy is "
        "100.0%. Until there is an alpha, the eval has not shown that the "
        "judge tracks the humans. Label more items by hand and run this "
        "again. If every compared label came out the same, check that the "
        "rubric leaves the judge and the humans room to differ."
    )


def test_a_defined_low_judge_agreement_keeps_the_threshold_title(judge_poor):
    """This ran on judge_mediocre, whose interval runs from 0.467 to 0.691.
    That interval crosses 0.667, so "below the working threshold" was never
    shown there, and the test pinned the point-estimate reading. It runs on
    a judge whose interval clears below instead. judge_mediocre moved to the
    straddling cases in the next section."""
    f = _one(audit(judge=judge_poor, config={"seed": 3}), "judge")
    assert f.result.ci_high < 0.667
    assert f.title == "Judge-human agreement is below the working threshold"
    assert NO_ALPHA_TO_HOLD not in f.detail


# --------------------------------------------------------------------------
# Position bias with nothing to score is undefined
# --------------------------------------------------------------------------

POSITION_UNDEFINED_TITLE = "Position bias is undefined on this data"
POSITION_UNDEFINED_LEAD = (
    "This asks whether the judge is reading position rather than quality, "
    "and this data gives nothing to measure it on."
)
POSITION_UNDEFINED_ACTION = (
    "Until the judge picks a side on some pairs, the eval has not shown "
    "whether position moves it. If it calls most pairs a tie, check whether "
    "the rubric makes a tie too easy an answer."
)


@pytest.fixture
def comparisons_all_ties():
    """Three pairs judged once, each a tie. Nothing to count."""
    return pd.DataFrame(
        [("p0", "x", "y", None), ("p1", "u", "v", None),
         ("p2", "s", "t", None)],
        columns=["pair_id", "option_a", "option_b", "winner"],
    )


@pytest.fixture
def comparisons_tie_in_every_couple():
    """Two pairs run both ways, each with a tie on one side, and one pair
    judged once with a winner, which the both-orders design sets aside."""
    return pd.DataFrame(
        [("p0", "x", "y", "x"), ("p0", "y", "x", None),
         ("p1", "u", "v", None), ("p1", "v", "u", "u"),
         ("p2", "s", "t", "s")],
        columns=["pair_id", "option_a", "option_b", "winner"],
    )


def test_a_randomised_frame_of_ties_is_undefined(comparisons_all_ties):
    """It was the info finding saying the data cannot show a position
    effect, a verdict on no data."""
    f = _one(audit(comparisons=comparisons_all_ties, config={"seed": 1}),
             "position")
    assert f.result.design == "randomised"
    assert f.severity == "warning"
    assert f.title == POSITION_UNDEFINED_TITLE
    assert f.detail == (
        f"{POSITION_UNDEFINED_LEAD} Each pair was judged once, so this would "
        f"report the position-A win rate. Every judgement was a tie, so there "
        f"is no rate to report and nothing here tests position. "
        f"{POSITION_UNDEFINED_ACTION}"
    )


def test_a_both_orders_frame_with_nothing_scored_is_undefined(
    comparisons_tie_in_every_couple
):
    """It was the same info finding, on a frame where no pair was scored."""
    f = _one(
        audit(comparisons=comparisons_tie_in_every_couple, config={"seed": 1}),
        "position",
    )
    assert f.result.design == "both_orders"
    assert f.severity == "warning"
    assert f.title == POSITION_UNDEFINED_TITLE
    assert f.detail == (
        f"{POSITION_UNDEFINED_LEAD} 2 of 3 pairs were run in both orders, so "
        f"this would report the consistency rate. In every pair run both "
        f"ways, the judge called a tie every time in at least one of the two "
        f"orders, so no pair could be scored and there is no rate to report. "
        f"Nothing here tests position. {POSITION_UNDEFINED_ACTION}"
    )


# --------------------------------------------------------------------------
# Agreement and judge verdicts read the interval
#
# The threshold decision comes from whether the interval on alpha clears the
# line, the rule the margin already follows. Wholly above is a pass, wholly
# below is the threshold warning, and an interval running both sides, or no
# interval at all, is a warning that the data cannot show the grades clear
# the line. The mutations these catch are reading the point estimate and
# reading the wrong end of the interval.
# --------------------------------------------------------------------------

THRESHOLD = 0.667
AGREEMENT_NOT_SHOWN_TITLE = (
    "The data cannot show that rater agreement clears the working threshold"
)
JUDGE_NOT_SHOWN_TITLE = (
    "The data cannot show that the judge clears the working threshold"
)
RUNS_BOTH_SIDES = "runs both sides of it."
NO_INTERVAL_TO_PLACE = "nothing places the estimate against it."


def _three_raters(seed, n, noise):
    """n items, three raters, each missing the truth at a set rate."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        truth = int(rng.integers(0, 2))
        for rater in ("r1", "r2", "r3"):
            value = truth if rng.random() > noise else 1 - truth
            rows.append({"item_id": f"i{i}", "rater_id": rater, "rating": value})
    return pd.DataFrame(rows)


def _judge_against_humans(seed, n, flip):
    """Human labels, and judge labels flipped at a set rate."""
    rng = np.random.default_rng(seed)
    human = rng.integers(0, 2, n)
    judge = human.copy()
    flipped = rng.random(n) < flip
    judge[flipped] = 1 - judge[flipped]
    return {"human": human, "judge": judge}


@pytest.fixture
def ratings_straddling_above():
    """Alpha 0.730, interval 0.466 to 0.933. Called "holds up" before."""
    return _three_raters(1, 20, 0.08)


@pytest.fixture
def ratings_straddling_below():
    """Alpha 0.475, interval 0.147 to 0.737. Called "below" before."""
    return _three_raters(0, 20, 0.12)


@pytest.fixture
def judge_straddling_above():
    """Alpha 0.801, interval 0.601 to 0.951. Called "tracks the humans"."""
    return _judge_against_humans(0, 40, 0.1)


@pytest.fixture
def judge_poor():
    """Alpha 0.405, interval 0.285 to 0.530. Clear below the line."""
    return _judge_against_humans(0, 200, 0.35)


AGREEMENT_STRADDLES = [
    ("ratings_straddling_above", True),
    ("ratings_straddling_below", False),
]
# judge_mediocre is the existing fixture, alpha 0.581 with an interval of
# 0.467 to 0.691. The seed is the one its other tests use.
JUDGE_STRADDLES = [
    ("judge_straddling_above", 1, True),
    ("judge_mediocre", 3, False),
]


@pytest.mark.parametrize("fixture_name, above", AGREEMENT_STRADDLES)
def test_the_agreement_fixtures_straddle_the_threshold(
    fixture_name, above, request
):
    """Guard the guard. The estimate sits on the named side of the line and
    the interval runs over it."""
    ratings = request.getfixturevalue(fixture_name)
    r = _one(audit(ratings=ratings, config={"seed": 1}), "agreement").result
    assert r.ci_low < THRESHOLD < r.ci_high
    assert (r.alpha > THRESHOLD) is above


@pytest.mark.parametrize("fixture_name, seed, above", JUDGE_STRADDLES)
def test_the_judge_fixtures_straddle_the_threshold(
    fixture_name, seed, above, request
):
    judge = request.getfixturevalue(fixture_name)
    r = _one(audit(judge=judge, config={"seed": seed}), "judge").result
    assert r.ci_low < THRESHOLD < r.ci_high
    assert (r.agreement > THRESHOLD) is above


@pytest.mark.parametrize("fixture_name, above", AGREEMENT_STRADDLES)
def test_agreement_whose_interval_straddles_the_line_is_not_shown(
    fixture_name, above, request
):
    ratings = request.getfixturevalue(fixture_name)
    f = _one(audit(ratings=ratings, config={"seed": 1}), "agreement")
    assert f.severity == "warning"
    assert f.title == AGREEMENT_NOT_SHOWN_TITLE
    assert RUNS_BOTH_SIDES in f.detail
    # The module summary says the grades may not fall short, so the action
    # does not say it again.
    assert (
        "The eval has not shown that its grades reproduce at the level this "
        "report holds them to. Grading more items twice narrows the interval."
    ) in f.detail
    assert f.detail.count("That does not mean it falls short of it.") == 1
    assert f.result.summary() in f.detail
    assert "reproduce at or above" not in f.detail
    assert "reproduce less well" not in f.detail


@pytest.mark.parametrize("fixture_name, seed, above", JUDGE_STRADDLES)
def test_a_judge_whose_interval_straddles_the_line_is_not_shown(
    fixture_name, seed, above, request
):
    judge = request.getfixturevalue(fixture_name)
    f = _one(audit(judge=judge, config={"seed": seed}), "judge")
    assert f.severity == "warning"
    assert f.title == JUDGE_NOT_SHOWN_TITLE
    assert RUNS_BOTH_SIDES in f.detail
    # The module summary says the judge may not fall short, so the action
    # does not say it again.
    assert (
        "The eval has not shown that the judge tracks the humans at the level "
        "this report holds it to. Labelling more items by hand narrows the "
        "interval."
    ) in f.detail
    assert f.detail.count("That does not mean it falls short of it.") == 1
    assert f.result.summary() in f.detail
    assert "The judge agrees with the humans at or above" not in f.detail
    assert "tracks them less closely" not in f.detail


def test_agreement_without_an_interval_is_not_shown(ratings_good):
    """n_boot=0 leaves alpha with no interval, so nothing clears the line."""
    f = _one(audit(ratings=ratings_good, config={"seed": 1, "n_boot": 0}),
             "agreement")
    assert not f.result.has_interval
    assert f.result.alpha > THRESHOLD
    assert f.severity == "warning"
    assert f.title == AGREEMENT_NOT_SHOWN_TITLE
    assert NO_INTERVAL_TO_PLACE in f.detail


def test_a_judge_without_an_interval_is_not_shown(judge_good):
    f = _one(audit(judge=judge_good, config={"seed": 1, "n_boot": 0}), "judge")
    assert not f.result.has_interval
    assert f.result.agreement > THRESHOLD
    assert f.severity == "warning"
    assert f.title == JUDGE_NOT_SHOWN_TITLE
    assert NO_INTERVAL_TO_PLACE in f.detail


def test_agreement_whose_interval_clears_the_line_holds_up(ratings_good):
    """Changed in 0.7.0 wave 3b (E2E-12 k). The interval here runs from
    0.706 to 0.916, so it clears the 0.667 floor and not the 0.800 line
    for reliable conclusions. The title used to say "holds up", which the
    summary beside it contradicted. It now names the tentative floor."""
    f = _one(audit(ratings=ratings_good, config={"seed": 1}), "agreement")
    assert f.result.ci_low > THRESHOLD
    assert f.result.ci_low <= 0.800
    assert f.severity == "info"
    assert f.title == (
        "Rater agreement clears the floor for tentative conclusions"
    )


def test_a_judge_whose_interval_clears_the_line_tracks_the_humans(judge_good):
    f = _one(audit(judge=judge_good, config={"seed": 3}), "judge")
    assert f.result.ci_low > THRESHOLD
    assert f.severity == "info"
    assert f.title == "The judge tracks the humans"


# --------------------------------------------------------------------------
# The judge's band sentence says what the lines were set for
#
# Krippendorff's lines were set for human coders. Without a baseline the
# judge's summary now says so after its band sentence and points at
# human_baseline, and it no longer says "The judge is not a stand-in for the
# humans at this level." below 0.667. The audit carries that summary word
# for word, so every judge finding with a band carries the new sentences.
# Rater agreement reads the same lines about human coders, so its findings
# do not.
# --------------------------------------------------------------------------

JUDGE_LINES = (
    "These lines were set for human coders, and how closely a judge has to "
    "agree depends on the decision it is used for. Calling judge_validation "
    "with a human_baseline measures the judge against a second human instead."
)
RETIRED_STAND_IN = "The judge is not a stand-in for the humans at this level."

# (fixture, config, title). Every judge finding that prints a band sentence.
JUDGE_FINDINGS_WITH_A_BAND = [
    ("judge_slice_failure", {"seed": 3},
     "The judge comes apart on one slice of the data"),
    ("judge_poor", {"seed": 3},
     "Judge-human agreement is below the working threshold"),
    ("judge_mediocre", {"seed": 3}, JUDGE_NOT_SHOWN_TITLE),
    ("judge_straddling_above", {"seed": 1}, JUDGE_NOT_SHOWN_TITLE),
    ("judge_good", {"seed": 1, "n_boot": 0}, JUDGE_NOT_SHOWN_TITLE),
    ("judge_good", {"seed": 3}, "The judge tracks the humans"),
]

AGREEMENT_FINDINGS_WITH_A_BAND = [
    ("ratings_good", {"seed": 1}),
    ("ratings_good", {"seed": 1, "n_boot": 0}),
    ("ratings_poor", {"seed": 1}),
    ("ratings_straddling_above", {"seed": 1}),
    ("ratings_straddling_below", {"seed": 1}),
]


@pytest.mark.parametrize(
    "fixture_name, config, title", JUDGE_FINDINGS_WITH_A_BAND,
    ids=[f"{n}-{i}" for i, (n, _, _) in enumerate(JUDGE_FINDINGS_WITH_A_BAND)],
)
def test_every_judge_finding_says_what_the_lines_were_set_for(
    fixture_name, config, title, request
):
    judge = request.getfixturevalue(fixture_name)
    f = _one(audit(judge=judge, config=config), "judge")
    assert f.title == title
    assert f.result.summary() in f.detail
    assert f.detail.count(JUDGE_LINES) == 1
    assert RETIRED_STAND_IN not in f.detail


@pytest.mark.parametrize(
    "fixture_name, config", AGREEMENT_FINDINGS_WITH_A_BAND,
    ids=[f"{n}-{i}" for i, (n, _) in enumerate(AGREEMENT_FINDINGS_WITH_A_BAND)],
)
def test_agreement_findings_do_not_carry_the_judge_lines(
    fixture_name, config, request
):
    ratings = request.getfixturevalue(fixture_name)
    f = _one(audit(ratings=ratings, config=config), "agreement")
    band = f.result.summary()
    assert band in f.detail
    assert "0.667" in band or "0.800" in band
    assert "These lines were set for human coders" not in f.detail
    assert "human_baseline" not in f.detail


def test_the_judge_finding_below_the_threshold_whole(judge_poor):
    f = _one(audit(judge=judge_poor, config={"seed": 3}), "judge")
    assert f.detail == (
        "The judge is standing in for the humans, and it tracks them less "
        "closely than the 0.667 this report is holding it to. Judge and human "
        "agree at alpha 0.405 (95% CI: 0.285 to 0.530, nominal, 200 items). "
        "Plain accuracy is 70.5%. The whole interval sits below 0.667, the "
        "conventional floor for drawing any conclusion from coded data. These "
        "lines were set for human coders, and how closely a judge has to agree "
        "depends on the decision it is used for. Calling judge_validation "
        "with a human_baseline measures the judge against a second human "
        "instead. Say which decision the judge is used for, and set "
        "judge_threshold from it."
    )


def test_the_judge_finding_straddling_the_threshold_whole(judge_mediocre):
    """The summary says a judge's threshold depends on the decision, so the
    action gives the instruction without making the point again."""
    f = _one(audit(judge=judge_mediocre, config={"seed": 3}), "judge")
    assert f.result.ci_low < THRESHOLD < f.result.ci_high
    assert f.detail == (
        "The report holds the judge to 0.667, and the interval on its "
        "agreement with the humans runs both sides of it. Judge and human "
        "agree at alpha 0.581 (95% CI: 0.467 to 0.691, nominal, 200 items). "
        "Plain accuracy is 79.0%. The interval runs both sides of 0.667, the "
        "conventional floor for drawing any conclusion from coded data, so the "
        "data cannot show that the judge's agreement with the humans clears "
        "it. That does not mean it falls short of it. These lines were set for "
        "human coders, and how closely a judge has to agree depends on the "
        "decision it is used for. Calling judge_validation with a "
        "human_baseline measures the judge against a second human instead. "
        "The eval has not shown that the judge tracks the humans at the level "
        "this report holds it to. "
        "Labelling more items by hand narrows the interval. Set "
        "judge_threshold from the decision the judge is used for."
    )


# --------------------------------------------------------------------------
# The report verdict with warnings, and with criticals
#
# "The result stands and the design weakens it" asserted the result holds
# whenever nothing was critical. "The conclusion ... does not hold as stated"
# read a conclusion the data cannot support as one shown to be false. Both
# now say what was and was not found, the way the clean verdict does.
# --------------------------------------------------------------------------

def test_the_warning_verdict_does_not_say_the_result_stands(ratings_poor):
    # 0.7.0 (AUD-C5). ratings_poor sits wholly below the 0.667 floor, so the
    # verdict says the scores do not support firm conclusions, in place of
    # saying nothing found leaves the conclusion unsupported.
    r = audit(ratings=ratings_poor, config={"seed": 1})
    assert r.severity_counts == {"critical": 0, "warning": 1, "info": 0}
    assert _one(r, "agreement").result.ci_high < 0.667
    assert r.summary().startswith(
        "No critical findings. 1 warning and 0 for context. Rater agreement "
        "sits wholly below the conventional floor of 0.667, so the scores "
        "from these raters do not support firm conclusions. Report the "
        "result with what the warning says attached."
    )
    assert "result stands" not in r.summary()


def test_the_warning_verdict_agrees_with_more_than_one_warning(
    ratings_poor, comparisons_biased
):
    r = audit(ratings=ratings_poor, comparisons=comparisons_biased,
              config={"seed": 1})
    assert r.severity_counts["warning"] == 2
    assert (
        "Report the result with what the warnings say attached."
    ) in r.summary()


def test_the_critical_verdict_says_unsupported_rather_than_false(
    undecided_scores
):
    r = audit(scores=undecided_scores, config=STATED_FIVE)
    assert r.severity_counts["critical"] == 2
    assert (
        "On the critical findings this data cannot support the conclusion as "
        "stated. That does not mean the conclusion is wrong."
    ) in r.summary()
    assert "does not hold" not in r.summary()


# --------------------------------------------------------------------------
# The power finding on a null margin reads the margin's interval
# --------------------------------------------------------------------------

POWER_RULED_OUT_TITLE = (
    "The interval on the margin rules out the effect at issue"
)


@pytest.fixture
def null_margin_inside_the_effect():
    """1,200 paired items and a 1.0-point margin, interval -3.0 to +5.0.

    A stated 5.5-point effect lies outside that interval in both directions,
    so the data rules it out. The design reaches 5.7 points at 80% power,
    so the old code called this critical and said no conclusion about an
    effect this size could be drawn in either direction.
    """
    return {"new": _scores(1200, 660, 7), "old": _scores(1200, 648, 8)}


def test_the_null_power_title_does_not_call_the_effect_undetectable(
    undecided_scores
):
    f = _one(audit(scores=undecided_scores, config=STATED_FIVE), "power")
    assert f.severity == "critical"
    assert f.title == NULL_POWER_TITLE
    assert "could not have detected" not in f.title
    assert "says nothing about the systems" not in f.detail


def test_a_null_margin_can_rule_the_effect_out_one_way(undecided_scores):
    """The interval runs from -8.3 to +18.1. A 10-point lead for old is
    outside it and a 10-point lead for new is inside it."""
    r = audit(scores=undecided_scores,
              config={"seed": 1, "effect_of_interest": 0.10})
    margin = _one(r, "compare").result
    assert margin.crosses_zero
    assert -0.10 < margin.ci_low
    assert margin.ci_high > 0.10
    f = _one(r, "power")
    assert f.severity == "critical"
    assert f.title == NULL_POWER_TITLE
    assert (
        "The interval on the margin rules out old ahead by this much, and it "
        "cannot rule out new ahead by this much."
    ) in f.detail
    assert "in either direction" not in f.detail


def test_a_null_margin_that_rules_the_effect_out_is_not_critical(
    null_margin_inside_the_effect
):
    r = audit(scores=null_margin_inside_the_effect,
              config={"seed": 1, "effect_of_interest": 0.055})
    margin = _one(r, "compare").result
    assert margin.crosses_zero
    assert -0.055 < margin.ci_low
    assert margin.ci_high < 0.055
    f = _one(r, "power")
    assert f.result.difference > 0.055
    assert f.severity == "info"
    assert f.title == POWER_RULED_OUT_TITLE
    assert (
        "Power is a design figure, and it has no bearing on a question the "
        "interval already answers. The data rules out a difference this "
        "large in either direction, whatever the design promised."
    ) in f.detail
    assert f.result.summary() in f.detail


def test_power_on_one_system_says_there_is_no_margin_to_read():
    r = audit(scores={"only": _scores(80, 40, 2)},
              config={"seed": 1, "effect_of_interest": 0.05})
    f = _one(r, "power")
    assert f.severity == "critical"
    assert (
        "No margin was measured here, so there is no interval to read against "
        "an effect this size."
    ) in f.detail


# --------------------------------------------------------------------------
# Actions over results short of their threshold
# --------------------------------------------------------------------------

def test_the_position_action_does_not_clear_the_judge(comparisons_clean):
    f = _one(audit(comparisons=comparisons_clean, config={"seed": 1}),
             "position")
    assert f.severity == "info"
    assert (
        "The data has not cleared the judge of position bias. Keep the order "
        "shuffled in the next round"
    ) in f.detail
    assert "Nothing to do here" not in f.detail


def test_the_length_action_does_not_clear_the_judge(length_clean):
    f = _one(audit(judge=length_clean, config={"seed": 1}), "length")
    assert f.severity == "info"
    assert f.detail.endswith(
        "The data has not cleared the judge of rewarding length."
    )
    assert "Nothing to do here" not in f.detail


# --------------------------------------------------------------------------
# The disagreeing length lead needs the preference fit to clear zero
# --------------------------------------------------------------------------

def _gap_shaped_judge(seed):
    """A judge whose taste for the longer answer fades as the gap widens.

    Every parameter is drawn from the seed, so the fixture is the seed.
    """
    rng = np.random.default_rng(seed)
    n = int(rng.choice([200, 300, 400]))
    len_a = rng.normal(800, 220, n)
    len_b = rng.normal(800, 220, n)
    gap = np.abs(len_a - len_b) / 220.0
    a_is_long = len_a > len_b
    top = rng.uniform(0.55, 0.9)
    bottom = rng.uniform(0.35, 0.6)
    p_long = bottom + (top - bottom) / (1 + np.exp(2.0 * (gap - 1.0)))
    judge_long = rng.random(n) < p_long
    if rng.random() < 0.5:
        human = a_is_long.astype(int)
    else:
        human = (~a_is_long).astype(int)
    return {
        "preferences": np.where(a_is_long, judge_long, ~judge_long).astype(int),
        "lengths": np.column_stack([len_a, len_b]),
        "human_preferences": human,
    }


@pytest.fixture
def length_preference_unshown():
    """Preference odds ratio 1.15, interval 0.94 to 1.40, so the preference
    fit does not clear zero. The disagreement fit clears it toward shorter
    answers. The old lead said the judge "picks the longer answer more
    often" off the preference fit's point estimate."""
    return _gap_shaped_judge(8)


def test_the_unshown_preference_fixture_is_what_it_says(
    length_preference_unshown
):
    """Guard the guard."""
    r = length_bias(
        length_preference_unshown["preferences"],
        length_preference_unshown["lengths"],
        human_preferences=length_preference_unshown["human_preferences"],
    )
    assert r.ci_low < 0 < r.ci_high
    assert r.coefficient > 0
    assert r.disagreement_ci_high < 0


def test_the_disagreeing_lead_needs_the_preference_fit_to_clear_zero(
    length_preference_unshown
):
    f = _one(audit(judge=length_preference_unshown, config={"seed": 1}),
             "length")
    assert f.severity == "warning"
    # Changed in 0.7.0 wave 3b (E2E-05). Association title, and the plain
    # lead without "whatever it says".
    assert f.title == (
        "The judge's departures from the humans are associated with shorter "
        "answers"
    )
    assert "Two models run here" not in f.detail
    assert "picks the longer answer more often" not in f.detail
    assert (
        "On the pairs where the judge breaks with the humans, it tends to "
        "break toward the shorter answer. A judge like that can rank the "
        "terser system higher for its brevity alone"
    ) in f.detail


# --------------------------------------------------------------------------
# Power with no stated effect reports the design's reach and stops
#
# With no effect_of_interest the audit used to make the observed margin the
# effect at issue. Power computed on an observed effect is a monotone
# function of the p-value, so on a null margin the finding repeated the
# comparison and added nothing. It now reports what the design could find
# at the configured power, as a warning, and makes no claim about the
# margin. A stated effect keeps every branch it had, pinned in the table
# below, so the two cannot drift into each other.
# --------------------------------------------------------------------------

REACH_TITLE = (
    "No effect of interest was stated, so this reports the eval's reach"
)
REACH_LEAD = (
    "Without a stated effect the audit does not know what size of difference "
    "matters. This reports what the design could find and makes no claim "
    "about the margin it measured."
)
REACH_ACTION = (
    "Set effect_of_interest in the config to the difference the decision "
    "turns on, and this check will say whether the eval could find it."
)

NO_EFFECT_CASES = [
    "undecided_scores",
    "decided_scores",
    "established_underpowered",
    "established_the_other_way",
    "null_margin_inside_the_effect",
]


@pytest.mark.parametrize("fixture_name", NO_EFFECT_CASES)
def test_without_a_stated_effect_power_reports_the_reach_and_stops(
    fixture_name, request
):
    """Null margins, margins that clear zero either way, and a margin whose
    interval sits tight around zero all get the same finding."""
    r = audit(scores=request.getfixturevalue(fixture_name), config={"seed": 1})
    f = _one(r, "power")
    assert isinstance(f.result, PowerResult)
    assert f.severity == "warning"
    assert f.title == REACH_TITLE
    # Re-pinned in 0.7.0 (EA-002). Every fixture here is two
    # equal-length systems with paired left as None, so the action now
    # ends by saying the pairing was inferred from equal length.
    assert f.detail == _detail(
        REACH_LEAD, f.result, REACH_ACTION + " " + PAIRING_DISCLOSURE
    )
    assert "The effect at issue" not in f.detail


def test_without_a_stated_effect_an_eval_with_no_reach_is_a_warning():
    """Twenty items, six discordant pairs. No difference reaches 80% power,
    and with no stated effect that is still a statement about the design."""
    a, b = _paired(6, 0, 8, 20)
    f = _one(audit(scores={"new": a, "old": b}, config={"seed": 1}), "power")
    assert f.result.attainable is False
    assert f.severity == "warning"
    assert f.title == REACH_TITLE


STATED_BRANCHES = [
    ("established_underpowered", 0.05, "info", ESTABLISHED_POWER_TITLE),
    ("established_the_other_way", 0.05, "info", ESTABLISHED_POWER_TITLE),
    ("undecided_scores", 0.50, "info",
     "This eval was large enough for the effect at issue"),
    ("null_margin_inside_the_effect", 0.055, "info", POWER_RULED_OUT_TITLE),
    ("undecided_scores", 0.10, "critical", NULL_POWER_TITLE),
    ("undecided_scores", 0.05, "critical", NULL_POWER_TITLE),
]


@pytest.mark.parametrize(
    "fixture_name, effect, severity, title", STATED_BRANCHES,
    ids=[f"{f}-{e}" for f, e, _, _ in STATED_BRANCHES],
)
def test_a_stated_effect_keeps_every_power_branch(
    fixture_name, effect, severity, title, request
):
    """Pinned so the stated and unstated branches cannot drift. Each row is
    the finding a stated effect gave before the unstated branch changed."""
    r = audit(scores=request.getfixturevalue(fixture_name),
              config={"seed": 1, "effect_of_interest": effect})
    f = _one(r, "power")
    assert f.severity == severity
    assert f.title == title
    # Re-pinned in 0.7.0 (EA-017). Effects print trimmed, the way the power
    # summary prints differences, so 0.05 is "5 points" and 0.055 is
    # "5.5 points".
    assert f.detail.startswith(
        f"The effect at issue is {round(effect * 100, 1):g} points, as "
        f"supplied in the config."
    )
    assert REACH_LEAD not in f.detail


def test_the_docstring_describes_the_power_check_without_a_stated_effect():
    doc = " ".join(audit.__doc__.split())
    assert "When no effect_of_interest is stated" in doc
    assert "makes no claim about the margin" in doc


# --------------------------------------------------------------------------
# Inputs the audit used to misread
# --------------------------------------------------------------------------

def test_missing_scores_are_refused_rather_than_read_as_a_margin():
    """A NaN score gave NaN bounds, and NaN bounds failed the test for
    crossing zero, so the report said the margin cleared zero."""
    with pytest.raises(ValueError, match="finite"):
        audit(scores={"A": [0.2, np.nan, 0.8], "B": [0.1, 0.3, 0.7]})


def test_power_does_not_run_on_unequal_independent_groups():
    """The power arithmetic assumes equal groups. Ten items against 990 was
    read as 500 in each, which claimed 80% power for a 15-point difference
    the design reaches about 13% of the time."""
    r = audit(
        scores={"A": [1] * 5 + [0] * 5, "B": [1] * 500 + [0] * 490},
        config={"seed": 1, "effect_of_interest": 0.15},
    )
    assert "power" in _skipped(r)
    assert not _by_check(r, "power")
    reason = _reason(r, "power")
    assert "10" in reason and "990" in reason
    assert "compare" not in _skipped(r)


def test_power_still_runs_on_equal_independent_groups():
    r = audit(
        scores={"A": [1, 0] * 50, "B": [1, 1, 0, 0] * 25},
        config={"seed": 1, "paired": False, "effect_of_interest": 0.15},
    )
    assert "power" not in _skipped(r)
    assert _one(r, "power").result.n_per_group == 100


def test_identical_binary_results_skip_power_instead_of_crashing():
    """Two systems that agree on every item have no discordant pairs, and
    paired power has nothing to run on. The other checks still report."""
    r = audit(scores={"A": [1, 0] * 50, "B": [1, 0] * 50},
              config={"seed": 1})
    assert "power" in _skipped(r)
    assert "disagree" in _reason(r, "power")
    assert _one(r, "compare").result.difference == 0
    assert len(_by_check(r, "scores")) == 2


def test_position_title_names_the_second_slot_when_that_is_the_bias():
    second = pd.DataFrame([
        {"pair_id": f"p{i}", "option_a": "alpha", "option_b": "beta",
         "winner": "beta"}
        for i in range(100)
    ])
    f = _one(audit(comparisons=second, config={"seed": 1}), "position")
    assert f.result.has_position_effect
    assert "second" in f.title
    assert "first" not in f.title


def test_position_title_names_the_first_slot_when_that_is_the_bias(
    comparisons_biased,
):
    f = _one(audit(comparisons=comparisons_biased, config={"seed": 1}),
             "position")
    assert "first" in f.title
    assert "second" not in f.title


# --------------------------------------------------------------------------
# The same inputs, with every message, reason and title compared whole
#
# The tests above look for words inside the text. A message that named the
# wrong system, a reason that read "100 and 990", or a title that read the
# other way could pass them. These compare the whole text.
# --------------------------------------------------------------------------

UNEQUAL_GROUPS_REASON = (
    "The two groups have 10 and 990 items. The power arithmetic here assumes "
    "equal groups, and splitting the total evenly would overstate what the "
    "smaller group can find. Nothing to report rather than a figure that "
    "does not apply."
)
NOT_PASS_RATES_REASON = (
    "The power arithmetic here is for pass rates and these scores are not "
    "0/1. Nothing to report rather than a figure that does not apply."
)
NO_DISAGREEMENT_REASON = (
    "The two systems never disagree on an item, so there are no discordant "
    "pairs and paired power has nothing to run on. The eval cannot say which "
    "system is better from these items."
)


def test_one_missing_score_names_its_system_and_position():
    with pytest.raises(ValueError) as refused:
        audit(scores={"A": [0.2, np.nan, 0.8], "B": [0.1, 0.3, 0.7]})
    assert str(refused.value) == (
        "scores for A must be finite numbers, got 1 missing or infinite "
        "value, at position 1. Drop or fill that item before computing an "
        "interval"
    )


def test_two_missing_scores_are_counted_from_the_first():
    with pytest.raises(ValueError) as refused:
        audit(scores={"A": [0.2, 0.5, 0.8], "B": [np.nan, 0.3, np.inf]})
    assert str(refused.value) == (
        "scores for B must be finite numbers, got 2 missing or infinite "
        "values, the first at position 0. Drop or fill those items before "
        "computing an interval"
    )


def test_unequal_binary_groups_give_the_unequal_groups_reason():
    r = audit(
        scores={"A": [1] * 5 + [0] * 5, "B": [1] * 500 + [0] * 490},
        config={"seed": 1, "effect_of_interest": 0.15},
    )
    comparison = _one(r, "compare").result
    assert (comparison.paired, comparison.binary) == (False, True)
    assert _reason(r, "power") == UNEQUAL_GROUPS_REASON


def test_unequal_continuous_groups_keep_the_pass_rate_reason():
    """Scores that are not 0/1 get no power check whatever the group sizes,
    and 0.5.0 said so. The check for unequal groups ran first and replaced
    that reason with one about group sizes, which suggests equal groups
    would get a figure."""
    r = audit(
        scores={
            "A": np.linspace(0.0, 0.9, 10),
            "B": np.linspace(0.05, 0.95, 20),
        },
        config={"seed": 1},
    )
    comparison = _one(r, "compare").result
    assert (comparison.paired, comparison.binary) == (False, False)
    assert _reason(r, "power") == NOT_PASS_RATES_REASON


def test_equal_continuous_groups_give_the_pass_rate_reason():
    r = audit(
        scores={
            "A": np.linspace(0.0, 0.9, 10),
            "B": np.linspace(0.05, 0.95, 10),
        },
        config={"seed": 1, "paired": False},
    )
    comparison = _one(r, "compare").result
    assert (comparison.paired, comparison.binary) == (False, False)
    assert _reason(r, "power") == NOT_PASS_RATES_REASON


def test_identical_binary_results_give_the_no_disagreement_reason():
    r = audit(scores={"A": [1, 0] * 50, "B": [1, 0] * 50},
              config={"seed": 1})
    comparison = _one(r, "compare").result
    assert (comparison.paired, comparison.binary) == (True, True)
    assert comparison.n_discordant == 0
    assert _reason(r, "power") == NO_DISAGREEMENT_REASON


def test_the_position_title_reads_second_in_full():
    second = pd.DataFrame([
        {"pair_id": f"p{i}", "option_a": "alpha", "option_b": "beta",
         "winner": "beta"}
        for i in range(100)
    ])
    f = _one(audit(comparisons=second, config={"seed": 1}), "position")
    assert f.result.has_position_effect
    assert f.result.position_a_rate < 0.5
    assert f.title == "The judge favours whichever answer it reads second"


def test_the_position_title_reads_first_in_full(comparisons_biased):
    f = _one(audit(comparisons=comparisons_biased, config={"seed": 1}),
             "position")
    assert f.result.has_position_effect
    assert f.result.position_a_rate > 0.5
    assert f.title == "The judge favours whichever answer it reads first"


# ==========================================================================
# 0.7.0. Audit logic
#
# Each block names the ledger issue it covers. Reference values come from
# scipy or from arithmetic written out here, never from the function under
# test. Number formatting is pinned only where formatting is the point.
# ==========================================================================

SUPPORTS_TITLE = "The headline margin supports the claimed winner"
UNTESTABLE_TITLE = "The headline margin cannot be tested on this data"
BORDERLINE_TITLE = "The headline margin is borderline"
POWER_DEFERS_TITLE = (
    "Power has no bearing on a margin that contradicts the claimed winner"
)
LENGTH_UNCHECKED_TITLE = "The length check could not be made on this data"
# Changed in 0.7.0 wave 3b (E2E-05). The fits measure association, so the
# title says so. This is the preference fit's title. The disagreement fit's
# names the judge's departures from the humans.
LENGTH_LONG_TITLE = "The judge's choices are associated with longer answers"
LENGTH_DEPARTS_LONG_TITLE = (
    "The judge's departures from the humans are associated with longer "
    "answers"
)
LENGTH_NONE_TITLE = "The data cannot show a length effect in the judge's choices"
AGREEMENT_HOLDS_TITLE = "Rater agreement holds up"
AGREEMENT_CLEARS_SET_TITLE = "Rater agreement clears the working threshold"
AGREEMENT_BELOW_TITLE = "Rater agreement is below the working threshold"
JUDGE_CLEARS_SET_TITLE = "The judge clears the working threshold"
JUDGE_BELOW_TITLE = "Judge-human agreement is below the working threshold"
SUPPORT_ACTION = (
    "Report the interval alongside the difference. The end of the interval "
    "nearer zero is the smallest margin this data supports."
)
PAIRING_DISCLOSURE = (
    "The pairing was inferred from equal length. Both systems scored the "
    "same number of items, so item i of one was read as item i of the "
    "other. Equal length does not show that the items match. Set "
    "paired=False in the config if item i of one system is not item i of "
    "the other, or paired=True to confirm the pairing."
)
RELATION_NOTE = (
    "The summary that follows reads the interval against the conventional "
    "lines. The title and severity here read it against the line this report "
    "set."
)
CLEAN_OPENER = "No critical findings and no warnings"
NOT_EVERY_CHECK = "Not every check could give an answer."
UNTESTABLE_ACTION = (
    "Do not report a margin or a direction from this data. Score more items, "
    "or items whose scores vary, and run the audit again."
)
BORDERLINE_ACTION = (
    "Do not report the direction as settled. Score more items until the "
    "interval and the test agree, and quote both until then."
)

WINS = {"new": [0] * 20 + [1] * 80, "old": [0] * 80 + [1] * 20}
LOSES = {"new": [0] * 80 + [1] * 20, "old": [0] * 20 + [1] * 80}


def _reversed(scores):
    return dict(reversed(list(scores.items())))


def _unanswered_sentence(k):
    if k == 1:
        return "1 check had data and could not give an answer. Its finding says why."
    return (
        f"{k} checks had data and could not give an answer. Their findings "
        f"say why."
    )


# --------------------------------------------------------------------------
# EA-001. The four claimed-winner states
# --------------------------------------------------------------------------

@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("winner_first", [True, False])
def test_a_claimed_winner_the_interval_supports(paired, winner_first):
    scores = WINS if winner_first else _reversed(WINS)
    r = audit(scores=scores, config={
        "claim": "new is better than old", "claimed_winner": "new",
        "paired": paired, "effect_of_interest": 0.1, "seed": 0,
    })
    f = _one(r, "compare")
    assert f.result.paired is paired
    if winner_first:
        assert f.result.ci_low > 0
    else:
        assert f.result.ci_high < 0
    first, second = scores
    assert f.severity == "info"
    assert f.title == SUPPORTS_TITLE
    assert f.answered is True
    # Changed in 0.7.0 wave 3b (E2E-12 d). The comparison summary names
    # "System A" or "System B", so the lead says once which is which.
    assert f.detail == (
        f"The claim names new as the winner, and the interval on the margin "
        f"between {first} and {second} puts new ahead. In the summary that "
        f"follows, System A is {first} and System B is {second}. "
        + f.result.summary() + " " + SUPPORT_ACTION
    )
    assert r.summary() == (
        "Claim under audit: new is better than old. No critical findings and "
        "no warnings. The 3 checks that ran did not find a problem in what "
        "they could test. That does not mean the eval is sound. The interval "
        "on the margin puts new ahead, as the claim says. 4 checks could not "
        "run for lack of data. They are listed at the end."
    )


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("winner_first", [True, False])
def test_a_claimed_winner_the_interval_contradicts(paired, winner_first):
    scores = LOSES if winner_first else _reversed(LOSES)
    r = audit(scores=scores, config={
        "claim": "new is better than old", "claimed_winner": "new",
        "paired": paired, "effect_of_interest": 0.1, "seed": 0,
    })
    f = _one(r, "compare")
    assert f.result.paired is paired
    assert f.severity == "critical"
    assert f.title == CONTRADICTS
    first, second = scores
    # Changed in 0.7.0 wave 3b (E2E-12 d). The letters are named once.
    assert f.detail == (
        "The claim names new as the winner, but the interval supports old "
        f"over new. In the summary that follows, System A is {first} and "
        f"System B is {second}. " + f.result.summary() + " Do not report "
        "new as better "
        "than old from this data. Report the opposite direction with its "
        "interval, or revisit the claim and the evaluation design."
    )
    assert "The interval on the margin shows new behind, against the claim." \
        in r.summary()
    assert SUPPORTS_TITLE not in r.to_markdown()


def test_the_power_finding_defers_to_a_contradicted_margin():
    """NEW-14. A contradicted claimed winner sat beside a power finding
    saying "Nothing here weakens the result"."""
    r = audit(scores=LOSES, config={
        "claim": "new is better than old", "claimed_winner": "new",
        "paired": False, "effect_of_interest": 0.1, "seed": 0,
    })
    assert _one(r, "compare").title == CONTRADICTS
    f = _one(r, "power")
    assert f.severity == "info"
    assert f.title == POWER_DEFERS_TITLE
    assert "Nothing here weakens the result" not in f.detail
    assert (
        "Read the compare finding first. It decides this report, and power "
        "cannot overturn it."
    ) in f.detail
    assert f.result.summary() in f.detail


def test_the_power_finding_on_a_supported_winner_keeps_the_established_text():
    r = audit(scores=WINS, config={
        "claimed_winner": "new", "paired": False, "effect_of_interest": 0.1,
        "seed": 0,
    })
    f = _one(r, "power")
    assert f.title == ESTABLISHED_POWER_TITLE
    assert ESTABLISHED_POWER_ACTION in f.detail


@pytest.mark.parametrize("ci_low, title", [
    (0.0, NOT_EXCLUDED), (0.001, SUPPORTS_TITLE), (-0.001, NOT_EXCLUDED),
])
def test_support_starts_only_past_zero(ci_low, title):
    """crosses_zero is inclusive, so an interval ending at zero does not
    support anyone. The p-value is set to agree with the interval, so the
    borderline rule stays out of the way."""
    excludes = ci_low > 0
    comparison = ComparisonResult(
        difference=0.05, ci_low=ci_low, ci_high=0.1,
        p_value=0.01 if excludes else 0.5, n=100, method="score",
        binary=True, paired=False,
    )
    cfg = AuditConfig(claimed_winner="new")
    f = _compare_finding(comparison, dict.fromkeys(["new", "old"]), cfg)
    assert f.title == title
    assert f.severity == ("info" if excludes else "critical")


def test_a_claimed_winner_with_a_zero_difference_is_unresolved():
    r = audit(scores={"new": [1, 0] * 50, "old": [0, 1] * 50}, config={
        "claim": "new is better than old", "claimed_winner": "new",
        "paired": False, "seed": 0,
    })
    f = _one(r, "compare")
    assert f.result.difference == 0
    assert f.severity == "critical"
    assert f.title == NOT_EXCLUDED
    assert "That does not mean the conclusion is wrong." in r.summary()
    assert SUPPORTS_TITLE not in r.to_markdown()


def test_integer_names_match_a_supported_winner():
    r = audit(scores={1: WINS["new"], 2: WINS["old"]}, config={
        "claimed_winner": 1, "paired": False, "seed": 0,
    })
    f = _one(r, "compare")
    assert f.title == SUPPORTS_TITLE
    assert f.detail.startswith(
        "The claim names 1 as the winner, and the interval on the margin "
        "between 1 and 2 puts 1 ahead. "
    )


def test_three_systems_refuse_a_claimed_winner():
    with pytest.raises(ValueError) as refused:
        audit(scores={"a": [0, 1], "b": [1, 0], "c": [1, 1]},
              config={"claimed_winner": "a"})
    assert str(refused.value) == (
        "claimed_winner needs exactly two score systems, got 3"
    )


def test_a_lower_is_better_metric_through_the_documented_transform():
    """Error rates, lower is better. new errs on 10 items in 100 and old
    on 40. The documented transform is 1 minus each 0/1 score."""
    errors = {"new": np.array([1] * 10 + [0] * 90),
              "old": np.array([1] * 40 + [0] * 60)}
    scores = {name: 1 - e for name, e in errors.items()}
    r = audit(scores=scores, config={
        "claim": "new makes fewer errors", "claimed_winner": "new",
        "paired": False, "effect_of_interest": 0.1, "seed": 0,
    })
    f = _one(r, "compare")
    assert f.result.difference == pytest.approx(0.3)
    assert f.title == SUPPORTS_TITLE
    assert isinstance(_one(r, "power").result, PowerResult)
    flipped = audit(scores=errors, config={
        "claimed_winner": "new", "paired": False, "seed": 0,
    })
    assert _one(flipped, "compare").title == CONTRADICTS


def test_a_claimed_winner_the_data_cannot_test():
    r = audit(scores={"new": [0.9], "old": [0.1]}, config={
        "claim": "new is better than old", "claimed_winner": "new",
    })
    f = _one(r, "compare")
    assert f.severity == "critical"
    assert f.title == UNTESTABLE_TITLE
    assert f.answered is False
    assert f.result is None
    assert f.detail.startswith(
        "This is the margin between new and old, and this data gives it no "
        "interval. The claim names new as the winner, and that claim cannot "
        "be checked here. "
    )
    # Changed in 0.7.0 wave 3b (E2E-10). The refusal quoted above ends with
    # its own fix, so the action points back at it instead of repeating
    # "Score more items". The refusal names the systems.
    assert "new and old must hold at least 6 paired items" in f.detail
    assert f.detail.endswith(
        "Do not report a margin or a direction from this data. Make the "
        "change the message above asks for and run the audit again. "
        + PAIRING_DISCLOSURE
    )
    summary = r.summary()
    assert "The claim that new is better cannot be checked on this data." \
        in summary
    assert CLEAN_OPENER not in summary


@pytest.mark.parametrize("winner", ["new", "old"])
def test_a_borderline_margin_never_supports_or_contradicts(winner):
    a, b = _paired(39, 23, 60, 200)
    r = audit(scores={"new": a, "old": b}, config={
        "claim": f"{winner} is better", "claimed_winner": winner,
        "paired": True, "seed": 0,
    })
    f = _one(r, "compare")
    assert f.result.ci_low > 0
    # Changed in 0.7.0 wave 3b (E2E-01). A borderline
    # margin under a claimed winner is critical, as one whose interval
    # includes zero is, and the title says which way it points.
    assert f.severity == "critical"
    side = "toward" if winner == "new" else "away from"
    assert f.title == (
        BORDERLINE_TOWARD_TITLE if winner == "new" else BORDERLINE_AWAY_TITLE
    )
    assert f"The interval points {side} {winner}, the claimed winner." \
        in f.detail
    assert (
        f"The headline margin is borderline and points {side} {winner}, so "
        f"its direction is not settled."
    ) in r.summary()


# --------------------------------------------------------------------------
# EA-015. The interval and the method's own test disagree about zero
# --------------------------------------------------------------------------

def _mcnemar_p(b, c):
    """McNemar's p-value as evalaudit documents it, from scipy."""
    if b + c < 25:
        return scipy_stats.binomtest(b, b + c, 0.5).pvalue
    statistic = (abs(b - c) - 1) ** 2 / (b + c)
    return scipy_stats.chi2.sf(statistic, 1)


@pytest.mark.parametrize("b, c, n, p_expected", [
    (39, 23, 200, 0.057), (4, 0, 20, 0.125),
], ids=["n200-b39-c23", "n20-b4-c0"])
def test_a_borderline_margin_is_a_warning(b, c, n, p_expected):
    a, other = _paired(b, c, 0, n)
    assert round(_mcnemar_p(b, c), 3) == p_expected
    for direction in (True, False):
        r = audit(scores={"new": a, "old": other}, config={
            "seed": 0, "paired": True, "claims_direction": direction,
        })
        f = _one(r, "compare")
        assert f.result.ci_low > 0
        assert f.result.p_value == pytest.approx(_mcnemar_p(b, c))
        assert f.result.p_value >= 1 - f.result.confidence
        # Changed in 0.7.0 wave 3b (E2E-01). Critical
        # when a direction is claimed, a warning when it is not, the same
        # split as an interval that includes zero.
        assert f.severity == ("critical" if direction else "warning")
        assert f.title == BORDERLINE_TITLE
        # Changed in 0.7.0 wave 6. The summary below ends by saying the test
        # does not reject beside an interval that excludes zero, so the lead
        # points to that ending instead of saying it first.
        assert f.detail.startswith(
            "This is the margin between new and old. Its interval is Tango's "
            "score interval and its test is McNemar's test, two procedures "
            "that can disagree near zero. The summary that follows ends with "
            "the test's result and what it means for the direction. "
        )
        assert f.result.summary() in f.detail
        assert f.detail.endswith(BORDERLINE_ACTION)
        assert "clears zero" not in f.title


def test_a_margin_whose_test_agrees_is_not_borderline(decided_scores):
    f = _one(audit(scores=decided_scores, config={"seed": 1}), "compare")
    assert f.result.p_value < 0.05
    assert f.title == "The headline margin clears zero"


def test_the_borderline_rule_catches_the_reverse_direction():
    """A test that rejects beside an interval that includes zero. McNemar
    never does this, the bootstrap and Wilcoxon can."""
    comparison = ComparisonResult(
        difference=0.05, ci_low=-0.001, ci_high=0.1, p_value=0.04, n=100,
        method="bootstrap", binary=False, paired=True,
    )
    f = _compare_finding(comparison, dict.fromkeys(["new", "old"]),
                         AuditConfig(paired=True))
    # Changed in 0.7.0 wave 3b (E2E-01). The default
    # config claims a direction, so a borderline margin is critical.
    assert f.severity == "critical"
    assert f.title == BORDERLINE_TITLE
    # Changed in 0.7.0 wave 6. The summary in the detail ends by saying the
    # test rejects beside an interval that includes zero, so the lead no
    # longer says it first.
    assert f.detail.startswith(
        "This is the margin between new and old. Its interval is the "
        "percentile bootstrap interval and its test is the bootstrap p-value "
        "read from the same resamples, two procedures that can disagree near "
        "zero."
    )
    assert (
        "The bootstrap test on the same resamples gives p=0.0400, which "
        "rejects a difference of zero at the 5% level."
    ) in f.detail
    no_claim = _compare_finding(
        comparison, dict.fromkeys(["new", "old"]),
        AuditConfig(paired=True, claims_direction=False),
    )
    assert no_claim.severity == "warning"


# --------------------------------------------------------------------------
# EA-002. A pairing read off equal length is disclosed
# --------------------------------------------------------------------------

def test_equal_length_independent_data_is_read_as_paired_and_says_so():
    rng = np.random.default_rng(3)
    scores = {"new": rng.integers(0, 2, 150), "old": rng.integers(0, 2, 150)}
    r = audit(scores=scores, config={"seed": 1, "effect_of_interest": 0.1})
    assert r.pairing_inferred is True
    assert _one(r, "compare").result.paired is True
    for check in ("compare", "power"):
        assert PAIRING_DISCLOSURE in _one(r, check).detail
    assert r.config.paired is None


@pytest.mark.parametrize("paired", [True, False])
def test_a_stated_pairing_is_not_disclosed_as_inferred(paired):
    rng = np.random.default_rng(3)
    scores = {"new": rng.integers(0, 2, 150), "old": rng.integers(0, 2, 150)}
    r = audit(scores=scores, config={
        "seed": 1, "effect_of_interest": 0.1, "paired": paired,
    })
    assert r.pairing_inferred is False
    assert _one(r, "compare").result.paired is paired
    for check in ("compare", "power"):
        assert "inferred from equal length" not in _one(r, check).detail


def test_unequal_lengths_are_not_disclosed_as_paired():
    r = audit(scores={"new": _scores(120, 66, 7), "old": _scores(90, 40, 8)},
              config={"seed": 1})
    assert r.pairing_inferred is False
    assert _one(r, "compare").result.paired is False
    assert "inferred from equal length" not in _one(r, "compare").detail


def test_paired_true_with_unequal_lengths_is_refused():
    with pytest.raises(ValueError) as refused:
        audit(scores={"new": [1, 0, 1], "old": [1, 0]},
              config={"paired": True})
    assert str(refused.value) == (
        "a paired comparison needs the same number of items from both "
        "systems, got 3 and 2. Set paired=False in the config if the two "
        "were run on different items"
    )


def _margin(report):
    m = _one(report, "compare").result
    return (m.difference, m.ci_low, m.ci_high, m.p_value, m.n_discordant)


def test_permuting_both_systems_together_leaves_the_paired_result():
    a, b = _paired(30, 12, 50, 160)
    order = np.random.default_rng(9).permutation(160)
    before = audit(scores={"new": a, "old": b}, config={"paired": True})
    after = audit(scores={"new": a[order], "old": b[order]},
                  config={"paired": True})
    assert _margin(before) == _margin(after)


def test_reordering_one_system_moves_only_the_paired_result():
    a, b = _paired(30, 12, 50, 160)
    shuffled = b[np.random.default_rng(9).permutation(160)]
    paired = [audit(scores={"new": a, "old": x}, config={"paired": True})
              for x in (b, shuffled)]
    independent = [audit(scores={"new": a, "old": x},
                         config={"paired": False}) for x in (b, shuffled)]
    assert _margin(paired[0]) != _margin(paired[1])
    assert _margin(independent[0]) == _margin(independent[1])


# --------------------------------------------------------------------------
# EA-004. Thresholds follow the configuration, and say how they relate to
# the conventional lines
#
# The rule. The interval on alpha decides. Wholly above the line passes,
# wholly below is the below-threshold warning, and an interval that touches
# or crosses the line has not cleared it either way.
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def ratings_alpha_036():
    """Alpha 0.366, interval 0.321 to 0.410 at seed 1. The case from the
    ledger, where a 0.3 threshold read as info beside "Fix the rubric"."""
    return _three_raters(2, 800, 0.2)


def test_the_low_threshold_fixture_is_what_it_says(ratings_alpha_036):
    f = _one(audit(ratings=ratings_alpha_036, config={"seed": 1}),
             "agreement")
    assert 0.30 < f.result.ci_low < f.result.alpha < f.result.ci_high < 0.667
    assert "Fix the rubric" in f.result.summary()


def test_a_threshold_below_the_convention_names_itself(ratings_alpha_036):
    r = audit(ratings=ratings_alpha_036,
              config={"seed": 1, "agreement_threshold": 0.3})
    f = _one(r, "agreement")
    assert f.severity == "info"
    assert f.title == AGREEMENT_CLEARS_SET_TITLE
    assert "Fix the rubric" in f.detail
    assert "Nothing to do here" not in f.detail
    assert RELATION_NOTE in f.detail
    assert "below the conventional floor of 0.667" in f.detail
    assert f.detail.index(RELATION_NOTE) < f.detail.index(f.result.summary())
    assert r.severity_counts == {"critical": 0, "warning": 0, "info": 1}


def test_the_default_threshold_carries_no_relation_note(ratings_alpha_036):
    f = _one(audit(ratings=ratings_alpha_036, config={"seed": 1}),
             "agreement")
    assert f.severity == "warning"
    assert f.title == AGREEMENT_BELOW_TITLE
    assert RELATION_NOTE not in f.detail


def test_a_threshold_above_the_convention_names_itself(ratings_good):
    f = _one(audit(ratings=ratings_good,
                   config={"seed": 1, "agreement_threshold": 0.95}),
             "agreement")
    assert f.result.ci_high < 0.95
    assert f.severity == "warning"
    assert f.title == AGREEMENT_BELOW_TITLE
    assert RELATION_NOTE in f.detail
    assert "above the conventional line of 0.800" in f.detail


def test_a_pass_above_the_convention_keeps_nothing_to_do(ratings_good):
    f = _one(audit(ratings=ratings_good,
                   config={"seed": 1, "agreement_threshold": 0.7}),
             "agreement")
    assert f.result.ci_low > 0.7
    assert f.severity == "info"
    assert f.title == AGREEMENT_CLEARS_SET_TITLE
    assert "between the conventional floor of 0.667 and the conventional " \
        "line of 0.800" in f.detail
    assert "Fix the rubric" not in f.detail


def _agreement_at(ratings, threshold):
    return _one(audit(ratings=ratings, config={
        "seed": 1, "agreement_threshold": threshold}), "agreement")


@pytest.mark.parametrize("end, step, title", [
    ("ci_low", 0, AGREEMENT_NOT_SHOWN_TITLE),
    ("ci_low", -1, AGREEMENT_CLEARS_SET_TITLE),
    ("ci_low", 1, AGREEMENT_NOT_SHOWN_TITLE),
    ("ci_high", 0, AGREEMENT_NOT_SHOWN_TITLE),
    ("ci_high", 1, AGREEMENT_BELOW_TITLE),
    ("ci_high", -1, AGREEMENT_NOT_SHOWN_TITLE),
])
def test_a_threshold_at_an_interval_end(ratings_alpha_036, end, step, title):
    """The threshold sits on an end of the interval, or one float either
    side. Touching the line is not clearing it."""
    base = _one(audit(ratings=ratings_alpha_036, config={"seed": 1}),
                "agreement").result
    at = getattr(base, end)
    threshold = at if step == 0 else float(
        np.nextafter(at, np.inf if step > 0 else -np.inf)
    )
    f = _agreement_at(ratings_alpha_036, threshold)
    assert getattr(f.result, end) == at
    assert f.title == title
    assert f.severity == ("info" if title == AGREEMENT_CLEARS_SET_TITLE
                          else "warning")


def test_a_judge_threshold_below_the_convention_names_itself(judge_poor):
    f = _one(audit(judge=judge_poor,
                   config={"seed": 3, "judge_threshold": 0.25}), "judge")
    assert f.result.ci_low > 0.25
    assert f.severity == "info"
    assert f.title == JUDGE_CLEARS_SET_TITLE
    assert RELATION_NOTE in f.detail
    assert "below the conventional floor of 0.667" in f.detail
    assert "Nothing to do here" not in f.detail


def test_the_two_thresholds_are_separate(judge_poor, ratings_alpha_036):
    r = audit(judge=judge_poor, ratings=ratings_alpha_036,
              config={"seed": 3, "judge_threshold": 0.25})
    assert _one(r, "judge").severity == "info"
    assert _one(r, "agreement").severity == "warning"
    assert RELATION_NOTE not in _one(r, "agreement").detail


def test_no_threshold_state_leaks_between_audits(ratings_alpha_036):
    from evalaudit import _types
    audit(ratings=ratings_alpha_036,
          config={"seed": 1, "agreement_threshold": 0.3})
    assert _types._ALPHA_FLOOR == 0.667
    assert AuditConfig().agreement_threshold == 0.667
    f = _one(audit(ratings=ratings_alpha_036, config={"seed": 1}),
             "agreement")
    assert f.title == AGREEMENT_BELOW_TITLE


@pytest.mark.parametrize("field", ["agreement_threshold", "judge_threshold"])
@pytest.mark.parametrize("value", [
    float("nan"), float("inf"), -float("inf"), "0.7", True, 1.5, None,
])
def test_a_bad_threshold_is_refused_up_front(field, value):
    with pytest.raises(ValueError) as refused:
        audit(scores={"a": [1, 0, 1]}, config={field: value})
    assert str(refused.value).startswith(
        f"{field} must be a finite number no greater than 1, got {value!r}."
    )


# --------------------------------------------------------------------------
# EA-005 and AUDIT 11. The length check reads the fit status
# --------------------------------------------------------------------------

def _always_longer(seed=0, n=100):
    """The historical case. The judge always picks the longer answer."""
    rng = np.random.default_rng(seed)
    len_a = rng.integers(100, 1000, n)
    len_b = rng.integers(100, 1000, n)
    len_b = np.where(len_b == len_a, len_b + 1, len_b)
    return {"preferences": (len_a > len_b).astype(int),
            "lengths": np.column_stack([len_a, len_b])}


def test_a_judge_that_always_picks_the_longer_answer_is_flagged():
    judge = _always_longer()
    assert length_bias(judge["preferences"], judge["lengths"]).separated
    r = audit(judge=judge, config={"seed": 1})
    f = _one(r, "length")
    assert f.severity == "warning"
    assert f.title == LENGTH_LONG_TITLE
    assert f.decided_by == "preference_fit"
    assert f.answered is True
    assert f.result.separation_direction == 1
    assert f.result.summary() in f.detail
    assert LENGTH_NONE_TITLE not in f.title


def test_the_always_longer_judge_with_random_humans_reads_the_disagreement():
    judge = _always_longer()
    judge["human_preferences"] = (
        np.random.default_rng(5).random(100) < 0.5
    ).astype(int)
    f = _one(audit(judge=judge, config={"seed": 1}), "length")
    assert f.result.disagreement_separated
    assert f.decided_by == "disagreement_fit"
    assert f.severity == "warning"
    # Changed in 0.7.0 wave 3b (E2E-05). The title names the deciding fit.
    assert f.title == LENGTH_DEPARTS_LONG_TITLE


@pytest.fixture
def length_preference_up_disagreement_flat():
    """AUDIT 11. Humans pick the longer answer more often, the judge follows
    the humans and breaks with them at random on 15% of pairs. The
    preference fit is clearly positive and the disagreement fit is flat."""
    rng = np.random.default_rng(3)
    n = 400
    len_a = rng.normal(800, 200, n)
    len_b = rng.normal(800, 200, n)
    gap = (len_a - len_b) / 200
    human = (rng.random(n) < 1 / (1 + np.exp(-2 * gap))).astype(int)
    judge = human.copy()
    flip = rng.random(n) < 0.15
    judge[flip] = 1 - judge[flip]
    return {"preferences": judge, "lengths": np.column_stack([len_a, len_b]),
            "human_preferences": human}


def test_the_disagreement_fit_decides_when_it_was_made(
    length_preference_up_disagreement_flat
):
    f = _one(audit(judge=length_preference_up_disagreement_flat,
                   config={"seed": 1}), "length")
    assert f.result.ci_low > 0
    assert f.result.disagreement_ci_low < 0 < f.result.disagreement_ci_high
    assert f.decided_by == "disagreement_fit"
    assert f.severity == "info"
    # 0.7.0 (AUD-C9). The disagreement fit decided, and the preference fit
    # clears zero, so the title speaks of departures from the humans. "No
    # length effect in the judge's choices" sat beside an odds ratio clear
    # of 1.
    assert f.title == (
        "The data cannot show that the judge departs from the humans on "
        "length"
    )


def test_too_few_pairs_could_not_be_checked():
    r = audit(judge={"preferences": [1, 0],
                     "lengths": np.array([[100, 200], [300, 100]])},
              config={"seed": 1})
    f = _one(r, "length")
    assert f.result.status == "too_few_pairs"
    assert f.severity == "warning"
    assert f.title == LENGTH_UNCHECKED_TITLE
    assert f.answered is False
    # Changed in 0.7.0 wave 3b (E2E-12 j). No fit was made, so no fit
    # decided the finding.
    assert f.decided_by is None
    assert CLEAN_OPENER not in r.summary()
    assert _unanswered_sentence(1) in r.summary()


def test_no_length_variation_could_not_be_checked():
    f = _one(audit(judge={"preferences": [1, 0, 1, 0, 1, 1],
                          "lengths": np.array([[200, 100]] * 6)},
                   config={"seed": 1}), "length")
    assert f.result.status == "no_predictor_variation"
    assert f.title == LENGTH_UNCHECKED_TITLE
    assert f.answered is False


def test_a_missing_disagreement_fit_is_said_out_loud():
    """Humans given, the judge never breaks with them, so the disagreement
    fit has nothing to model.

    Changed in 0.7.0 wave 3b (E2E-05). The preference fit used to decide
    and flag the judge as pulled by length. The judge's choices here are
    the humans' choices, so that fit measures the humans' own length
    association. The finding now says the check on the judge's own could
    not be made, as a warning with no deciding fit.
    """
    rng = np.random.default_rng(4)
    n = 300
    len_a = rng.normal(800, 200, n)
    len_b = rng.normal(800, 200, n)
    human = (rng.random(n) < 1 / (1 + np.exp(-2 * (len_a - len_b) / 200))
             ).astype(int)
    f = _one(audit(judge={"preferences": human, "human_preferences": human,
                          "lengths": np.column_stack([len_a, len_b])},
                   config={"seed": 1}), "length")
    assert f.result.disagreement_status == "no_outcome_variation"
    assert f.result.ci_low > 0
    assert f.decided_by is None
    assert f.severity == "warning"
    assert f.answered is False
    assert f.title == NEVER_DISAGREES_TITLE
    assert f.detail.startswith(
        "The judge matched the humans on all 300 pairs, so whatever "
        "association its choices have with length is the humans' own. The "
        "check on a length association of the judge's own reads the pairs "
        "where it breaks with the humans, and there are none."
    )


def test_the_never_disagreeing_clean_judge_also_says_so(length_clean):
    """Changed in 0.7.0 wave 3b (E2E-05). Info with the preference fit
    deciding read as the judge cleared. It is now the same warning as any
    judge that never broke with the humans."""
    judge = dict(length_clean)
    judge["human_preferences"] = judge["preferences"]
    f = _one(audit(judge=judge, config={"seed": 1}), "length")
    assert f.severity == "warning"
    assert f.decided_by is None
    assert (
        "The check on a length association of the judge's own reads the "
        "pairs where it breaks with the humans, and there are none."
    ) in f.detail


# --------------------------------------------------------------------------
# EA-006. Data too thin for an interval
# --------------------------------------------------------------------------

def test_one_item_per_system_is_reported_rather_than_raised():
    r = audit(scores={"a": [0.9], "b": [0.1]})
    for name in ("a", "b"):
        f = [g for g in _by_check(r, "scores") if name in g.title][0]
        assert f.severity == "warning"
        assert f.title == f"The score for {name} has no interval"
        assert f.answered is False
        assert f.detail.startswith(
            f"The headline number for {name} has no interval on this data. "
            f"scores must hold at least 2 items"
        )
    compare = _one(r, "compare")
    assert compare.severity == "critical"
    assert compare.title == UNTESTABLE_TITLE
    assert compare.answered is False
    assert all("clears zero" not in f.title for f in r.findings)
    assert CLEAN_OPENER not in r.summary()
    assert _unanswered_sentence(2) in r.summary()


def test_an_untestable_margin_with_no_direction_claimed_is_a_warning():
    r = audit(scores={"a": [0.9], "b": [0.1]},
              config={"claims_direction": False})
    assert _one(r, "compare").severity == "warning"
    assert _one(r, "compare").title == UNTESTABLE_TITLE


def test_one_binary_item_per_system_does_not_crash_power():
    r = audit(scores={"a": [1], "b": [0]}, config={"effect_of_interest": 0.1})
    assert "power" in _skipped(r)
    skip = [s for s in r.not_run if s.check == "power"][0]
    assert skip.had_data is True
    assert skip.reason.startswith("The eval scored 1 paired item")
    assert r.summary().endswith(
        "4 checks could not run for lack of data and 1 check had data it "
        "could not use. They are listed at the end."
    )


def test_identical_constant_scores_are_reported():
    r = audit(scores={"a": [0.5] * 10, "b": [0.5] * 10})
    assert [f.severity for f in _by_check(r, "scores")] == ["warning"] * 2
    assert "all 0.5" in _by_check(r, "scores")[0].detail
    assert _one(r, "compare").title == UNTESTABLE_TITLE
    assert "a - b must vary across items" in _one(r, "compare").detail


def test_identical_paired_differences_are_reported():
    a = np.array([0.5, 0.75, 1.0, 0.25, 0.625])
    r = audit(scores={"a": a, "b": a - 0.125})
    assert [f.severity for f in _by_check(r, "scores")] == ["info"] * 2
    f = _one(r, "compare")
    assert f.title == UNTESTABLE_TITLE
    assert f.answered is False


def test_two_items_per_system_get_an_interval():
    """Changed in 0.7.0 wave 5. Two paired items got the interval from the
    smaller difference to the larger, which with no difference at all
    cleared zero on half of simulated samples. A paired interval now needs
    6 items that differ at 95%, so the margin is untestable here."""
    r = audit(scores={"a": [0.9, 0.8], "b": [0.1, 0.2]}, config={"seed": 0})
    f = _one(r, "compare")
    assert f.title == UNTESTABLE_TITLE
    assert f.answered is False
    assert "must differ on at least 6 items" in f.detail
    six = audit(scores={"a": [0.9, 0.8, 0.7, 0.95, 0.85, 0.75],
                        "b": [0.1, 0.2, 0.3, 0.15, 0.25, 0.35]},
                config={"seed": 0})
    f = _one(six, "compare")
    assert f.result.has_interval
    assert f.answered is True


# --------------------------------------------------------------------------
# EA-030 and NEW-13. The verdict never reads clean over an unanswered check
# --------------------------------------------------------------------------

def test_scenario_w_every_check_ran_and_answered(clean_inputs):
    r = audit(**clean_inputs)
    assert all(f.answered for f in r.findings)
    assert r.unanswered == ()
    # Changed in 0.7.0 wave 3b (E2E-04). The pairing here is
    # inferred from equal length, and the summary now says so.
    assert r.summary().endswith(
        CLEAN_VERDICT_SEVEN + " " + PAIRING_SUMMARY + " Every check ran."
    )


def test_a_report_of_info_only_reads_clean(ratings_good):
    r = audit(ratings=ratings_good, config={"seed": 1})
    assert r.summary().startswith(CLEAN_OPENER)
    assert r.unanswered == ()


def test_a_mixed_report_counts_every_severity(undecided_scores, ratings_poor,
                                              comparisons_clean):
    r = audit(scores=undecided_scores, ratings=ratings_poor,
              comparisons=comparisons_clean, config=STATED_FIVE)
    assert r.severity_counts == {"critical": 2, "warning": 1, "info": 3}
    assert r.summary().startswith(
        "2 critical findings, 1 warning and 3 for context."
    )
    assert r.unanswered == ()


def test_an_undefined_alpha_is_not_read_as_clean(ratings_unanimous):
    r = audit(ratings=ratings_unanimous, config={"seed": 1})
    f = _one(r, "agreement")
    assert f.title == AGREEMENT_UNDEFINED_TITLE
    assert f.answered is False
    assert r.unanswered == ("agreement",)
    assert CLEAN_OPENER not in r.summary()
    assert _unanswered_sentence(1) in r.summary()


def test_an_undefined_judge_agreement_is_not_read_as_clean():
    r = audit(judge={"human": [1] * 40, "judge": [1] * 40},
              config={"seed": 1})
    f = _one(r, "judge")
    assert f.title == JUDGE_UNDEFINED_TITLE
    assert f.answered is False
    assert _unanswered_sentence(1) in r.summary()


def test_a_position_check_with_nothing_scored_is_unanswered(
    comparisons_all_ties
):
    r = audit(comparisons=comparisons_all_ties, config={"seed": 1})
    assert _one(r, "position").answered is False
    assert r.unanswered == ("position",)


def test_a_power_check_with_data_it_cannot_use_has_its_own_wording():
    """NEW-13. Continuous scores, a stated effect and a margin clear of
    zero. Power had data and no figure applies. That used to be counted as
    a check that could not run for lack of data, under a clean verdict."""
    r = audit(scores={"a": np.linspace(0.5, 0.9, 40),
                      "b": np.linspace(0.1, 0.5, 40)},
              config={"seed": 1, "paired": False,
                      "effect_of_interest": 0.1})
    assert _one(r, "compare").answered is True
    skip = [s for s in r.not_run if s.check == "power"][0]
    assert skip.had_data is True
    assert r.unanswered == ("power",)
    summary = r.summary()
    assert CLEAN_OPENER not in summary
    assert summary.startswith(NOT_EVERY_CHECK)
    assert summary.endswith(
        "4 checks could not run for lack of data and 1 check had data it "
        "could not use. They are listed at the end."
    )


def test_checks_with_no_data_keep_the_lack_of_data_wording(ratings_good):
    r = audit(ratings=ratings_good, config={"seed": 1})
    assert all(not s.had_data for s in r.not_run)
    assert r.summary().endswith(
        "6 checks could not run for lack of data. They are listed at the end."
    )


def test_three_systems_have_data_the_comparison_cannot_use():
    scores = {"a": _scores(60, 30, 1), "b": _scores(60, 33, 2),
              "c": _scores(60, 36, 3)}
    r = audit(scores=scores, config={"seed": 1})
    compare = [s for s in r.not_run if s.check == "compare"][0]
    assert compare.had_data is True
    assert r.unanswered == ("compare", "power")
    assert r.summary() == (
        "Not every check could give an answer. The one check that ran did "
        "not find a problem in what it could test. That does not mean the "
        "eval is sound. 4 checks could not run for lack of data and 2 checks "
        "had data they could not use. They are listed at the end."
    )


@pytest.mark.parametrize("given, missing", [
    ("human", "judge"), ("judge", "human"),
])
def test_half_a_judge_validation_names_the_missing_half(given, missing,
                                                        judge_good):
    r = audit(judge={given: judge_good[given]}, config={"seed": 1})
    reason = _reason(r, "judge")
    assert reason.startswith(
        f"The judge mapping has {given} labels and no {missing} labels."
    )


def test_a_contradicted_winner_is_never_clean():
    r = audit(scores=LOSES, config={
        "claimed_winner": "new", "paired": False, "effect_of_interest": 0.1,
        "seed": 0,
    })
    assert r.severity_counts["critical"] == 1
    assert CLEAN_OPENER not in r.summary()


# --------------------------------------------------------------------------
# EA-007, EA-008, EA-014, NEW-02. Score inputs are refused by system name
# --------------------------------------------------------------------------

@pytest.mark.parametrize("values, start", [
    ([1, pd.NA, 0], "scores for a must be finite numbers, got 1 missing"),
    (["1", "0", "1"],
     "scores for a must be numbers, got the string '1' at position 0."),
    ([[1, 0], [1, 1]], "scores for a must be one-dimensional"),
    (pd.DataFrame({"x": [1, 0]}), "scores for a must be one-dimensional"),
    ([1, object(), 0], "scores for a must be numbers"),
    ([1, None, 0], "scores for a must be finite numbers"),
    ([1, float("inf"), 0], "scores for a must be finite numbers"),
    ([], "scores for a must not be empty"),
])
def test_bad_scores_are_refused_with_the_system_name(values, start):
    with pytest.raises(ValueError) as refused:
        audit(scores={"a": values, "b": [1, 0, 1]})
    assert str(refused.value).startswith(start)


def test_booleans_are_still_scores():
    r = audit(scores={"a": [True, False, True, True],
                      "b": [False, False, True, False]}, config={"seed": 1})
    assert _by_check(r, "scores")[0].result.binary is True
    assert _by_check(r, "scores")[0].result.estimate == 0.75


def test_names_that_collide_as_text_are_refused():
    with pytest.raises(ValueError) as refused:
        audit(scores={1: [1, 0, 1, 1], "1": [0, 0, 1, 0]})
    assert str(refused.value) == (
        "system names must stay distinct when read as text, got 1 and '1', "
        "which both read as '1'. Rename one of them"
    )


# --------------------------------------------------------------------------
# EA-013. A measurement level for the judge labels
# --------------------------------------------------------------------------

@pytest.fixture
def ordinal_ratings_and_text_labels():
    rng = np.random.default_rng(8)
    rows = []
    for i in range(60):
        truth = int(rng.integers(1, 6))
        for rater in ("r1", "r2"):
            noise = int(rng.integers(-1, 2)) if rng.random() < 0.3 else 0
            rows.append({"item_id": i, "rater_id": rater,
                         "rating": int(np.clip(truth + noise, 1, 5))})
    human = rng.choice(["good", "bad"], 80)
    judge = np.where(rng.random(80) < 0.1,
                     np.where(human == "good", "bad", "good"), human)
    return pd.DataFrame(rows), {"human": list(human), "judge": list(judge)}


def test_ordinal_ratings_beside_nominal_judge_labels(
    ordinal_ratings_and_text_labels
):
    ratings, judge = ordinal_ratings_and_text_labels
    r = audit(ratings=ratings, judge=judge, config={
        "seed": 1, "level": "ordinal", "judge_level": "nominal",
    })
    assert _one(r, "agreement").result.level == "ordinal"
    assert _one(r, "judge").result.level == "nominal"


def test_judge_level_defaults_to_level(judge_good):
    r = audit(judge=judge_good, config={"seed": 3, "level": "ordinal"})
    assert r.config.judge_level is None
    assert _one(r, "judge").result.level == "ordinal"


def test_an_unknown_judge_level_is_refused():
    with pytest.raises(ValueError) as refused:
        audit(scores={"a": [1, 0, 1]}, config={"judge_level": "ratio"})
    assert str(refused.value).startswith(
        "judge_level must be None or one of ['interval', 'nominal', "
        "'ordinal'], got 'ratio'."
    )


def test_an_ordinal_judge_level_with_text_labels_names_the_labels(
    ordinal_ratings_and_text_labels
):
    _, judge = ordinal_ratings_and_text_labels
    with pytest.raises(ValueError) as refused:
        audit(judge=judge, config={"judge_level": "ordinal"})
    message = str(refused.value)
    assert message.startswith(
        "human labels must be numbers at judge_level='ordinal', got the "
        "string"
    )
    assert "judge_level='nominal'" in message


# --------------------------------------------------------------------------
# EA-017. Power quotes the size the stated effect needs
# --------------------------------------------------------------------------

def _connor_pairs(effect, rate, alpha=0.05, power=0.8):
    """Connor's paired size, written out from the published formula."""
    z = scipy_stats.norm.ppf(1 - alpha / 2)
    z_beta = scipy_stats.norm.ppf(power)
    root = z * math.sqrt(rate) + z_beta * math.sqrt(rate - effect ** 2)
    return math.ceil(root ** 2 / effect ** 2)


def _two_proportion_items(effect, baseline, alpha=0.05, power=0.8):
    """The pooled two-proportion size, both groups, written out."""
    z = scipy_stats.norm.ppf(1 - alpha / 2)
    z_beta = scipy_stats.norm.ppf(power)
    second = baseline + effect
    pooled = (baseline + second) / 2
    root = (z * math.sqrt(2 * pooled * (1 - pooled))
            + z_beta * math.sqrt(baseline * (1 - baseline)
                                 + second * (1 - second)))
    return 2 * math.ceil(root ** 2 / effect ** 2)


def _needs(n, unit):
    return f"you would have needed roughly {n:,} {unit}"


def test_the_ledger_case_quotes_the_stated_effect(undecided_scores):
    a, b = undecided_scores["new"], undecided_scores["old"]
    rate = float(np.mean(a != b))
    assert _connor_pairs(0.08, rate) == 673
    f = _one(audit(scores=undecided_scores,
                   config={"seed": 1, "effect_of_interest": 0.08}), "power")
    assert f.severity == "critical"
    assert _needs(673, "comparisons") in f.detail
    assert "5-point" not in f.detail
    assert "1,725" not in f.detail
    assert f.result.n_for_reference == 673


@pytest.mark.parametrize("effect, alpha, power", [
    (0.03, 0.05, 0.8), (0.08, 0.05, 0.8), (0.2, 0.05, 0.8),
    (0.08, 0.01, 0.9),
])
def test_paired_sizes_follow_the_stated_effect(effect, alpha, power):
    """One system, explicit discordance."""
    r = audit(scores={"only": _scores(60, 30, 2)}, config={
        "seed": 1, "effect_of_interest": effect, "alpha": alpha,
        "power": power, "confidence": 1 - alpha, "discordance_rate": 0.4,
    })
    f = _one(r, "power")
    n = _connor_pairs(effect, 0.4, alpha, power)
    assert f.result.n_for_reference == n
    if f.severity == "critical":
        assert f"{n:,}" in f.detail


def test_the_default_discordance_is_used_and_said():
    r = audit(scores={"only": _scores(60, 30, 2)},
              config={"seed": 1, "effect_of_interest": 0.1})
    f = _one(r, "power")
    assert f.result.discordance_assumed is True
    assert f.result.n_for_reference == _connor_pairs(0.1, 0.3)
    assert f"{_connor_pairs(0.1, 0.3):,}" in f.detail


@pytest.mark.parametrize("effect", [0.05, 0.15])
def test_independent_sizes_follow_the_stated_effect(effect):
    scores = {"A": [1, 0] * 50, "B": [1, 1, 0, 0] * 25}
    f = _one(audit(scores=scores, config={
        "seed": 1, "paired": False, "effect_of_interest": effect,
    }), "power")
    assert f.result.n_for_reference == _two_proportion_items(effect, 0.5)
    assert _needs(_two_proportion_items(effect, 0.5), "items") in f.detail


def test_an_effect_past_the_discordance_rate_is_out_of_reach():
    r = audit(scores={"only": _scores(60, 30, 2)}, config={
        "seed": 1, "effect_of_interest": 0.5, "discordance_rate": 0.3,
    })
    f = _one(r, "power")
    assert f.severity == "warning"
    assert f.title == "The effect at issue is out of reach for this design"
    assert f.result.n_for_reference is None
    assert (
        "An effect of 50 points is out of reach for this design. A paired "
        "difference cannot exceed the discordance rate"
    ) in f.detail


def test_effect_sizes_in_points_print_one_way(undecided_scores):
    f = _one(audit(scores=undecided_scores,
                   config={"seed": 1, "effect_of_interest": 0.05}), "power")
    assert f.detail.startswith(
        "The effect at issue is 5 points, as supplied in the config."
    )
    assert "5.0 points" not in f.detail


def test_without_an_effect_the_reference_price_stays(undecided_scores):
    f = _one(audit(scores=undecided_scores, config={"seed": 1}), "power")
    assert f.result.reference_difference == 0.05
    assert "5-point" in f.detail


# --------------------------------------------------------------------------
# NEW-03. The config is checked before any check runs
# --------------------------------------------------------------------------

@pytest.mark.parametrize("config, start", [
    ({"power": 0.04, "alpha": 0.05},
     "power must exceed alpha, got power=0.04 and alpha=0.05."),
    ({"power": 0.05, "alpha": 0.05},
     "power must exceed alpha, got power=0.05 and alpha=0.05."),
    ({"discordance_rate": float("inf")},
     "discordance_rate must be a finite number above 0 and at most 1, got "
     "inf."),
    ({"discordance_rate": 0.0},
     "discordance_rate must be a finite number above 0 and at most 1, got "
     "0.0."),
    ({"discordance_rate": 1.2},
     "discordance_rate must be a finite number above 0 and at most 1, got "
     "1.2."),
    ({"effect_of_interest": float("nan")},
     "effect_of_interest must be a finite number above 0 and at most 1, "
     "got nan."),
    ({"effect_of_interest": 1.5},
     "effect_of_interest must be a finite number above 0 and at most 1, "
     "got 1.5."),
    ({"n_boot": -1}, "n_boot must be 0 for no interval"),
    ({"n_boot": 2.5}, "n_boot must be a whole number, got 2.5"),
    ({"n_boot": True}, "n_boot must be a whole number, got True"),
    ({"level": "ratio"}, "level must be one of"),
    # The shared check every module runs reads confidence since wave 7, and
    # its range message ends at the value.
    ({"confidence": float("nan")},
     "confidence must be in (0, 1), got nan"),
    ({"power": 1.0}, "power must be in (0, 1), got 1.0. 0.8 is the usual"),
    ({"alpha": 0.0}, "alpha must be in (0, 1), got 0.0. 0.05 is the usual"),
    ({"paired": "yes"}, "paired must be None, True or False, got 'yes'."),
    ({"paired": False, "discordance_rate": 0.3},
     "discordance_rate applies to paired designs only"),
])
def test_a_bad_config_is_refused_before_any_check(config, start):
    """Continuous scores, so the power check would never have run and the
    old code let these through."""
    with pytest.raises(ValueError) as refused:
        audit(scores={"a": [0.2, 0.4, 0.9], "b": [0.1, 0.5, 0.7]},
              config=config)
    assert str(refused.value).startswith(start)


def test_effect_of_interest_of_one_is_allowed():
    r = audit(scores={"a": [0.2, 0.4, 0.9], "b": [0.1, 0.5, 0.7]},
              config={"effect_of_interest": 1.0, "seed": 1})
    assert r.config.effect_of_interest == 1.0


# --------------------------------------------------------------------------
# EA-016, AUDIT 14b, AUDIT 14c, EA-029
# --------------------------------------------------------------------------

def test_mismatched_confidence_and_alpha_are_said(undecided_scores):
    f = _one(audit(scores=undecided_scores, config={
        "seed": 1, "confidence": 0.9, "alpha": 0.05,
    }), "power")
    assert (
        "The interval on the margin and the power figure are at different "
        "levels."
    ) in f.detail


def test_matched_confidence_and_alpha_say_nothing(undecided_scores):
    f = _one(audit(scores=undecided_scores, config={
        "seed": 1, "confidence": 0.9, "alpha": 0.1,
    }), "power")
    assert "different levels" not in f.detail


def test_confidence_reaches_position_and_length(comparisons_biased,
                                                length_biased):
    r = audit(comparisons=comparisons_biased, judge=length_biased,
              config={"seed": 1, "confidence": 0.9})
    assert _one(r, "position").result.confidence == 0.9
    assert _one(r, "length").result.confidence == 0.9


def test_a_bradley_terry_frame_is_pointed_at_bradley_terry():
    frame = pd.DataFrame({
        "item_id": ["q1", "q1", "q2"], "model_a": ["x", "y", "x"],
        "model_b": ["y", "z", "z"], "winner": ["x", "z", "x"],
    })
    with pytest.raises(ValueError) as refused:
        audit(comparisons=frame)
    assert str(refused.value) == (
        "comparisons must be the position-bias frame, with pair_id, "
        "option_a, option_b and winner columns, got columns item_id, "
        "model_a, model_b and winner. That is the frame bradley_terry takes. "
        "audit reads comparisons only for position bias, where option_a is "
        "the answer shown first. For a leaderboard from these judgements, "
        "call bradley_terry on the frame directly"
    )


def test_audit_does_not_write_to_its_inputs(ratings_good, judge_good,
                                            comparisons_biased,
                                            length_biased):
    scores = {"new": np.array(_scores(120, 66, 7), dtype=float),
              "old": pd.Series(_scores(120, 60, 8))}
    judge = {**{k: np.array(v) for k, v in judge_good.items()},
             **length_biased}
    inputs = dict(scores=scores, ratings=ratings_good,
                  comparisons=comparisons_biased, judge=judge)
    before = copy.deepcopy(inputs)
    audit(**inputs, config={"seed": 1})
    np.testing.assert_array_equal(scores["new"], before["scores"]["new"])
    pd.testing.assert_series_equal(scores["old"], before["scores"]["old"])
    pd.testing.assert_frame_equal(ratings_good, before["ratings"])
    pd.testing.assert_frame_equal(comparisons_biased, before["comparisons"])
    for key, value in judge.items():
        np.testing.assert_array_equal(value, before["judge"][key])
    assert list(judge) == list(before["judge"])


def test_docstrings_state_the_rules():
    doc = " ".join(audit.__doc__.split())
    for phrase in (
        "supports the claimed winner", "contradicts the claimed winner",
        "cannot be tested on this data", "borderline",
        "inferred from equal length", "Touching the line is not clearing it",
        "could not give an answer",
    ):
        assert phrase in doc, phrase
    config_doc = " ".join(AuditConfig.__doc__.split())
    for phrase in ("judge_level", "inferred from equal length",
                   "Touching the line is not clearing it"):
        assert phrase in config_doc, phrase


# --------------------------------------------------------------------------
# Wave 3 item 1. The article before a figure in audit's own sentences.
# --------------------------------------------------------------------------

def test_the_level_note_reads_an_8_percent_significance_level(
        undecided_scores):
    """alpha=0.08 read "at a 8% significance level"."""
    f = _one(audit(scores=undecided_scores, config={
        "seed": 1, "alpha": 0.08, "confidence": 0.95,
    }), "power")
    assert "the power is for a test at an 8% significance level" in f.detail
    assert "a 8%" not in f.detail


def test_an_effect_out_of_reach_on_an_80_percent_baseline():
    """An independent effect that would push the other rate past 100% as a
    rise. A drop of 25 points from 80% fits, so it is sized as a drop and is
    not out of reach."""
    scores = {"A": [1] * 80 + [0] * 20, "B": [1, 0, 1, 1, 1] * 20}
    f = _one(audit(scores=scores, config={
        "seed": 1, "paired": False, "effect_of_interest": 0.25,
    }), "power")
    assert (
        "On an 80% baseline a rise of 25 points would put the other pass "
        "rate above 100%, so the effect is sized as a drop."
    ) in f.detail
    assert "out of reach" not in f.detail
    assert "a 80%" not in f.detail


# --------------------------------------------------------------------------
# Wave 3 item 2. audit's own figures never print on a line they are not on.
#
# A configured threshold is read against 0.667 and 0.800 in the note, and
# against 0 and 1 as the ends of the scale. Each printed threshold has to
# sit on the same side of each of those lines as the value, print on one
# only when the value is on it, and stay within a unit of its own last
# digit of the value. The check reads the printed figure with Decimal and
# the value as the float it is, so nothing here comes from the formatter.
# --------------------------------------------------------------------------

from decimal import Decimal  # noqa: E402

_THRESHOLD_LINES = (0.0, 0.667, 0.8, 1.0)
_THRESHOLD_FIGURE = re.compile(
    r"(?:holds the (?:grades|judge) to|less (?:well|closely) than the|"
    r"at or above the|sets the line at|This clears the) "
    r"(-?\d+(?:\.\d+)?)"
)


def _threshold_figures(finding) -> list:
    """Every threshold figure in audit's own sentences of a finding."""
    own = finding.detail
    if finding.result is not None:
        own = own.replace(finding.result.summary(), " ")
    return _THRESHOLD_FIGURE.findall(own)


def _side(a, b) -> int:
    return (a > b) - (a < b)


def _check_shown(figure: str, value: float) -> None:
    shown = Decimal(figure)
    places = -shown.as_tuple().exponent
    assert abs(shown - Decimal(value)) <= Decimal(1).scaleb(-places), (
        figure, value)
    for line in _THRESHOLD_LINES:
        assert _side(shown, Decimal(repr(line))) == _side(value, line), (
            figure, value, line)


@pytest.mark.parametrize("threshold", [
    0.6668, 0.66604, 0.6672, 0.66696, 0.79996, 0.80004, 0.7996, 0.99996,
    0.0004, -0.0004, 0.3, 0.7, 0.95,
])
def test_a_set_agreement_threshold_prints_on_its_own_side_of_each_line(
        ratings_alpha_036, threshold):
    """0.6668 printed as "the line at 0.667, below the conventional floor
    of 0.667"."""
    f = _agreement_at(ratings_alpha_036, threshold)
    figures = _threshold_figures(f)
    assert len(figures) >= 2, f.detail
    for figure in figures:
        _check_shown(figure, threshold)


@pytest.mark.parametrize("threshold", [0.6668, 0.79996, 0.0004, 0.99996])
def test_a_set_judge_threshold_prints_on_its_own_side_of_each_line(
        judge_poor, threshold):
    f = _one(audit(judge=judge_poor, config={
        "seed": 3, "judge_threshold": threshold}), "judge")
    figures = _threshold_figures(f)
    assert len(figures) >= 2, f.detail
    for figure in figures:
        _check_shown(figure, threshold)


@pytest.mark.parametrize("threshold", [0.6668, 0.0004])
def test_a_threshold_held_against_no_alpha_prints_on_its_own_side(threshold):
    """The undefined-alpha branch prints the threshold too."""
    ratings = pd.DataFrame({
        "item_id": [f"i{i}" for i in range(10) for _ in range(2)],
        "rater_id": ["r1", "r2"] * 10,
        "rating": [1] * 20,
    })
    f = _agreement_at(ratings, threshold)
    assert f.title == AGREEMENT_UNDEFINED_TITLE
    figures = _threshold_figures(f)
    assert figures, f.detail
    for figure in figures:
        _check_shown(figure, threshold)


def _bound_beside(result, end: str, step: int) -> float:
    """A threshold one float to one side of an interval end."""
    at = getattr(result, end)
    return float(np.nextafter(at, np.inf if step > 0 else -np.inf))


@pytest.mark.parametrize("end, step, words, side", [
    ("ci_low", 1, "The lower end of the interval is", "below"),
    ("ci_high", -1, "The upper end of the interval is", "above"),
])
def test_an_interval_end_that_prints_as_a_set_threshold_is_named(
        ratings_alpha_036, end, step, words, side):
    """The module summary prints its bounds against the conventional lines
    only. A bound one float from a threshold set in the config prints as
    that threshold there, so the finding says which side it is on."""
    base = _one(audit(ratings=ratings_alpha_036, config={"seed": 1}),
                "agreement").result
    threshold = _bound_beside(base, end, step)
    bound = getattr(base, end)
    assert f"{bound:.3f}" == f"{threshold:.3f}"
    f = _agreement_at(ratings_alpha_036, threshold)
    assert getattr(f.result, end) == bound
    assert words in f.detail
    sentence = f.detail[f.detail.index(words):]
    figure = re.match(rf"{words} (-?\d+\.\d+)", sentence).group(1)
    assert _side(Decimal(figure), Decimal(repr(threshold))) == (
        _side(bound, threshold))
    assert f"just {side} the line" in sentence
    # The sentence sits in audit's own words, ahead of the summary.
    assert f.detail.index(words) < f.detail.index(f.result.summary())


def test_an_interval_end_three_places_from_a_set_threshold_is_named(
        judge_poor):
    """The judge finding names an end that rounds onto its threshold."""
    base = _one(audit(judge=judge_poor, config={"seed": 3}), "judge").result
    threshold = round(base.ci_high, 3)
    assert threshold != base.ci_high
    f = _one(audit(judge=judge_poor, config={
        "seed": 3, "judge_threshold": threshold}), "judge")
    assert "The upper end of the interval is" in f.detail


def test_no_end_is_named_when_the_threshold_is_a_conventional_line(
        ratings_alpha_036, judge_poor):
    """At 0.667 and 0.800 the summary already prints its bounds against the
    threshold, so there is nothing to add."""
    for threshold in (0.667, 0.8):
        f = _agreement_at(ratings_alpha_036, threshold)
        assert "end of the interval is" not in f.detail
        f = _one(audit(judge=judge_poor, config={
            "seed": 3, "judge_threshold": threshold}), "judge")
        assert "end of the interval is" not in f.detail


def test_a_tiny_effect_of_interest_is_not_zero_points(undecided_scores):
    """effect_of_interest=0.0004 printed as "0.0 points"."""
    f = _one(audit(scores=undecided_scores, config={
        "seed": 1, "effect_of_interest": 0.0004}), "power")
    assert "The effect at issue is 0.04 points" in f.detail
    assert "0.0 points" not in f.detail
    assert not re.search(r"(?<![\d.])0 points", f.detail)


def test_a_power_just_short_of_one_is_not_printed_as_100_percent(
        undecided_scores):
    """The critical title printed cfg.power with :g."""
    f = _one(audit(scores=undecided_scores, config={
        "seed": 1, "effect_of_interest": 0.05, "power": 0.9999996,
    }), "power")
    assert f.severity == "critical"
    assert "100%" not in f.title
    assert f.title == (
        "This eval had under 99.99996% power for the effect at issue"
    )


# --------------------------------------------------------------------------
# Wave 3 item 3. The verdict and the coverage sentence agree.
#
# A report with no findings and nothing in not_run read "No check could
# run, so this report has tested nothing. Every check ran." audit never
# builds one, since every check lands in one list or the other. A report
# built by hand can.
# --------------------------------------------------------------------------

def test_an_empty_report_does_not_say_every_check_ran():
    r = AuditReport(findings=(), not_run=(), config=AuditConfig())
    text = r.summary()
    assert "Every check ran" not in text
    assert "No check could run" not in text
    assert text == (
        "This report holds no findings and lists no check that could not "
        "run, so it has tested nothing."
    )


def test_an_empty_report_with_a_claim_reads_the_same_way():
    r = AuditReport(findings=(), not_run=(),
                    config=AuditConfig(claim="new beats old"))
    assert r.summary() == (
        "Claim under audit: new beats old. This report holds no findings and "
        "lists no check that could not run, so it has tested nothing."
    )


def test_a_report_where_no_check_ran_counts_what_did_not():
    r = audit(judge={"slices": ["a", "b"]}, config={"seed": 1})
    text = r.summary()
    assert text.startswith(
        "No check could run, so this report has tested nothing."
    )
    assert "Every check ran" not in text
    assert f"{len(r.not_run)} checks could not run" in text


def test_a_report_with_findings_and_nothing_skipped_still_says_so(
        undecided_scores):
    r = audit(scores=undecided_scores, config={"seed": 1})
    hand = AuditReport(findings=r.findings, not_run=(), config=r.config)
    assert hand.summary().endswith(" Every check ran.")
    assert "tested nothing" not in hand.summary()


# --------------------------------------------------------------------------
# Wave 3 item 5. A pass on an interval with no width says so.
#
# Perfect agreement gives a 1.000 to 1.000 interval, which clears any line
# below 1. The finding stayed a pass at info severity, and its detail
# carried the module's disclosure. Since wave 3b an interval with no width
# is no pass. It is a warning that could not give an answer, and the
# detail still carries the disclosure. The action never says there is nothing to do.
# --------------------------------------------------------------------------

_PERFECT_LABELS = [1, 2, 3, 1, 2, 3, 1, 2, 3, 2, 3, 1]


def _perfect_ratings():
    labels = _PERFECT_LABELS
    return pd.DataFrame({
        "item_id": np.repeat(np.arange(len(labels)), 2),
        "rater_id": ["a", "b"] * len(labels),
        "rating": np.repeat(labels, 2),
    })


def _cp_bound_twelve():
    """The exact 95% Clopper-Pearson upper bound for no events in 12."""
    return scipy_stats.beta.ppf(0.975, 1, 12)


def test_a_perfect_agreement_pass_carries_the_no_width_disclosure():
    """Changed in 0.7.0 wave 3b (E2E-02). A perfect record
    stayed a pass at info severity with a disclosure. An interval with no
    width is now a warning that could not give an answer, with the exact
    bound on the share of items that could still disagree. Since wave 7 a
    perfect record passes when its lower bound on alpha clears the line.
    Here that bound is 0.682, so the line is set at 0.7 to keep the
    warning this test reads."""
    r = audit(ratings=_perfect_ratings(),
              config={"seed": 1, "agreement_threshold": 0.7})
    f = _one(r, "agreement")
    assert f.severity == "warning"
    assert f.answered is False
    assert f.title == (
        "Rater agreement is perfect on 12 items, and its interval has no "
        "width"
    )
    assert (f.result.ci_low, f.result.ci_high) == (1.0, 1.0)
    assert (
        "Every resample gave alpha 1.000, so the interval has no width and "
        "does not measure sampling error. A perfect record on 12 items "
        "graded more than once is still consistent with some disagreement"
    ) in f.detail
    assert (
        f"The exact 95% Clopper-Pearson upper bound on the share of items "
        f"with any disagreement is {_cp_bound_twelve() * 100:.1f}%"
    ) in f.detail
    assert "Nothing to do here" not in f.detail
    assert "This pass rests on" not in f.detail


def test_a_perfect_judge_pass_carries_the_no_width_disclosure():
    """Changed in 0.7.0 wave 3b (E2E-02). As above, for the
    judge, with the line at 0.7 for the same reason."""
    labels = _PERFECT_LABELS
    r = audit(judge={"human": labels, "judge": labels},
              config={"seed": 1, "judge_threshold": 0.7})
    f = _one(r, "judge")
    assert f.severity == "warning"
    assert f.answered is False
    assert f.title == (
        "Judge-human agreement is perfect on 12 items, and its interval has "
        "no width"
    )
    assert (f.result.ci_low, f.result.ci_high) == (1.0, 1.0)
    assert (
        "Every resample gave alpha 1.000, so the interval has no width and "
        "does not measure sampling error. A perfect record on 12 items is "
        "still consistent with some disagreement"
    ) in f.detail
    assert (
        f"The exact 95% Clopper-Pearson upper bound on the share of items "
        f"with any disagreement is {_cp_bound_twelve() * 100:.1f}%"
    ) in f.detail
    assert "Nothing to do here" not in f.detail
    assert "This pass rests on" not in f.detail


def test_a_pass_on_an_interval_with_width_keeps_its_action(ratings_good):
    """Guard. An ordinary pass still says there is nothing to do."""
    r = audit(ratings=ratings_good, config={"seed": 1})
    f = _one(r, "agreement")
    if f.severity == "info" and f.result.ci_low < f.result.ci_high:
        assert "Nothing to do here." in f.detail
        assert "no width" not in f.detail


# ==========================================================================
# 0.7.0 wave 3b. The end-to-end findings (wave3-E2E.md) on audit
#
# Each block names the E2E finding and the ledger policy it follows. The
# data come from the reproduction in the finding. Reference values come from
# scipy or from arithmetic written out here.
# ==========================================================================

UNSUPPORTED_ANYWAY = "did not find a problem that leaves the conclusion"
BORDERLINE_TOWARD_TITLE = (
    "The headline margin is borderline and points toward the claimed winner"
)
BORDERLINE_AWAY_TITLE = (
    "The headline margin is borderline and points away from the claimed "
    "winner"
)
BORDERLINE_SENTENCE = (
    "The headline margin is borderline, so its direction is not settled."
)
_RANK = {"critical": 2, "warning": 1, "info": 0}


def _t_data(first_only, second_only):
    """The E2E-01 data. 200 paired 0/1 items, 70 where both pass."""
    return _paired(first_only, second_only, 70, 200)


# --------------------------------------------------------------------------
# E2E-01. A borderline margin under a direction claim is critical
# --------------------------------------------------------------------------

def test_the_e2e01_data_sit_where_the_finding_says():
    """Guard the guard. 24, 23 and then 40 against 39 discordant pairs give
    an interval across zero, a borderline margin and a settled one."""
    rows = []
    for first_only, second_only in ((39, 24), (39, 23), (40, 23)):
        a, b = _t_data(first_only, second_only)
        r = audit(scores={"a": a, "b": b}, config={"paired": True, "seed": 0})
        c = _one(r, "compare").result
        rows.append((c.crosses_zero, c.p_value < 0.05,
                     round(_mcnemar_p(first_only, second_only), 4)))
    assert rows == [(True, False, 0.0778), (False, False, 0.0568),
                    (False, True, 0.0438)]


@pytest.mark.parametrize("config, expected", [
    ({"claimed_winner": "b"}, ["critical", "critical", "critical"]),
    ({"claimed_winner": "a"}, ["critical", "critical", "info"]),
    ({}, ["critical", "critical", "info"]),
    ({"claims_direction": False}, ["warning", "warning", "info"]),
], ids=["against-b", "for-a", "direction-claimed", "no-direction"])
def test_borderline_severity_is_monotone_in_the_evidence(config, expected):
    """39 to 24, then 39 to 23, then 40 to 23. Each row is more evidence for
    a than the last, so the severity against b can only rise and the
    severity for a can only fall. 23 gave a milder verdict than 24."""
    severities = []
    for first_only, second_only in ((39, 24), (39, 23), (40, 23)):
        a, b = _t_data(first_only, second_only)
        r = audit(scores={"a": a, "b": b},
                  config={**config, "paired": True, "seed": 0})
        severities.append(_one(r, "compare").severity)
    assert severities == expected
    ranks = [_RANK[s] for s in severities]
    if config.get("claimed_winner") == "b":
        assert ranks == sorted(ranks)
    else:
        assert ranks == sorted(ranks, reverse=True)


def test_a_borderline_margin_against_the_claimed_winner_is_critical():
    """The minimal reproduction from E2E-01."""
    a = [1] * 39 + [0] * 23 + [1] * 70 + [0] * 68
    b = [0] * 39 + [1] * 23 + [1] * 70 + [0] * 68
    r = audit(scores={"a": a, "b": b},
              config={"claim": "b beats a", "claimed_winner": "b",
                      "paired": True, "seed": 0})
    f = _one(r, "compare")
    assert f.result.ci_low > 0
    assert f.severity == "critical"
    assert f.title == BORDERLINE_AWAY_TITLE
    assert "The interval points away from b, the claimed winner." in f.detail
    summary = r.summary()
    assert UNSUPPORTED_ANYWAY not in summary
    assert summary.startswith(
        "Claim under audit: b beats a. 1 critical finding"
    )
    assert (
        "The headline margin is borderline and points away from b, so its "
        "direction is not settled."
    ) in summary


def test_a_borderline_margin_toward_the_claimed_winner_is_critical():
    a, b = _t_data(39, 23)
    r = audit(scores={"a": a, "b": b},
              config={"claimed_winner": "a", "paired": True, "seed": 0})
    f = _one(r, "compare")
    assert f.severity == "critical"
    assert f.title == BORDERLINE_TOWARD_TITLE
    assert "The interval points toward a, the claimed winner." in f.detail
    summary = r.summary()
    assert UNSUPPORTED_ANYWAY not in summary
    assert (
        "The headline margin is borderline and points toward a, so its "
        "direction is not settled."
    ) in summary


def test_a_borderline_margin_with_a_direction_claimed_and_no_winner():
    a, b = _t_data(39, 23)
    r = audit(scores={"a": a, "b": b}, config={"paired": True, "seed": 0})
    f = _one(r, "compare")
    assert f.severity == "critical"
    assert f.title == BORDERLINE_TITLE
    assert UNSUPPORTED_ANYWAY not in r.summary()
    assert BORDERLINE_SENTENCE in r.summary()


def test_a_borderline_margin_with_no_direction_claimed_is_a_warning():
    """No direction is claimed, so the margin is a warning. The summary
    still never says no problem leaves the conclusion unsupported."""
    a, b = _t_data(39, 23)
    r = audit(scores={"a": a, "b": b},
              config={"claims_direction": False, "paired": True, "seed": 0})
    f = _one(r, "compare")
    assert f.severity == "warning"
    assert f.title == BORDERLINE_TITLE
    summary = r.summary()
    assert UNSUPPORTED_ANYWAY not in summary
    assert summary.startswith("No critical findings. 2 warnings and 2 for "
                              "context. " + BORDERLINE_SENTENCE)
    assert summary.count("borderline") == 1


@pytest.mark.parametrize("difference, winner, title, side", [
    (0.05, "new", BORDERLINE_TOWARD_TITLE, "toward"),
    (0.05, "old", BORDERLINE_AWAY_TITLE, "away from"),
    (-0.05, "new", BORDERLINE_AWAY_TITLE, "away from"),
])
def test_a_test_that_rejects_across_zero_names_the_direction(
        difference, winner, title, side):
    """The reverse case. The test rejects and the interval includes zero,
    so the direction comes from the point estimate the test reads."""
    low, high = (-0.001, 0.1) if difference > 0 else (-0.1, 0.001)
    comparison = ComparisonResult(
        difference=difference, ci_low=low, ci_high=high, p_value=0.04,
        n=100, method="bootstrap", binary=False, paired=True,
    )
    f = _compare_finding(comparison, dict.fromkeys(["new", "old"]),
                         AuditConfig(paired=True, claimed_winner=winner))
    assert f.severity == "critical"
    assert f.title == title
    assert f"The point estimate points {side} {winner}, the claimed winner." \
        in f.detail


def test_the_docstrings_give_the_revised_borderline_rule():
    for doc in (audit.__doc__, AuditConfig.__doc__):
        text = " ".join(doc.split())
        assert "borderline (warning)" not in text
        assert "or when the margin is borderline, which is a warning" \
            not in text
    # The rule itself, in each docstring's own words. The sentences above
    # only say the old rule is gone, so deleting the passage passed.
    assert (
        "a borderline margin is critical when a direction is claimed and a "
        "warning when ``claims_direction`` is False."
    ) in " ".join(audit.__doc__.split())
    assert (
        "It is critical when ``claims_direction`` is True, since the claimed "
        "direction is not settled by every procedure the report shows, and a "
        "warning when it is False."
    ) in " ".join(AuditConfig.__doc__.split())


# --------------------------------------------------------------------------
# E2E-02. A zero-width agreement or judge interval is no pass
# --------------------------------------------------------------------------

def _perfect_five():
    return pd.DataFrame({
        "item_id": [f"i{i}" for i in range(5) for _ in range(2)],
        "rater_id": ["ana", "raj"] * 5,
        "rating": [0, 0, 1, 1, 0, 0, 1, 1, 1, 1],
    })


def _cp_upper_none(n, confidence):
    """The exact Clopper-Pearson upper bound for 0 events in n, two ways."""
    closed = 1 - ((1 - confidence) / 2) ** (1 / n)
    reference = scipy_stats.beta.ppf(1 - (1 - confidence) / 2, 1, n)
    assert closed == pytest.approx(reference, abs=1e-12)
    return closed


def test_perfect_agreement_on_five_items_is_not_a_pass():
    """The minimal reproduction from E2E-02, seeded. About 9% of resamples
    are unanimous and undefined, close to the 10% at which the interval is
    withheld, so an unseeded run would sometimes test the other branch."""
    r = audit(ratings=_perfect_five(), config={"seed": 0})
    f = _one(r, "agreement")
    assert (f.result.ci_low, f.result.ci_high) == (1.0, 1.0)
    assert f.severity == "warning"
    assert f.answered is False
    assert f.title == (
        "Rater agreement is perfect on 5 items, and its interval has no width"
    )
    bound = _cp_upper_none(5, 0.95)
    assert f"{bound * 100:.1f}%" == "52.2%"
    assert (
        "The exact 95% Clopper-Pearson upper bound on the share of items with "
        "any disagreement is 52.2%"
    ) in f.detail
    assert f.result.summary() in f.detail
    assert "Nothing to do here" not in f.detail
    summary = r.summary()
    assert CLEAN_OPENER not in summary
    assert _unanswered_sentence(1) in summary


def test_a_perfect_judge_on_six_items_is_not_a_pass():
    r = audit(judge={"human": ["pass", "fail"] * 3,
                     "judge": ["pass", "fail"] * 3}, config={"seed": 0})
    f = _one(r, "judge")
    assert (f.result.ci_low, f.result.ci_high) == (1.0, 1.0)
    assert f.severity == "warning"
    assert f.answered is False
    assert f.title == (
        "Judge-human agreement is perfect on 6 items, and its interval has "
        "no width"
    )
    bound = _cp_upper_none(6, 0.95)
    assert (
        f"The exact 95% Clopper-Pearson upper bound on the share of items "
        f"with any disagreement is {bound * 100:.1f}%"
    ) in f.detail
    assert CLEAN_OPENER not in r.summary()


def test_the_bound_follows_the_report_confidence():
    """At 90% the bound is read at (1 - 0.9) / 2 in each tail. The lower
    bound on alpha at 90% is 0.749, which clears 0.667, so the lines are
    set at 0.8 to keep the warning that quotes this figure."""
    labels = _PERFECT_LABELS
    r = audit(ratings=_perfect_ratings(), judge={"human": labels,
                                                 "judge": labels},
              config={"confidence": 0.9, "seed": 1,
                      "agreement_threshold": 0.8, "judge_threshold": 0.8})
    bound = _cp_upper_none(12, 0.9)
    for check in ("agreement", "judge"):
        f = _one(r, check)
        assert f.answered is False
        assert (
            f"The exact 90% Clopper-Pearson upper bound on the share of items "
            f"with any disagreement is {bound * 100:.1f}%"
        ) in f.detail


def test_a_constant_interval_below_one_is_not_a_pass(monkeypatch):
    """No real data was found to give a zero-width interval below 1.000, so
    the module result is built by hand. Three of ten items carry some
    disagreement, and the exact bound for 3 events in 10 is scipy's."""
    import importlib

    # The package exports the audit function under the module's name, so
    # the module itself comes from the import system.
    audit_module = importlib.import_module("evalaudit.audit")

    table = pd.DataFrame({
        "item_id": [f"i{i}" for i in range(10)],
        "n_ratings": [2] * 10,
        "disagreement": [0.5] * 3 + [0.0] * 7,
        "vs_chance": [1.0] * 3 + [0.0] * 7,
    })
    built = AgreementResult(
        alpha=0.75, ci_low=0.75, ci_high=0.75, n_items=10, n_raters=2,
        n_overlapping_items=10, level="nominal", item_disagreement=table,
        rater_dropout=pd.DataFrame(), confidence=0.95, n_boot=1000,
        n_boot_usable=1000,
    )
    monkeypatch.setattr(audit_module, "rater_agreement",
                        lambda *args, **kwargs: built)
    f = _one(audit(ratings=_perfect_five()), "agreement")
    assert f.severity == "warning"
    assert f.answered is False
    assert f.title == (
        "Rater agreement is constant across resamples of 10 items, and its "
        "interval has no width"
    )
    bound = scipy_stats.beta.ppf(0.975, 4, 7)
    assert (
        f"The exact 95% Clopper-Pearson upper bound on the share of items with "
        f"any disagreement is {bound * 100:.1f}%"
    ) in f.detail
    assert "3 of the 10 items" in f.detail


# --------------------------------------------------------------------------
# E2E-03. An established margin below the stated effect is a warning
# --------------------------------------------------------------------------

def _scenario_a():
    """The E2E scenario A data. 300 paired items with a shared difficulty."""
    rng = np.random.default_rng(101)
    d = rng.normal(size=300)
    new = (rng.random(300) < 1 / (1 + np.exp(-(1.2 + d)))).astype(int)
    old = (rng.random(300) < 1 / (1 + np.exp(-(0.2 + d)))).astype(int)
    return {"new": new, "old": old}


ESTABLISHED_BELOW_TITLE = (
    "The margin is real and smaller than the effect at issue"
)


def test_an_established_margin_below_the_effect_is_a_warning():
    r = audit(scores=_scenario_a(), config={
        "claimed_winner": "new", "paired": True, "effect_of_interest": 0.30,
        "seed": 0,
    })
    margin = _one(r, "compare").result
    assert 0 < margin.ci_low and margin.ci_high < 0.30
    f = _one(r, "power")
    assert f.severity == "warning"
    assert f.title == ESTABLISHED_BELOW_TITLE
    assert "Nothing here weakens the result" not in f.detail
    assert (
        "The interval on the margin clears zero and stops short of the effect "
        "at issue, so the margin is real and smaller than the effect the "
        "decision turns on."
    ) in f.detail
    assert f.result.summary() in f.detail
    assert CLEAN_OPENER not in r.summary()


def test_an_established_margin_below_the_effect_the_other_way():
    """Old ahead. The interval is read by its size, whatever the sign."""
    data = _scenario_a()
    r = audit(scores={"new": data["old"], "old": data["new"]}, config={
        "paired": True, "effect_of_interest": 0.30, "seed": 0,
    })
    assert _one(r, "compare").result.ci_high < 0
    f = _one(r, "power")
    assert f.severity == "warning"
    assert f.title == ESTABLISHED_BELOW_TITLE


def test_an_interval_that_contains_the_effect_cannot_tell(
        established_underpowered):
    """Interval 1.1% to 9.0% against an effect of 5 points."""
    r = audit(scores=established_underpowered, config=STATED_FIVE)
    f = _one(r, "power")
    assert f.severity == "info"
    assert f.title == ESTABLISHED_POWER_TITLE
    assert (
        "The interval on the margin includes the effect at issue, so it "
        "cannot tell whether the margin reaches it."
    ) in f.detail


def test_an_interval_wholly_above_the_effect_says_so():
    r = audit(scores=_scenario_a(), config={
        "claimed_winner": "new", "paired": True, "effect_of_interest": 0.05,
        "seed": 0,
    })
    f = _one(r, "power")
    assert f.severity == "info"
    assert f.title == ESTABLISHED_POWER_TITLE
    assert (
        "The whole interval on the margin sits above the effect at issue, so "
        "the margin reaches it."
    ) in f.detail


def test_an_effect_the_interval_ends_on_is_contained():
    """Touching the effect is not falling short of it."""
    from evalaudit.audit import _effect_reach
    comparison = ComparisonResult(
        difference=0.1, ci_low=0.05, ci_high=0.2, p_value=0.001, n=200,
        method="mcnemar", binary=True, paired=True,
    )
    assert _effect_reach(comparison, 0.2) == "contains"
    assert _effect_reach(comparison, 0.05) == "contains"
    assert _effect_reach(comparison, 0.2000001) == "below"
    assert _effect_reach(comparison, 0.0499999) == "above"


# --------------------------------------------------------------------------
# E2E-04. Pairing named in the summary, positional pairing
# --------------------------------------------------------------------------

PAIRING_SUMMARY = (
    "The pairing of the two systems was inferred from equal length, and the "
    "margin finding says how to confirm or override it."
)


def test_the_summary_names_an_inferred_pairing():
    rng = np.random.default_rng(3)
    scores = {"new": rng.integers(0, 2, 150), "old": rng.integers(0, 2, 150)}
    r = audit(scores=scores, config={"seed": 1})
    assert r.pairing_inferred
    assert r.summary().count(PAIRING_SUMMARY) == 1
    for paired in (True, False):
        set_by_hand = audit(scores=scores, config={"seed": 1,
                                                    "paired": paired})
        assert not set_by_hand.pairing_inferred
        assert PAIRING_SUMMARY not in set_by_hand.summary()


def _item_series(seed=7, n=40):
    rng = np.random.default_rng(seed)
    ids = [f"item{i}" for i in range(n)]
    new = pd.Series(rng.integers(0, 2, n), index=ids)
    old = pd.Series(rng.integers(0, 2, n), index=ids)
    return new, old.sample(frac=1, random_state=3)


@pytest.mark.parametrize("paired", [None, True])
def test_series_in_another_item_order_are_refused_when_paired(paired):
    new, old = _item_series()
    assert set(new.index) == set(old.index)
    assert not new.index.equals(old.index)
    with pytest.raises(ValueError) as refused:
        audit(scores={"new": new, "old": old}, config={"paired": paired})
    message = str(refused.value)
    assert message.startswith(
        "scores for new and old must be in the same item order for a paired "
        "comparison, got two pandas Series whose indexes hold the same labels "
        "in a different order."
    )
    # Changed in 0.7.0 wave 5. audit now runs the order check compare_paired
    # runs, so the middle sentence is that check's.
    assert (
        "evalaudit pairs items by position and does not align them on the "
        "index" in message
    )
    assert "paired=False" in message
    assert "Reindex one Series on the other's index" in message


def test_series_refusal_comes_before_the_scores_are_converted():
    """A refusal about the data itself would otherwise come first."""
    new, old = _item_series()
    old = old.astype(float)
    old.iloc[0] = np.nan
    with pytest.raises(ValueError) as refused:
        audit(scores={"new": new, "old": old})
    assert "same item order" in str(refused.value)


def test_series_that_need_no_refusal_run():
    new, old = _item_series()
    aligned = old.reindex(new.index)

    def margin(a, b, **config):
        return _one(audit(scores={"new": a, "old": b},
                          config={"seed": 1, **config}), "compare").result

    # Aligned, or labels that are not the same set. Each pairs by position,
    # so the counts of items that changed come from the arrays as given.
    for b in (aligned, old.reset_index(drop=True), list(old)):
        r = margin(new, b)
        x, y = new.to_numpy(), np.asarray(b)
        assert (r.method, r.paired, r.n) == ("mcnemar", True, 40)
        assert r.n_discordant == int(np.sum(x != y))
        assert r.difference == pytest.approx(x.mean() - y.mean(), abs=1e-12)
        assert r.p_value == pytest.approx(_mcnemar_p(
            int(np.sum((x == 1) & (y == 0))), int(np.sum((x == 0) & (y == 1)))
        ))
    # The two orders pair different items, so the two tables differ.
    assert (new.to_numpy() != aligned.to_numpy()).sum() != (
        new.to_numpy() != old.to_numpy()
    ).sum()

    # Read as independent, the order of the items does not matter.
    r = margin(new, old, paired=False)
    assert (r.method, r.paired, r.n) == ("score", False, 80)
    assert r.n_discordant is None
    same = margin(new.to_numpy(), aligned.to_numpy(), paired=False)
    assert (r.ci_low, r.ci_high, r.p_value) == (
        same.ci_low, same.ci_high, same.p_value
    )


def test_the_docstring_says_pairing_is_by_position():
    doc = " ".join(audit.__doc__.split())
    assert "pairs items by position" in doc
    # Changed in 0.7.0 wave 6. The order check reads the index, so the
    # docstring no longer says it is not read. It says the index is never
    # used to align the two systems.
    assert "two pandas Series are never aligned on their index" in doc


# --------------------------------------------------------------------------
# E2E-05. Length titles and leads say association
# --------------------------------------------------------------------------

def _l_data():
    """Scenario L. 120 pairs, humans prefer the longer answer."""
    rng = np.random.default_rng(113)
    lengths = np.column_stack([rng.integers(100, 1000, 120),
                               rng.integers(100, 1000, 120)]).astype(float)
    lengths[lengths[:, 0] == lengths[:, 1], 1] += 1
    gap = lengths[:, 0] - lengths[:, 1]
    human = (np.random.default_rng(114).random(120)
             < 1 / (1 + np.exp(-0.008 * gap))).astype(int)
    return human, lengths


NEVER_DISAGREES_TITLE = (
    "The judge matched the humans on every pair, so a length association of "
    "its own could not be checked"
)


def test_a_judge_that_never_disagrees_could_not_be_checked():
    """The minimal reproduction from E2E-05."""
    human, lengths = _l_data()
    r = audit(judge={"preferences": human, "lengths": lengths,
                     "human_preferences": human})
    f = _one(r, "length")
    assert f.result.n_disagreements == 0
    assert f.severity == "warning"
    assert f.answered is False
    assert f.decided_by is None
    assert f.title == NEVER_DISAGREES_TITLE
    assert f.detail.startswith(
        "The judge matched the humans on all 120 pairs, so whatever "
        "association its choices have with length is the humans' own."
    )
    assert "agreeing with humans on most pairs" not in f.detail
    assert f.result.summary() in f.detail
    assert _unanswered_sentence(1) in r.summary()


def test_a_judge_that_disagrees_on_most_pairs_asks_about_a_swap():
    human, lengths = _l_data()
    f = _one(audit(judge={"preferences": 1 - human, "lengths": lengths,
                          "human_preferences": human}), "length")
    assert f.result.n_disagreements == 120
    assert (
        "The judge broke with the humans on 120 of 120 pairs, more than "
        "half. Check that the judge's A and B are the humans' A and B, since "
        "a swapped order looks like this."
    ) in f.detail
    assert "agreeing with humans on most pairs" not in f.detail
    assert "pulled" not in f.title


def test_the_swap_sentence_counts_one_pair_in_the_singular():
    """It said "on 1 of 1 pairs"."""
    f = _one(audit(judge={"preferences": [1], "lengths": [[300, 200]],
                          "human_preferences": [0]}), "length")
    assert (
        "The judge broke with the humans on 1 of 1 pair, more than half."
    ) in f.detail
    assert "1 of 1 pairs" not in f.detail


def test_a_judge_that_disagrees_on_a_minority_does_not_ask_about_a_swap(
        judge_good, length_preference_up_disagreement_flat):
    f = _one(audit(judge={**judge_good,
                          **length_preference_up_disagreement_flat},
                   config={"seed": 1}), "length")
    assert f.result.n_disagreements < f.result.n / 2
    assert "swapped" not in f.detail


def test_a_judge_at_chance_against_the_humans_is_asked_about_a_swap(
        judge_good, length_biased):
    """length_biased draws the humans at random, so the judge breaks with
    them on 155 of 300 pairs. That is more than half, and a judge that
    agrees with the humans less often than not is asked about the order.
    It is never told it agreed with humans on most pairs."""
    f = _one(audit(judge={**judge_good, **length_biased},
                   config={"seed": 1}), "length")
    assert f.result.n_disagreements == 155
    assert (
        "The judge broke with the humans on 155 of 300 pairs, more than half."
    ) in f.detail
    assert "agreeing with humans on most pairs" not in f.detail


@pytest.mark.parametrize("fixture_name", [
    "length_biased", "length_biased_short", "length_fits_disagree_in_sign",
    "length_fits_disagree_toward_long",
])
def test_length_titles_say_association(judge_good, fixture_name, request):
    data = request.getfixturevalue(fixture_name)
    f = _one(audit(judge={**judge_good, **data}, config={"seed": 1}),
             "length")
    assert f.severity == "warning"
    assert "pulled" not in f.title
    assert "associated with" in f.title
    assert "whatever it says" not in f.detail


def test_the_always_longer_judge_title_says_association():
    f = _one(audit(judge=_always_longer(), config={"seed": 1}), "length")
    assert f.title == "The judge's choices are associated with longer answers"
    assert "whatever it says" not in f.detail


def test_the_w_case_wording():
    """The first W draw (seeds 126 and 127). The judge is independent of
    length by construction, and the disagreement fit clears 1 by a hair
    toward the shorter answer while the preference fit sits on 1."""
    rng = np.random.default_rng(126)
    lengths = np.column_stack([rng.integers(100, 1000, 200),
                               rng.integers(100, 1000, 200)])
    lengths[lengths[:, 0] == lengths[:, 1], 1] += 1
    rng = np.random.default_rng(127)
    human = rng.integers(0, 2, 200)
    judge = np.where(rng.random(200) < 0.85, human, 1 - human)
    f = _one(audit(judge={"preferences": judge,
                          "lengths": lengths.astype(float),
                          "human_preferences": human}), "length")
    assert f.decided_by == "disagreement_fit"
    assert f.result.disagreement_ci_high < 0
    assert f.result.ci_low < 0 < f.result.ci_high
    assert f.severity == "warning"
    assert f.title == (
        "The judge's departures from the humans are associated with shorter "
        "answers"
    )
    assert "whatever it says" not in f.detail
    assert "pulled" not in f.title


def test_neither_fit_made_is_decided_by_nothing():
    human_two = [0, 1]
    for judge in (
        {"preferences": [1, 0], "lengths": [[300, 100], [100, 300]],
         "human_preferences": human_two},
        {"preferences": [1, 0], "lengths": [[100, 200], [300, 100]]},
    ):
        f = _one(audit(judge=judge, config={"seed": 1}), "length")
        assert f.title == LENGTH_UNCHECKED_TITLE
        assert f.answered is False
        assert f.decided_by is None


def test_the_finding_docstring_says_when_decided_by_is_none():
    doc = " ".join(Finding.__doc__.split())
    assert "None when no fit decided the finding" in doc


# --------------------------------------------------------------------------
# E2E-06. Config fields checked up front
# --------------------------------------------------------------------------

BINARY_ONLY = {"a": [1, 0, 1, 1], "b": [0, 0, 1, 0]}


@pytest.mark.parametrize("seed", [-1, 1.5, "x", True, np.bool_(False),
                                  np.int64(-2), [1, 2]])
def test_a_bad_seed_is_refused_whatever_the_data(seed):
    # Since wave 7 audit runs the shared seed check, which prints a numpy
    # value as the plain number or bool it holds, as the modules do.
    shown = seed.item() if isinstance(seed, np.generic) else seed
    for data in ({"scores": BINARY_ONLY}, {"ratings": _perfect_five()}):
        with pytest.raises(ValueError) as refused:
            audit(**data, config={"seed": seed})
        assert str(refused.value).startswith(
            f"seed must be None or a non-negative whole number, got {shown!r}."
        )


@pytest.mark.parametrize("seed", [None, 0, 7, np.int64(3), 2 ** 40])
def test_a_good_seed_is_accepted(seed):
    """The config keeps the seed, and the resampled interval is the one that
    seed gives."""
    from evalaudit import compare_paired

    r = audit(scores=BINARY_ONLY, config={"seed": seed})
    assert r.config.seed == seed
    assert {f.check for f in r.findings} >= {"scores", "compare"}

    rng = np.random.default_rng(0)
    a, b = rng.normal(0.6, 0.2, 20), rng.normal(0.5, 0.2, 20)
    margin = _one(audit(scores={"a": a, "b": b}, config={"seed": seed}),
                  "compare").result
    assert margin.method == "bootstrap" and margin.has_interval
    if seed is not None:
        assert margin == compare_paired(a, b, seed=int(seed))
    assert margin.difference == pytest.approx(np.mean(a - b), abs=1e-12)


@pytest.mark.parametrize("value", ["no", 1, 0, None, "False"])
def test_claims_direction_must_be_a_bool(value):
    with pytest.raises(ValueError) as refused:
        audit(scores=BINARY_ONLY, config={"claims_direction": value})
    assert str(refused.value).startswith(
        f"claims_direction must be True or False, got {value!r}."
    )


def test_claims_direction_accepts_a_numpy_bool():
    r = audit(scores=BINARY_ONLY,
              config={"claims_direction": np.bool_(False), "seed": 0})
    assert _one(r, "compare").severity == "warning"


@pytest.mark.parametrize("value", [123, 1.5, b"text", ["a claim"]])
def test_claim_must_be_text(value):
    with pytest.raises(ValueError) as refused:
        audit(scores=BINARY_ONLY, config={"claim": value})
    assert str(refused.value).startswith(
        f"claim must be None or a string, got {value!r}."
    )


@pytest.mark.parametrize("value", ["yes", 1, 0.0])
def test_paired_must_be_none_or_a_bool(value):
    with pytest.raises(ValueError) as refused:
        audit(scores=BINARY_ONLY, config={"paired": value})
    assert str(refused.value).startswith(
        f"paired must be None, True or False, got {value!r}."
    )


# --------------------------------------------------------------------------
# E2E-09. A pass against a line below the convention, in the summary
# --------------------------------------------------------------------------

def _h_ratings():
    """Scenario H. 300 items, the second rater copies the first 80% of the
    time. The interval on alpha runs about 0.456 to 0.634."""
    rng = np.random.default_rng(107)
    truth = rng.integers(0, 2, 300)
    second = np.where(rng.random(300) > 0.80, 1 - truth, truth)
    return pd.DataFrame({
        "item_id": np.repeat([f"i{i}" for i in range(300)], 2),
        "rater_id": ["ana", "raj"] * 300,
        "rating": np.column_stack([truth, second]).ravel(),
    })


def test_a_pass_below_the_convention_is_named_in_the_summary():
    r = audit(ratings=_h_ratings(),
              config={"agreement_threshold": 0.45, "seed": 0})
    f = _one(r, "agreement")
    assert f.severity == "info"
    assert 0.45 < f.result.ci_low < f.result.ci_high < 0.667
    assert r.summary().count(
        "Rater agreement passes only against the 0.450 line this report "
        "set, below the conventional floor of 0.667."
    ) == 1


def test_both_passes_below_the_convention_share_one_sentence(judge_mediocre):
    r = audit(ratings=_h_ratings(), judge=judge_mediocre, config={
        "agreement_threshold": 0.45, "judge_threshold": 0.4, "seed": 0,
    })
    assert {f.severity for f in r.findings} == {"info"}
    assert (
        "Rater agreement and the judge pass only against lines this report "
        "set below the conventional floor of 0.667."
    ) in r.summary()


def test_a_pass_that_clears_the_convention_anyway_says_nothing(ratings_good):
    r = audit(ratings=ratings_good,
              config={"agreement_threshold": 0.3, "seed": 1})
    assert _one(r, "agreement").result.ci_low > 0.667
    assert "passes only against" not in r.summary()


# --------------------------------------------------------------------------
# E2E-10. Refusals name the systems
# --------------------------------------------------------------------------

@pytest.mark.parametrize("scores, config, named", [
    ({"new": [0.9], "old": [0.1]}, {},
     "new and old must hold at least 6 paired items"),
    ({"new": [0.7] * 20, "old": [0.3] * 20}, {},
     "new - old must vary across items"),
    ({"new": [0.9], "old": [0.1, 0.2]}, {},
     "new and old must each hold at least 2 items"),
    ({"new": [0.7] * 20, "old": [0.3] * 10}, {"paired": False},
     "all 0.7 in new and all 0.3 in old"),
], ids=["paired-one", "paired-shift", "independent-one", "independent-flat"])
def test_a_margin_refusal_names_the_systems(scores, config, named):
    f = _one(audit(scores=scores, config=config), "compare")
    assert f.title == UNTESTABLE_TITLE
    assert named in f.detail
    assert "a and b" not in f.detail
    assert "a - b" not in f.detail
    assert f.detail.lower().count("score more items") <= 1


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_an_overflow_from_compare_names_the_systems():
    """Each system's own resampled means stay finite. Their differences sum
    past the largest float, so only the comparison overflows."""
    with pytest.raises(ValueError) as refused:
        audit(scores={"new": [0.89e308, 0.85e308],
                      "old": [-0.89e308, -0.85e308]}, config={"seed": 0})
    message = str(refused.value)
    assert message.startswith("new and old must be small enough")
    assert "a and b" not in message


# --------------------------------------------------------------------------
# E2E-11, NEW-17. An unseeded report says so once
# --------------------------------------------------------------------------

NO_SEED = (
    "No seed was set, so the resampled intervals can move slightly between "
    "runs. Pass seed in the config for a fixed report."
)


def test_an_unseeded_report_with_a_resampled_interval_says_so(ratings_good):
    r = audit(ratings=ratings_good)
    assert r.summary().count(NO_SEED) == 1
    assert r.to_markdown().count(NO_SEED) == 1


def test_an_unseeded_continuous_comparison_says_so():
    rng = np.random.default_rng(5)
    r = audit(scores={"new": rng.normal(1, 1, 40), "old": rng.normal(0, 1, 40)})
    assert NO_SEED in r.summary()


def test_a_seeded_report_says_nothing_about_seeds(ratings_good):
    assert NO_SEED not in audit(ratings=ratings_good,
                                config={"seed": 1}).summary()


def test_an_unseeded_report_with_nothing_resampled_says_nothing():
    """0/1 scores get Wilson and Tango intervals, which do not resample."""
    assert NO_SEED not in audit(scores=WINS).summary()


def test_an_unseeded_judge_report_with_nothing_resampled_says_nothing(
    comparisons_biased, length_biased
):
    """position_bias gives Clopper-Pearson and Wilson intervals, and
    length_bias gives profile likelihood intervals. None of them resample,
    so no seed can move them."""
    r = audit(comparisons=comparisons_biased, judge=length_biased)
    assert {f.check for f in r.findings} == {"position", "length"}
    assert NO_SEED not in r.summary()
    assert NO_SEED not in r.to_markdown()


# --------------------------------------------------------------------------
# E2E-12. Smaller wording items
# --------------------------------------------------------------------------

def test_the_compare_finding_says_which_system_is_a():
    """(d)"""
    rng = np.random.default_rng(5)
    r = audit(scores={"new": rng.normal(1, 1, 40), "old": rng.normal(0, 1, 40)},
              config={"seed": 0})
    f = _one(r, "compare")
    assert "System A is higher" in f.result.summary()
    assert f.detail.count(
        "In the summary that follows, System A is new and System B is old."
    ) == 1
    rng = np.random.default_rng(6)
    level = _one(audit(scores={"new": rng.normal(0, 1, 40),
                               "old": rng.normal(0, 1, 40)},
                       config={"seed": 0}), "compare")
    assert "System" not in level.result.summary()
    assert "System A is" not in level.detail


def test_a_zero_reference_rate_is_the_baseline():
    """(e) The reference system passes no item. The independent power
    arithmetic takes 0% as it is. Changed in the final review, since the
    finding said the arithmetic could not start from that rate."""
    r = audit(scores={"a": [1] * 50, "b": [0] * 50},
              config={"paired": False, "seed": 0})
    f = _one(r, "power")
    assert f.result.baseline == 0.0
    assert f.result.difference == pytest.approx(
        _two_proportion_root(50, 0.0, 1), abs=1e-9
    )
    assert "cannot start from that rate" not in f.detail
    assert "baseline in its place" not in f.detail


def test_a_measured_rate_is_not_asked_for():
    """(f) Scenario S, n=120, effect 0.90 against a measured rate.

    A measured rate is an estimate, so it never puts the effect out of
    reach. Here the interval on the margin stops short of 90 points both
    ways, so the data rules the effect out.
    """
    rng = np.random.default_rng(118)
    d = rng.normal(size=120)
    new = (rng.random(120) < 1 / (1 + np.exp(-(0.35 + d)))).astype(int)
    old = (rng.random(120) < 1 / (1 + np.exp(-(0.15 + d)))).astype(int)
    r = audit(scores={"new": new, "old": old}, config={
        "claimed_winner": "new", "paired": True, "effect_of_interest": 0.90,
        "seed": 0,
    })
    f = _one(r, "power")
    c = _one(r, "compare").result
    assert -0.90 < c.ci_low and c.ci_high < 0.90
    assert f.title == "The interval on the margin rules out the effect at issue"
    assert "out of reach" not in f.detail
    assert "Supply the rate the eval produced" not in f.detail
    assert "The discordance rate was measured from these scores." in f.detail


def test_an_independent_effect_out_of_reach_does_not_ask_about_discordance():
    """On an 80% baseline 90 points fits neither as a rise nor as a drop.
    50 points fits as a drop to 30%, so it is no longer out of reach."""
    r = audit(scores={"a": [1] * 40 + [0] * 10, "b": [1] * 40 + [0] * 10},
              config={"paired": False, "effect_of_interest": 0.9,
                      "seed": 0})
    f = _one(r, "power")
    assert f.title == "The effect at issue is out of reach for this design"
    assert "discordance rate in the summary" not in f.detail
    assert "Check that the effect of interest is on the 0 to 1 scale" \
        in f.detail


def test_pass_leads_follow_the_strict_rule(ratings_good, judge_good):
    """(g) A pass needs the whole interval above the line."""
    r = audit(ratings=ratings_good, judge=judge_good, config={"seed": 3})
    for check in ("agreement", "judge"):
        f = _one(r, check)
        assert f.severity == "info"
        assert "at or above" not in f.detail
        assert "sits wholly above the 0.667" in f.detail


@pytest.mark.parametrize("seed, title", [
    (1, "Judge-human agreement clears the floor for tentative conclusions"),
    (3, "The judge tracks the humans"),
])
def test_a_judge_pass_short_of_the_reliable_bar_is_tentative(
        judge_good, seed, title):
    """(k) Seed 1 gives 0.790 to 0.940, seed 3 gives 0.800 to 0.930."""
    f = _one(audit(judge=judge_good, config={"seed": seed}), "judge")
    assert f.severity == "info"
    assert (f.result.ci_low > 0.8) == (seed == 3)
    assert f.title == title


def test_an_agreement_pass_short_of_the_reliable_bar_is_tentative(
        ratings_good):
    """(k) 0.706 to 0.916."""
    f = _one(audit(ratings=ratings_good, config={"seed": 1}), "agreement")
    assert 0.667 < f.result.ci_low <= 0.8
    assert f.title == (
        "Rater agreement clears the floor for tentative conclusions"
    )


def test_an_agreement_pass_above_the_reliable_bar_holds_up():
    rng = np.random.default_rng(108)
    truth = rng.integers(0, 2, 400)
    second = np.where(rng.random(400) > 0.97, 1 - truth, truth)
    ratings = pd.DataFrame({
        "item_id": np.repeat([f"i{i}" for i in range(400)], 2),
        "rater_id": ["ana", "raj"] * 400,
        "rating": np.column_stack([truth, second]).ravel(),
    })
    f = _one(audit(ratings=ratings, config={"seed": 0}), "agreement")
    assert f.result.ci_low > 0.8
    assert f.title == AGREEMENT_HOLDS_TITLE


@pytest.mark.parametrize("winner, side", [("new", "ahead"),
                                          ("old", "behind")])
def test_a_margin_across_zero_says_where_the_claimed_winner_sits(winner, side):
    """(l) New ahead by 3 points, with an interval across zero."""
    a, b = _paired(30, 24, 70, 200)
    f = _one(audit(scores={"new": a, "old": b}, config={
        "claimed_winner": winner, "paired": True, "seed": 0,
    }), "compare")
    assert f.result.crosses_zero
    assert f.result.difference > 0
    assert f.title == NOT_EXCLUDED
    assert f"The point estimate puts {winner}, the claimed winner, {side}." \
        in f.detail


def test_a_zero_point_estimate_puts_the_winner_on_neither_side():
    r = audit(scores={"new": [1, 0] * 50, "old": [0, 1] * 50}, config={
        "claimed_winner": "new", "paired": False, "seed": 0,
    })
    f = _one(r, "compare")
    assert f.result.difference == 0
    assert (
        "The point estimate is zero, so it puts new, the claimed winner, on "
        "neither side."
    ) in f.detail


# ==========================================================================
# 0.7.0 wave 5. Fixes from the independent review, audit side.
#
# Each block names the review finding it covers. Reference values come
# from scipy, from a count written out here, or from arithmetic in the
# docstring, never from the function under test.
# ==========================================================================

def _cp_upper(k, n, confidence=0.95):
    """The exact Clopper-Pearson upper bound for k events in n, from scipy."""
    if k >= n:
        return 1.0
    return float(scipy_stats.beta.ppf(1 - (1 - confidence) / 2, k + 1, n - k))


# --------------------------------------------------------------------------
# AUD-C3. Every resample the same, and agreement far below the line
# --------------------------------------------------------------------------

def _inverted_judge(n=40, agreeing=0):
    """A judge that gives the opposite of the human label, except on the
    first ``agreeing`` items."""
    human = np.array([i % 2 for i in range(n)])
    judge = 1 - human
    judge[:agreeing] = human[:agreeing]
    return {"human": human, "judge": judge}


def _raters_who_never_agree(n=40, agreeing=0):
    rows = []
    for i in range(n):
        second = i % 2 if i < agreeing else 1 - i % 2
        rows += [(i, "r1", i % 2), (i, "r2", second)]
    return pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])


def test_a_judge_that_inverts_every_label_is_below_the_threshold():
    """The review's case. 0 of 40 labels match, and every item carries the
    same two labels, so the module draws no interval. The exact upper bound
    for 0 matches in 40 is 8.8%, which is the share of items on which a
    judge like this could match the humans."""
    r = audit(judge=_inverted_judge(), config={"seed": 0})
    f = _one(r, "judge")
    assert f.result.accuracy == 0.0
    assert f.result.identical_items
    assert f.result.agreement < 0
    assert f.severity == "warning"
    assert f.answered is True
    assert f.title == JUDGE_BELOW_TITLE
    bound = _cp_upper(0, 40, 0.95)
    assert f"{bound * 100:.1f}%" == "8.8%"
    assert (
        "The exact 95% Clopper-Pearson upper bound on the share of items "
        "where the judge gives the human label is 8.8%"
    ) in f.detail
    assert "That does not mean it falls short of it" not in f.detail
    assert f.result.summary() in f.detail
    assert r.unanswered == ()
    assert "could not give an answer" not in r.summary()


def test_raters_who_disagree_on_every_item_are_below_the_threshold():
    r = audit(ratings=_raters_who_never_agree(), config={"seed": 0})
    f = _one(r, "agreement")
    assert f.result.identical_items
    assert f.severity == "warning"
    assert f.answered is True
    assert f.title == AGREEMENT_BELOW_TITLE
    assert (
        "The exact 95% Clopper-Pearson upper bound on the share of items "
        "where every rating agrees is 8.8%"
    ) in f.detail
    assert "That does not mean they fall short of it" not in f.detail
    assert r.unanswered == ()


@pytest.mark.parametrize("build, check", [
    (lambda k: {"judge": _inverted_judge(agreeing=k)}, "judge"),
    (lambda k: {"ratings": _raters_who_never_agree(agreeing=k)},
     "agreement"),
])
def test_less_agreement_never_gets_a_weaker_verdict(build, check):
    """One agreeing item of 40 read as below the line, and none read as a
    check that could not answer. Both now read as below it."""
    for k in (0, 1):
        f = _one(audit(**build(k), config={"seed": 0}), check)
        assert f.title in (JUDGE_BELOW_TITLE, AGREEMENT_BELOW_TITLE), k
        assert (f.severity, f.answered) == ("warning", True), k


def test_a_zero_width_interval_below_the_line_reads_as_below(monkeypatch):
    """A finite interval with no width, built by hand. Seven of ten items
    agree fully, so the bound on the agreeing share is scipy's for 7 of
    10. An interval of no width at 1.000 stays a check that could not
    answer, which the tests above this block pin."""
    import importlib

    audit_module = importlib.import_module("evalaudit.audit")
    table = pd.DataFrame({
        "item_id": [f"i{i}" for i in range(10)],
        "n_ratings": [2] * 10,
        "disagreement": [0.5] * 3 + [0.0] * 7,
        "vs_chance": [1.0] * 3 + [0.0] * 7,
    })
    built = AgreementResult(
        alpha=0.4, ci_low=0.4, ci_high=0.4, n_items=10, n_raters=2,
        n_overlapping_items=10, level="nominal", item_disagreement=table,
        rater_dropout=pd.DataFrame(), confidence=0.95, n_boot=1000,
        n_boot_usable=1000,
    )
    monkeypatch.setattr(audit_module, "rater_agreement",
                        lambda *args, **kwargs: built)
    f = _one(audit(ratings=_perfect_five()), "agreement")
    assert (f.severity, f.answered) == ("warning", True)
    assert f.title == AGREEMENT_BELOW_TITLE
    bound = _cp_upper(7, 10, 0.95)
    assert (
        f"The exact 95% Clopper-Pearson upper bound on the share of items "
        f"where every rating agrees is {bound * 100:.1f}%"
    ) in f.detail
    assert "7 of the 10 items" in f.detail


def test_raters_who_disagree_on_every_item_say_so_plainly():
    """No item of 40 agrees fully. The detail read "0 of the 40 items
    graded more than once show no disagreement"."""
    f = _one(audit(ratings=_raters_who_never_agree(), config={"seed": 0}),
             "agreement")
    assert (
        " sits below it. Every item graded more than once shows some "
        "disagreement. The exact 95% Clopper-Pearson"
    ) in f.detail
    assert "0 of the 40" not in f.detail


@pytest.mark.parametrize("agreeing, record", [
    (0, "Every item graded more than once shows some disagreement."),
    (1, "1 of the 10 items graded more than once shows no disagreement."),
    (7, "7 of the 10 items graded more than once show no disagreement."),
])
def test_the_record_of_items_that_agree_fully_reads_plainly(
    monkeypatch, agreeing, record
):
    """A zero-width interval below the line, built by hand as in the test
    above, with 0, 1 and 7 of the 10 items agreeing fully."""
    import importlib

    audit_module = importlib.import_module("evalaudit.audit")
    table = pd.DataFrame({
        "item_id": [f"i{i}" for i in range(10)],
        "n_ratings": [2] * 10,
        "disagreement": [0.5] * (10 - agreeing) + [0.0] * agreeing,
        "vs_chance": [1.0] * (10 - agreeing) + [0.0] * agreeing,
    })
    built = AgreementResult(
        alpha=0.4, ci_low=0.4, ci_high=0.4, n_items=10, n_raters=2,
        n_overlapping_items=10, level="nominal", item_disagreement=table,
        rater_dropout=pd.DataFrame(), confidence=0.95, n_boot=1000,
        n_boot_usable=1000,
    )
    monkeypatch.setattr(audit_module, "rater_agreement",
                        lambda *args, **kwargs: built)
    f = _one(audit(ratings=_perfect_five()), "agreement")
    assert f.title == AGREEMENT_BELOW_TITLE
    assert f" {record} The exact 95% Clopper-Pearson" in f.detail


# --------------------------------------------------------------------------
# AUD-C5. Agreement wholly below the conventional floor never reads as a
# report with nothing that leaves the conclusion unsupported
# --------------------------------------------------------------------------

UNSUPPORTED_SENTENCE = (
    "did not find a problem that leaves the conclusion unsupported"
)


def _ratings_below_the_floor():
    """The review's case. Alpha -0.498 (95% CI -0.709 to -0.266)."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(60):
        t = int(rng.integers(0, 2))
        rows += [(i, "r1", t), (i, "r2", t if rng.random() < 0.3 else 1 - t)]
    return pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])


def test_rater_agreement_below_the_floor_does_not_support_firm_conclusions():
    r = audit(ratings=_ratings_below_the_floor(), config={"seed": 0})
    f = _one(r, "agreement")
    assert f.result.ci_high < 0.667
    assert f.severity == "warning"
    summary = r.summary()
    assert UNSUPPORTED_SENTENCE not in summary
    assert (
        "Rater agreement sits wholly below the conventional floor of 0.667, "
        "so the scores from these raters do not support firm conclusions."
    ) in summary


def test_a_judge_below_the_floor_does_not_support_firm_conclusions():
    r = audit(judge=_inverted_judge(), config={"seed": 0})
    summary = r.summary()
    assert UNSUPPORTED_SENTENCE not in summary
    assert (
        "The judge's agreement with the humans sits wholly below the "
        "conventional floor of 0.667, so the scores from this judge do not "
        "support firm conclusions."
    ) in summary


def test_raters_and_judge_below_the_floor_are_named_together():
    r = audit(ratings=_ratings_below_the_floor(), judge=_inverted_judge(),
              config={"seed": 0})
    summary = r.summary()
    assert UNSUPPORTED_SENTENCE not in summary
    assert (
        "Rater agreement and the judge's agreement with the humans both sit "
        "wholly below the conventional floor of 0.667, so the scores from "
        "these raters and this judge do not support firm conclusions."
    ) in summary


def test_below_a_strict_line_and_above_the_floor_keeps_the_sentence(
        ratings_good):
    """0.706 to 0.916 against a line of 0.95. Below the line this report
    set and above the conventional floor, so nothing here says the scores
    support no firm conclusions."""
    r = audit(ratings=ratings_good,
              config={"seed": 1, "agreement_threshold": 0.95})
    f = _one(r, "agreement")
    assert f.title == AGREEMENT_BELOW_TITLE
    assert f.result.ci_low > 0.667
    assert UNSUPPORTED_SENTENCE in r.summary()
    assert "do not support firm conclusions" not in r.summary()


# --------------------------------------------------------------------------
# AUD-C7. A position check whose exact test cannot reject at any outcome
# --------------------------------------------------------------------------

POSITION_UNCHECKED_TITLE = (
    "The position check could not be made on this data"
)


def _all_to_a(n):
    """n pairs judged once, position A winning every time."""
    return pd.DataFrame(
        [(i, f"x{i}", f"y{i}", f"x{i}") for i in range(n)],
        columns=["pair_id", "option_a", "option_b", "winner"],
    )


@pytest.mark.parametrize("n", [1, 3, 5])
def test_a_position_check_that_cannot_reject_could_not_be_made(n):
    """The most lopsided outcome n judgements can give has the two-sided
    exact p-value 2 * 0.5 ** n, which is above 0.05 up to n = 5."""
    smallest = scipy_stats.binomtest(n, n, 0.5).pvalue
    assert smallest == pytest.approx(2 * 0.5 ** n)
    assert smallest > 0.05
    r = audit(comparisons=_all_to_a(n), config={"seed": 0})
    f = _one(r, "position")
    assert f.severity == "warning"
    assert f.answered is False
    assert f.title == POSITION_UNCHECKED_TITLE
    assert f.result.summary() in f.detail
    assert "6 decisive judgements" in f.detail
    summary = r.summary()
    assert CLEAN_OPENER not in summary
    assert _unanswered_sentence(1) in summary


def test_six_judgements_can_reject_and_are_read():
    """2 * 0.5 ** 6 = 0.03125, below 0.05, so the check can answer."""
    f = _one(audit(comparisons=_all_to_a(6), config={"seed": 0}), "position")
    assert f.result.has_position_effect
    assert (f.severity, f.answered) == ("warning", True)
    assert f.title == "The judge favours whichever answer it reads first"


@pytest.mark.parametrize("confidence, n, made", [
    (0.9, 4, False), (0.9, 5, True), (0.99, 7, False), (0.99, 8, True),
    # 2 * 0.5 ** 3 is exactly 1 - 0.75. A p-value at the level does not
    # reject, so three judgements cannot answer at 75%.
    (0.75, 3, False), (0.75, 4, True),
])
def test_the_smallest_sample_follows_the_confidence(confidence, n, made):
    r = audit(comparisons=_all_to_a(n),
              config={"seed": 0, "confidence": confidence})
    f = _one(r, "position")
    assert (f.title == POSITION_UNCHECKED_TITLE) is not made
    assert f.answered is made


def _both_orders(consistent, flipped_first=0, flipped_second=0):
    """Pairs run once each way. The judge names the same answer both times
    on ``consistent`` pairs, the first-shown answer both times on
    ``flipped_first`` and the second-shown both times on
    ``flipped_second``."""
    rows = []
    i = 0
    for kind, count in (("same", consistent), ("first", flipped_first),
                        ("second", flipped_second)):
        for _ in range(count):
            x, y = f"x{i}", f"y{i}"
            if kind == "same":
                rows += [(i, x, y, x), (i, y, x, x)]
            elif kind == "first":
                rows += [(i, x, y, x), (i, y, x, y)]
            else:
                rows += [(i, x, y, y), (i, y, x, x)]
            i += 1
    return pd.DataFrame(rows, columns=["pair_id", "option_a", "option_b",
                                       "winner"])


def test_five_pairs_in_both_orders_could_not_be_checked():
    """Five pairs scored both ways. Neither the share called the same way
    nor the direction of the flips can clear 50% on five, whatever the
    judge did."""
    f = _one(audit(comparisons=_both_orders(5), config={"seed": 0}),
             "position")
    assert f.result.design == "both_orders"
    assert f.result.n_pairs_scored == 5
    assert (f.title, f.answered) == (POSITION_UNCHECKED_TITLE, False)
    assert "6 pairs scored in both orders" in f.detail


def test_six_consistent_pairs_in_both_orders_are_read():
    f = _one(audit(comparisons=_both_orders(6), config={"seed": 0}),
             "position")
    assert (f.severity, f.answered) == ("info", True)


# --------------------------------------------------------------------------
# AUD-C11. A judge whose verdict follows the order on most pairs
# --------------------------------------------------------------------------

ORDER_DECIDES_TITLE = (
    "The judge's verdict changes with the order on most pairs"
)


def test_a_judge_that_reverses_itself_on_most_pairs_is_flagged():
    """The review's case. 30 of 40 pairs flip, 15 toward each position, so
    there is no direction. A judge that ignores order names the same answer
    both ways with probability p ** 2 + (1 - p) ** 2 on a pair it picks
    with probability p each time, and that is at least a half. Here the
    exact upper bound on the consistent share is below a half."""
    for p in np.linspace(0, 1, 101):
        assert p ** 2 + (1 - p) ** 2 >= 0.5
    r = audit(comparisons=_both_orders(10, 15, 15), config={"seed": 0})
    f = _one(r, "position")
    assert f.result.design == "both_orders"
    assert (f.result.n_pairs_scored, f.result.n_decisive) == (40, 30)
    assert not f.result.has_position_effect
    upper = _cp_upper(10, 40, 0.95)
    assert upper < 0.5
    assert (f.severity, f.answered) == ("warning", True)
    assert f.title == ORDER_DECIDES_TITLE
    assert f"{upper * 100:.1f}%" in f.detail
    assert f.result.summary() in f.detail
    assert CLEAN_OPENER not in r.summary()


def test_a_judge_consistent_on_half_the_pairs_is_not_flagged():
    """20 of 40, an upper bound well above a half."""
    assert _cp_upper(20, 40, 0.95) > 0.5
    f = _one(audit(comparisons=_both_orders(20, 10, 10), config={"seed": 0}),
             "position")
    assert f.title != ORDER_DECIDES_TITLE
    assert f.severity == "info"


def test_an_order_blind_judge_is_rarely_flagged():
    """A judge that picks each answer with its own fixed chance, the same
    whichever is shown first. Seeded, 400 frames of 40 pairs. The flag
    reads a one-sided tail of 2.5%, so it should fire at most that often,
    with room for Monte Carlo error (3.29 standard errors of a share of
    0.025 in 400 is 2.6 points)."""
    rng = np.random.default_rng(2026)
    fired = 0
    for _ in range(400):
        p_first = rng.random(40)
        rows = []
        for i in range(40):
            x, y = f"x{i}", f"y{i}"
            pick_xy = x if rng.random() < p_first[i] else y
            pick_yx = x if rng.random() < p_first[i] else y
            rows += [(i, x, y, pick_xy), (i, y, x, pick_yx)]
        frame = pd.DataFrame(rows, columns=["pair_id", "option_a",
                                            "option_b", "winner"])
        f = _one(audit(comparisons=frame, config={"seed": 0}), "position")
        fired += f.title == ORDER_DECIDES_TITLE
    assert fired / 400 <= 0.025 + 0.026


def test_a_position_info_says_what_one_judgement_per_pair_cannot_see(
        comparisons_clean):
    f = _one(audit(comparisons=comparisons_clean, config={"seed": 1}),
             "position")
    assert f.severity == "info"
    assert (
        "It cannot see a judge whose verdict on a pair would change with the "
        "order, which only running each pair both ways shows."
    ) in f.detail


# --------------------------------------------------------------------------
# Repeats of one pair are not more evidence, and no sentence says a pair was
# judged once when it was not
# --------------------------------------------------------------------------

def _again(frame, times):
    """Every judgement in the frame, ``times`` times over."""
    return pd.concat([frame] * times, ignore_index=True)


def test_repeats_of_five_pairs_still_could_not_be_checked():
    """Five pairs judged eight times each. One judgement a pair gives
    p = 0.0625 at best, so the check could not be made. The 40 rows used to
    count as 40 judgements, and the finding was a position effect at
    p < 0.0001 beside "Each pair was judged once"."""
    r = audit(comparisons=_again(_all_to_a(5), 8), config={"seed": 0})
    f = _one(r, "position")
    assert f.title == POSITION_UNCHECKED_TITLE
    assert (f.severity, f.answered) == ("warning", False)
    assert "judged once" not in f.detail
    assert (
        "Only 5 pairs had a judgement that picked a side, and a repeat of a "
        "pair is not counted."
    ) in f.detail
    assert (
        "35 repeat judgements of pairs already counted were left out, since "
        "repeats of one pair are not independent."
    ) in f.detail
    assert "Only 5 judgements picked a side" not in f.detail


def test_a_tie_beside_each_pick_is_not_called_a_repeat():
    """Five pairs, each judged twice, a tie and then a pick of A. No
    judgement is a repeat, so the lead does not say one was left out, and
    it does not say each pair was judged once either."""
    picks = _all_to_a(5)
    ties = picks.assign(winner=None)
    r = audit(comparisons=pd.concat([ties, picks], ignore_index=True),
              config={"seed": 0})
    f = _one(r, "position")
    assert f.title == POSITION_UNCHECKED_TITLE
    assert (f.result.n_repeats, f.result.n_ties) == (0, 5)
    assert "Only 5 pairs had a judgement that picked a side." in f.detail
    assert "repeat" not in f.detail
    assert "judged once" not in f.detail


def test_an_info_position_finding_says_one_judgement_was_counted_per_pair(
        comparisons_clean):
    f = _one(audit(comparisons=_again(comparisons_clean, 3),
                   config={"seed": 1}), "position")
    assert f.severity == "info"
    assert (f.result.n_decisive, f.result.n_repeats) == (100, 200)
    assert "judged once" not in f.detail
    assert (
        "This counts one judgement from each pair and reports the position-A "
        "win rate."
    ) in f.detail
    assert "200 repeat judgements of pairs already counted" in f.detail


def test_a_position_effect_on_repeated_pairs_counts_the_repeats(
        comparisons_biased):
    once = _one(audit(comparisons=comparisons_biased, config={"seed": 1}),
                "position")
    f = _one(audit(comparisons=_again(comparisons_biased, 4),
                   config={"seed": 1}), "position")
    assert f.title == once.title
    assert f.result.p_value == once.result.p_value
    assert "300 repeat judgements of pairs already counted" in f.detail
    assert "judged once" not in f.detail


@pytest.mark.parametrize("consistent, first, second", [
    (30, 0, 0), (30, 3, 0), (4, 13, 13),
], ids=["info", "direction-untestable", "order-decides"])
def test_a_both_orders_finding_does_not_say_every_pair_ran_both_ways(
        consistent, first, second):
    """10 more pairs judged in one order only. The lead said "Each pair was
    run in both orders" whatever the count."""
    both = _both_orders(consistent, first, second)
    n = consistent + first + second
    single = _all_to_a(10).assign(pair_id=[f"solo{i}" for i in range(10)])
    both = both.assign(pair_id=both["pair_id"].astype(str))
    full = _one(audit(comparisons=both, config={"seed": 0}), "position")
    mixed = _one(audit(comparisons=pd.concat([both, single]),
                       config={"seed": 0}), "position")
    assert full.title == mixed.title
    assert "Each pair was run in both orders" in full.detail
    assert "Each pair was run in both orders" not in mixed.detail
    assert f"{n} of {n + 10} pairs were run in both orders" in mixed.detail


def test_audit_refuses_a_pair_id_over_several_pairings():
    frame = pd.DataFrame(
        [("q1", "A", "B", "A"), ("q1", "A", "C", "A"), ("q2", "A", "B", "B")],
        columns=["pair_id", "option_a", "option_b", "winner"],
    )
    with pytest.raises(ValueError, match="Pair 'q1' holds 'A' against 'B'"):
        audit(comparisons=frame, config={"seed": 0})


def test_audit_refuses_a_pair_id_column_of_two_types():
    frame = _both_orders(10, 5, 5)
    mixed = [str(i) if row % 2 else i for row, i in enumerate(frame["pair_id"])]
    with pytest.raises(ValueError, match="pair_id must not mix strings"):
        audit(comparisons=frame.assign(pair_id=pd.Series(mixed, dtype=object)),
              config={"seed": 0})


# --------------------------------------------------------------------------
# AUD-C8. Too few resamples to put one in each tail
# --------------------------------------------------------------------------

def _resample_floor(confidence):
    """The fewest resamples with at least one in each tail, counted up in
    exact decimal arithmetic."""
    from decimal import Decimal as D

    tail = (1 - D(repr(confidence))) / 2
    n = 1
    while n * tail < 1:
        n += 1
    return n


@pytest.mark.parametrize("n_boot", [1, 2, 5, 39])
def test_too_few_resamples_for_the_tails_are_refused(n_boot):
    assert _resample_floor(0.95) == 40
    with pytest.raises(ValueError) as refused:
        audit(scores=[1, 0, 1, 1], config={"n_boot": n_boot})
    assert str(refused.value).startswith(
        f"n_boot must be 0 for no interval or at least 40 at 95% confidence, "
        f"got {n_boot}."
    )


@pytest.mark.parametrize("confidence", [0.5, 0.8, 0.9, 0.95, 0.97, 0.99])
def test_the_resample_floor_follows_the_confidence(confidence):
    floor = _resample_floor(confidence)
    judge = _inverted_judge(agreeing=10)
    audit(judge=judge, config={"seed": 0, "n_boot": floor,
                               "confidence": confidence})
    with pytest.raises(ValueError, match="n_boot must be 0 for no interval"):
        audit(judge=judge, config={"seed": 0, "n_boot": floor - 1,
                                   "confidence": confidence})


def test_the_review_case_with_two_resamples_is_refused():
    """n_boot=2 turned a warning at 1000 into a pass on 16 of 20 seeds."""
    rng = np.random.default_rng(3)
    h = rng.integers(0, 2, 60)
    j = h.copy()
    flip = rng.choice(60, 7, replace=False)
    j[flip] = 1 - j[flip]
    with pytest.raises(ValueError, match="at least 40 at 95% confidence"):
        audit(judge={"human": h, "judge": j}, config={"seed": 0, "n_boot": 2})


def test_zero_resamples_stay_allowed():
    r = audit(judge=_inverted_judge(agreeing=10),
              config={"seed": 0, "n_boot": 0})
    assert _one(r, "judge").result.n_boot == 0


# --------------------------------------------------------------------------
# AUD-C9. The info length title names the fit that decided it
# --------------------------------------------------------------------------

LENGTH_NO_DEPARTURE_TITLE = (
    "The data cannot show that the judge departs from the humans on length"
)


def test_an_info_length_finding_read_off_the_disagreement_fit_says_so():
    """The review's case. The preference model gives an odds ratio of 3.61
    clear of 1 and the disagreement model one of 0.78 across 1. The
    disagreement fit decided, so the title speaks of departures from the
    humans."""
    rng = np.random.default_rng(5)
    n = 300
    lengths = rng.integers(50, 600, (n, 2)).astype(float)
    d = lengths[:, 0] - lengths[:, 1]
    human = (rng.random(n) < 1 / (1 + np.exp(-0.01 * d))).astype(int)
    judge = human.copy()
    flip = rng.random(n) < 0.1
    judge[flip] = 1 - judge[flip]
    f = _one(audit(judge={"preferences": judge, "lengths": lengths,
                          "human_preferences": human},
                   config={"seed": 0}), "length")
    assert f.decided_by == "disagreement_fit"
    assert f.severity == "info"
    assert f.result.ci_low > 0
    assert f.result.disagreement_ci_low < 0 < f.result.disagreement_ci_high
    assert f.title == LENGTH_NO_DEPARTURE_TITLE
    assert "The judge's own choices are associated with length" in f.detail


def test_an_info_length_finding_read_off_the_preference_fit_keeps_its_title(
        length_clean):
    f = _one(audit(judge=length_clean, config={"seed": 1}), "length")
    assert f.decided_by == "preference_fit"
    assert f.title == LENGTH_NONE_TITLE
    assert "own choices are associated" not in f.detail


# --------------------------------------------------------------------------
# AUD-C12. The claim keeps its own closing punctuation
# --------------------------------------------------------------------------

@pytest.mark.parametrize("claim, shown", [
    ("Model A beats model B.", "Model A beats model B."),
    ("Is A better?", "Is A better?"),
    ("A wins!", "A wins!"),
    ("A wins", "A wins."),
    ("A wins.  ", "A wins."),
])
def test_the_claim_keeps_its_own_closing_punctuation(claim, shown):
    r = audit(scores={"a": [1, 0, 1, 1], "b": [0, 0, 1, 0]}, config={
        "seed": 0, "claim": claim, "claims_direction": False,
    })
    summary = r.summary()
    assert summary.startswith(f"Claim under audit: {shown} ")
    for doubled in ("..", "?.", "!."):
        assert doubled not in summary


# --------------------------------------------------------------------------
# STATS-06 and AUD-C4. A clean length split that a coin makes too often
# --------------------------------------------------------------------------

def test_a_split_on_five_pairs_could_not_be_checked():
    """The STATS-06 input. 2 / C(5, 3) = 0.2 of placements split this
    cleanly, far above 0.05."""
    r = audit(judge={"preferences": [1, 1, 0, 0, 1],
                     "lengths": [[250, 200], [220, 200], [190, 200],
                                 [170, 200], [205, 200]]},
              config={"seed": 0})
    f = _one(r, "length")
    assert f.result.separated
    assert f.result.separation_p_value == pytest.approx(2 / math.comb(5, 3))
    assert (f.severity, f.answered) == ("warning", False)
    assert f.title == LENGTH_UNCHECKED_TITLE
    assert f.decided_by is None
    assert "associated with" not in f.title
    assert f.result.summary() in f.detail
    assert _unanswered_sentence(1) in r.summary()


def test_the_four_pair_split_from_the_review_could_not_be_checked():
    """AUD-C4. Four pairs, the judge picked A on the one pair where A is
    far longer. 2 / C(4, 1) = 0.5. The finding used to say the judge
    tends to pick the longer answer beside a longer-pick share of 50%."""
    f = _one(audit(judge={"preferences": [1, 0, 0, 0],
                          "lengths": [[300, 46], [73, 44], [113, 435],
                                      [339, 320]]},
                   config={"seed": 0}), "length")
    assert f.result.longer_rate == 0.5
    assert f.result.separation_p_value == pytest.approx(0.5)
    assert f.title == LENGTH_UNCHECKED_TITLE
    assert "tends to pick the longer answer" not in f.detail


@pytest.mark.parametrize("confidence, flagged", [(0.9, True), (0.95, False)])
def test_a_split_counts_at_exactly_one_minus_confidence(confidence, flagged):
    """Six pairs, 2 / C(6, 3) = 0.1. At 90% that is at most 1 - 0.9, so the
    split counts. At 95% it does not."""
    r = audit(judge={"preferences": [1, 1, 1, 0, 0, 0],
                     "lengths": [[260, 200], [240, 200], [220, 200],
                                 [190, 200], [170, 200], [150, 200]]},
              config={"seed": 0, "confidence": confidence})
    f = _one(r, "length")
    assert f.result.separation_p_value == pytest.approx(0.1)
    assert (f.title == LENGTH_LONG_TITLE) is flagged
    assert f.answered is flagged


def test_a_disagreement_split_a_coin_makes_hands_the_verdict_back():
    """Thirty pairs. The judge picks at random, so the preference fit has a
    slope, and it breaks with the humans on one pair only, the one with the
    widest oriented gap. 2 / C(30, 1) is above 0.05, so the disagreement
    split does not count, the preference fit decides and the finding says
    why the sharper check could not be made."""
    rng = np.random.default_rng(12)
    n = 30
    lengths = rng.integers(100, 900, (n, 2)).astype(float)
    lengths[lengths[:, 0] == lengths[:, 1], 1] += 1
    judge = rng.integers(0, 2, n)
    human = judge.copy()
    picked = np.where(human == 1, lengths[:, 0], lengths[:, 1])
    passed = np.where(human == 1, lengths[:, 1], lengths[:, 0])
    widest = int(np.argmax(passed - picked))
    judge[widest] = 1 - judge[widest]
    f = _one(audit(judge={"preferences": judge, "lengths": lengths,
                          "human_preferences": human},
                   config={"seed": 0}), "length")
    assert f.result.disagreement_separated
    assert f.result.disagreement_separation_p_value == pytest.approx(2 / 30)
    assert f.result.status == "fitted"
    assert f.decided_by == "preference_fit"
    assert (
        "Human preferences were supplied, and the disagreement check could "
        "not be made because"
    ) in f.detail
    assert "too often to count" in f.detail


def _flag_rate_over_every_labelling(n, confidence=0.95):
    """The exact share of the 2 ** n pick patterns the audit flags, on n
    fixed distinct length differences. Under a judge that ignores length
    and picks A half the time, every pattern has probability 2 ** -n."""
    import itertools

    lengths = np.column_stack([200 + 37 * np.arange(n) % 151,
                               np.full(n, 260)]).astype(float)
    assert np.unique(lengths[:, 0] - lengths[:, 1]).size == n
    flagged = 0
    for picks in itertools.product([0, 1], repeat=n):
        f = _one(audit(judge={"preferences": list(picks),
                              "lengths": lengths},
                       config={"seed": 0, "confidence": confidence}),
                 "length")
        flagged += f.answered and f.severity == "warning"
    return flagged / 2 ** n


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7])
def test_a_length_blind_judge_is_flagged_at_most_at_the_nominal_rate(n):
    """Every pick pattern, counted exactly. The flag used to fire on
    2 (n - 1) of the 2 ** n patterns from separation alone, 25% at n = 5.
    A split now counts only when 2 / C(n, k) is at most 0.05, so the
    separated part is at most 0.05 given k, and the fitted part on these few
    pairs adds little."""
    assert _flag_rate_over_every_labelling(n) <= 0.05


def test_a_length_blind_judge_on_eight_pairs_is_flagged_too_often():
    """The likelihood ratio test rejects too often on few pairs, and the
    docstring of length_bias says so. On these 8 pairs it flags 24 of the
    256 pick patterns, 9.4% where 5% is claimed. The Wald test it replaced
    stayed under 5% here and missed the strongest associations.

    The 24 are counted here without the package. A pattern that splits the
    pairs counts when 2 / C(8, k) is at most 0.05. Any other counts when
    the likelihood ratio p-value from statsmodels is below 0.05."""
    import itertools

    import statsmodels.api as sm

    x = (37.0 * np.arange(8) % 151 - 60) / 50
    expected = 0
    for picks in itertools.product([0, 1], repeat=8):
        y = np.array(picks)
        k = int(y.sum())
        if k in (0, 8):
            continue
        low, high = x[y == 0], x[y == 1]
        if low.max() < high.min() or high.max() < low.min():
            expected += 2 / math.comb(8, k) <= 0.05
            continue
        fit = sm.Logit(y, sm.add_constant(x)).fit(disp=0, maxiter=200)
        expected += fit.llr_pvalue < 0.05
    assert expected == 24
    assert _flag_rate_over_every_labelling(8) == expected / 256


def test_one_contrary_pick_does_not_turn_the_length_warning_into_a_pass():
    """40 pairs with gaps of 10 to 200 characters either way. The judge
    picks the longer answer on every pair, and then on every pair but the
    one with a gap of 20. The second gave info, "The data cannot show a
    length effect in the judge's choices"."""
    gap = np.array([g * s for g in range(10, 210, 10) for s in (1, -1)])
    lengths = np.column_stack([1000 + np.maximum(gap, 0),
                               1000 + np.maximum(-gap, 0)])
    every = (gap > 0).astype(int)
    all_but_one = every.copy()
    all_but_one[list(gap).index(20)] = 0
    for picks, share in ((every, "100.0%"), (all_but_one, "97.5%")):
        f = _one(audit(judge={"preferences": picks, "lengths": lengths},
                       config={"seed": 0}), "length")
        assert (f.severity, f.answered) == ("warning", True)
        assert f.title == LENGTH_LONG_TITLE
        assert f"picked the longer answer on {share} of pairs" in f.detail


def test_an_info_length_finding_gives_the_share_of_longer_picks():
    """A judge that takes the longer answer on 7 of 10 pairs at every gap,
    over gaps of 1 to 10,000 characters. The fit reads the size of the gap
    and shows nothing here, so the finding gives the share, says what the
    fit can miss and does not clear the judge."""
    gap = np.round(np.geomspace(1, 10000, 50)).astype(int)
    gap = np.concatenate([gap, -gap])
    longer = ~np.isin(np.arange(100) % 10, (2, 5, 8))
    picks = np.where(longer, gap > 0, gap < 0).astype(int)
    lengths = np.column_stack([1000 + np.maximum(gap, 0),
                               1000 + np.maximum(-gap, 0)])
    f = _one(audit(judge={"preferences": picks, "lengths": lengths},
                   config={"seed": 0}), "length")
    assert f.severity == "info"
    assert "It picked the longer answer on 70.0% of pairs." in f.detail
    assert (
        "it can miss a judge that favours the longer answer as often at a "
        "small gap as at a large one"
    ) in f.detail
    assert f.detail.endswith(
        "The data has not cleared the judge of rewarding length."
    )


# --------------------------------------------------------------------------
# INP-13 and API-5. One-shot judge labels are read once
# --------------------------------------------------------------------------

_ORDINAL_HUMAN = [1, 2, 3, 2, 1, 3, 2, 2, 1, 3] * 3
_ORDINAL_JUDGE = [1, 2, 3, 2, 2, 3, 2, 1, 1, 3] * 3


@pytest.mark.parametrize("level", ["nominal", "ordinal", "interval"])
@pytest.mark.parametrize("make", [
    iter, lambda xs: (x for x in xs), lambda xs: map(int, xs),
], ids=["iter", "generator", "map"])
def test_one_shot_judge_labels_are_read_once(level, make):
    from evalaudit import judge_validation

    expected = judge_validation(_ORDINAL_HUMAN, _ORDINAL_JUDGE, level=level,
                                seed=0, n_boot=200)
    r = audit(judge={"human": make(_ORDINAL_HUMAN),
                     "judge": make(_ORDINAL_JUDGE)},
              config={"seed": 0, "n_boot": 200, "level": level})
    f = _one(r, "judge")
    assert f.result.n_items == 30
    assert f.result.agreement == expected.agreement
    assert (f.result.ci_low, f.result.ci_high) == (
        expected.ci_low, expected.ci_high)


def test_one_shot_preferences_and_lengths_are_read_once(length_biased):
    expected = _one(audit(judge=length_biased, config={"seed": 1}), "length")
    r = audit(judge={
        "preferences": iter(length_biased["preferences"]),
        "lengths": iter(length_biased["lengths"].tolist()),
        "human_preferences": iter(length_biased["human_preferences"]),
    }, config={"seed": 1})
    assert _one(r, "length").detail == expected.detail


# --------------------------------------------------------------------------
# INP-14. A setting that is not a number is told it must be one
# --------------------------------------------------------------------------

@pytest.mark.parametrize("field, value, usual", [
    ("power", "0.8", "0.8"), ("alpha", "0.05", "0.05"),
])
def test_a_setting_that_is_not_a_number_is_told_so(field, value, usual):
    with pytest.raises(ValueError) as refused:
        audit(scores=[1, 0, 1, 1], config={field: value})
    message = str(refused.value)
    assert message == (
        f"{field} must be a number in (0, 1), got {value!r} "
        f"({type(value).__name__}). Pass it as a number, such as {usual}"
    )


@pytest.mark.parametrize("value, message", [
    ("0.95", "confidence must be in (0, 1), got '0.95', which is not a "
             "number. Pass the level as a number, such as 0.95"),
    (None, "confidence must be in (0, 1), got None, which is not a number. "
           "Pass the level as a number, such as 0.95"),
    (True, "confidence must be in (0, 1), got True"),
])
def test_a_confidence_that_is_not_a_number_is_told_so(value, message):
    """Since wave 7 audit reads confidence with the check every module
    runs, so the refusal is the one score_ci gives. True is a number to
    that check, read as 1, which is out of range."""
    with pytest.raises(ValueError) as refused:
        audit(scores=[1, 0, 1, 1], config={"confidence": value})
    assert str(refused.value) == message


# --------------------------------------------------------------------------
# API-3. Judge labels are refused only where the module would refuse them
# --------------------------------------------------------------------------

_STRING_HUMAN = ["1", "2", "3", "2", "1", "3", "2", "2", "1", "3"] * 3
_STRING_JUDGE = ["1", "2", "3", "2", "2", "3", "2", "1", "1", "3"] * 3


@pytest.mark.parametrize("level", ["ordinal", "interval"])
def test_numeric_string_judge_labels_are_read_as_numbers(level):
    """judge_validation reads '1', '2' and '3' as 1, 2 and 3 at these
    levels, and so does audit. The reference alpha comes from the
    krippendorff package on the numbers."""
    import krippendorff

    reference = krippendorff.alpha(
        reliability_data=[[float(v) for v in _STRING_HUMAN],
                          [float(v) for v in _STRING_JUDGE]],
        level_of_measurement=level,
    )
    f = _one(audit(judge={"human": _STRING_HUMAN, "judge": _STRING_JUDGE},
                   config={"seed": 0, "level": level}), "judge")
    assert f.result.level == level
    assert f.result.agreement == pytest.approx(reference, abs=1e-12)


def test_a_word_among_numeric_strings_is_named():
    human = ["1", "2", "3", "good"] * 5
    judge = ["1", "2", "3", "3"] * 5
    with pytest.raises(ValueError) as refused:
        audit(judge={"human": human, "judge": judge},
              config={"seed": 0, "judge_level": "ordinal"})
    assert str(refused.value).startswith(
        "human labels must be numbers at judge_level='ordinal', got the "
        "string 'good'."
    )


# --------------------------------------------------------------------------
# AUD-C1, AUD-C2, AUD-C10, STATS-04. What the power check calls out of reach
#
# A measured discordance rate is an estimate. An effect above it is not
# ruled out by it, so the eval stays underpowered for that effect and the
# finding stays critical. Only a rate that was supplied or assumed can put
# an effect out of reach. On an independent design an effect is out of
# reach only when neither a rise nor a drop of that size fits between 0 and
# 1. Less evidence must never earn a milder finding.
# --------------------------------------------------------------------------

_POWER_RANK = {"info": 0, "warning": 1, "critical": 2}
_UNDERPOWERED = "This eval had under 80% power for the effect at issue"
_OUT_OF_REACH = "The effect at issue is out of reach for this design"


def _c1_scores(k_new, k_old):
    """40 pairs. new alone passes k_new, old alone passes k_old, both pass
    the last 20, and both fail the rest."""
    a = np.zeros(40, int)
    b = np.zeros(40, int)
    a[:k_new] = 1
    b[k_new:k_new + k_old] = 1
    a[20:] = 1
    b[20:] = 1
    return {"new": a, "old": b}


def _c1_audit(k_new, k_old):
    return audit(scores=_c1_scores(k_new, k_old), config={
        "effect_of_interest": 0.10, "paired": True,
        "claims_direction": False, "seed": 0,
    })


def test_a_measured_rate_below_the_effect_keeps_the_critical_finding():
    """3 discordant pairs of 40 read 'out of reach' as a warning, and the
    summary said no problem left the conclusion unsupported."""
    r = _c1_audit(2, 1)
    f = _one(r, "power")
    assert f.result.discordance_rate == 3 / 40
    assert f.severity == "critical"
    assert f.title == _UNDERPOWERED
    assert "out of reach" not in f.detail
    assert "no number of items finds it" not in f.detail
    assert r.severity_counts["critical"] >= 1
    assert "No critical findings" not in r.summary()
    # The margin's own interval includes the effect, so nothing in the
    # report rules a 10-point effect out.
    c = _one(r, "compare").result
    assert c.ci_low < 0.10 < c.ci_high


def test_the_measured_rate_note_gives_the_exact_upper_bound():
    f = _one(_c1_audit(2, 1), "power")
    upper = _cp_upper(3, 40)
    assert upper == pytest.approx(0.2039, abs=1e-4)
    assert (
        f"The discordance rate was measured from these scores. It is 7.5%, "
        f"3 discordant pairs out of 40, and a paired difference cannot "
        f"exceed it. That rate is an estimate, and the true rate may be "
        f"higher. Its exact upper bound at 95% confidence is "
        f"{upper * 100:.1f}%."
    ) in f.detail
    assert "Supply the rate the eval produced" not in f.detail
    assert "No size is quoted" in f.detail
    assert f.result.n_for_reference is None


def test_fewer_discordant_pairs_never_soften_the_power_finding():
    """From most discordant pairs to fewest, severity never falls."""
    cases = [(4, 2), (3, 3), (2, 2), (3, 0), (2, 1), (1, 1), (1, 0)]
    ranks = []
    for k_new, k_old in cases:
        f = _one(_c1_audit(k_new, k_old), "power")
        ranks.append(_POWER_RANK[f.severity])
        assert f.title == _UNDERPOWERED, (k_new, k_old, f.title)
    assert ranks == sorted(ranks)


def test_an_established_margin_is_not_called_out_of_reach_by_its_rate():
    """8 of 20 pairs discordant, all one way. The margin interval runs from
    about 17% to 61%, which includes the 45-point effect."""
    a = np.zeros(20, int)
    b = np.zeros(20, int)
    a[:8] = 1
    r = audit(scores={"new": a, "old": b}, config={
        "effect_of_interest": 0.45, "paired": True, "claimed_winner": "new",
        "seed": 0,
    })
    f = _one(r, "power")
    c = _one(r, "compare").result
    assert c.ci_low < 0.45 < c.ci_high
    assert "out of reach" not in f.detail
    assert "no number of items finds it" not in f.detail
    upper = _cp_upper(8, 20)
    assert upper == pytest.approx(0.6395, abs=1e-4)
    assert (
        f"It is 40%, 8 discordant pairs out of 20, and a paired difference "
        f"cannot exceed it. That rate is an estimate, and the true rate may "
        f"be higher. Its exact upper bound at 95% confidence is "
        f"{upper * 100:.1f}%."
    ) in f.detail
    assert (
        "The interval on the margin includes the effect at issue, so it "
        "cannot tell whether the margin reaches it."
    ) in f.detail


def test_an_assumed_rate_below_the_effect_is_still_out_of_reach():
    """One system, no rate supplied, so 30% is assumed. Only the caller can
    say the rate is higher."""
    r = audit(scores={"only": _scores(60, 30, 2)},
              config={"seed": 1, "effect_of_interest": 0.5})
    f = _one(r, "power")
    assert f.result.discordance_assumed is True
    assert f.severity == "warning"
    assert f.title == _OUT_OF_REACH
    assert "Supply the rate the eval produced" in f.detail


def _c2_scores(per_group, new_rate=0.75, old_rate=0.80):
    k_new = int(round(new_rate * per_group))
    k_old = int(round(old_rate * per_group))
    return {
        "new": np.r_[np.ones(k_new, int), np.zeros(per_group - k_new, int)],
        "old": np.r_[np.ones(k_old, int), np.zeros(per_group - k_old, int)],
    }


def _c2_audit(per_group, effect=0.30, **extra):
    return audit(scores=_c2_scores(per_group), config={
        "paired": False, "effect_of_interest": effect,
        "claims_direction": False, "seed": 0, **extra,
    })


def test_an_independent_effect_that_fits_as_a_drop_is_sized_as_one():
    """75% against 80%, 20 a group, effect 30 points. 80% + 30 passes 100%,
    and 80% - 30 is 50%."""
    r = _c2_audit(20)
    f = _one(r, "power")
    c = _one(r, "compare").result
    assert c.ci_low < -0.30 < c.ci_high
    assert f.severity == "critical"
    assert f.title == _UNDERPOWERED
    assert "out of reach" not in f.detail
    from statsmodels.stats.proportion import (
        samplesize_proportions_2indep_onetail,
    )

    drop = _two_proportion_items(-0.30, 0.80)
    assert drop == 2 * math.ceil(samplesize_proportions_2indep_onetail(
        -0.30, 0.80, 0.8, alternative="two-sided"
    ))
    assert f.result.n_for_reference == drop
    assert (
        "On an 80% baseline a rise of 30 points would put the other pass "
        "rate above 100%, so the effect is sized as a drop."
    ) in f.detail
    assert "No critical findings" not in r.summary()


def test_fewer_items_never_soften_the_independent_power_finding():
    ranks = [
        _POWER_RANK[_one(_c2_audit(m), "power").severity]
        for m in (200, 100, 50, 20, 10)
    ]
    assert ranks == sorted(ranks)
    assert ranks[-1] == _POWER_RANK["critical"]


def test_an_observed_drop_is_never_called_out_of_reach():
    """new 45%, old 80%, 100 a group. The margin is a measured 35-point
    drop, so a 30-point effect cannot be out of reach."""
    r = audit(scores={
        "new": np.r_[np.ones(45, int), np.zeros(55, int)],
        "old": np.r_[np.ones(80, int), np.zeros(20, int)],
    }, config={"paired": False, "effect_of_interest": 0.30,
               "claimed_winner": "old", "seed": 0})
    c = _one(r, "compare").result
    assert c.ci_high < 0 and c.ci_low < -0.30 < c.ci_high
    f = _one(r, "power")
    assert "out of reach" not in f.detail
    assert f.result.n_for_reference == _two_proportion_items(-0.30, 0.80)


def test_an_independent_effect_impossible_both_ways_is_out_of_reach():
    scores = {"A": [1] * 80 + [0] * 20, "B": [1, 0, 1, 1, 1] * 20}
    f = _one(audit(scores=scores, config={
        "seed": 1, "paired": False, "effect_of_interest": 0.9,
    }), "power")
    assert f.severity == "warning"
    assert f.title == _OUT_OF_REACH
    assert (
        "An effect of 90 points is out of reach for this design. On an 80% "
        "baseline a rise that large would put the other pass rate above "
        "100%, and a drop that large would put it below 0%."
    ) in f.detail
    assert f.result.n_for_reference is None


def _two_proportion_root(per_group, baseline, sign, alpha=0.05, power=0.8):
    """The smallest change one way reaching the power, by bisection.

    sign is +1 for a rise and -1 for a drop. Bisects the unrounded pooled
    size per group, written out again here, against the group size.
    """
    z = scipy_stats.norm.ppf(1 - alpha / 2)
    z_beta = scipy_stats.norm.ppf(power)

    def per_group_needed(d):
        second = baseline + sign * d
        pooled = (baseline + second) / 2
        root = (z * math.sqrt(2 * pooled * (1 - pooled))
                + z_beta * math.sqrt(baseline * (1 - baseline)
                                     + second * (1 - second)))
        return root ** 2 / d ** 2

    lo, hi = 1e-9, 1 - baseline if sign > 0 else baseline
    for _ in range(200):
        mid = (lo + hi) / 2
        if per_group_needed(mid) > per_group:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def test_a_near_ceiling_reference_reports_the_drop_the_eval_could_find():
    """97% against 96%, 100 a group, no stated effect."""
    r = audit(scores={"new": [1] * 97 + [0] * 3, "old": [1] * 96 + [0] * 4},
              config={"paired": False, "seed": 0})
    f = _one(r, "power")
    drop = _two_proportion_root(100, 0.96, -1)
    assert drop == pytest.approx(0.11750, abs=1e-4)
    assert "no difference of any size" not in f.detail
    assert (
        f"the smallest difference it could have found is a drop of "
        f"{drop * 100:.1f} points."
    ) in f.detail


def test_one_system_on_an_independent_design_is_sized_on_two_groups():
    """One system of 100 items read as '100 items, 50 in each group'."""
    a = np.r_[np.ones(60, int), np.zeros(40, int)]
    f = _one(audit(scores=a, config={
        "seed": 0, "paired": False, "effect_of_interest": 0.1,
    }), "power")
    assert f.result.n == 200
    assert f.result.n_per_group == 100
    assert "50 in each group" not in f.detail
    assert (
        "Only one system was scored, on 100 items. The figures above are for "
        "comparing it with a second system scored on 100 items of its own, "
        "200 items in all."
    ) in f.detail
    rise = _two_proportion_root(100, 0.6, +1)
    assert rise == pytest.approx(0.182, abs=1e-3)
    assert f.result.difference == pytest.approx(rise, rel=1e-6)
    assert f.result.n_for_reference == _two_proportion_items(0.1, 0.6)
    assert f.severity == "critical"


# --------------------------------------------------------------------------
# 0.7.0. One order check, shared with compare_paired, for the scores and
# the judge inputs (API-1, INP-05, INP-08, INP-17).
# --------------------------------------------------------------------------

def test_audit_pairs_a_nullable_index_with_a_numpy_one():
    """The same labels in the same order. audit used to refuse these as
    'a different order', and compare_paired crashed with IndexError."""
    a = pd.Series([1, 0, 1, 1, 0, 1], index=pd.Index(range(6), dtype="Int64"))
    b = pd.Series([0, 0, 1, 0, 0, 1], index=pd.Index(range(6)))
    by_series = audit(scores={"a": a, "b": b}, config={"seed": 0})
    by_arrays = audit(scores={"a": a.to_numpy(), "b": b.to_numpy()},
                      config={"seed": 0})
    assert by_series.summary() == by_arrays.summary()


def test_audit_refuses_nan_labels_in_another_order():
    """compare_paired refused these and audit paired them, because a
    Counter keys every NaN separately."""
    a = pd.Series([1, 0, 1, 1, 0, 1, 1, 0],
                  index=[np.nan, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    b = pd.Series([0, 0, 1, 0, 0, 1, 1, 1],
                  index=[7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, np.nan])
    with pytest.raises(ValueError) as refused:
        audit(scores={"A": a, "B": b}, config={"seed": 0})
    assert str(refused.value).startswith(
        "scores for A and B must be in the same item order for a paired "
        "comparison, got two pandas Series whose indexes hold the same labels "
        "in a different order."
    )


def test_audit_refuses_scores_sharing_most_labels_in_another_order():
    rng = np.random.default_rng(1)
    ids = [f"q{i:03d}" for i in range(200)]
    new = pd.Series(rng.integers(0, 2, 200), index=ids)
    old = new.sample(frac=1, random_state=0)
    old = old.rename(index={old.index[0]: "q999"})
    with pytest.raises(ValueError) as refused:
        audit(scores={"new": new, "old": old}, config={"seed": 0})
    message = str(refused.value)
    assert "share labels but hold them at different positions" in message
    assert "paired=False" in message
    audit(scores={"new": new, "old": old}, config={"seed": 0, "paired": False})


def test_audit_refuses_judge_labels_in_another_order():
    ids = [f"q{i}" for i in range(12)]
    labels = ["pass", "pass", "fail", "pass", "fail", "fail", "pass", "fail",
              "pass", "pass", "fail", "fail"]
    human = pd.Series(labels, index=ids)
    with pytest.raises(ValueError) as refused:
        audit(judge={"human": human, "judge": human.sort_index()},
              config={"seed": 0, "n_boot": 200})
    assert str(refused.value).startswith(
        "human and judge must list the items in the same order"
    )
    r = audit(judge={"human": human, "judge": human.copy()},
              config={"seed": 0, "n_boot": 200})
    assert _one(r, "judge").result.agreement == pytest.approx(1.0)


def test_audit_refuses_judge_preferences_in_another_order():
    ids = [f"p{i}" for i in range(12)]
    prefs = pd.Series([1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1], index=ids)
    lengths = np.column_stack([np.arange(12) + 10, np.full(12, 15)])
    with pytest.raises(ValueError, match="preferences and human_preferences"):
        audit(judge={"preferences": prefs, "lengths": lengths,
                     "human_preferences": prefs.sort_index()})


# --------------------------------------------------------------------------
# 0.7.0. A paired margin on fewer than 6 items that differ, at 95%, has no
# interval (AUD-C6). Two items used to give the interval from the smaller
# difference to the larger, and with no true difference 23% of such audits
# read 'supports the claimed winner'.
# --------------------------------------------------------------------------

def test_a_two_item_paired_audit_cannot_support_a_claimed_winner():
    r = audit(scores={"new": [0.5, 0.7], "old": [0.2, 0.1]},
              config={"claimed_winner": "new", "seed": 0})
    f = _one(r, "compare")
    assert f.title == UNTESTABLE_TITLE
    assert f.severity == "critical"
    assert f.answered is False
    assert "new and old must differ on at least 6 items" in f.detail
    assert "a and b" not in f.detail


def test_a_small_independent_audit_cannot_support_a_claimed_winner():
    r = audit(scores={"new": [0.5, 0.7, 0.9], "old": [0.2, 0.1, 0.15]},
              config={"claimed_winner": "new", "seed": 0, "paired": False})
    f = _one(r, "compare")
    assert f.title == UNTESTABLE_TITLE
    assert "new and old must hold enough items" in f.detail


# ==========================================================================
# 0.7.0 wave 6. Residual review items on the audit text.
# ==========================================================================

# --------------------------------------------------------------------------
# AUD-C3, module side. The summary carried in a below-the-line finding
# said agreement may not fall short of the lines, beside 0.0% accuracy.
# --------------------------------------------------------------------------

FALLS_SHORT_WORDS = ("does not mean it falls short", "does not mean they fall")
SITS_BELOW_THE_FLOOR = (
    "The alpha itself sits below 0.667, the conventional floor for drawing "
    "any conclusion from coded data."
)


@pytest.mark.parametrize("n_boot", [1000, 0])
def test_an_inverted_judge_finding_never_says_it_may_not_fall_short(n_boot):
    r = audit(judge=_inverted_judge(),
              config={"seed": 0, "n_boot": n_boot})
    f = _one(r, "judge")
    assert f.title == JUDGE_BELOW_TITLE
    assert (f.severity, f.answered) == ("warning", True)
    assert f.result.summary() in f.detail
    assert SITS_BELOW_THE_FLOOR in f.detail
    for words in FALLS_SHORT_WORDS:
        assert words not in f.detail


@pytest.mark.parametrize("n_boot", [1000, 0])
def test_a_never_agreeing_rater_finding_never_says_it_may_not_fall_short(
        n_boot):
    r = audit(ratings=_raters_who_never_agree(),
              config={"seed": 0, "n_boot": n_boot})
    f = _one(r, "agreement")
    assert f.title == AGREEMENT_BELOW_TITLE
    assert f.result.summary() in f.detail
    assert SITS_BELOW_THE_FLOOR in f.detail
    for words in FALLS_SHORT_WORDS:
        assert words not in f.detail


# --------------------------------------------------------------------------
# A borderline margin said how the interval and the test part in the lead,
# and the comparison summary it carries word for word said it again.
# --------------------------------------------------------------------------

def _borderline_lead(interval, test):
    return (
        f"This is the margin between new and old. Its interval is {interval} "
        f"and its test is {test}, two procedures that can disagree near zero. "
        f"The summary that follows ends with the test's result and what it "
        f"means for the direction."
    )


@pytest.mark.parametrize("config, extra", [
    ({}, ""),
    ({"claims_direction": False}, ""),
    ({"claimed_winner": "new"},
     " The interval points toward new, the claimed winner."),
], ids=["direction", "no-direction", "winner"])
def test_a_borderline_finding_says_how_the_two_part_once(config, extra):
    a, b = _paired(39, 23, 0, 200)
    r = audit(scores={"new": a, "old": b},
              config={"seed": 0, "paired": True, **config})
    f = _one(r, "compare")
    summary = f.result.summary()
    assert f.result.p_value == pytest.approx(_mcnemar_p(39, 23))
    assert summary.endswith(
        "The test and the interval disagree about zero, so read the "
        "direction as borderline until more items settle it."
    )
    assert f.detail == (
        _borderline_lead("Tango's score interval", "McNemar's test") + extra
        + " In the summary that follows, System A is new and System B is "
        "old. " + summary + " " + BORDERLINE_ACTION
    )
    assert f.detail.count("disagree about zero") == 1
    assert f.detail.count("does not reject") == 1
    assert "excludes zero" not in f.detail


def test_a_borderline_finding_on_a_test_that_rejects_says_it_once():
    comparison = ComparisonResult(
        difference=0.05, ci_low=-0.001, ci_high=0.1, p_value=0.04, n=100,
        method="bootstrap", binary=False, paired=True,
    )
    f = _compare_finding(comparison, dict.fromkeys(["new", "old"]),
                         AuditConfig(paired=True))
    assert f.title == BORDERLINE_TITLE
    assert f.detail == (
        _borderline_lead(
            "the percentile bootstrap interval",
            "the bootstrap p-value read from the same resamples",
        )
        + " " + comparison.summary() + " " + BORDERLINE_ACTION
    )
    assert f.detail.count("rejects") == 1
    assert f.detail.count("disagree about zero") == 1


def test_a_borderline_finding_with_no_p_value_says_it_once():
    comparison = ComparisonResult(
        difference=0.2, ci_low=0.01, ci_high=0.39, p_value=float("nan"),
        n=60, method="t", binary=False, paired=False,
    )
    f = _compare_finding(comparison, dict.fromkeys(["new", "old"]),
                         AuditConfig(paired=False))
    assert f.title == BORDERLINE_TITLE
    assert f.detail.startswith(
        _borderline_lead("the Welch interval", "Welch's t test") + " "
    )
    assert comparison.summary() in f.detail
    assert f.detail.count("gave no p-value") == 1
    assert "does not reject" not in f.detail


# --------------------------------------------------------------------------
# The audit, AuditConfig and n_boot docstrings against what the code does
# --------------------------------------------------------------------------

def _flat(doc):
    return " ".join(doc.split())


def test_the_audit_docstring_gives_the_order_check_as_it_runs():
    text = _flat(audit.__doc__)
    assert "The index of a pandas Series is not read" not in text
    assert "hold the same labels in a different order are refused" not in text
    assert (
        "When the comparison would be paired and the two indexes hold a "
        "shared label at different positions, audit refuses them and names "
        "both systems"
    ) in text
    assert (
        "Indexes that share no label, such as a default RangeIndex beside "
        "item ids, pair by position."
    ) in text
    assert (
        "human with judge and with slices, and preferences with "
        "human_preferences and with lengths"
    ) in text


def test_the_audit_docstring_gives_the_separated_fit_rule():
    text = _flat(audit.__doc__)
    assert "A separated fit is flagged with its direction." not in text
    assert (
        "counts only when a judge that ignores length would split them that "
        "cleanly with exact probability at most 1 - confidence"
    ) in text
    assert "2 / C(n, k)" in text


def test_the_audit_docstring_gives_the_position_minimum():
    text = _flat(audit.__doc__)
    assert (
        "When too few judgements picked a side for any outcome to reject at "
        "the report's confidence, 6 at 95%, the finding says the check "
        "could not be made"
    ) in text
    # The 6 is the first n with 2 * 0.5 ** n below 0.05.
    assert min(n for n in range(1, 20) if 2 * 0.5 ** n < 0.05) == 6


def test_the_audit_docstring_reads_a_borderline_margin_as_null_for_power():
    text = _flat(audit.__doc__)
    assert (
        "When the margin's interval includes zero, the margin is borderline, "
        "or there is no comparison to read"
    ) in text


def test_the_docstrings_give_the_resample_floor():
    text = _flat(audit.__doc__)
    assert (
        "An n_boot that leaves less than one resample in each tail of the "
        "interval is refused"
    ) in text
    config = _flat(AuditConfig.__doc__)
    assert "The default of 1000 is below that floor above 99.8% confidence" \
        in config
    # 2 / (1 - c) passes 1000 only when 1 - c is below 0.002. At 99.85%
    # it is 2 / 0.0015, which rounds up to 1334.
    assert math.ceil(2 / 0.0015) == 1334
    with pytest.raises(ValueError, match="at least 1334 at"):
        audit(scores=WINS, config={"confidence": 0.9985, "seed": 0})
    ran = audit(scores=WINS, config={"confidence": 0.998, "seed": 0})
    assert ran.config.n_boot == 1000


def test_the_n_boot_check_does_not_claim_its_messages_are_from_0_6_0():
    from evalaudit._types import _check_n_boot

    text = _flat(_check_n_boot.__doc__)
    assert "Each message keeps its first sentence from 0.6.0" not in text
    assert "n_boot must not be negative" in text


# --------------------------------------------------------------------------
# INP-19, audit part. System names that print as nothing, or as each other
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["", " ", "\t", "  \n "])
def test_a_blank_system_name_is_refused(name):
    with pytest.raises(ValueError) as refused:
        audit(scores={name: [1, 0, 1, 1], "old": [0, 0, 1, 0]})
    assert str(refused.value) == (
        f"system names must not be empty or only whitespace, got {name!r}. "
        f"Name each system with the text the report should print for it"
    )


def test_a_single_blank_system_is_refused_too():
    with pytest.raises(ValueError, match="must not be empty or only"):
        audit(scores={"": [1, 0, 1, 1]})


@pytest.mark.parametrize("first, second", [
    ("A", "A "), (" A", "A"), ("A\t", " A"),
])
def test_names_that_match_once_trimmed_are_refused(first, second):
    with pytest.raises(ValueError) as refused:
        audit(scores={first: [1, 0, 1, 1], second: [0, 0, 1, 0]})
    assert str(refused.value) == (
        f"system names must stay distinct once leading and trailing "
        f"whitespace is removed, got {first!r} and {second!r}, which both "
        f"read as 'A'. Rename one of them"
    )


def test_a_name_with_outer_whitespace_and_no_twin_is_kept():
    r = audit(scores={"A ": [1, 0, 1, 1, 0, 1], "B": [0, 0, 1, 0, 1, 0]},
              config={"seed": 0})
    titles = [f.title for f in _by_check(r, "scores")]
    assert "Score interval for A " in titles


def test_names_are_checked_before_the_order_of_the_items():
    """A blank name would otherwise print as nothing in the order refusal."""
    first = pd.Series([1, 0, 1, 1], index=["a", "b", "c", "d"])
    second = first.iloc[::-1]
    with pytest.raises(ValueError) as refused:
        audit(scores={"": first, "old": second})
    assert str(refused.value).startswith(
        "system names must not be empty or only whitespace"
    )


def test_names_that_collide_as_text_keep_their_message():
    """The text collision is found first, so its message is unchanged even
    with a name that matches only once trimmed further on."""
    with pytest.raises(ValueError) as refused:
        audit(scores={1: [1, 0, 1, 1], "1": [0, 0, 1, 0], "1 ": [1, 1, 0, 0]})
    assert str(refused.value) == (
        "system names must stay distinct when read as text, got 1 and '1', "
        "which both read as '1'. Rename one of them"
    )
    with pytest.raises(ValueError) as refused:
        audit(scores={1: [1, 0, 1, 1], "1 ": [0, 0, 1, 0]})
    assert str(refused.value) == (
        "system names must stay distinct once leading and trailing "
        "whitespace is removed, got 1 and '1 ', which both read as '1'. "
        "Rename one of them"
    )


# --------------------------------------------------------------------------
# 0.7.0 wave 7. audit runs the order check on every pair of judge inputs
# that pair by position, whatever type the first one has. With human as a
# list, a slices Series in another order was paired with the wrong items,
# and the critical slice finding dropped to a warning. With preferences as
# a list, a length frame in another order turned a length warning into a
# pass.
# --------------------------------------------------------------------------

def _sliced_judge():
    rng = np.random.default_rng(0)
    n = 120
    ids = [f"q{i:03d}" for i in range(n)]
    human = rng.integers(0, 2, n)
    judge = human.copy()
    judge[60:] = rng.integers(0, 2, 60)
    slices = pd.Series(["easy"] * 60 + ["hard"] * 60, index=ids)
    return list(human), pd.Series(judge, index=ids), slices


def test_audit_compares_judge_and_slices_when_human_is_a_list():
    human, judge, slices = _sliced_judge()
    aligned = audit(judge={"human": human, "judge": judge, "slices": slices},
                    config={"seed": 0})
    as_arrays = audit(
        judge={"human": human, "judge": judge.to_numpy(),
               "slices": slices.to_numpy()},
        config={"seed": 0},
    )
    assert aligned.summary() == as_arrays.summary()
    assert _one(aligned, "judge").title == (
        "The judge comes apart on one slice of the data"
    )
    shuffled = slices.sample(frac=1, random_state=1)
    with pytest.raises(ValueError) as refused:
        audit(judge={"human": human, "judge": judge, "slices": shuffled},
              config={"seed": 0})
    assert str(refused.value).startswith(
        "judge and slices must list the items in the same order, got two "
        "pandas Series whose indexes hold the same labels in a different "
        "order."
    )
    with pytest.raises(ValueError, match="^judge and slices must list"):
        audit(judge={"human": human, "judge": judge.iloc[::-1],
                     "slices": slices}, config={"seed": 0})


def _length_pairs_by_id():
    rng = np.random.default_rng(2)
    n = 200
    ids = [f"p{i}" for i in range(n)]
    lengths = rng.integers(50, 600, (n, 2)).astype(float)
    difference = lengths[:, 0] - lengths[:, 1]
    humans = (rng.random(n) < 0.5).astype(int)
    picks = humans.copy()
    flip = rng.random(n) < 0.3
    picks[flip] = (difference[flip] > 0).astype(int)
    frame = pd.DataFrame(lengths, index=ids, columns=["a", "b"])
    return list(picks), frame, pd.Series(humans, index=ids)


def test_audit_compares_lengths_and_human_picks_when_picks_are_a_list():
    picks, lengths, humans = _length_pairs_by_id()
    aligned = audit(
        judge={"preferences": picks, "lengths": lengths,
               "human_preferences": humans},
        config={"seed": 0},
    )
    as_arrays = audit(
        judge={"preferences": picks, "lengths": lengths.to_numpy(),
               "human_preferences": humans.to_numpy()},
        config={"seed": 0},
    )
    assert aligned.summary() == as_arrays.summary()
    for shuffled in (
        {"lengths": lengths.sample(frac=1, random_state=3),
         "human_preferences": humans},
        {"lengths": lengths,
         "human_preferences": humans.sample(frac=1, random_state=3)},
    ):
        with pytest.raises(ValueError) as refused:
            audit(judge={"preferences": picks, **shuffled},
                  config={"seed": 0})
        assert str(refused.value).startswith(
            "lengths and human_preferences must list the items in the same "
            "order, got a pandas DataFrame and a pandas Series whose indexes "
            "hold the same labels in a different order."
        )


# --------------------------------------------------------------------------
# 0.7.0 wave 7. audit refuses a judge input that is not one label per item
# with the module's own message at every judge level. At ordinal and
# interval it read a frame's column names or a dict's keys as word labels
# first, and said "human labels must be numbers at level='ordinal', got the
# string 'h'" about labels that were numbers.
# --------------------------------------------------------------------------

H12 = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 2, 3]
J12 = [1, 2, 3, 4, 4, 1, 2, 3, 5, 5, 2, 3]
NOT_ONE_LABEL = "must be one-dimensional, one label per item, got"

CONTAINER_JUDGE_INPUTS = [
    ("human", lambda: pd.DataFrame({"h": H12}), H12, J12,
     f"human {NOT_ONE_LABEL} a DataFrame of shape (12, 1). Pass the one "
     f"column that holds the labels, such as df['label']"),
    ("human", lambda: dict(zip("abcdefghijkl", H12)), H12, J12,
     f"human {NOT_ONE_LABEL} a dict. Python reads a mapping as its keys, "
     f"which are not the labels. Pass the labels in item order, as a list or "
     f"as pd.Series(mapping)"),
    ("human", lambda: {"a", "b", "c"}, H12, J12,
     f"human {NOT_ONE_LABEL} a set. A set has no order, so it cannot say "
     f"which item each label belongs to. Pass a list in item order"),
    ("judge", lambda: "abcdefghijkl", H12, J12,
     f"judge {NOT_ONE_LABEL} a single value of type str. Pass a list or "
     f"array with one label for each item"),
    ("judge", lambda: bytearray(b"abcdefghijkl"), H12, J12,
     f"judge {NOT_ONE_LABEL} a single value of type bytearray. Pass a list "
     f"or array with one label for each item"),
]


@pytest.mark.parametrize("config", [
    {"level": "nominal"}, {"level": "ordinal"}, {"level": "interval"},
    {"level": "nominal", "judge_level": "ordinal"},
], ids=["nominal", "ordinal", "interval", "judge_level"])
@pytest.mark.parametrize(
    "side, make, human, judge, message", CONTAINER_JUDGE_INPUTS,
    ids=["frame", "dict", "set", "str", "bytearray"],
)
def test_audit_refuses_a_judge_container_alike_at_every_level(
    config, side, make, human, judge, message
):
    data = {"human": list(human), "judge": list(judge)}
    data[side] = make()
    with pytest.raises(ValueError) as refused:
        audit(judge=data, config={"seed": 0, **config})
    assert str(refused.value) == message


def test_a_judge_frame_is_refused_as_a_frame_before_its_order_is_read():
    ids = [f"q{i}" for i in range(12)]
    human = pd.DataFrame({"h": H12}, index=ids)
    judge = pd.Series(J12, index=ids).iloc[::-1]
    with pytest.raises(ValueError) as refused:
        audit(judge={"human": human, "judge": judge}, config={"seed": 0})
    assert str(refused.value).startswith(
        f"human {NOT_ONE_LABEL} a DataFrame of shape (12, 1)."
    )
    slices = pd.DataFrame({"s": ["x", "y"] * 6}, index=ids).iloc[::-1]
    with pytest.raises(ValueError) as refused:
        audit(judge={"human": H12, "judge": pd.Series(J12, index=ids),
                     "slices": slices}, config={"seed": 0})
    assert str(refused.value).startswith(
        f"slices {NOT_ONE_LABEL} a DataFrame of shape (12, 1)."
    )


def test_audit_still_names_word_labels_at_an_ordinal_level():
    words = [np.array(w) for w in ["good", "bad"] * 6]
    with pytest.raises(ValueError) as refused:
        audit(judge={"human": words, "judge": J12},
              config={"seed": 0, "level": "ordinal"})
    assert str(refused.value).startswith(
        "human labels must be numbers at level='ordinal', got the string "
        "'good'."
    )


# --------------------------------------------------------------------------
# 0.7.0 wave 7. audit reads masked and 0-d judge labels as the module does.
# --------------------------------------------------------------------------

def test_audit_sets_a_masked_judge_label_aside():
    human = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1] * 3
    judge = [1, 0, 0, 1, 0, 1, 0, 1, 1, 1] * 3
    mask = [0, 0, 1] + [0] * 27
    for level in ("nominal", "ordinal"):
        r = audit(judge={"human": np.ma.array(human, mask=mask),
                         "judge": judge},
                  config={"seed": 0, "level": level})
        with_none = audit(
            judge={"human": [None if m else v for v, m in zip(human, mask)],
                   "judge": judge},
            config={"seed": 0, "level": level},
        )
        result = _one(r, "judge").result
        assert result.n_dropped == 1
        assert result.n_items == 29
        assert r.summary() == with_none.summary()


def test_audit_reads_zero_dimensional_judge_labels_as_their_values():
    human = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1] * 3
    judge = [1, 0, 0, 1, 0, 1, 0, 1, 1, 1] * 3
    wrapped = audit(judge={"human": [np.array(v) for v in human],
                           "judge": judge},
                    config={"seed": 0, "level": "ordinal"})
    plain = audit(judge={"human": human, "judge": judge},
                  config={"seed": 0, "level": "ordinal"})
    assert wrapped.summary() == plain.summary()


# --------------------------------------------------------------------------
# 0.7.0 wave 7. A missing value inside a MultiIndex label counts as the same
# label on both sides, so a reversed MultiIndex holding NaN gets the
# wording for the same labels in a different order.
# --------------------------------------------------------------------------

def test_audit_reads_a_reversed_multiindex_with_nan_as_the_same_labels():
    index = pd.MultiIndex.from_arrays([[np.nan, 1, 2, 3, 4, 5, 6, 7], [0] * 8])
    a = pd.Series([1, 0, 1, 1, 0, 1, 1, 0], index=index)
    b = pd.Series([0, 0, 1, 0, 0, 1, 1, 1], index=index[::-1])
    with pytest.raises(ValueError) as refused:
        audit(scores={"A": a, "B": b}, config={"seed": 0})
    assert str(refused.value).startswith(
        "scores for A and B must be in the same item order for a paired "
        "comparison, got two pandas Series whose indexes hold the same labels "
        "in a different order."
    )


# --------------------------------------------------------------------------
# 0.7.0 wave 7. The score functions take a list, tuple, 1-D array or pandas
# Series. A generator or an iterator was refused as "a single value of type
# generator", which it is not. The label functions read one once, and the
# score functions now say what they take instead.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("make", [
    lambda: (x for x in [1, 0, 1, 1, 0, 1]),
    lambda: iter([1, 0, 1, 1, 0, 1]),
    lambda: map(int, "101101"),
], ids=["generator", "list_iterator", "map"])
def test_scores_given_as_an_iterator_are_refused_in_words_that_fit(make):
    from evalaudit import compare_independent, compare_paired, score_ci
    kind = type(make()).__name__
    tail = (
        f"must be a list, tuple, 1-D array or pandas Series, one score per "
        f"item, got a {kind}. Read it into a list first, for example with "
        f"list()"
    )
    other = [0, 0, 1, 0, 1, 1]
    for call, name in [
        (lambda: score_ci(make()), "scores"),
        (lambda: compare_paired(make(), other), "a"),
        (lambda: compare_independent(other, make()), "b"),
        (lambda: audit(scores={"new": make(), "old": other}),
         "scores for new"),
    ]:
        with pytest.raises(ValueError) as refused:
            call()
        assert str(refused.value) == f"{name} {tail}"
        assert "single value" not in str(refused.value)


# ==========================================================================
# 0.7.0 wave 7. Audit verdicts after the second review.
#
# Reference values come from scipy, from counts written out here, or from
# arithmetic in the docstrings, never from the function under test.
# ==========================================================================

WHOLLY_BELOW = "wholly below the conventional floor"


def _ratings_every_fifth_split(n=30):
    """Two raters on n binary items. The second rater gives the other label
    on every fifth item, so 6 of 30 items disagree and alpha is near 0.6."""
    rng = np.random.default_rng(1)
    rows = []
    for i in range(n):
        t = int(rng.integers(0, 2))
        rows += [(i, "r1", t), (i, "r2", t if i % 5 else 1 - t)]
    return pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])


def _judge_every_fifth_flipped(n=30):
    human = [i % 2 for i in range(n)]
    judge = [1 - h if i % 5 == 0 else h for i, h in enumerate(human)]
    return {"human": human, "judge": judge}


def _two_items_one_split():
    """Two items, one of them split. A resample draws the agreeing item
    twice a quarter of the time, every rating in it is then 0 and alpha is
    undefined, which is past the tenth at which the module draws no
    interval. Alpha is 1 - 3 * 2 / 6 = 0 (N = 4, observed 2, expected
    16 - 9 - 1 = 6)."""
    return pd.DataFrame({
        "item_id": [0, 0, 1, 1], "rater_id": ["a", "b", "a", "b"],
        "rating": [0, 0, 0, 1],
    })


# --------------------------------------------------------------------------
# An estimate with no interval never reads as wholly below the floor
# --------------------------------------------------------------------------

@pytest.mark.parametrize("data, check, n_boot", [
    (lambda: {"ratings": _ratings_every_fifth_split()}, "agreement", 0),
    (lambda: {"judge": _judge_every_fifth_flipped()}, "judge", 0),
    (lambda: {"ratings": _two_items_one_split()}, "agreement", 1000),
], ids=["ratings-no-interval-asked", "judge-no-interval-asked",
        "ratings-undefined-resamples"])
def test_an_estimate_with_no_interval_never_reads_as_wholly_below(
        data, check, n_boot):
    r = audit(**data(), config={"seed": 0, "n_boot": n_boot})
    f = _one(r, check)
    estimate = f.result.alpha if check == "agreement" else f.result.agreement
    assert estimate < 0.667
    assert not f.result.has_interval
    assert not f.result.identical_items
    assert (f.severity, f.answered) == ("warning", False)
    summary = r.summary()
    assert WHOLLY_BELOW not in summary
    assert "do not support firm conclusions" not in summary
    # The one finding gave no answer, so the summary does not say the checks
    # found no problem. Changed in the final review.
    assert UNSUPPORTED_SENTENCE not in summary
    assert _NO_ANSWER in summary
    assert _unanswered_sentence(1) in summary


def test_the_two_item_case_has_no_interval_for_the_stated_reason():
    """Guard the fixture. The agreeing item is drawn twice in a quarter of
    resamples, so roughly 250 of 1000 come back undefined."""
    f = _one(audit(ratings=_two_items_one_split(), config={"seed": 0}),
             "agreement")
    assert f.result.alpha == pytest.approx(0.0, abs=1e-12)
    assert f.result.n_boot == 1000
    assert 150 < f.result.n_boot - f.result.n_boot_usable < 350


@pytest.mark.parametrize("n_boot", [0, 1000])
def test_a_value_no_resample_moves_still_reads_as_wholly_below(n_boot):
    """Every item carries the same two labels, so every resample is the
    same data and the estimate itself is fixed. That case keeps the
    sentence with or without an interval asked for."""
    for data in ({"judge": _inverted_judge()},
                 {"ratings": _raters_who_never_agree()}):
        r = audit(**data, config={"seed": 0, "n_boot": n_boot})
        assert WHOLLY_BELOW in r.summary()


def _random_two_raters(seed, n, flip):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        t = int(rng.integers(0, 2))
        rows += [(i, "r1", t), (i, "r2", t if rng.random() > flip else 1 - t)]
    return pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])


def test_less_information_never_gives_a_stronger_summary():
    """The same data with no interval and with one. The summary without an
    interval may say agreement sits wholly below the floor only when the
    summary with one says so too."""
    datasets = [{"ratings": _ratings_every_fifth_split(n)}
                for n in (10, 20, 30, 60)]
    datasets += [{"judge": _judge_every_fifth_flipped(n)} for n in (20, 30)]
    datasets += [{"ratings": _random_two_raters(seed, n, flip)}
                 for seed in range(6) for n in (8, 30)
                 for flip in (0.1, 0.3, 0.5)]
    datasets += [{"ratings": _ratings_below_the_floor()},
                 {"judge": _inverted_judge()},
                 {"ratings": _raters_who_never_agree()}]
    for data in datasets:
        without = audit(**data, config={"seed": 0, "n_boot": 0}).summary()
        with_one = audit(**data, config={"seed": 0, "n_boot": 1000}).summary()
        if WHOLLY_BELOW in without:
            assert WHOLLY_BELOW in with_one


# --------------------------------------------------------------------------
# The sentence that the grades may not fall short appears once per finding
# --------------------------------------------------------------------------

_FALLS_SHORT = re.compile(r"That does not mean (?:it falls|they fall) short")


@pytest.mark.parametrize("make, check, config", [
    (lambda request: {"ratings": _ratings_every_fifth_split()}, "agreement",
     {"seed": 0, "n_boot": 0}),
    (lambda request: {"judge": _judge_every_fifth_flipped()}, "judge",
     {"seed": 0, "n_boot": 0}),
    (lambda request: {"ratings": _two_items_one_split()}, "agreement",
     {"seed": 0}),
    (lambda request: {
        "ratings": request.getfixturevalue("ratings_straddling_above")},
     "agreement", {"seed": 1}),
    (lambda request: {
        "ratings": request.getfixturevalue("ratings_straddling_below")},
     "agreement", {"seed": 1}),
    (lambda request: {
        "judge": request.getfixturevalue("judge_straddling_above")},
     "judge", {"seed": 1}),
    (lambda request: {"judge": request.getfixturevalue("judge_mediocre")},
     "judge", {"seed": 3}),
    (lambda request: {"ratings": _perfect_five()}, "agreement", {"seed": 0}),
    (lambda request: {"judge": {"human": ["pass", "fail"] * 3,
                                "judge": ["pass", "fail"] * 3}},
     "judge", {"seed": 0}),
], ids=["ratings-no-interval", "judge-no-interval", "ratings-undefined",
        "ratings-straddle-above", "ratings-straddle-below",
        "judge-straddle-above", "judge-straddle-below", "ratings-perfect-5",
        "judge-perfect-6"])
def test_the_falls_short_sentence_appears_once(make, check, config, request):
    f = _one(audit(**make(request), config=config), check)
    assert f.severity == "warning"
    assert len(_FALLS_SHORT.findall(f.detail)) == 1, f.detail


# --------------------------------------------------------------------------
# A perfect record on enough items passes on an exact bound
#
# With no item of n carrying any disagreement, the exact one-sided
# Clopper-Pearson upper bound on the share of items that disagree is
# 1 - (1 - c) ** (1 / n). A disagreeing item adds at most a fixed amount
# to the observed disagreement, so alpha is at least 1 - q * W / D_e. D_e
# is the alpha denominator on these ratings. W is the most a disagreeing
# item can add per rating. The bound is read at the nominal level only,
# with every rating on a disagreeing item counted as a different label, so
# an item of m ratings adds at most m (m (m - 1) ordered pairs apart, over
# m - 1). W is the most ratings on any item over the fewest, which is 1
# with two ratings per item.
# --------------------------------------------------------------------------

AGREEMENT_FLOOR_TITLE = (
    "Rater agreement clears the floor for tentative conclusions"
)


def _cp_one_sided_none(n, confidence=0.95):
    """No events in n, one-sided at the confidence, two ways."""
    closed = 1 - (1 - confidence) ** (1 / n)
    reference = scipy_stats.beta.ppf(confidence, 1, n)
    assert closed == pytest.approx(reference, abs=1e-12)
    return closed


def _perfect_record(labels, raters=2, missing=()):
    """Every rater gives each item its label. ``missing`` lists the
    (item, rater) positions left out."""
    rows = []
    for i, label in enumerate(labels):
        for r in range(raters):
            if (i, r) not in missing:
                rows.append((f"i{i}", f"r{r}", label))
    return pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])


def _denominator(counts, distance):
    """The alpha denominator, sum over value pairs of n_c n_k d(c, k),
    divided by N (N - 1)."""
    total = sum(counts.values())
    pairs = sum(counts[c] * counts[k] * distance(c, k)
                for c in counts for k in counts)
    return pairs / (total * (total - 1))


def _nominal(c, k):
    return float(c != k)


def test_a_perfect_record_on_a_hundred_items_passes_on_the_bound():
    """The review's case. 100 items, two raters, half of them 1."""
    labels = [i % 2 for i in range(100)]
    r = audit(ratings=_perfect_record(labels), config={"seed": 0})
    f = _one(r, "agreement")
    assert (f.result.ci_low, f.result.ci_high) == (1.0, 1.0)
    q = _cp_one_sided_none(100)
    d_e = _denominator({0: 100, 1: 100}, _nominal)
    assert d_e == pytest.approx(100 / 199)
    bound = 1 - q / d_e
    # q is 2.951%, which prints at one place as 3.0%.
    assert f"{q * 100:.1f}%" == "3.0%"
    assert f"{bound:.3f}" == "0.941"
    assert (f.severity, f.answered) == ("info", True)
    assert f.title == AGREEMENT_HOLDS_TITLE
    assert f.lower_bound == pytest.approx(bound, abs=1e-12)
    assert (
        "The one-sided 95% Clopper-Pearson upper bound on the share of items "
        "with any disagreement is 3.0%."
    ) in f.detail
    assert "alpha would still be 0.941" in f.detail
    assert f.result.summary() in f.detail
    assert r.unanswered == ()
    assert r.summary().startswith(CLEAN_OPENER)


def test_a_perfect_judge_on_a_hundred_items_passes_on_the_bound():
    labels = [i % 2 for i in range(100)]
    r = audit(judge={"human": labels, "judge": labels}, config={"seed": 0})
    f = _one(r, "judge")
    bound = 1 - _cp_one_sided_none(100) / (100 / 199)
    assert (f.severity, f.answered) == ("info", True)
    assert f.title == "The judge tracks the humans"
    assert f.lower_bound == pytest.approx(bound, abs=1e-12)
    assert (
        "The one-sided 95% Clopper-Pearson upper bound on the share of items "
        "where the judge departs from the humans is 3.0%."
    ) in f.detail
    assert "would still be alpha 0.941" in f.detail
    assert r.unanswered == ()


def test_one_disagreement_no_longer_reads_better_than_none():
    """The review's pair. One item of 100 split passes, so the record with
    none has to pass too."""
    labels = [i % 2 for i in range(100)]
    perfect = _perfect_record(labels)
    split = perfect.copy()
    split.loc[split.index[-1], "rating"] = 1 - split.loc[split.index[-1],
                                                         "rating"]
    for config in ({"seed": 0}, {"seed": 0, "confidence": 0.99},
                   {"seed": 0, "agreement_threshold": 0.8}):
        one = _one(audit(ratings=split, config=config), "agreement")
        none = _one(audit(ratings=perfect, config=config), "agreement")
        assert one.severity == "info"
        assert (none.severity, none.answered) == ("info", True)


def test_twelve_items_on_three_labels_clear_the_floor_on_the_bound():
    """Twelve items, two raters, four of each of three labels. N is 24 and
    D_e = (24 ** 2 - 3 * 8 ** 2) / (24 * 23) = 384 / 552. The bound is
    1 - 0.2209 / 0.6957 = 0.682, above 0.667 and below 0.800."""
    labels = [1, 2, 3] * 4
    f = _one(audit(ratings=_perfect_record(labels), config={"seed": 1}),
             "agreement")
    d_e = _denominator({1: 8, 2: 8, 3: 8}, _nominal)
    assert d_e == pytest.approx(384 / 552)
    bound = 1 - _cp_one_sided_none(12) / d_e
    assert f"{bound:.3f}" == "0.682"
    assert (f.severity, f.answered) == ("info", True)
    assert f.title == AGREEMENT_FLOOR_TITLE
    assert f.lower_bound == pytest.approx(bound, abs=1e-12)
    # At a line the bound does not clear, the record keeps the warning.
    g = _one(audit(ratings=_perfect_record(labels),
                   config={"seed": 1, "agreement_threshold": 0.7}),
             "agreement")
    assert (g.severity, g.answered) == ("warning", False)
    assert g.title == (
        "Rater agreement is perfect on 12 items, and its interval has no width"
    )
    assert g.lower_bound == pytest.approx(bound, abs=1e-12)


@pytest.mark.parametrize("level", ["interval", "ordinal"])
def test_a_perfect_record_on_a_five_point_scale_stays_unanswered(level):
    """200 items, two raters, 40 at each of 1 to 5. The audit does not know
    the scale's range at the ordinal and interval levels, so it reads no
    bound there, and a perfect record is the warning that could not give
    an answer, even with the values seen spanning 1 to 5."""
    labels = [1 + i % 5 for i in range(200)]
    f = _one(audit(ratings=_perfect_record(labels),
                   config={"seed": 0, "level": level}), "agreement")
    assert (f.result.ci_low, f.result.ci_high) == (1.0, 1.0)
    assert (f.severity, f.answered) == ("warning", False)
    assert f.title == (
        "Rater agreement is perfect on 200 items, and its interval has no "
        "width"
    )
    assert f.lower_bound is None


def test_three_raters_count_the_widest_split_an_item_can_have():
    """60 items, three raters, half of them 1. A disagreeing item could use
    a label never seen here, so each of its three ratings counts as a
    different label. That is 3 * 2 = 6 ordered pairs apart, divided by
    m - 1 = 2, so the item adds at most 3 over its 3 ratings. N is 180 with
    90 of each label."""
    labels = [i % 2 for i in range(60)]
    f = _one(audit(ratings=_perfect_record(labels, raters=3),
                   config={"seed": 0}), "agreement")
    d_e = _denominator({0: 90, 1: 90}, _nominal)
    bound = 1 - _cp_one_sided_none(60) * (3 / 3) / d_e
    assert (f.severity, f.answered) == ("info", True)
    assert f.lower_bound == pytest.approx(bound, abs=1e-12)


def test_missing_ratings_read_the_largest_item_over_the_smallest():
    """90 items, three raters, and the third rater left out of every third
    item, so items carry two or three ratings. A disagreeing item adds at
    most 3 (three ratings, each a different label), and an item carries at
    least 2 ratings, so W is 3 / 2."""
    labels = [i % 2 for i in range(90)]
    missing = {(i, 2) for i in range(0, 90, 3)}
    frame = _perfect_record(labels, raters=3, missing=missing)
    counts = {0: 0, 1: 0}
    for i, label in enumerate(labels):
        counts[label] += 2 if i % 3 == 0 else 3
    d_e = _denominator(counts, _nominal)
    bound = 1 - _cp_one_sided_none(90) * 1.5 / d_e
    f = _one(audit(ratings=frame, config={"seed": 0}), "agreement")
    assert f.lower_bound == pytest.approx(bound, abs=1e-12)
    assert (f.severity == "info") is (bound > 0.667)


def test_a_perfect_record_with_a_rare_label_stays_unanswered():
    """40 items, 2 of them 1. D_e = 2 * 4 * 76 / (80 * 79) = 0.0962, so the
    bound is far below the line, and one disagreement on the same items
    does not pass either."""
    labels = [1, 1] + [0] * 38
    perfect = _perfect_record(labels)
    f = _one(audit(ratings=perfect, config={"seed": 0}), "agreement")
    bound = 1 - _cp_one_sided_none(40) / (2 * 4 * 76 / (80 * 79))
    assert bound < 0.667
    assert f.answered is False
    assert f.severity == "warning"
    assert f.lower_bound == pytest.approx(bound, abs=1e-12)
    split = perfect.copy()
    split.loc[split.index[-1], "rating"] = 1
    assert _one(audit(ratings=split, config={"seed": 0}),
                "agreement").severity != "info"


def test_the_five_item_record_stays_unanswered_with_its_bound():
    f = _one(audit(ratings=_perfect_five(), config={"seed": 0}), "agreement")
    bound = 1 - _cp_one_sided_none(5) / _denominator({0: 4, 1: 6}, _nominal)
    assert bound < 0.2
    assert (f.severity, f.answered) == ("warning", False)
    assert f.lower_bound == pytest.approx(bound, abs=1e-12)


def test_no_interval_asked_reads_no_bound():
    labels = [i % 2 for i in range(100)]
    f = _one(audit(ratings=_perfect_record(labels),
                   config={"seed": 0, "n_boot": 0}), "agreement")
    assert (f.severity, f.answered) == ("warning", False)
    assert f.lower_bound is None


def test_the_bound_is_read_where_too_many_resamples_were_undefined():
    """30 items, 2 of them 1. A resample misses both in (28 / 30) ** 30 =
    13% of draws, past the tenth at which no interval is drawn, so the
    bound is read in place of a missing interval. D_e = 2 * 4 * 56 /
    (60 * 59) and the bound clears a line of 0.0."""
    labels = [1, 1] + [0] * 28
    assert (28 / 30) ** 30 > 0.1
    f = _one(audit(ratings=_perfect_record(labels),
                   config={"seed": 0, "agreement_threshold": 0.0}),
             "agreement")
    assert not f.result.has_interval
    bound = 1 - _cp_one_sided_none(30) / (2 * 4 * 56 / (60 * 59))
    assert 0.0 < bound < 0.667
    assert f.lower_bound == pytest.approx(bound, abs=1e-12)
    assert (f.severity, f.answered) == ("info", True)


def test_a_bound_pass_below_the_floor_is_named_in_the_summary():
    """12 items, two raters, six of them 1. D_e = 2 * 12 * 12 / (24 * 23)
    and the bound is 0.577, which clears 0.5 and not 0.667."""
    labels = [i % 2 for i in range(12)]
    r = audit(ratings=_perfect_record(labels),
              config={"seed": 0, "agreement_threshold": 0.5})
    f = _one(r, "agreement")
    bound = 1 - _cp_one_sided_none(12) / (2 * 12 * 12 / (24 * 23))
    assert f"{bound:.3f}" == "0.577"
    assert (f.severity, f.answered) == ("info", True)
    assert f.title == AGREEMENT_CLEARS_SET_TITLE
    assert "Nothing to do here" not in f.detail
    assert "not the conventional 0.667 floor" in f.detail
    assert (
        "Rater agreement passes only against the 0.500 line this report "
        "set, below the conventional floor of 0.667."
    ) in r.summary()


def _split_one_item(perfect, raters):
    """The last item, which carries label 0, split as evenly as two labels
    allow, the widest disagreement an item of that many ratings can have."""
    split = perfect.copy()
    last = split["item_id"] == split["item_id"].iloc[-1]
    rows = split.index[last][: raters // 2]
    split.loc[rows, "rating"] = 1
    return split


@pytest.mark.parametrize("raters", [2])
@pytest.mark.parametrize("level", ["nominal"])
def test_a_perfect_record_never_reads_weaker_than_one_split_item(
        raters, level):
    """For every size, label balance and line here, when one widely split
    item passes, the record with none passes too. This holds with two
    ratings per item at the nominal level and 95%. The ordinal and interval
    levels read no bound, three or more ratings per item and 99% are
    pinned on their own below."""
    for n in (10, 20, 40, 100):
        for share in (0.5, 0.2):
            ones = round(share * n)
            perfect = _perfect_record([1] * ones + [0] * (n - ones), raters)
            split = _split_one_item(perfect, raters)
            for line in (0.5, 0.667, 0.8, 0.9):
                config = {"seed": 0, "level": level,
                          "agreement_threshold": line}
                one = _one(audit(ratings=split, config=config), "agreement")
                none = _one(audit(ratings=perfect, config=config),
                            "agreement")
                if one.severity == "info":
                    assert none.severity == "info", (n, share, line)


def test_a_perfect_judge_never_reads_weaker_than_one_departure():
    for n in (10, 20, 40, 100):
        for share in (0.5, 0.2):
            ones = round(share * n)
            human = [1] * ones + [0] * (n - ones)
            departs = human[:-1] + [1]
            for line in (0.5, 0.667, 0.8, 0.9):
                config = {"seed": 0, "judge_threshold": line}
                one = _one(audit(judge={"human": human, "judge": departs},
                                 config=config), "judge")
                none = _one(audit(judge={"human": human, "judge": human},
                                  config=config), "judge")
                if one.severity == "info":
                    assert none.severity == "info", (n, share, line)


def test_a_perfect_record_rarely_passes_a_population_below_the_line():
    """Two raters, binary labels. In the population a share q of items
    disagree and the rest carry label 1 with chance p. Alpha there is
    1 - q / (2 pi (1 - pi)) with pi = (1 - q) p + q / 2, and q is set so
    alpha sits a hair below the line. A sample of n items passes only when
    no item disagrees, chance (1 - q) ** n, and the bound clears the line,
    which turns on how many of the n items carry label 1. Summing over that
    binomial count gives the pass rate exactly. It has to stay at or under
    1 - confidence. Whether each count passes is read from audit."""
    from scipy import optimize

    for n in (20, 60):
        for line in (0.5, 0.667, 0.8, 0.9):
            passing = [
                ones for ones in range(1, n)
                if _one(audit(
                    ratings=_perfect_record([1] * ones + [0] * (n - ones)),
                    config={"seed": 0, "n_boot": 40,
                            "agreement_threshold": line},
                ), "agreement").severity == "info"
            ]
            for p in np.linspace(0.05, 0.5, 10):
                def alpha(q, p=p):
                    pi = (1 - q) * p + q / 2
                    return 1 - q / (2 * pi * (1 - pi))

                q = optimize.brentq(lambda q: alpha(q) - line, 1e-12, 1.0)
                q *= 1 + 1e-9
                assert alpha(q) < line
                rate = (1 - q) ** n * sum(
                    scipy_stats.binom.pmf(ones, n, p) for ones in passing
                )
                assert rate <= 0.05, (n, line, p, rate)


# --------------------------------------------------------------------------
# Pairs run in both orders: the direction of the flips is read on the flips
# --------------------------------------------------------------------------

DIRECTION_UNCHECKED_TITLE = (
    "The position check could not test the direction of the flips"
)


@pytest.mark.parametrize("consistent", [1, 5, 35])
def test_five_flips_cannot_show_a_direction_however_many_pairs(consistent):
    """5 flips all to the first position. The exact two-sided test of 5 of
    5 gives 0.0625, above 0.05, so no outcome on 5 flips could show a
    lean. 1 consistent pair of 6 has an exact upper bound of 64.1% on the
    share called the same way, above a half, so the order is not shown to
    set most verdicts either."""
    assert scipy_stats.binomtest(5, 5, 0.5).pvalue == pytest.approx(0.0625)
    r = audit(comparisons=_both_orders(consistent, flipped_first=5),
              config={"seed": 0})
    f = _one(r, "position")
    assert f.result.design == "both_orders"
    assert (f.result.n_pairs_scored, f.result.n_decisive) == (
        consistent + 5, 5)
    assert _cp_upper(consistent, consistent + 5, 0.95) > 0.5
    assert f.result.status == "too_few_to_test"
    assert (f.severity, f.answered) == ("warning", False)
    assert f.title == DIRECTION_UNCHECKED_TITLE
    assert f.result.summary() in f.detail
    assert "6 flips" in f.detail
    summary = r.summary()
    assert CLEAN_OPENER not in summary
    assert _unanswered_sentence(1) in summary


def test_five_flips_split_both_ways_cannot_show_a_direction_either():
    f = _one(audit(comparisons=_both_orders(35, 3, 2), config={"seed": 0}),
             "position")
    assert (f.severity, f.answered) == ("warning", False)
    assert f.title == DIRECTION_UNCHECKED_TITLE


_SEVERITY_RANK = {"info": 0, "warning": 1, "critical": 2}


def test_more_flips_toward_one_position_never_read_milder():
    """40 pairs, f of them flipping toward the first position. None is
    info, 1 to 5 could not be checked, and 6 or more show the lean."""
    previous = -1
    for flips in range(0, 11):
        f = _one(audit(comparisons=_both_orders(40 - flips, flips),
                       config={"seed": 0}), "position")
        rank = _SEVERITY_RANK[f.severity]
        assert rank >= previous, flips
        previous = rank
        if flips == 0:
            assert (f.severity, f.answered) == ("info", True)
        elif flips < 6:
            assert (f.severity, f.answered) == ("warning", False), flips
        else:
            assert f.result.has_position_effect
            assert (f.severity, f.answered) == ("warning", True), flips


def test_more_consistent_pairs_never_turn_five_flips_into_a_pass():
    for consistent in range(0, 41):
        f = _one(audit(comparisons=_both_orders(consistent, 5),
                       config={"seed": 0}), "position")
        assert (f.severity, f.answered) == ("warning", False), consistent


# --------------------------------------------------------------------------
# audit reads confidence and seed with the shared checks
# --------------------------------------------------------------------------

_SCORES_AND_RATINGS = {
    "scores": {"new": [1, 0, 1, 1, 0, 1, 1, 1, 1, 0],
               "old": [0, 0, 1, 0, 0, 1, 0, 1, 1, 0]},
}


def test_audit_reads_any_number_type_for_confidence_as_the_modules_do():
    from decimal import Decimal
    from fractions import Fraction

    data = dict(_SCORES_AND_RATINGS, ratings=_ratings_every_fifth_split())
    plain = audit(**data, config={"seed": 0})
    for level in (Decimal("0.95"), Fraction(19, 20), np.float64(0.95),
                  np.float32(0.95)):
        r = audit(**data, config={"seed": 0, "confidence": level})
        assert type(r.config.confidence) is float
        assert r.config.confidence == 0.95
        assert r.summary() == plain.summary()
        assert [f.detail for f in r.findings] == [
            f.detail for f in plain.findings]


@pytest.mark.parametrize("value", ["0.95", None, b"0.95", True, 1.5,
                                   float("nan")], ids=repr)
def test_audit_refuses_a_level_in_the_words_the_modules_use(value):
    from evalaudit import score_ci

    with pytest.raises(ValueError) as from_module:
        score_ci([1, 0, 1, 1], confidence=value)
    with pytest.raises(ValueError) as from_audit:
        audit(scores=[1, 0, 1, 1], config={"confidence": value})
    assert str(from_audit.value) == str(from_module.value)


def test_a_string_level_gets_the_shared_sentence():
    with pytest.raises(ValueError) as refused:
        audit(scores=[1, 0, 1, 1], config={"confidence": "0.95"})
    assert str(refused.value) == (
        "confidence must be in (0, 1), got '0.95', which is not a number. "
        "Pass the level as a number, such as 0.95"
    )


@pytest.mark.parametrize("seed, shown", [
    (np.int64(-2), "-2"), (np.bool_(False), "False"), (-1, "-1"),
    (True, "True"), (1.5, "1.5"), ("1", "'1'"),
], ids=repr)
def test_audit_refuses_a_seed_in_the_words_the_modules_use(seed, shown):
    from evalaudit import score_ci

    expected = (
        f"seed must be None or a non-negative whole number, got {shown}. "
        f"Pass an int such as 0 for results that reproduce, or None for "
        f"fresh resamples on every run"
    )
    with pytest.raises(ValueError) as from_module:
        score_ci([0.2, 0.5, 0.9, 0.4], seed=seed)
    assert str(from_module.value) == expected
    for data in ({"scores": [1, 0, 1, 1]}, {"ratings": _perfect_five()}):
        with pytest.raises(ValueError) as from_audit:
            audit(**data, config={"seed": seed})
        assert str(from_audit.value) == expected


@pytest.mark.parametrize("make", [
    lambda: np.random.default_rng(0),
    lambda: np.random.SeedSequence(0),
    lambda: np.random.PCG64(0),
], ids=["Generator", "SeedSequence", "PCG64"])
def test_audit_refuses_a_numpy_seed_object_that_the_modules_take(make):
    from evalaudit import score_ci

    assert score_ci([0.2, 0.5, 0.9, 0.4], seed=make()) is not None
    seed = make()
    with pytest.raises(ValueError) as refused:
        audit(scores=[1, 0, 1, 1], config={"seed": seed})
    message = str(refused.value)
    assert message.startswith(
        f"seed must be None or a non-negative whole number, got a numpy "
        f"{type(seed).__name__}."
    )
    assert "0x" not in message


def test_audit_takes_a_decimal_power_and_alpha():
    from decimal import Decimal

    config = {"seed": 0, "effect_of_interest": 0.2}
    plain = audit(**_SCORES_AND_RATINGS, config=config)
    r = audit(**_SCORES_AND_RATINGS, config=dict(
        config, power=Decimal("0.8"), alpha=Decimal("0.05")))
    assert (type(r.config.power), type(r.config.alpha)) == (float, float)
    assert r.summary() == plain.summary()
    assert [f.detail for f in r.findings] == [
        f.detail for f in plain.findings]


# ==========================================================================
# 0.7.0 wave 8. The perfect-record bound at the nominal level only, and the
# levels in the config read at their own precision.
#
# Reference values come from scipy, from counts written out here, or from
# arithmetic in the docstrings, never from the function under test.
# ==========================================================================

# --------------------------------------------------------------------------
# At the ordinal and interval levels a perfect record reads no bound
# --------------------------------------------------------------------------

PERFECT_TITLE = (
    "Rater agreement is perfect on {n} items, and its interval has no width"
)


@pytest.mark.parametrize("level", ["interval", "ordinal"])
def test_a_perfect_record_on_part_of_an_ordered_scale_never_passes(level):
    """Agreeing items rated 2 to 4 say nothing about how far apart a
    disagreement could be, since a 1 against a 5 never shows. A population
    with a few such splits can sit below the line while most samples of it
    show none. So no perfect record passes at these levels, at any line."""
    rng = np.random.default_rng(11)
    for n in (22, 57, 109):
        for _ in range(2):
            labels = rng.integers(2, 5, size=n).tolist()
            frame = _perfect_record(labels)
            for line in (0.0, 0.5, 0.667, 0.8, 0.9):
                f = _one(audit(ratings=frame, config={
                    "seed": 0, "n_boot": 40, "level": level,
                    "agreement_threshold": line,
                }), "agreement")
                assert (f.severity, f.answered) == ("warning", False)
                assert f.title == PERFECT_TITLE.format(n=n)
                assert f.lower_bound is None


@pytest.mark.parametrize("level", ["interval", "ordinal"])
def test_an_ordered_record_with_no_interval_reads_no_bound(level):
    """30 items, 2 of them rated 5 and the rest 2. Too many resamples miss
    both 5s for an interval, and at these levels no bound stands in, so a
    line of 0.0 is not cleared either."""
    labels = [5, 5] + [2] * 28
    f = _one(audit(ratings=_perfect_record(labels), config={
        "seed": 0, "level": level, "agreement_threshold": 0.0,
    }), "agreement")
    assert not f.result.has_interval
    assert (f.severity, f.answered) == ("warning", False)
    assert f.lower_bound is None


@pytest.mark.parametrize("judge_level", ["interval", "ordinal"])
def test_a_perfect_judge_on_an_ordered_scale_stays_unanswered(judge_level):
    labels = [1 + i % 5 for i in range(100)]
    data = {"judge": {"human": labels, "judge": labels}}
    f = _one(audit(**data, config={"seed": 0, "judge_level": judge_level}),
             "judge")
    assert (f.severity, f.answered) == ("warning", False)
    assert f.title == (
        "Judge-human agreement is perfect on 100 items, and its interval has "
        "no width"
    )
    assert f.lower_bound is None
    # The same labels read as names pass on the bound. D_e is 4 / 5 times
    # 200 / 199, the chance two of 200 labels spread evenly over five differ.
    g = _one(audit(**data, config={"seed": 0, "judge_level": "nominal"}),
             "judge")
    bound = 1 - _cp_one_sided_none(100) / (0.8 * 200 / 199)
    assert (g.severity, g.answered) == ("info", True)
    assert g.lower_bound == pytest.approx(bound, abs=1e-12)


@pytest.mark.parametrize("level", ["interval", "ordinal"])
def test_one_mild_disagreement_can_pass_where_the_perfect_record_cannot(
        level):
    """The limitation the docs state. 20 items rated 1 to 5 in turn. With
    every item agreed the finding could not give an answer. With item 0
    rated 1 against 2 the interval on alpha sits above 0.800 and passes."""
    labels = [1 + i % 5 for i in range(20)]
    perfect = _perfect_record(labels)
    mild = perfect.copy()
    mild.loc[1, "rating"] = 2
    assert list(mild.loc[:1, "rating"]) == [1, 2]
    none = _one(audit(ratings=perfect, config={"seed": 0, "level": level}),
                "agreement")
    one = _one(audit(ratings=mild, config={"seed": 0, "level": level}),
               "agreement")
    assert (none.severity, none.answered) == ("warning", False)
    assert none.lower_bound is None
    assert (one.severity, one.answered) == ("info", True)
    assert one.title == AGREEMENT_HOLDS_TITLE


# --------------------------------------------------------------------------
# At the nominal level every rating on a disagreeing item counts as its own
# label, so a label that shows only on contested items is covered
# --------------------------------------------------------------------------

def _contested_third_label_alpha(q):
    """Population alpha for three raters at the nominal level. Agreeing
    items are AAA or BBB, a half each. A share q of items is split A, B, C,
    which adds 3 * 2 ordered pairs apart over m - 1 = 2, so 3, over its 3
    ratings. Every item has 3 ratings, so D_o is q and the label shares are
    A and B (1 - q) / 2 + q / 3 each and C q / 3. D_e is 1 minus the sum of
    the squared shares."""
    a = (1 - q) / 2 + q / 3
    c = q / 3
    return 1 - q / (1 - 2 * a ** 2 - c ** 2)


def _contested_bound(n, k, weight, confidence=0.95):
    """The bound on n perfect items, k of them AAA and the rest BBB, with W
    the given weight. N is 3n, with 3k A and 3(n - k) B."""
    total = 3 * n
    d_e = (total ** 2 - (3 * k) ** 2 - (3 * (n - k)) ** 2) / (
        total * (total - 1))
    return 1 - (1 - (1 - confidence) ** (1 / n)) * weight / d_e


def _contested_pass_rate(n, q, line, weight):
    """Exact pass rate of a perfect record. A sample of n items shows no
    split with chance (1 - q) ** n. Then the count of AAA items is
    Binomial(n, 1/2), and a count passes when its bound clears the line. A
    count of 0 or n uses one label, which gives no bound."""
    k = np.arange(1, n)
    passes = _contested_bound(n, k, weight) > line
    return (1 - q) ** n * scipy_stats.binom.pmf(k, n, 0.5)[passes].sum()


def test_a_label_seen_only_on_contested_items_cannot_lift_the_pass_rate():
    """Three raters. A perfect sample shows only A and B, though the split
    items use C as well. Reading each rating on a split item as a
    different label, W is 3 / 3 = 1, and the exact pass rate stays within
    1 - confidence at every line. Reading only the two labels seen, an
    item could add 2 over 3 ratings, W would be 2 / 3, and the rate would
    pass 5% at the three upper lines. Past the n at which (1 - q) ** n
    drops to 5% the rate is below that whatever the bound does, and the
    search runs well beyond it."""
    from scipy import optimize

    checked = 0
    for line in (0.5, 0.667, 0.8, 0.9):
        q = optimize.brentq(
            lambda q: _contested_third_label_alpha(q) - (line - 1e-3),
            1e-9, 0.6,
        )
        assert _contested_third_label_alpha(q) < line
        sizes = range(3, 400)
        assert (1 - q) ** sizes[-1] < 1e-6
        rates = {n: _contested_pass_rate(n, q, line, 1.0) for n in sizes}
        worst = max(rates, key=rates.get)
        assert rates[worst] <= 0.05, (line, worst, rates[worst])
        seen_only = {n: _contested_pass_rate(n, q, line, 2 / 3)
                     for n in sizes}
        worst_seen = max(seen_only, key=seen_only.get)
        if line > 0.5:
            assert seen_only[worst_seen] > 0.05, line
        # audit reads the bound with W = 1, at the sizes where either
        # reading peaks. Counts too unlikely to matter are taken as passing,
        # which can only raise the rate.
        for n in sorted({worst, worst_seen}):
            pmf = scipy_stats.binom.pmf(np.arange(n + 1), n, 0.5)
            mass = 0.0
            for k in range(1, n // 2 + 1):
                twice = 1 if 2 * k == n else 2
                if pmf[k] < 1e-6:
                    mass += twice * pmf[k]
                    continue
                labels = ["A"] * k + ["B"] * (n - k)
                f = _one(audit(
                    ratings=_perfect_record(labels, raters=3),
                    config={"seed": 0, "n_boot": 40,
                            "agreement_threshold": line},
                ), "agreement")
                expected = _contested_bound(n, k, 1.0)
                assert f.lower_bound == pytest.approx(expected, abs=1e-12)
                assert (f.severity == "info") is (expected > line)
                if f.severity == "info":
                    mass += twice * pmf[k]
                checked += 1
            assert (1 - q) ** n * mass <= 0.05, (line, n)
    assert checked > 50


def test_the_bound_reads_every_rating_on_a_split_item_as_its_own_label():
    """Four raters on 40 items, 10 of them A. Four ratings that all differ
    are 4 * 3 = 12 ordered pairs apart, over m - 1 = 3, so 4 over 4
    ratings, and W is 1. N is 160 with 40 A and 120 B."""
    labels = ["A"] * 10 + ["B"] * 30
    f = _one(audit(ratings=_perfect_record(labels, raters=4),
                   config={"seed": 0, "agreement_threshold": 0.5}),
             "agreement")
    d_e = _denominator({"A": 40, "B": 120}, _nominal)
    assert d_e == pytest.approx(2 * 40 * 120 / (160 * 159))
    bound = 1 - _cp_one_sided_none(40) * 1.0 / d_e
    assert f.lower_bound == pytest.approx(bound, abs=1e-12)
    assert (f.severity == "info") is (bound > 0.5)


@pytest.mark.parametrize("check", ["agreement", "judge"])
def test_the_bound_on_many_labels_builds_no_table_of_items_by_labels(
    check, monkeypatch
):
    """300 items, each with a label of its own, and no disagreement. A table
    of items by labels would hold 90,000 entries, and at 4,000 items the
    audit peaked at 135 MiB on it. The bound needs the ratings on each
    item, the ratings on each label and whether each item uses one label,
    and all three are read from the cells the ratings fill. N is 600 with
    every label taken twice, so D_e is (600 ** 2 - 300 * 2 ** 2) /
    (600 * 599)."""
    from evalaudit import agreement as agreement_module

    def no_table(self):
        raise AssertionError("the bound built the table of items by labels")

    monkeypatch.setattr(agreement_module._Units, "counts", property(no_table))
    labels = [f"label {i}" for i in range(300)]
    if check == "agreement":
        report = audit(ratings=_perfect_record(labels), config={"seed": 0})
    else:
        report = audit(judge={"human": labels, "judge": labels},
                       config={"seed": 0})
    f = _one(report, check)
    d_e = _denominator({label: 2 for label in labels}, _nominal)
    assert d_e == pytest.approx((600 ** 2 - 300 * 4) / (600 * 599))
    bound = 1 - _cp_one_sided_none(300) / d_e
    assert f.lower_bound == pytest.approx(bound, abs=1e-12)
    assert (f.severity, f.answered) == ("info", True)


def test_the_review_cases_keep_their_nominal_readings():
    """Two raters on 100 binary items still pass, and five agreeing items
    still could not give an answer. With two ratings per item W is 1, so
    the new reading changes neither."""
    hundred = _one(audit(ratings=_perfect_record([i % 2 for i in range(100)]),
                         config={"seed": 0}), "agreement")
    assert (hundred.severity, hundred.answered) == ("info", True)
    assert hundred.lower_bound == pytest.approx(
        1 - _cp_one_sided_none(100) / (100 / 199), abs=1e-12)
    five = _one(audit(ratings=_perfect_five(), config={"seed": 0}),
                "agreement")
    assert (five.severity, five.answered) == ("warning", False)
    assert five.lower_bound == pytest.approx(
        1 - _cp_one_sided_none(5) / _denominator({0: 4, 1: 6}, _nominal),
        abs=1e-12)


def test_with_three_raters_one_narrow_split_can_pass_where_none_cannot():
    """The limitation the docs state. 40 items, three raters, 8 of them 1.
    The bound counts each rating on a disagreeing item as a different
    label, so W is 1. N is 120 with 24 ones, D_e = 2 * 24 * 96 / (120 *
    119) and the bound is 0.776. One item split 2 against 1 adds 2 over 3
    ratings, less than the bound allows for, and its interval clears 0.8."""
    labels = [1] * 8 + [0] * 32
    perfect = _perfect_record(labels, raters=3)
    split = _split_one_item(perfect, 3)
    assert sorted(split.loc[split["item_id"] == "i39", "rating"]) == [0, 0, 1]
    bound = 1 - _cp_one_sided_none(40) / (2 * 24 * 96 / (120 * 119))
    assert f"{bound:.3f}" == "0.776"
    config = {"seed": 0, "agreement_threshold": 0.8}
    none = _one(audit(ratings=perfect, config=config), "agreement")
    one = _one(audit(ratings=split, config=config), "agreement")
    assert none.lower_bound == pytest.approx(bound, abs=1e-12)
    assert (none.severity, none.answered) == ("warning", False)
    assert (one.severity, one.answered) == ("info", True)


def test_at_95_percent_and_default_resamples_one_split_passes_no_line_none_cannot():
    """With two ratings per item every disagreement adds the same, so the
    bound assumes nothing the record does not show. At 95% and the default
    resamples, with the split on a label the record uses, over sizes from
    6 to 200 and label counts down to one item, one split item clears a
    line of 0 or above only where the perfect record's bound does too. On
    a handful of items with one rare label the bootstrap at one split can
    sit above the bound, and only at lines below 0. Fewer resamples, or a
    split to a label no item uses, can differ, as pinned at the end of
    this file."""
    for n in (6, 8, 11, 15, 20, 30, 45, 60, 100, 200):
        for ones in sorted({1, 2, max(1, n // 5), n // 2}):
            perfect = _perfect_record([1] * ones + [0] * (n - ones))
            split = perfect.copy()
            split.loc[split.index[-1], "rating"] = 1
            config = {"seed": 0, "agreement_threshold": -1.0}
            none = _one(audit(ratings=perfect, config=config), "agreement")
            one = _one(audit(ratings=split, config=config), "agreement")
            assert none.lower_bound is not None
            # One split passes a line t and none does not for t from the
            # bound up to the lower end, so that band has to sit below 0.
            if one.result.has_interval and (
                    one.result.ci_low > none.lower_bound):
                assert one.result.ci_low <= 0, (n, ones)


# --------------------------------------------------------------------------
# At 99% one disagreement can read stronger than none
# --------------------------------------------------------------------------

def _alternating_with_splits(n, k):
    """Two raters on n binary items, labels alternating, with the second
    rater giving the other label on the first k items."""
    rows = []
    for i in range(n):
        label = i % 2
        rows += [(i, "r1", label), (i, "r2", 1 - label if i < k else label)]
    return pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])


def test_at_99_percent_one_disagreement_can_read_stronger_than_none():
    """The limitation the docs state, at 99%. With no disagreement the
    bound uses the exact one-sided share, about -ln(1 - c) / n. With one
    disagreeing item the percentile bootstrap counts copies of it in each
    resample, roughly Poisson(1), and reads near its upper 1 - (1 - c) / 2
    quantile. The seed and the number of resamples decide the count drawn
    there. At 99% the bound allows for 4.605 and that quantile is 4, so
    one disagreement can read stronger than none. At 95% the bound allows
    for 2.996 and the quantile is 3, and at the default resamples these
    45 items keep the order. Fewer resamples, or a disagreement on a label
    no item uses, can still reverse it at 95%, as pinned further down this
    file."""
    assert scipy_stats.poisson.ppf(0.975, 1) == 3
    assert -math.log(0.05) < 3
    assert scipy_stats.poisson.ppf(0.995, 1) == 4
    assert -math.log(0.01) > 4

    # 45 alternating items carry 23 zeros and 22 ones, so 46 and 44 of the
    # 90 ratings.
    d_e = 2 * 46 * 44 / (90 * 89)
    bound_99 = 1 - (1 - 0.01 ** (1 / 45)) / d_e
    assert f"{bound_99:.4f}" == "0.8075"
    none = _one(audit(ratings=_alternating_with_splits(45, 0),
                      config={"seed": 0, "confidence": 0.99}), "agreement")
    one = _one(audit(ratings=_alternating_with_splits(45, 1),
                     config={"seed": 0, "confidence": 0.99}), "agreement")
    assert none.lower_bound == pytest.approx(bound_99, abs=1e-12)
    assert one.result.ci_low > bound_99
    line = (bound_99 + one.result.ci_low) / 2
    config = {"seed": 0, "confidence": 0.99, "agreement_threshold": line}
    none = _one(audit(ratings=_alternating_with_splits(45, 0),
                      config=config), "agreement")
    one = _one(audit(ratings=_alternating_with_splits(45, 1),
                     config=config), "agreement")
    assert (none.severity, none.answered) == ("warning", False)
    assert (one.severity, one.answered) == ("info", True)
    # At 95% the same items keep the order.
    bound_95 = 1 - _cp_one_sided_none(45) / d_e
    one_95 = _one(audit(ratings=_alternating_with_splits(45, 1),
                        config={"seed": 0}), "agreement")
    assert one_95.result.ci_low < bound_95


# --------------------------------------------------------------------------
# A float32 or float16 power or alpha reads as the level it prints
# --------------------------------------------------------------------------

def _paired_two_hundred():
    a = np.zeros(200, dtype=int)
    b = np.zeros(200, dtype=int)
    a[:60] = 1
    b[:50] = 1
    a[100:110] = 1
    return {"new": a, "old": b}


DIFFERENT_LEVELS = "at different levels"


@pytest.mark.parametrize("given", [
    {"alpha": np.float32(0.05)},
    {"alpha": np.float16(0.05)},
    {"power": np.float32(0.8)},
    {"confidence": np.float32(0.95), "alpha": np.float32(0.05),
     "power": np.float32(0.8)},
], ids=["float32-alpha", "float16-alpha", "float32-power", "all-float32"])
def test_a_low_precision_level_reads_as_the_number_it_prints(given):
    """As a float64, np.float32(0.05) is 0.05000000074505806, which does
    not add to 1 with 0.95, so the report used to say the interval and the
    power figure were at different levels while printing 95% and 5%."""
    assert float(np.float32(0.05)) != 0.05
    config = {"seed": 0, "effect_of_interest": 0.1}
    plain = audit(scores=_paired_two_hundred(), config=config)
    r = audit(scores=_paired_two_hundred(), config=dict(config, **given))
    for name in ("confidence", "power", "alpha"):
        assert type(getattr(r.config, name)) is float
    assert (r.config.confidence, r.config.power, r.config.alpha) == (
        0.95, 0.8, 0.05)
    assert all(DIFFERENT_LEVELS not in f.detail for f in r.findings)
    assert r.summary() == plain.summary()
    assert [f.detail for f in r.findings] == [
        f.detail for f in plain.findings]


def test_a_float32_alpha_off_the_confidence_still_gets_the_note():
    r = audit(scores=_paired_two_hundred(), config={
        "seed": 0, "effect_of_interest": 0.1, "alpha": np.float32(0.1)})
    assert r.config.alpha == 0.1
    assert DIFFERENT_LEVELS in _one(r, "power").detail


@pytest.mark.parametrize("name, usual", [("power", "0.8"), ("alpha", "0.05")])
def test_a_float32_out_of_range_is_refused_as_before(name, usual):
    with pytest.raises(ValueError) as refused:
        audit(scores=[1, 0, 1, 1], config={name: np.float32(1.5)})
    assert str(refused.value) == (
        f"{name} must be in (0, 1), got 1.5. {usual} is the usual choice"
    )


# ==========================================================================
# Where the perfect-record bound reads against the evidence, and what it
# assumes
#
# The bound at the nominal level stays as it is. These tests pin the cases
# where it is not monotone in the evidence, and the design it does not
# cover, as limitations the docs state. Expected bounds are worked out here
# from the label counts. Bootstrap ends come from audit, since the order of
# the two readings is the behaviour being pinned.
# ==========================================================================

def _first_ones(n, ones, splits=0):
    """Two raters on n binary items, the first ``ones`` of them 1. The
    second rater gives the other label on the last ``splits`` items."""
    rows = []
    for i in range(n):
        label = 1 if i < ones else 0
        second = 1 - label if i >= n - splits else label
        rows += [(i, "r1", label), (i, "r2", second)]
    return pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])


def _two_rater_bound(n, ones, confidence):
    """The bound for two raters on n agreeing items, ``ones`` of them 1.
    N is 2n with 2 * ones ones, and W is 1."""
    total = 2 * n
    d_e = 2 * (2 * ones) * (2 * (n - ones)) / (total * (total - 1))
    return 1 - (1 - (1 - confidence) ** (1 / n)) / d_e


@pytest.mark.parametrize("confidence, n, ones, seed, shown", [
    (0.96, 45, 22, 0, "0.8634"),
    (0.97, 60, 30, 0, "0.8874"),
    (0.98, 60, 20, 3, "0.8592"),
    (0.985, 45, 15, 0, "0.8017"),
    (0.952, 300, 150, 3, "0.9799"),
])
def test_above_95_percent_one_disagreement_can_read_stronger_than_none(
        confidence, n, ones, seed, shown):
    """The limitation the docs state. Between 95% and 99% the exact bound
    allows for about -ln(1 - c) disagreeing items, which passes 3 at
    1 - e ** -3, just above 95%. The bootstrap at one split item turns on
    the resamples drawn, through the copies of it they hold and their mix
    of labels. In these cases the split record's interval starts above the
    perfect record's bound, and a line between them passes the split
    record and leaves the perfect one unanswered."""
    assert 0.95 < 1 - math.exp(-3) < 0.9503
    bound = _two_rater_bound(n, ones, confidence)
    assert f"{bound:.4f}" == shown
    base = {"seed": seed, "confidence": confidence}
    none = _one(audit(ratings=_first_ones(n, ones), config=base),
                "agreement")
    one = _one(audit(ratings=_first_ones(n, ones, 1), config=base),
               "agreement")
    assert none.lower_bound == pytest.approx(bound, abs=1e-12)
    assert one.result.ci_low > bound
    line = (bound + one.result.ci_low) / 2
    config = dict(base, agreement_threshold=line)
    none = _one(audit(ratings=_first_ones(n, ones), config=config),
                "agreement")
    one = _one(audit(ratings=_first_ones(n, ones, 1), config=config),
               "agreement")
    assert (none.severity, none.answered) == ("warning", False)
    assert none.title == PERFECT_TITLE.format(n=n)
    assert (one.severity, one.answered) == ("info", True)


@pytest.mark.parametrize("confidence", [0.9, 0.95])
def test_at_default_resamples_to_95_percent_one_split_reads_stronger_only_below_0(
        confidence):
    """At 90% and 95%, at the default resamples and with the split on a
    label the record uses, over several seeds, sizes and label counts, a
    split item's interval starts above the perfect record's bound only on
    a few items with one rare label, and there both sit below 0. Fewer
    resamples, or a split to a label no item uses, can put it above 0 at
    95%, as pinned further down this file."""
    below = 0
    for n in (6, 8, 45, 100, 300):
        for ones in sorted({1, max(1, n // 5), n // 2}):
            config = {"seed": 0, "confidence": confidence,
                      "agreement_threshold": -1.0}
            none = _one(audit(ratings=_first_ones(n, ones), config=config),
                        "agreement")
            assert none.lower_bound == pytest.approx(
                _two_rater_bound(n, ones, confidence), abs=1e-12)
            for seed in (0, 1):
                one = _one(audit(ratings=_first_ones(n, ones, 1),
                                 config=dict(config, seed=seed)),
                           "agreement")
                if one.result.ci_low > none.lower_bound:
                    assert one.result.ci_low <= 0, (n, ones, seed)
                    below += 1
    # The corner exists, so the test can tell the two readings apart.
    assert below > 0


def _alternating_with_extra(n, extra):
    """Two raters on n alternating binary items, and a third rater who
    gives the same label on the first ``extra`` items."""
    rows = []
    for i in range(n):
        label = i % 2
        rows += [(i, "r1", label), (i, "r2", label)]
        if i < extra:
            rows.append((i, "r3", label))
    return pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])


def test_one_extra_agreeing_rating_can_turn_a_pass_into_no_answer():
    """The limitation the docs state. 40 alternating items, two raters, so
    N is 80 with 40 of each label and W is 2 / 2. A third rater who agrees
    on item 0, a 0, makes N 81 with 41 zeros, and W 3 / 2, since that item
    could have been three different labels. The bound falls from 0.857 to
    0.786, and a line of 0.8 the record passed is left unanswered."""
    q = _cp_one_sided_none(40)
    before = 1 - q / (2 * 40 * 40 / (80 * 79))
    after = 1 - q * 1.5 / (2 * 41 * 40 / (81 * 80))
    assert (f"{before:.3f}", f"{after:.3f}") == ("0.857", "0.786")
    config = {"seed": 0, "agreement_threshold": 0.8}
    plain = _one(audit(ratings=_alternating_with_extra(40, 0),
                       config=config), "agreement")
    extra = _one(audit(ratings=_alternating_with_extra(40, 1),
                       config=config), "agreement")
    assert plain.lower_bound == pytest.approx(before, abs=1e-12)
    assert (plain.severity, plain.answered) == ("info", True)
    assert extra.lower_bound == pytest.approx(after, abs=1e-12)
    assert (extra.severity, extra.answered) == ("warning", False)
    assert extra.title == PERFECT_TITLE.format(n=40)


@pytest.mark.parametrize("raters, n, ones, shown", [
    (3, 15, 7, "0.644"),
    (4, 25, 5, "0.651"),
])
def test_with_three_or_four_raters_one_split_can_pass_at_the_defaults(
        raters, n, ones, shown):
    """The limitation the docs state, at the default confidence and line.
    The bound counts every rating on a disagreeing item as a different
    label, so W is 1. A split of two against one, or two against two, adds
    less than that, and its interval can clear 0.667 where the bound does
    not. N is raters * n with raters * ones ones."""
    total = raters * n
    d_e = 2 * (raters * ones) * (total - raters * ones) / (
        total * (total - 1))
    bound = 1 - _cp_one_sided_none(n) / d_e
    assert f"{bound:.3f}" == shown
    perfect = _perfect_record([1] * ones + [0] * (n - ones), raters)
    split = _split_one_item(perfect, raters)
    last = split.loc[split["item_id"] == f"i{n - 1}", "rating"]
    assert sorted(last) == [0] * (raters - raters // 2) + [1] * (raters // 2)
    none = _one(audit(ratings=perfect, config={"seed": 0}), "agreement")
    one = _one(audit(ratings=split, config={"seed": 0}), "agreement")
    assert none.lower_bound == pytest.approx(bound, abs=1e-12)
    assert (none.severity, none.answered) == ("warning", False)
    assert (one.severity, one.answered) == ("info", True)
    assert one.title == AGREEMENT_FLOOR_TITLE


def _third_rater_alpha(q):
    """Population alpha at the nominal level. Agreeing items carry two
    ratings, AA or BB with chance a half each. A share q of items carry
    three ratings, A, B and C. Per item that is 2 + q ratings on average:
    1 A, 1 B and q C. A contested item has 3 * 2 ordered pairs apart, over
    m - 1 = 2, so it adds 3. D_o is 3q / (2 + q), and D_e is 1 minus the
    sum of the squared label shares."""
    total = 2 + q
    d_o = 3 * q / total
    d_e = 1 - (1 + 1 + q * q) / total ** 2
    return 1 - d_o / d_e


def test_the_bound_does_not_cover_extra_raters_on_contested_items():
    """The limitation the docs state. A perfect sample shows only the
    agreeing two-rating items, so W is 1, while each contested item carries
    three ratings. With alpha 0.001 below 0.667, a sample of 19 shows no
    contested item with chance (1 - q) ** 19, and audit passes a count of
    AA items from 6 to 13. The exact pass rate is then above 5%."""
    from scipy import optimize

    # The formula against the module, on a population built to the counts.
    rows = []
    for i in range(4000):
        if i < 400:
            rows += [(i, "r1", "A"), (i, "r2", "B"), (i, "r3", "C")]
        else:
            label = "A" if i % 2 else "B"
            rows += [(i, "r1", label), (i, "r2", label)]
    population = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    from evalaudit import rater_agreement
    measured = rater_agreement(population, bootstrap_ci=False).alpha
    assert measured == pytest.approx(_third_rater_alpha(0.1), abs=1e-3)

    q = optimize.brentq(lambda q: _third_rater_alpha(q) - 0.666, 1e-9, 0.9)
    n = 19
    mass = 0.0
    passing = []
    for k in range(1, n):
        frame = _perfect_record(["A"] * k + ["B"] * (n - k))
        f = _one(audit(ratings=frame, config={"seed": 0, "n_boot": 40}),
                 "agreement")
        d_e = 2 * (2 * k) * (2 * (n - k)) / (2 * n * (2 * n - 1))
        expected = 1 - _cp_one_sided_none(n) / d_e
        assert f.lower_bound == pytest.approx(expected, abs=1e-12)
        if f.severity == "info":
            passing.append(k)
            mass += scipy_stats.binom.pmf(k, n, 0.5)
    assert passing == list(range(6, 14))
    rate = (1 - q) ** n * mass
    assert f"{rate:.3f}" == "0.064"
    assert rate > 0.05


def test_a_pass_on_the_bound_says_what_it_assumes():
    """A pass on the bound names the ratings count it takes as the most a
    disagreeing item carries. The judge check pairs one human label with
    one judge label on every item, so the condition always holds there and
    the judge finding does not repeat it."""
    labels = [i % 2 for i in range(100)]
    f = _one(audit(ratings=_perfect_record(labels), config={"seed": 0}),
             "agreement")
    assert (f.severity, f.answered) == ("info", True)
    assert (
        "The bound assumes an item where the raters disagree carries at "
        "most 2 ratings, the most any item here carries, which does not "
        "hold if contested items were sent to extra raters."
    ) in f.detail
    g = _one(audit(ratings=_perfect_record(labels, raters=3),
                   config={"seed": 0}), "agreement")
    assert "carries at most 3 ratings, the most any item here" in g.detail
    # One item of 40 carries a third rating, so the most is 3 and the
    # fewest 2. The bound there is 0.786, a pass at 0.667.
    h = _one(audit(ratings=_alternating_with_extra(40, 1),
                   config={"seed": 0}), "agreement")
    assert (h.severity, h.answered) == ("info", True)
    assert "carries at most 3 ratings, the most any item here" in h.detail
    j = _one(audit(judge={"human": labels, "judge": labels},
                   config={"seed": 0}), "judge")
    assert j.severity == "info"
    assert "The bound assumes" not in j.detail


@pytest.mark.parametrize("level", ["interval", "ordinal"])
def test_an_ordered_record_with_no_interval_is_the_cannot_show_warning(level):
    """30 items, two of them rated 5 and the rest 2. Too many resamples are
    undefined for an interval, so the perfect record is the warning that
    the data cannot show agreement clears the line, which gives no bound
    on the share of items with a disagreement."""
    labels = [5, 5] + [2] * 28
    f = _one(audit(ratings=_perfect_record(labels),
                   config={"seed": 0, "level": level}), "agreement")
    assert not f.result.has_interval
    assert (f.severity, f.answered) == ("warning", False)
    assert f.title == (
        "The data cannot show that rater agreement clears the working "
        "threshold"
    )
    assert "Clopper-Pearson" not in f.detail


def test_the_docs_state_where_the_bound_falls_short():
    doc = " ".join(audit.__doc__.split())
    assert "At 99% confidence and above" not in doc
    assert "a perfect record is always that warning" not in doc
    for phrase in (
        "can be tighter than the exact bound",
        "even one that agrees",
        "with three or four raters",
        "no more ratings than the most any item in the data carries",
        "the data cannot show agreement clears the line",
    ):
        assert phrase in doc, phrase
    config_doc = " ".join(AuditConfig.__doc__.split())
    assert "Otherwise, and always at the ordinal and interval levels" \
        not in config_doc
    for phrase in (
        "no more ratings than the most any item in the data carries",
        "the data cannot show agreement clears the threshold",
    ):
        assert phrase in config_doc, phrase
    finding_doc = " ".join(Finding.__doc__.split())
    assert "no more ratings than the most any item" in finding_doc


# ==========================================================================
# With two ratings per item one disagreement can read stronger than none
#
# The docs state this without a range of levels or sizes. These tests pin
# it at the default confidence, once with fewer resamples and once with a
# disagreement on a label no other rating uses. The bootstrap ends are
# worked out here from the draw the package makes,
# rng.integers(0, n, size=(n_boot, n)), and from alpha written out over the
# label counts of each resample.
# ==========================================================================

def _two_rater_items(n, ones, last=None):
    """The two ratings on each of n items, the first ``ones`` of them 1.
    ``last`` is the second rating on the last item, if it differs."""
    items = [(1, 1) if i < ones else (0, 0) for i in range(n)]
    if last is not None:
        items[-1] = (items[-1][0], last)
    return items


def _two_rater_frame(items):
    rows = []
    for i, (first, second) in enumerate(items):
        rows += [(i, "r1", first), (i, "r2", second)]
    return pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])


def _two_rater_alpha(counts, apart):
    """Nominal alpha for two ratings per item. ``counts`` holds the label
    counts and ``apart`` the items whose two ratings differ, each adding 2
    to the sum behind D_o. The last axis of ``counts`` runs over labels."""
    counts = np.asarray(counts, dtype=float)
    total = counts.sum(axis=-1)
    d_o = 2 * np.asarray(apart, dtype=float) / total
    d_e = (total ** 2 - (counts ** 2).sum(axis=-1)) / (total * (total - 1))
    return 1 - d_o / d_e


def _two_rater_bootstrap(items, n_boot, seed, confidence=0.95):
    """The percentile lower end, every resample's alpha, and how many
    copies of the last item each resample drew."""
    n = len(items)
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    copies = (idx[:, :, None] == np.arange(n)).sum(axis=1)
    labels = sorted({label for pair in items for label in pair})
    per_item = np.array([[pair.count(label) for label in labels]
                         for pair in items])
    counts = copies @ per_item
    apart = copies @ np.array([float(a != b) for a, b in items])
    defined = (counts > 0).sum(axis=1) >= 2
    alphas = np.where(defined, _two_rater_alpha(counts, apart), np.nan)
    good = alphas[np.isfinite(alphas)]
    low = float(np.percentile(good, 100 * (1 - confidence) / 2))
    return low, alphas, copies[:, -1]


def test_with_fewer_resamples_one_disagreement_can_pass_at_95_percent():
    """The limitation the docs state, at the default confidence and line.
    18 items, 6 of them 1, so N is 36 with 12 ones and the perfect
    record's bound is 0.665, just short of 0.667. The bound allows for
    2.76 disagreeing items. With 40 resamples the lower end rests on the
    second most extreme of them, which with seed 3 drew the split item
    twice. So the split record's interval starts at 0.751 and passes. At
    the default 1000 resamples the same seed reads 3 copies there and
    starts below the bound."""
    n, ones = 18, 6
    bound = 1 - _cp_one_sided_none(n) / (2 * 12 * 24 / (36 * 35))
    assert f"{bound:.3f}" == "0.665"
    assert f"{n * _cp_one_sided_none(n):.2f}" == "2.76"
    split = _two_rater_items(n, ones, last=1)
    low, alphas, copies = _two_rater_bootstrap(split, 40, 3)
    assert f"{low:.3f}" == "0.751"
    assert copies[np.argsort(alphas)[1]] == 2
    low_full, alphas_full, copies_full = _two_rater_bootstrap(split, 1000, 3)
    assert low_full < bound
    assert set(copies_full[np.argsort(alphas_full)[24:26]]) == {3}

    config = {"seed": 3, "n_boot": 40}
    none = _one(audit(ratings=_two_rater_frame(_two_rater_items(n, ones)),
                      config=config), "agreement")
    one = _one(audit(ratings=_two_rater_frame(split), config=config),
               "agreement")
    assert none.lower_bound == pytest.approx(bound, abs=1e-12)
    assert (none.severity, none.answered) == ("warning", False)
    assert none.title == PERFECT_TITLE.format(n=n)
    assert one.result.ci_low == pytest.approx(low, abs=1e-12)
    assert (one.severity, one.answered) == ("info", True)
    assert one.title == AGREEMENT_FLOOR_TITLE
    full = _one(audit(ratings=_two_rater_frame(split), config={"seed": 3}),
                "agreement")
    assert full.result.ci_low == pytest.approx(low_full, abs=1e-12)


def test_a_disagreement_on_a_label_no_item_uses_can_read_stronger_at_95_percent():
    """The limitation the docs state, at the default confidence and
    resamples. 24 items, 9 of them 1. On the last item, a 0, the second
    rater gives 2, a label no other rating uses. That adds as much to D_o
    as a 1 would and raises D_e more, so alpha reads higher. With seed 0
    the split record's interval starts above the perfect record's bound,
    and a line between them passes it and leaves the perfect record
    unanswered. A split to 1, a label in use, starts below the bound."""
    n, ones = 24, 9
    bound = _two_rater_bound(n, ones, 0.95)
    assert f"{bound:.4f}" == "0.7549"
    new = _two_rater_items(n, ones, last=2)
    seen = _two_rater_items(n, ones, last=1)
    # N is 48. One item apart in each. The new label leaves 29 zeros, 18
    # ones and one 2. The split to 1 leaves 29 zeros and 19 ones.
    alpha_new = float(_two_rater_alpha([29, 18, 1], 1))
    alpha_seen = float(_two_rater_alpha([29, 19], 1))
    assert (f"{alpha_new:.4f}", f"{alpha_seen:.4f}") == ("0.9174", "0.9147")
    low_new = _two_rater_bootstrap(new, 1000, 0)[0]
    low_seen = _two_rater_bootstrap(seen, 1000, 0)[0]
    assert low_seen < bound < low_new

    config = {"seed": 0, "agreement_threshold": -1.0}
    with_new = _one(audit(ratings=_two_rater_frame(new), config=config),
                    "agreement")
    with_seen = _one(audit(ratings=_two_rater_frame(seen), config=config),
                     "agreement")
    assert with_new.result.alpha == pytest.approx(alpha_new, abs=1e-12)
    assert with_new.result.ci_low == pytest.approx(low_new, abs=1e-12)
    assert with_seen.result.alpha == pytest.approx(alpha_seen, abs=1e-12)
    assert with_seen.result.ci_low == pytest.approx(low_seen, abs=1e-12)

    line = (bound + low_new) / 2
    config = {"seed": 0, "agreement_threshold": line}
    none = _one(audit(ratings=_two_rater_frame(_two_rater_items(n, ones)),
                      config=config), "agreement")
    one = _one(audit(ratings=_two_rater_frame(new), config=config),
               "agreement")
    assert none.lower_bound == pytest.approx(bound, abs=1e-12)
    assert (none.severity, none.answered) == ("warning", False)
    assert none.title == PERFECT_TITLE.format(n=n)
    assert (one.severity, one.answered) == ("info", True)
    assert one.title == AGREEMENT_CLEARS_SET_TITLE


def test_a_pass_on_the_bound_names_the_most_ratings_on_an_item():
    """Three raters, and each of 60 alternating items graded by two of
    them. Every item carries 2 ratings, so the bound is the two-rater one
    and the sentence says 2. The number of raters, 3, is not what the
    bound reads."""
    labels = [i % 2 for i in range(60)]
    frame = _perfect_record(labels, raters=3,
                            missing={(i, i % 3) for i in range(60)})
    assert frame["rater_id"].nunique() == 3
    assert set(frame.groupby("item_id").size()) == {2}
    f = _one(audit(ratings=frame, config={"seed": 0}), "agreement")
    assert f.lower_bound == pytest.approx(
        _two_rater_bound(60, 30, 0.95), abs=1e-12)
    assert (f.severity, f.answered) == ("info", True)
    assert (
        "The bound assumes an item where the raters disagree carries at "
        "most 2 ratings, the most any item here carries, which does not "
        "hold if contested items were sent to extra raters."
    ) in f.detail
    assert "at most 3 ratings" not in f.detail


def test_the_docs_give_the_two_rater_case_without_a_range():
    """The docs say what makes one disagreement read stronger than none,
    with one example. A range of levels or a smallest sample taken from a
    grid of sizes can be broken by a finer search, so none is quoted."""
    import pathlib

    root = pathlib.Path(__file__).resolve().parent.parent
    texts = {
        "audit": audit.__doc__,
        "README": (root / "README.md").read_text(encoding="utf-8"),
        "CHANGELOG": (root / "CHANGELOG.md").read_text(encoding="utf-8"),
    }
    for name, text in texts.items():
        flat = " ".join(text.split())
        for phrase in (
            "at confidence levels above 95%",
            "smallest sample it showed on",
            "300 items at 95.2%",
            "and below it showed only on lines below 0",
        ):
            assert phrase not in flat, (name, phrase)
        for phrase in (
            "can be tighter than the exact bound",
            "at a high confidence such as 99% than at 95%",
            "with fewer resamples",
            "a label no agreeing item uses",
            "On 18 items graded by two raters, the first 6 of them 1",
            "n_boot=40",
            "0.751",
        ):
            assert phrase in flat, (name, phrase)


# --------------------------------------------------------------------------
# 0.7.0 wave 11. The judge finding reads every slice. A few odd items in a
# slice of their own used to turn the critical finding into a warning or a
# pass, and a slice the judge got wrong on every item raised nothing.
# --------------------------------------------------------------------------

SLICE_CRITICAL = "The judge comes apart on one slice of the data"
SLICE_PROVISIONAL = "The judge may come apart on a thin slice of the data"


def _labels(n, accuracy, rng):
    human = rng.choice(["pass", "fail"], n)
    judge = human.copy()
    flip = rng.random(n) > accuracy
    judge[flip] = np.where(human[flip] == "pass", "fail", "pass")
    return list(human), list(judge)


def _judge_parts(*parts, seed=0):
    """Slices built in turn. A part is (name, n, accuracy), or (name, human,
    judge) with the labels given."""
    rng = np.random.default_rng(seed)
    human, judge, slices = [], [], []
    for name, first, second in parts:
        h, j = (
            _labels(first, second, rng) if isinstance(first, int)
            else (first, second)
        )
        human, judge = human + h, judge + j
        slices += [name] * len(h)
    return {"human": human, "judge": judge, "slices": slices}


EASY_AND_HARD = [("easy", 400, 0.98), ("hard", 80, 0.55)]


@pytest.mark.parametrize("extra, named, title, leans", [
    ([], "hard", SLICE_CRITICAL, "slice 'hard'"),
    ([("rare", ["fail"] * 2, ["pass"] * 2)], "hard", SLICE_CRITICAL,
     "slice 'hard'"),
    ([("flip", ["fail"] * 5, ["pass"] * 5)], "hard", SLICE_CRITICAL,
     "slice 'hard'"),
    ([("rare", ["pass"] * 18 + ["fail"] * 2, ["pass"] * 20)], "hard",
     SLICE_CRITICAL, "slice 'hard'"),
    # 'hard' sits below the overall interval on 80 items too, and neither
    # slice clears 0.667, so the finding names both.
    ([("wrong", ["fail"] * 40, ["pass"] * 40)], "wrong",
     "The judge comes apart on 2 slices of the data",
     "slices 'wrong' and 'hard'"),
], ids=["alone", "two-items", "five-items", "rare-fails", "a-worse-slice"])
def test_the_critical_slice_finding_names_the_slice_the_rule_picked(
    extra, named, title, leans
):
    f = _one(audit(judge=_judge_parts(*EASY_AND_HARD, *extra),
                   config={"seed": 0}), "judge")
    assert (f.severity, f.answered, f.title) == ("critical", True, title)
    assert f.result.worst_slice == named
    assert f"lice {named!r} agrees at" in f.detail
    assert f"Any ranking that leans on {leans} is unsupported" in f.detail
    assert "No slice carries both" not in f.detail


def test_a_slice_wrong_on_every_item_is_critical_when_the_rest_is_good():
    """40 items the humans fail and the judge passes, beside 560 at 98%.
    This read as a pass."""
    r = audit(judge=_judge_parts(
        ("code", 300, 0.98), ("math", 260, 0.98),
        ("safety", ["fail"] * 40, ["pass"] * 40),
    ), config={"seed": 0})
    f = _one(r, "judge")
    assert (f.severity, f.title) == ("critical", SLICE_CRITICAL)
    assert "Worst slice 'safety' agrees at -0.975 on 40 items" in f.detail
    assert "Any ranking that leans on slice 'safety' is unsupported" in f.detail
    assert "No critical findings" not in r.summary()


@pytest.mark.parametrize("thin", [
    ("tiny", ["fail"] * 12, ["pass"] * 12),
    ("tiny", ["fail", "pass"] * 6, ["pass", "fail"] * 5 + ["fail", "pass"]),
], ids=["fixed", "interval"])
def test_only_a_thin_slice_is_a_provisional_warning(thin):
    """Below 30 items the overall verdict would have been a pass, so the
    finding is a warning that names the slice and its item count."""
    f = _one(audit(judge=_judge_parts(("most", 600, 0.98), thin),
                   config={"seed": 0}), "judge")
    assert f.result.ci_low > 0.8
    assert f.result.worst_slice is None
    assert (f.severity, f.answered, f.title) == (
        "warning", True, SLICE_PROVISIONAL
    )
    assert "Slice 'tiny' agrees at" in f.detail
    assert f.detail.startswith(
        "The interval on the judge's agreement with the humans sits wholly "
        "above the 0.667 this report is holding it to, and a thin slice of "
        "the data sits wholly below that interval. "
    )
    assert f.detail.endswith(
        " That slice holds only 12 items, fewer than the 30 a slice needs "
        "before it is named as the worst, so treat the gap as provisional and "
        "grade more of them before acting. This finding is provisional, since "
        "it rests on a slice that thin. Have humans label more items from "
        "slice 'tiny' before any ranking leans on it."
    )
    assert "Nothing to do here" not in f.detail


def test_a_thin_slice_keeps_the_overall_warning_and_is_still_named():
    """The judge already falls short over the whole eval, which is the firmer
    result, so the title stays on that. The detail names the thin slice and
    calls it provisional."""
    data = _judge_parts(
        ("most", 400, 0.75), ("tiny", ["fail"] * 12, ["pass"] * 12)
    )
    f = _one(audit(judge=data, config={"seed": 0}), "judge")
    assert f.result.ci_high < 0.667
    assert (f.severity, f.title) == (
        "warning", "Judge-human agreement is below the working threshold"
    )
    assert "Slice 'tiny' agrees at" in f.detail
    assert "provisional" in f.detail


def test_a_thin_slice_finding_keeps_the_note_on_a_configured_line():
    data = _judge_parts(
        ("most", 600, 0.98), ("tiny", ["fail"] * 12, ["pass"] * 12)
    )
    f = _one(audit(judge=data, config={"seed": 0, "judge_threshold": 0.7}),
             "judge")
    assert f.title == SLICE_PROVISIONAL
    assert "This report sets the line at 0.700" in f.detail


def test_adding_worse_items_never_softens_the_slice_finding():
    """One more wrong answer at a time, from 35 of 40 wrong to all 40. The
    last step withholds the interval and used to drop the finding."""
    for wrong in range(35, 41):
        data = _judge_parts(
            ("most", 560, 0.98),
            ("bad", ["fail"] * 40, ["pass"] * wrong + ["fail"] * (40 - wrong)),
        )
        f = _one(audit(judge=data, config={"seed": 0}), "judge")
        assert (f.severity, f.result.worst_slice) == ("critical", "bad"), wrong


# ==========================================================================
# 0.7.0. The margin finding when the systems' own names end in A or B, when
# scores come as dict views, and when the scores are in tenths.
# ==========================================================================

_HIGH = [1] * 34 + [0] * 6
_LOW = [0] * 30 + [1] * 10


@pytest.mark.parametrize("first, second", [
    ("System B", "System A"),
    ("system b", "system a"),
    ("B", "A"),
    ("model-b", "model-a"),
    ("System B", "baseline"),
    ("baseline", "System A"),
    ("prompt_B", "control"),
])
@pytest.mark.parametrize("first_wins", [True, False])
@pytest.mark.parametrize("claim", ["none", "winner", "loser"])
def test_names_that_cross_the_letters_are_printed_in_their_place(
    first, second, first_wins, claim
):
    """With 'System B' passed first, the comparison summary's System A was
    the client's System B. One paragraph said System A is higher and then
    not to report System A as better."""
    scores = {first: _HIGH, second: _LOW} if first_wins else {
        first: _LOW, second: _HIGH}
    higher, lower = (first, second) if first_wins else (second, first)
    config = {"seed": 0, "paired": True}
    if claim != "none":
        config["claimed_winner"] = higher if claim == "winner" else lower
    f = _one(audit(scores=scores, config=config), "compare")
    assert not f.result.crosses_zero
    assert "In the summary that follows" not in f.detail
    assert f" {higher} is higher by this measure." in f.detail
    assert f.detail.count("is higher by this measure") == 1
    # The rest of the comparison summary is still there word for word.
    word = "A" if first_wins else "B"
    assert f.result.summary().replace(
        f"System {word} is higher", f"{higher} is higher") in f.detail
    if claim == "loser":
        assert f"Do not report {lower} as better than {higher}" in f.detail


def test_a_borderline_margin_between_crossed_names_prints_the_names():
    a, b = _paired(39, 23, 0, 200)
    f = _one(audit(scores={"System B": a, "System A": b},
                   config={"seed": 0, "paired": True}), "compare")
    assert f.title == "The headline margin is borderline"
    assert "In the summary that follows" not in f.detail
    assert " System B is higher by this measure." in f.detail
    assert "System A is higher" not in f.detail


def test_names_that_already_match_the_letters_need_no_key():
    f = _one(audit(scores={"System A": _HIGH, "System B": _LOW},
                   config={"seed": 0, "paired": True}), "compare")
    assert "In the summary that follows" not in f.detail
    assert f.result.summary() in f.detail
    assert "System A is higher by this measure." in f.detail


@pytest.mark.parametrize("first, second", [
    ("System B v2", "System A v1"),
    ("System B (new)", "System A (old)"),
    ("System B.", "System A."),
    ("SystemB", "SystemA"),
    ("system_b-2024", "baseline"),
    ("baseline", "SYSTEM A (2023)"),
    ("System A v2", "System A v1"),
    ("System B v2", "System B v1"),
    ("B v2", "A v1"),
    ("arm B, long prompt", "control"),
    ("System A v1", "System B v2"),
    ("System A (old)", "System B (new)"),
    ("System A", "baseline"),
    ("baseline", "System B"),
    ("SystemA", "SystemB"),
])
@pytest.mark.parametrize("first_wins", [True, False])
@pytest.mark.parametrize("claim", ["none", "winner", "loser"])
def test_names_that_hold_the_letters_are_printed_in_their_place(
    first, second, first_wins, claim
):
    """'System B v2' before 'System A v1' printed "In the summary that
    follows, System A is System B v2 and System B is System A v1." and then
    "System A is higher by this measure." A reader could take either letter
    for either system. The names go in place of the letters whenever the
    first name holds B or the second holds A, as a word of its own, and
    whenever either name holds System A or System B, where a key would read
    "System A is System A v1"."""
    scores = {first: _HIGH, second: _LOW} if first_wins else {
        first: _LOW, second: _HIGH}
    higher, lower = (first, second) if first_wins else (second, first)
    config = {"seed": 0, "paired": True}
    if claim != "none":
        config["claimed_winner"] = higher if claim == "winner" else lower
    f = _one(audit(scores=scores, config=config), "compare")
    assert not f.result.crosses_zero
    assert "In the summary that follows" not in f.detail
    assert f" {higher} is higher by this measure." in f.detail
    assert f.detail.count("is higher by this measure") == 1
    word = "A" if first_wins else "B"
    assert f.result.summary().replace(
        f"System {word} is higher", f"{higher} is higher") in f.detail
    # A name that ends in a full stop is no longer followed by a second one
    # in the key.
    assert "System A.." not in f.detail and "System B.." not in f.detail
    if claim == "loser":
        assert f"Do not report {lower} as better than {higher}" in f.detail


@pytest.mark.parametrize("first, second", [
    ("Plan A", "Plan B"), ("arm a, short prompt", "arm b"),
    ("Alpha", "Beta"), ("about", "bravo"), ("systematic", "cab"),
    ("A1", "B1"),
])
def test_names_whose_letters_match_their_places_keep_the_key(first, second):
    """Nothing in either name can be read as the other place's letter, and
    neither holds System A or System B, so the key reads plainly and the
    summary stays word for word."""
    f = _one(audit(scores={first: _HIGH, second: _LOW},
                   config={"seed": 0, "paired": True}), "compare")
    assert (
        f"In the summary that follows, System A is {first} and System B is "
        f"{second}. " + f.result.summary()
    ) in f.detail


@pytest.mark.parametrize("first, second", [("v2.", "v1."), ("new", "old!"),
                                           ("why?", "plan.")])
@pytest.mark.parametrize("claim", ["none", "winner", "loser"])
def test_a_name_that_ends_a_sentence_gets_no_second_mark(first, second, claim):
    """'System B.' and 'System A.' printed "System A.." in the key and in the
    sentence on a contradicted claim. A name that already ends in a full
    stop, a question mark or an exclamation mark keeps its own mark there,
    as a claim does in the report's summary."""
    config = {"seed": 0, "paired": True}
    if claim != "none":
        config["claimed_winner"] = first if claim == "winner" else second
    f = _one(audit(scores={first: _HIGH, second: _LOW}, config=config),
             "compare")
    for mark in ".?!":
        assert f"{mark}." not in f.detail
    assert (
        f"In the summary that follows, System A is {first} and System B is "
        f"{second} " + f.result.summary()
    ) in f.detail
    if claim == "loser":
        assert (
            f"The claim names {second} as the winner, but the interval "
            f"supports {first} over {second} "
        ) in f.detail


@pytest.mark.parametrize("first, second", [("new", "old"), ("a", "b"),
                                           ("model-a", "model-b"),
                                           ("data", "club")])
def test_names_that_do_not_cross_the_letters_keep_the_key(first, second):
    f = _one(audit(scores={first: _HIGH, second: _LOW},
                   config={"seed": 0, "paired": True}), "compare")
    assert (
        f"In the summary that follows, System A is {first} and System B is "
        f"{second}. " + f.result.summary()
    ) in f.detail


@pytest.mark.parametrize("first, second", [
    ("System Bravo", "System Alpha"),
    ("System Alpha", "System Bravo"),
    ("system bravo 2", "control"),
    ("control", "SYSTEM ALPHA"),
    ("System-Beta", "System_Alpha"),
    ("our System Bob build", "baseline"),
    ("baseline", "System Apex (old)"),
    ("SystemBravo", "SystemAlpha"),
    ("systemBeta", "control"),
])
@pytest.mark.parametrize("first_wins", [True, False])
@pytest.mark.parametrize("claim", ["none", "winner", "loser"])
def test_names_that_hold_a_system_label_with_more_after_it_are_printed(
    first, second, first_wins, claim
):
    """'System Bravo' before 'System Alpha' printed "In the summary that
    follows, System A is System Bravo and System B is System Alpha." and then
    "System A is higher by this measure." The label only counted when no
    letter followed it. A name that holds System A or System B, in any case
    and with anything after it, now has the names printed in place of the
    letters."""
    scores = {first: _HIGH, second: _LOW} if first_wins else {
        first: _LOW, second: _HIGH}
    higher, lower = (first, second) if first_wins else (second, first)
    config = {"seed": 0, "paired": True}
    if claim != "none":
        config["claimed_winner"] = higher if claim == "winner" else lower
    f = _one(audit(scores=scores, config=config), "compare")
    assert not f.result.crosses_zero
    assert "In the summary that follows" not in f.detail
    assert f" {higher} is higher by this measure." in f.detail
    assert f.detail.count("is higher by this measure") == 1
    assert "System A is higher" not in f.detail
    assert "System B is higher" not in f.detail
    word = "A" if first_wins else "B"
    assert f.result.summary().replace(
        f"System {word} is higher", f"{higher} is higher") in f.detail
    if claim == "loser":
        assert f"Do not report {lower} as better than {higher}" in f.detail


@pytest.mark.parametrize("first, second", [
    ("systematic", "cab"), ("Systematic", "Cab"), ("SYSTEMATIC", "CAB"),
    ("Systems", "Bravo"), ("subsystem", "about"),
])
def test_system_run_into_a_word_is_not_a_label(first, second):
    """With no gap, the letter after "system" counts when no letter follows
    it, or when it is a capital after a lower-case "system", as in
    "SystemBravo". So "systematic" in any case is a word and keeps the
    key."""
    f = _one(audit(scores={first: _HIGH, second: _LOW},
                   config={"seed": 0, "paired": True}), "compare")
    assert (
        f"In the summary that follows, System A is {first} and System B is "
        f"{second}. " + f.result.summary()
    ) in f.detail


# --------------------------------------------------------------------------
# 0.7.0, round five. Names are read after NFKC normalisation and case
# folding. "System \uff22" before "System \uff21", in fullwidth letters,
# printed "In the summary that follows, System A is System \uff22 and System
# B is System \uff21." and then "System A is higher by this measure."
# --------------------------------------------------------------------------

@pytest.mark.parametrize("first, second, reads", [
    ("System \uff22", "System \uff21", ("System B", "System A")),
    ("\uff33\uff39\uff33\uff34\uff25\uff2d \uff22", "control",
     ("SYSTEM B", "control")),
    ("\uff53\uff59\uff53\uff54\uff45\uff4d\uff42", "control",
     ("systemb", "control")),
    ("\uff33\uff59\uff53\uff54\uff45\uff4d\uff22\uff52\uff41\uff56\uff4f",
     "control", ("SystemBravo", "control")),
    ("System \u24b7", "System \u24b6", ("System B", "System A")),
    ("System \U0001d401", "System \U0001d400", ("System B", "System A")),
    ("model \uff22", "baseline", ("model B", "baseline")),
    ("control", "arm \u24d0", ("control", "arm a")),
], ids=["fullwidth", "fullwidth-upper", "fullwidth-no-gap", "fullwidth-camel",
        "circled", "math-bold", "letter-word-first", "letter-word-second"])
@pytest.mark.parametrize("first_wins", [True, False])
def test_names_in_compatibility_letters_are_read_as_their_letters(
    first, second, reads, first_wins
):
    """Each name reads as the plain text beside it once NFKC folds its
    compatibility characters. As plain text the pair would have its names
    printed, so it does in these letters too."""
    import unicodedata

    assert tuple(
        unicodedata.normalize("NFKC", name) for name in (first, second)
    ) == reads
    scores = {first: _HIGH, second: _LOW} if first_wins else {
        first: _LOW, second: _HIGH}
    higher = first if first_wins else second
    f = _one(audit(scores=scores, config={"seed": 0, "paired": True}),
             "compare")
    assert not f.result.crosses_zero
    assert "In the summary that follows" not in f.detail
    assert f" {higher} is higher by this measure." in f.detail
    assert f.detail.count("is higher by this measure") == 1
    word = "A" if first_wins else "B"
    assert f.result.summary().replace(
        f"System {word} is higher", f"{higher} is higher") in f.detail
    plain = _one(audit(scores=dict(zip(reads, scores.values())),
                       config={"seed": 0, "paired": True}), "compare")
    assert "In the summary that follows" not in plain.detail


@pytest.mark.parametrize("first, second", [
    ("arm \uff21", "arm \uff22"), ("\uff2e\uff45\uff57", "\uff2f\uff4c\uff44"),
    ("model \u2460", "model \u2461"),
], ids=["letters-in-place", "fullwidth-words", "circled-digits"])
def test_compatibility_names_that_do_not_cross_keep_the_key(first, second):
    """A first name that reads as arm A and a second that reads as arm B put
    each letter in its own place, and the key is kept."""
    f = _one(audit(scores={first: _HIGH, second: _LOW},
                   config={"seed": 0, "paired": True}), "compare")
    assert (
        f"In the summary that follows, System A is {first} and System B is "
        f"{second}. " + f.result.summary()
    ) in f.detail


@pytest.mark.parametrize("first", ["System B\u0307", "model B\u0307"],
                         ids=["system-label", "letter-word"])
def test_a_name_that_counts_as_given_still_counts_after_nfkc(first):
    """B followed by a combining dot holds the letter B as given. NFKC joins
    the two into one letter that is not B, and the name still counts, so
    the names are printed as before."""
    import unicodedata

    assert "B" not in unicodedata.normalize("NFKC", first)
    f = _one(audit(scores={first: _HIGH, "control": _LOW},
                   config={"seed": 0, "paired": True}), "compare")
    assert "In the summary that follows" not in f.detail
    assert f" {first} is higher by this measure." in f.detail


# --------------------------------------------------------------------------
# 0.7.0, round five. Where the normal approximation puts every paired
# difference out of reach and the shipped McNemar test reaches the power at
# a difference equal to the rate, the power summary says so. The finding
# read the approximation alone. With an effect equal to the rate it said
# "This eval had under 80% power for the effect at issue" beside a summary
# that gave the shipped test 86.3% there, and asked for 231 pairs where the
# 220 run were enough. It now reads the summary's figure. A smaller effect
# keeps the approximation's verdict, and the finding says whose it is.
# --------------------------------------------------------------------------

from evalaudit._types import _rate  # noqa: E402
from evalaudit.audit import _points  # noqa: E402


def _trinomial_power(n, rate, difference, alpha):
    """Power of the rule compare_paired runs, summed over every table of n
    pairs. b pairs favour the first system and c the second, with chances
    (rate + d) / 2 and (rate - d) / 2, and the rest agree. Below 25
    discordant pairs the rule is the exact binomial p-value, and from 25 the
    corrected chi-square, rejecting below alpha."""
    from scipy.special import gammaln, xlogy

    b, c = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    b, c = b[b + c <= n], c[b + c <= n]
    m = b + c
    with np.errstate(divide="ignore"):
        log_p = (
            gammaln(n + 1) - gammaln(b + 1) - gammaln(c + 1)
            - gammaln(n - m + 1) + xlogy(b, (rate + difference) / 2)
            + xlogy(c, (rate - difference) / 2) + xlogy(n - m, 1 - rate)
        )
    p_value = np.ones(m.shape)
    small = (m > 0) & (m < 25)
    p_value[small] = np.minimum(2 * scipy_stats.binom.cdf(
        np.minimum(b, c)[small], m[small], 0.5), 1.0)
    large = m >= 25
    p_value[large] = scipy_stats.chi2.sf(
        (np.abs(b - c)[large] - 1.0) ** 2 / m[large], 1)
    return float(np.exp(log_p)[p_value < alpha].sum())


def _connor_power(n, rate, difference, alpha):
    """Connor's normal approximation to McNemar's power, as published."""
    z = scipy_stats.norm.ppf(1 - alpha / 2)
    spread = rate - difference ** 2
    reach = math.sqrt(n) * difference - z * math.sqrt(rate)
    if spread <= 0:
        return 1.0 if reach > 0 else 0.0
    return float(scipy_stats.norm.cdf(reach / math.sqrt(spread)))


def _paired_power_finding(n, rate, alpha, power, effect):
    """One system scored on n items, read as paired at a supplied rate."""
    scores = {"model": [1] * (n // 2) + [0] * (n - n // 2)}
    return _one(audit(scores=scores, config=dict(
        paired=True, discordance_rate=rate, alpha=alpha, power=power,
        effect_of_interest=effect, seed=0)), "power")


_UNDER = "This eval had under {power} power for the effect at issue"
_ON_THE_APPROXIMATION = (
    "On the normal approximation this eval had under {power} power for the "
    "effect at issue"
)


def _at_the_rate(figure):
    return (
        f"The effect at issue equals the discordance rate. There every "
        f"discordant pair goes one way, and the test evalaudit runs has the "
        f"{figure} power the summary gives."
    )


def _below_the_rate(figure, power):
    return (
        f" The verdict that this eval had under {power} power is the normal "
        f"approximation's. The test evalaudit runs has less power at the "
        f"effect at issue than the {figure} the summary gives at the rate, "
        f"and this check does not work out whether it reaches {power} there."
    )


@pytest.mark.parametrize("n, rate, alpha, power, figure", [
    (220, 0.05, 0.01, 0.8, "86.3%"), (100, 0.1, 0.05, 0.9, "94.2%"),
    (184, 0.05, 0.05, 0.9, "90.2%"), (204, 0.05, 0.01, 0.8, "80.4%"),
    (40, 0.075, 0.05, 0.8, None), (220, 0.024, 0.05, 0.8, None),
])
def test_an_effect_equal_to_the_rate_is_read_as_the_summary_reads_it(
    n, rate, alpha, power, figure
):
    """At the first four settings the shipped test reaches the power at a
    difference equal to the rate, over every table, and the finding says
    the eval was large enough. At the last two it falls short there too,
    and the finding stays critical beside the plain cap."""
    exact = _trinomial_power(n, rate, rate, alpha)
    assert _connor_power(n, rate, rate, alpha) < power
    shown = _rate(power)
    f = _paired_power_finding(n, rate, alpha, power, rate)
    assert not f.result.attainable and f.result.has_difference
    if figure is not None:
        assert exact >= power and f"{100 * exact:.1f}%" == figure
        assert f.severity == "info"
        assert f.title == "This eval was large enough for the effect at issue"
        assert f"its power is {figure}." in f.detail
        assert _at_the_rate(figure) in f.detail
        assert "would take roughly" not in f.detail
        assert f"under {shown} power" not in f.detail
    else:
        assert exact < power
        assert f.severity == "critical"
        assert f.title == _UNDER.format(power=shown)
        assert (
            f"so at a rate of {_rate(rate)} no difference of any size reaches "
            f"{shown} power."
        ) in f.detail
        assert "equals the discordance rate" not in f.detail


def test_a_measured_rate_equal_to_the_effect_reads_the_shipped_power():
    """220 paired items, 8 won by new alone and 3 by old alone, so the
    measured rate is 5%. At a 1% level the interval includes zero and runs
    past 5 points on new's side. The shipped test has 86.3% power at a
    5-point difference, and the finding no longer asks for 231 pairs."""
    new = np.array([1] * 100 + [0] * 120)
    old = new.copy()
    old[:8] = 0
    old[150:153] = 1
    assert np.mean(new != old) == 0.05
    exact = _trinomial_power(220, 0.05, 0.05, 0.01)
    assert f"{100 * exact:.1f}%" == "86.3%"
    f = _one(audit(scores={"new": new, "old": old}, config=dict(
        paired=True, alpha=0.01, confidence=0.99, effect_of_interest=0.05,
        seed=0)), "power")
    assert f.severity == "info"
    assert f.title == "This eval was large enough for the effect at issue"
    assert _at_the_rate("86.3%") in f.detail
    assert (
        "The interval on the margin rules out old ahead by this much, and it "
        "cannot rule out new ahead by this much."
    ) in f.detail
    assert "231" not in f.detail


@pytest.mark.parametrize("effect", [0.049, 0.045, 0.025])
def test_an_effect_below_the_rate_says_the_verdict_is_the_approximations(
    effect
):
    """220 pairs at a 5% rate and a 1% level. Connor's power is under 80% at
    each effect, so the verdict stays critical. Over every table the shipped
    test has 82.1% at 4.9 points, which reaches 80%, and less at the other
    two. So the finding says the verdict is the approximation's and gives
    the shipped test's power at the rate as the most it can have."""
    exact = _trinomial_power(220, 0.05, effect, 0.01)
    most = _trinomial_power(220, 0.05, 0.05, 0.01)
    assert _connor_power(220, 0.05, effect, 0.01) < 0.8
    assert exact < most
    if effect == 0.049:
        assert exact >= 0.8
    f = _paired_power_finding(220, 0.05, 0.01, 0.8, effect)
    assert f.severity == "critical"
    assert f.title == _ON_THE_APPROXIMATION.format(power="80%")
    assert (
        f"its power is {_rate(most)}. At any smaller difference its power is "
        f"lower."
    ) in f.detail
    assert _below_the_rate(_rate(most), "80%") in f.detail
    assert (
        f"Finding an effect of {_points(effect)} at 80% power would take"
    ) in f.detail


def test_an_effect_below_the_rate_under_the_plain_cap_keeps_its_title():
    """40 pairs at a 7.5% rate. The shipped test has 7.6% power at a
    difference equal to the rate, so at 7 points it has less still and the
    plain verdict holds on the approximation and on the shipped test."""
    assert _trinomial_power(40, 0.075, 0.07, 0.05) < \
        _trinomial_power(40, 0.075, 0.075, 0.05) < 0.8
    f = _paired_power_finding(40, 0.075, 0.05, 0.8, 0.07)
    assert f.severity == "critical"
    assert f.title == _UNDER.format(power="80%")
    assert "normal approximation's" not in f.detail


_RATE_GRID = dict(alphas=(0.05, 0.01, 1e-3), powers=(0.5, 0.8, 0.9),
                  rates=(0.05, 0.1, 0.3),
                  sizes=(10, 20, 30, 40, 60, 100, 150, 220, 300))


def test_every_effect_at_the_rate_gets_the_verdict_the_tables_give():
    """Over a grid of levels, powers, rates and sizes where Connor's formula
    puts the figure above the rate, an effect equal to the rate is called
    large enough exactly where the shipped test reaches the power over
    every table."""
    from evalaudit import detectable_effect

    seen = {"reached": 0, "short": 0}
    for alpha in _RATE_GRID["alphas"]:
        for power in _RATE_GRID["powers"]:
            for rate in _RATE_GRID["rates"]:
                for n in _RATE_GRID["sizes"]:
                    r = detectable_effect(n, alpha=alpha, power=power,
                                          discordance_rate=rate)
                    if r.attainable or not r.has_difference:
                        continue
                    exact = _trinomial_power(n, rate, rate, alpha)
                    if abs(exact - power) < 1e-9:
                        continue
                    f = _paired_power_finding(n, rate, alpha, power, rate)
                    key = (alpha, power, rate, n, exact)
                    if exact > power:
                        seen["reached"] += 1
                        assert f.title == (
                            "This eval was large enough for the effect at "
                            "issue"), key
                    else:
                        seen["short"] += 1
                        assert f.title == _UNDER.format(
                            power=_rate(power)), key
    assert seen["reached"] > 0 and seen["short"] > 0


def test_scores_given_as_dict_views_are_refused_as_dict_views():
    """0.6.0 read them. The refusal called a view of six scores "a single
    value of type dict_values"."""
    new = {f"q{i}": s for i, s in enumerate([1, 0, 1, 1, 0, 1])}
    old = {f"q{i}": s for i, s in enumerate([0, 0, 1, 0, 1, 1])}
    with pytest.raises(ValueError) as refused:
        audit(scores={"new": new.values(), "old": old.values()},
              config={"seed": 0})
    assert str(refused.value) == (
        "scores for new must be a list, tuple, 1-D array or pandas Series, "
        "one score per item, got a dict view, dict_values. Pass list(...) of "
        "it instead. That reads it in the dict's own order, so check that "
        "this is the item order"
    )
    r = audit(scores={"new": list(new.values()), "old": list(old.values())},
              config={"seed": 0})
    assert _one(r, "compare").result.n == 6


@pytest.mark.parametrize("divide_by", [10, 3])
@pytest.mark.parametrize("seed", range(5))
def test_the_margin_finding_does_not_depend_on_the_unit_of_the_scores(
    divide_by, seed
):
    """In whole points this margin does not exclude zero. In tenths a bound
    of 1e-17 read as clearing it, and the finding went from critical to
    info."""
    a = np.array([5, 8, 8, 5, 7, 8, 5, 2, 6, 8])
    b = np.array([4, 7, 7, 5, 6, 7, 6, 3, 5, 7])
    config = {"seed": seed, "paired": True, "claimed_winner": "new"}
    whole = _one(audit(scores={"new": a, "old": b}, config=config), "compare")
    scaled = _one(audit(scores={"new": a / divide_by, "old": b / divide_by},
                        config=config), "compare")
    assert whole.title == "The headline margin does not exclude zero"
    assert (scaled.title, scaled.severity) == (whole.title, whole.severity)
    assert scaled.severity == "critical"
    assert scaled.result.p_value == whole.result.p_value


def test_a_level_margin_in_tenths_puts_the_claimed_winner_on_neither_side():
    a = np.array([3, 7, 6, 2, 9, 4, 8, 1]) / 10
    b = np.array([1, 8, 3, 6, 8, 7, 1, 6]) / 10
    f = _one(audit(scores={"new": a, "old": b},
                   config={"seed": 0, "paired": True, "claimed_winner": "new"}),
             "compare")
    assert (
        "The point estimate is zero, so it puts new, the claimed winner, on "
        "neither side."
    ) in f.detail


# ==========================================================================
# 0.7.0, final review. The power finding, the config and the rater finding
#
# Reference values come from scipy, from a formula or a count written out
# here, or from arithmetic in the docstring.
# ==========================================================================

_LARGE_ENOUGH_TITLE = "This eval was large enough for the effect at issue"


def _paired_counts(first_only, second_only, both, neither):
    """Two systems on the same items, built from the four counts."""
    new = [1] * first_only + [0] * second_only + [1] * both + [0] * neither
    old = [0] * first_only + [1] * second_only + [1] * both + [0] * neither
    return {"new": new, "old": old}


# --------------------------------------------------------------------------
# A null margin is informative only when its interval excludes the effect
# --------------------------------------------------------------------------

def test_a_null_that_still_contains_the_effect_is_not_called_informative():
    """38 pairs won by new, 28 by old, 100 both pass and 54 both fail. The
    interval runs from -2.7 to 11.8 points and the effect is 10.5, which the
    design reaches. The finding used to end "Nothing to do here. A null
    result from this eval would be worth something", beside a margin finding
    that asks for more items. Changed in round seven. Connor's formula
    reaches 80% at 10.5 points here, and the shipped test has 78.7% at the
    measured 30% rate, summed over every table. So the finding is the
    critical one, and it says why."""
    r = audit(scores=_paired_counts(38, 28, 100, 54), config={
        "effect_of_interest": 0.105, "paired": True, "seed": 0,
    })
    margin = _one(r, "compare")
    assert margin.severity == "critical"
    assert -0.105 < margin.result.ci_low < 0 < 0.105 < margin.result.ci_high
    f = _one(r, "power")
    assert f.result.difference <= 0.105
    exact = _leading_trinomial(220, 0.3, 0.105, 0.05)
    assert _connor_power(220, 0.3, 0.105, 0.05) >= 0.8 > exact
    assert (f.severity, f.title) == ("critical", _UNDER.format(power="80%"))
    assert "worth something" not in f.detail
    assert "Nothing to do here" not in f.detail
    assert (
        "The interval on the margin rules out old ahead by this much, and it "
        "cannot rule out new ahead by this much."
        + _short_sentence(f"{100 * exact:.1f}%", "the measured rate of 30%")
    ) in f.detail
    assert "run enough more items to close the interval" in margin.detail
    assert "state the result as unresolved" in margin.detail


def test_a_null_that_contains_the_effect_both_ways_says_so():
    """30 wins each on 200 items. The design reaches 10.6 points at 80%
    power and a 5% level. The interval is at 99.99%, where it runs about
    3.89 * sqrt(60) / 200, 15 points, either side of zero. So it contains a
    12-point effect both ways."""
    r = audit(scores=_paired_counts(30, 30, 70, 70), config={
        "paired": True, "seed": 0, "n_boot": 0, "confidence": 0.9999,
        "effect_of_interest": 0.12,
    })
    c = _one(r, "compare").result
    assert c.ci_low < -0.12 and 0.12 < c.ci_high
    f = _one(r, "power")
    assert f.title == _LARGE_ENOUGH_TITLE
    assert (
        "The interval on the margin runs past an effect this size in both "
        "directions, so the data cannot show an effect this size and cannot "
        "rule one out. Power says what an eval this size could be expected "
        "to find before it ran."
    ) in f.detail
    assert "rules out a difference this large" not in f.detail
    assert "report the effect as unresolved" in f.detail


def test_a_null_whose_interval_excludes_the_effect_may_say_so():
    """1,200 items, 100 discordant pairs split 52 to 48. The interval is
    within 2 points either side, so it excludes 5 points both ways, and the
    design reaches 5 points."""
    r = audit(scores=_paired_counts(52, 48, 600, 500), config={
        "effect_of_interest": 0.05, "paired": True, "seed": 0,
    })
    c = _one(r, "compare").result
    assert c.crosses_zero
    assert -0.05 < c.ci_low and c.ci_high < 0.05
    f = _one(r, "power")
    assert (f.severity, f.title) == ("info", _LARGE_ENOUGH_TITLE)
    assert (
        "The interval on the margin also stops short of the effect in both "
        "directions, so this data rules out a difference this large. A "
        "smaller difference is still open, and the margin finding covers it."
    ) in f.detail
    assert "Nothing to do here" not in f.detail
    assert "unresolved" not in f.detail


def test_the_power_finding_reads_the_interval_on_every_null():
    """Random paired evals. When a margin is null and the design reaches the
    effect, the finding says the effect is ruled out exactly when the
    interval excludes it on both sides. Each effect is drawn just above the
    smallest difference the design reaches, where both cases turn up."""
    from evalaudit import detectable_effect

    rng = np.random.default_rng(2026)
    ruled_out = left_open = 0
    for _ in range(150):
        n = int(rng.integers(60, 900))
        rate = rng.uniform(0.05, 0.4)
        counts = rng.multinomial(
            n, [rate / 2, rate / 2, (1 - rate) / 2, (1 - rate) / 2]
        )
        discordant = counts[0] + counts[1]
        if discordant == 0:
            continue
        reach = detectable_effect(n, discordance_rate=discordant / n)
        effect = float(reach.difference * rng.uniform(1.0, 1.3))
        r = audit(scores=_paired_counts(*counts), config={
            "effect_of_interest": effect, "paired": True, "seed": 0,
        })
        c = _one(r, "compare").result
        f = _one(r, "power")
        if f.title != _LARGE_ENOUGH_TITLE:
            continue
        excluded = -effect < c.ci_low and c.ci_high < effect
        assert ("this data rules out a difference this large" in f.detail) \
            == excluded
        assert ("report the effect as unresolved" in f.detail) != excluded
        assert "worth something" not in f.detail
        ruled_out += excluded
        left_open += not excluded
    assert ruled_out > 20 and left_open > 10


def test_one_system_with_enough_power_has_no_null_to_read():
    r = audit(scores={"only": _scores(2000, 1000, 3)}, config={
        "effect_of_interest": 0.1, "discordance_rate": 0.3, "seed": 0,
    })
    f = _one(r, "power")
    assert (f.severity, f.title) == ("info", _LARGE_ENOUGH_TITLE)
    assert (
        "No margin was measured here, so there is no interval to read against "
        "an effect this size. Power says what an eval this size could be "
        "expected to find before it ran. Once there is a margin, read its "
        "interval against the effect before calling a null result "
        "informative."
    ) in f.detail
    assert "Nothing to do here" not in f.detail


def test_the_audit_docstring_says_when_a_null_is_informative():
    text = " ".join(audit.__doc__.split())
    assert (
        "On a null margin the finding calls the effect ruled out only when "
        "the interval stops short of it in both directions, however much "
        "power the eval had."
    ) in text


# --------------------------------------------------------------------------
# A measured reference rate of 0% or 100% is used as it is
# --------------------------------------------------------------------------

def _pooled_normal_power(m, baseline, change, z):
    """Power of the pooled two-proportion z test, normal approximation."""
    second = baseline + change
    pooled = (baseline + second) / 2
    null = math.sqrt(2 * pooled * (1 - pooled) / m)
    spread = math.sqrt(
        (baseline * (1 - baseline) + second * (1 - second)) / m
    )
    if spread == 0:
        return float(abs(change) > z * null)
    return float(scipy_stats.norm.cdf((abs(change) - z * null) / spread))


def _pooled_exact_power(m, baseline, change, z):
    """The same test's rejection rate, summed over every pair of counts. At
    a baseline of 0 or 1 the reference count does not vary."""
    assert baseline in (0.0, 1.0)
    k = np.arange(m + 1)
    weight = scipy_stats.binom.pmf(k, m, baseline + change)
    gap = np.abs(k / m - baseline)
    pooled = (k / m + baseline) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        statistic = gap / np.sqrt(2 * pooled * (1 - pooled) / m)
    return float(weight[np.nan_to_num(statistic, nan=0.0) > z].sum())


def _plain_exact_power(m, baseline, change, z):
    """The chance of a plain winner at the same counts. The test above has
    to reject, and Fisher's exact test, worked out in exact fractions, has
    to reject at 5% too. At a baseline of 0 or 1 the reference count does
    not vary."""
    assert baseline in (0.0, 1.0)
    reference = int(baseline * m)
    total = 0.0
    for k in range(m + 1):
        gap = abs(k / m - baseline)
        pooled = (k / m + baseline) / 2
        spread = math.sqrt(2 * pooled * (1 - pooled) / m)
        if spread == 0 or not gap / spread > z:
            continue
        passes = k + reference
        seen = math.comb(m, k) * math.comb(m, reference)
        tail = sum(
            math.comb(m, j) * math.comb(m, passes - j)
            for j in range(max(0, passes - m), min(passes, m) + 1)
            if math.comb(m, j) * math.comb(m, passes - j) <= seen
        )
        if fractions.Fraction(tail, math.comb(2 * m, passes)) < \
                fractions.Fraction(1, 20):
            total += scipy_stats.binom.pmf(k, m, baseline + change)
    return total


def _independent(new_passes, old_passes, m, effect, **config):
    return audit(
        scores={"new": [1] * new_passes + [0] * (m - new_passes),
                "old": [1] * old_passes + [0] * (m - old_passes)},
        config={"paired": False, "effect_of_interest": effect, "seed": 0,
                **config},
    )


def test_a_zero_reference_rate_is_used_as_measured():
    """The reference passes no item. With no stated effect the finding gives
    the smallest rise from 0% the design reaches, found here by bisection on
    the pooled size. The figure used to run on a 50% baseline."""
    r = audit(scores={"a": [1] * 50, "b": [0] * 50},
              config={"paired": False, "seed": 0})
    f = _one(r, "power")
    assert f.result.baseline == 0.0
    assert f.result.difference == pytest.approx(
        _two_proportion_root(50, 0.0, 1), abs=1e-9
    )
    assert f"{f.result.difference:.4f}" == "0.1424"
    assert "against a 0% baseline" in f.detail
    assert "cannot start from" not in f.detail
    assert "not a measurement" not in f.detail


def test_a_perfect_reference_does_not_make_a_large_eval_underpowered():
    """97 of 100 against 100 of 100, effect 8 points. It was critical, with
    19.3 points detectable and 1,218 items asked for. From 100% the pooled
    test has 96% power for an 8-point drop at 100 a group."""
    z = scipy_stats.norm.ppf(0.975)
    assert _pooled_exact_power(100, 1.0, -0.08, z) > 0.95
    f = _one(_independent(97, 100, 100, 0.08), "power")
    assert f.result.baseline == 1.0
    assert (f.severity, f.title) == ("info", _LARGE_ENOUGH_TITLE)
    assert f"{f.result.difference:.4f}" == "0.0747"
    assert f.result.difference == pytest.approx(
        _two_proportion_root(100, 1.0, -1), abs=1e-9
    )
    assert f.result.n_for_reference == 186
    assert (
        "On a 100% baseline a rise of 8 points would put the other pass rate "
        "above 100%, so the effect is sized as a drop."
    ) in f.detail


def test_a_zero_reference_does_not_put_a_possible_rise_out_of_reach():
    """80 points were measured beside "An effect of 60 points is out of
    reach for this design", which came from the 50% baseline."""
    settled = _one(_independent(40, 50, 50, 0.6, claimed_winner="new"), "power")
    assert settled.result.baseline == 1.0
    f = _one(_independent(40, 0, 50, 0.6), "power")
    assert f.result.baseline == 0.0
    assert "out of reach" not in f.title
    assert "out of reach" not in f.detail
    assert f.severity == "info"
    small = _one(_independent(1, 0, 4, 0.6), "power")
    z = scipy_stats.norm.ppf(0.975)
    assert _pooled_exact_power(4, 0.0, 0.6, z) < 0.5
    assert small.severity == "critical"
    assert small.title == _UNDERPOWERED
    assert small.result.n_for_reference == 16
    assert "roughly 16" in small.detail


def test_power_verdicts_at_0_and_100_percent_agree_with_the_pooled_test():
    """A grid of null margins beside a reference at 0% or 100%. The verdict
    is the normal power at the effect against 80%. The exact power of the
    same test, summed over every count, backs it up. Every effect called
    large enough has at least 80% exact power. The approximation errs the
    other way near 80%, as it does at a 2% baseline, so a finding short of
    power can have up to 94% (60 a group, 12 points). Nothing that fits
    between 0 and 1 is out of reach, and a rate and its complement give the
    same verdict."""
    z = scipy_stats.norm.ppf(0.975)
    seen = {"reached": 0, "short": 0}
    for m in (4, 6, 10, 20, 35, 60, 100, 200):
        for failures in (0, 1, 2, 3):
            for effect in (0.02, 0.05, 0.08, 0.12, 0.2, 0.35, 0.6, 0.9):
                if failures > m:
                    continue
                low = _one(_independent(failures, 0, m, effect), "power")
                high = _one(_independent(m - failures, m, m, effect), "power")
                case = (m, failures, effect)
                assert low.result.baseline == 0.0, case
                assert high.result.baseline == 1.0, case
                assert (low.severity, low.title) == (high.severity, high.title)
                assert low.result.difference == pytest.approx(
                    high.result.difference, abs=1e-9
                ) or not low.result.has_difference, case
                for f, baseline, sign in ((low, 0.0, 1), (high, 1.0, -1)):
                    assert "out of reach" not in f.title, case
                    normal = _pooled_normal_power(m, baseline, sign * effect, z)
                    exact = _pooled_exact_power(m, baseline, sign * effect, z)
                    if f.title == _LARGE_ENOUGH_TITLE:
                        seen["reached"] += 1
                        assert normal >= 0.8 and exact >= 0.8, case
                    elif f.title == _UNDERPOWERED:
                        seen["short"] += 1
                        assert f.severity == "critical"
                        if normal >= 0.8:
                            # Changed in 0.7.0. Where the normal power
                            # reaches 80%, the finding also needs a plain
                            # winner, which needs Fisher's exact test, to
                            # come up 80% of the time. On 4 a group at 90
                            # points from 0% it comes up 65.6% of the time,
                            # 0.9 ** 4, since 3 of 4 against 0 of 4 has a
                            # Fisher p-value of 1/7.
                            assert _plain_exact_power(
                                m, baseline, sign * effect, z
                            ) < 0.8, case
                            continue
                        assert normal < 0.8 and exact < 0.945, case
                        if normal < 0.7:
                            assert exact < 0.85, case
    assert seen["reached"] > 40 and seen["short"] > 100


def test_a_paired_report_reads_the_same_whatever_the_reference_rate():
    """Guard. Paired power does not use the baseline, and the finding says
    nothing about one that stood in."""
    r = audit(scores={"new": [1] * 30 + [0] * 10, "old": [1] * 40},
              config={"paired": True, "effect_of_interest": 0.2, "seed": 0})
    f = _one(r, "power")
    assert f.result.baseline == 1.0
    assert "baseline in its place" not in f.detail


def test_one_perfect_system_is_sized_from_its_own_rate():
    """One system at 100% on 100 items, sized against a second group."""
    r = audit(scores={"only": [1] * 100}, config={
        "paired": False, "effect_of_interest": 0.08, "seed": 0,
    })
    f = _one(r, "power")
    assert f.result.baseline == 1.0
    assert f.title == _LARGE_ENOUGH_TITLE


# --------------------------------------------------------------------------
# Thresholds, rates and effects are read the way a level is
# --------------------------------------------------------------------------

@pytest.mark.parametrize("field", ["agreement_threshold", "judge_threshold"])
@pytest.mark.parametrize("value, read", [
    (decimal.Decimal("0.7"), 0.7),
    (fractions.Fraction(7, 10), 0.7),
    (np.float32(0.7), 0.7),
    (np.float16(0.7), 0.7),
    (np.float64(0.7), 0.7),
    (np.float32(0.667), 0.667),
    (decimal.Decimal("0.667"), 0.667),
    (1, 1.0),
    (np.int64(0), 0.0),
    (-0.5, -0.5),
])
def test_a_threshold_is_read_as_the_plain_float(
    field, value, read, undecided_scores
):
    r = audit(scores=undecided_scores, config={field: value, "seed": 0})
    got = getattr(r.config, field)
    assert type(got) is float
    assert got == read


def test_a_float32_threshold_is_the_conventional_floor(ratings_poor):
    """float(np.float32(0.667)) is 0.6669999957, so the same line typed as a
    float32 printed a sentence about a line the report had set below 0.667."""
    plain = audit(ratings=ratings_poor, config={"seed": 1})
    narrow = audit(ratings=ratings_poor, config={
        "agreement_threshold": np.float32(0.667),
        "judge_threshold": decimal.Decimal("0.667"), "seed": 1,
    })
    assert narrow.summary() == plain.summary()
    assert [f.summary() for f in narrow.findings] \
        == [f.summary() for f in plain.findings]


@pytest.mark.parametrize("field", ["agreement_threshold", "judge_threshold"])
@pytest.mark.parametrize("value", ["0.7", True, None, np.bool_(True), 1j])
def test_a_threshold_of_the_wrong_type_is_told_so(field, value):
    """"0.7" was refused with "must be a finite number no greater than 1",
    which 0.7 is."""
    with pytest.raises(ValueError) as refused:
        audit(scores={"a": [1, 0, 1]}, config={field: value})
    message = str(refused.value)
    assert message == (
        f"{field} must be a finite number no greater than 1, got {value!r}. "
        f"Its type is {type(value).__name__}. Pass the line as a number, such "
        f"as 0.667"
    )


@pytest.mark.parametrize("value", [
    decimal.Decimal("Infinity"), 10**400, fractions.Fraction(3, 2),
    float("inf"), np.float32("inf"), 1.0000001,
])
def test_a_threshold_out_of_range_is_refused_in_any_number_type(value):
    with pytest.raises(ValueError) as refused:
        audit(scores={"a": [1, 0, 1]}, config={"agreement_threshold": value})
    message = str(refused.value)
    assert message.startswith(
        "agreement_threshold must be a finite number no greater than 1, got "
    )
    assert "Alpha cannot exceed 1" in message


@pytest.mark.parametrize("field", ["agreement_threshold", "judge_threshold"])
@pytest.mark.parametrize("value", [
    float("nan"), np.float64("nan"), np.float32("nan"), np.float16("nan"),
    decimal.Decimal("NaN"), decimal.Decimal("sNaN"), -float("inf"),
    decimal.Decimal("-Infinity"), -(10**400),
], ids=repr)
def test_a_threshold_that_is_not_a_finite_number_is_told_so(field, value):
    """A NaN line was refused with "Alpha cannot exceed 1, so a line above
    it can never be cleared." NaN is not above 1, and minus infinity is not
    either. The reason is that neither is a number a line can sit at."""
    with pytest.raises(ValueError) as refused:
        audit(scores={"a": [1, 0, 1]}, config={field: value})
    message = str(refused.value)
    what = "NaN is not a number" if "nan" in repr(value).lower() else (
        "As a float it is minus infinity")
    assert message == (
        f"{field} must be a finite number no greater than 1, got {value!r}. "
        f"{what}, so it sets no line to hold alpha to. Pass the line as a "
        f"number, such as 0.667"
    )
    assert "Alpha cannot exceed 1" not in message


@pytest.mark.parametrize("field", ["effect_of_interest", "discordance_rate"])
def test_an_effect_and_a_rate_are_read_the_same_way(field):
    scores = {"a": _scores(200, 100, 1)}
    plain = audit(scores=scores, config={
        "effect_of_interest": 0.05, "discordance_rate": 0.3, "seed": 0,
        field: 0.2,
    })
    for value in (decimal.Decimal("0.2"), fractions.Fraction(1, 5),
                  np.float32(0.2), np.float16(0.2)):
        r = audit(scores=scores, config={
            "effect_of_interest": 0.05, "discordance_rate": 0.3, "seed": 0,
            field: value,
        })
        assert type(getattr(r.config, field)) is float
        assert r.config == plain.config
        assert r.summary() == plain.summary()
        assert [f.detail for f in r.findings] \
            == [f.detail for f in plain.findings]
    for bad in (decimal.Decimal("1.5"), "0.2", True, 0, decimal.Decimal("NaN")):
        with pytest.raises(ValueError, match=field):
            audit(scores=scores, config={field: bad})


def test_the_config_docs_say_how_a_threshold_is_read():
    text = " ".join(AuditConfig.__doc__.split())
    assert (
        "``agreement_threshold``, ``judge_threshold``, "
        "``effect_of_interest`` and ``discordance_rate`` are read the same way"
    ) in text


# --------------------------------------------------------------------------
# A blank claim, and unknown keys of mixed types
# --------------------------------------------------------------------------

@pytest.mark.parametrize("claim", ["", " ", "\n\t "])
def test_a_blank_claim_is_no_claim(claim, decided_scores):
    """A claim of spaces got the warning that its direction was not checked,
    in a report that printed no claim."""
    none = audit(scores=decided_scores, config={"seed": 0})
    blank = audit(scores=decided_scores, config={"seed": 0, "claim": claim})
    assert _one(blank, "compare").title == _one(none, "compare").title
    assert _one(blank, "compare").severity == "info"
    assert blank.summary() == none.summary()


@pytest.mark.parametrize("kwargs, opening", [
    ({"scores": {"a": [1, 0, 1]}, "config": {1: 2, "foo": 3, None: 4}},
     "unknown config keys [1, None, 'foo']."),
    ({"judge": {1: [1], "foo": [2]}}, "unknown judge keys [1, 'foo']."),
])
def test_unknown_keys_of_mixed_types_are_named(kwargs, opening):
    """Sorting 1 beside "foo" stopped with a TypeError from Python."""
    with pytest.raises(ValueError) as refused:
        audit(**kwargs)
    assert str(refused.value).startswith(opening)


# --------------------------------------------------------------------------
# Raters who share no label get one piece of advice
# --------------------------------------------------------------------------

def _no_shared_label_ratings(first, second):
    return pd.DataFrame({
        "item_id": [f"i{i}" for i in range(len(first)) for _ in range(2)],
        "rater_id": ["ana", "raj"] * len(first),
        "rating": [v for pair in zip(first, second) for v in pair],
    })


_SPELLED_TWO_WAYS = _no_shared_label_ratings(
    ["1", "2"] * 20, ["01", "02"] * 20
)
_ALWAYS_ONE_LABEL_EACH = _no_shared_label_ratings(["1"] * 30, ["01"] * 30)
_TWO_ENDS_OF_A_SCALE = _no_shared_label_ratings([1, 2] * 20, [4, 5] * 20)
_LABEL_ADVICE = (
    "Check the labels first. Write each grade the same way for every rater "
    "and run this again. Until then the item table cannot tell an unclear "
    "rubric from one grade written two ways."
)
_NUMBER_ADVICE = (
    "Check the labels first. Ask each rater what the numbers they used stand "
    "for, settle one meaning for each in the rubric, and grade the items "
    "again."
)


@pytest.mark.parametrize("ratings, n_boot, advice", [
    (_SPELLED_TWO_WAYS, 1000, _LABEL_ADVICE),
    (_SPELLED_TWO_WAYS, 0, _LABEL_ADVICE),
    (_ALWAYS_ONE_LABEL_EACH, 1000, _LABEL_ADVICE),
    (_TWO_ENDS_OF_A_SCALE, 1000, _NUMBER_ADVICE),
    (_TWO_ENDS_OF_A_SCALE, 0, _NUMBER_ADVICE),
], ids=["text", "text-no-interval", "text-fixed", "numbers",
        "numbers-no-interval"])
def test_raters_with_no_label_in_common_are_told_to_check_the_labels(
    ratings, n_boot, advice
):
    """The finding said to check the labels and then that ambiguous wording
    was the usual cause."""
    f = _one(audit(ratings=ratings, config={"seed": 0, "n_boot": n_boot}),
             "agreement")
    assert f.result.n_shared_labels == 0
    assert f.severity == "warning"
    assert f.detail.endswith(advice)
    assert "ambiguous wording" not in f.detail
    assert "measuring the rubric as much" not in f.detail
    assert "Grading more items twice" not in f.detail


def test_raters_who_share_a_label_keep_the_rubric_advice(ratings_poor):
    f = _one(audit(ratings=ratings_poor, config={"seed": 1}), "agreement")
    assert f.result.n_shared_labels > 0
    assert "Check the labels first" not in f.detail
    assert "ambiguous wording is the usual cause" in f.detail
    fixed = _one(audit(ratings=_raters_who_never_agree(), config={"seed": 1}),
                 "agreement")
    assert fixed.result.n_shared_labels > 0
    assert "ambiguous wording is the usual cause" in fixed.detail


# --------------------------------------------------------------------------
# A check with nothing to measure gave no answer
# --------------------------------------------------------------------------

def test_agreement_that_was_never_measurable_is_unanswered(
    ratings_no_overlap, decided_scores
):
    """No item was graded twice, so alpha is undefined. It stayed critical
    with answered=True and the report listed nothing as unanswered."""
    alone = audit(ratings=ratings_no_overlap, config={"seed": 0})
    f = _one(alone, "agreement")
    assert f.title == "Agreement was never measurable"
    assert f.severity == "critical"
    assert f.answered is False
    assert alone.unanswered == ("agreement",)
    assert (
        "1 check had data and could not give an answer. Its finding says why."
    ) in alone.summary()
    both = audit(ratings=ratings_no_overlap, scores=decided_scores,
                 config={"seed": 0})
    assert both.worst_severity == "critical"
    assert both.unanswered == ("agreement",)
    assert both.summary().count("could not give an answer") == 1


# --------------------------------------------------------------------------
# A report in which no check gave an answer
# --------------------------------------------------------------------------

_NO_ANSWER = (
    "No check that ran gave an answer, so this report has not tested the "
    "conclusion."
)


def test_a_report_with_no_answer_does_not_say_it_found_no_problem():
    """Every rating is the same, so alpha is undefined and nothing was
    tested. The summary said "The checks that ran did not find a problem
    that leaves the conclusion unsupported"."""
    ratings = pd.DataFrame({
        "item_id": [f"i{i}" for i in range(20) for _ in range(2)],
        "rater_id": ["ana", "raj"] * 20, "rating": [1] * 40,
    })
    r = audit(ratings=ratings, config={"seed": 0})
    assert [f.answered for f in r.findings] == [False]
    text = r.summary()
    assert UNSUPPORTED_ANYWAY not in text
    assert "Report the result with what" not in text
    assert text.startswith(
        "No critical findings. 1 warning and 0 for context. " + _NO_ANSWER
        + " 1 check had data and could not give an answer. Its finding says "
        "why."
    )


def test_two_unanswered_checks_read_the_same_way():
    ratings = pd.DataFrame({
        "item_id": [f"i{i}" for i in range(20) for _ in range(2)],
        "rater_id": ["ana", "raj"] * 20, "rating": [1] * 40,
    })
    r = audit(ratings=ratings,
              judge={"human": ["a"] * 20, "judge": ["a"] * 20},
              config={"seed": 0})
    assert r.unanswered and not any(f.answered for f in r.findings)
    assert _NO_ANSWER in r.summary()
    assert UNSUPPORTED_ANYWAY not in r.summary()


def test_one_answered_check_keeps_the_usual_reading(decided_scores):
    """Guard. A score finding is an answer, so the usual sentence stays."""
    ratings = pd.DataFrame({
        "item_id": [f"i{i}" for i in range(20) for _ in range(2)],
        "rater_id": ["ana", "raj"] * 20, "rating": [1] * 40,
    })
    r = audit(ratings=ratings, scores=decided_scores, config={"seed": 0})
    assert r.worst_severity == "warning"
    assert _NO_ANSWER not in r.summary()
    assert UNSUPPORTED_ANYWAY in r.summary()


# --------------------------------------------------------------------------
# The report docstring, the first paired refusal, and dead code
# --------------------------------------------------------------------------

def test_the_report_docstring_limits_its_promise_to_a_warning():
    """A pass on a lowered threshold can sit wholly below 0.667 beside the
    usual sentence. The docstring said that never happens."""
    text = " ".join(AuditReport.__doc__.split())
    assert "Nor does it say so when rater or judge agreement sits" not in text
    assert (
        "Nor does it say so when an agreement or judge warning has its whole "
        "interval below the conventional 0.667 floor."
    ) in text
    assert (
        "A pass on a threshold set below 0.667 keeps that sentence, even "
        "with its whole interval below the floor, and the summary then names "
        "the threshold and the floor."
    ) in text
    ratings = _ratings_below_the_floor()
    low = audit(ratings=ratings, config={
        "seed": 0, "agreement_threshold": 0.2,
    })
    f = _one(low, "agreement")
    if f.severity == "info":
        assert f.result.ci_high < 0.667
        assert "passes only against the 0.200 line" in low.summary()


@pytest.mark.parametrize("confidence, need", [
    (0.9, 5), (0.95, 6), (0.99, 8),
])
def test_the_first_paired_refusal_gives_the_real_minimum(confidence, need):
    """One item a side was told "at least 2 paired items". Two to five items
    then got a second refusal that asks for 6. 2 ** (1 - m) is first below
    1 - confidence at m = 5, 6 and 8."""
    assert 2.0 ** (1 - need) < 1 - confidence <= 2.0 ** (2 - need)
    f = _one(audit(scores={"new": [0.9], "old": [0.1]},
                   config={"confidence": confidence, "seed": 0}), "compare")
    assert (
        f"new and old must hold at least {need} paired items for a bootstrap "
        f"interval at {confidence * 100:.0f}%, got 1."
    ) in f.detail
    second = _one(audit(
        scores={"new": [0.9, 0.8], "old": [0.1, 0.3]},
        config={"confidence": confidence, "seed": 0},
    ), "compare")
    assert f"must differ on at least {need} items" in second.detail


def test_the_power_helpers_take_no_unused_argument():
    import inspect

    from evalaudit import audit as _  # noqa: F401
    import sys

    module = sys.modules["evalaudit.audit"]
    assert list(inspect.signature(module._needed_sentence).parameters) == [
        "effect", "result",
    ]
    assert list(inspect.signature(module._next_run).parameters) == [
        "effect", "result",
    ]
    assert "except" not in inspect.getsource(module._power_finding)
    assert not hasattr(module, "_baseline_note")


# --------------------------------------------------------------------------
# 0.7.0, round six. With no rate supplied, 30% is assumed. An effect equal
# to it was called large enough wherever the shipped McNemar test reaches
# the power at a difference equal to the rate. That figure is its power at a
# rate of exactly 30%, which nothing measured. Below 30% the effect cannot
# happen, and on 19 items a rate of 31% already leaves it short. And an
# effect a rounding error away from the rate, such as 0.1 + 0.2 beside 0.3,
# was compared exactly, so it read as out of reach while both printed as 30.
# --------------------------------------------------------------------------

def _assumed_at_the_rate(figure, power="95%", rate="30%"):
    return (
        f" The verdict that this eval had under {power} power is the normal "
        f"approximation's. The {figure} the summary gives the test evalaudit "
        f"runs is its power at a rate of exactly {rate}, where every "
        f"discordant pair goes one way. That rate was assumed. A real effect "
        f"this size needs a true rate at least that large. At a higher rate "
        f"some discordant pairs go the other way, and that figure no longer "
        f"applies. So this check does not call the eval large enough on an "
        f"assumed rate."
    )


def _one_system_power(n, alpha, power, effect, **rate):
    """One system scored on n items, read as paired. The rate is the one
    given in ``rate``, or the assumed 30% when none is."""
    scores = {"model": [1] * (n // 2) + [0] * (n - n // 2)}
    return _one(audit(scores=scores, config=dict(
        paired=True, alpha=alpha, power=power, effect_of_interest=effect,
        seed=0, **rate)), "power")


_LARGE_ENOUGH_TITLE = "This eval was large enough for the effect at issue"


@pytest.mark.parametrize("n, alpha, figure, above", [
    (19, 0.3, "95.4%", (0.9335, 0.8725, 0.8206)),
    (28, 0.1, "95.3%", (0.9308, 0.8529, 0.7791)),
])
def test_an_effect_equal_to_an_assumed_rate_is_not_called_large_enough(
    n, alpha, figure, above
):
    """Over every table the shipped test has 95.4% power at 30 points on 19
    pairs when the rate is exactly 30%. At 31%, 35% and 40% it has 93.4%,
    87.2% and 82.1%, and below 30% a 30-point effect cannot happen. So the
    verdict that the eval was large enough would rest on the assumed rate
    alone, and the finding says why. Changed in round seven. It was critical
    with the approximation's title. An assumed rate the shipped test reaches
    the power at now gets the warning that the figure rests on it, as on
    the formula's path."""
    exact = _trinomial_power(n, 0.3, 0.3, alpha)
    assert exact >= 0.95 and f"{100 * exact:.1f}%" == figure
    assert _connor_power(n, 0.3, 0.3, alpha) < 0.95
    for rate, power in zip((0.31, 0.35, 0.4), above):
        assert _trinomial_power(n, rate, 0.3, alpha) == pytest.approx(
            power, abs=5e-5)
        assert power < 0.95
    f = _one_system_power(n, alpha, 0.95, 0.3)
    assert f.result.discordance_assumed and f.result.discordance_rate == 0.3
    assert f.severity == "warning"
    assert f.title == _ASSUMED_TITLE
    assert f"its power is {figure}." in f.detail
    assert (
        _assumed_reach(figure, True) + _REAL_EFFECT + _GIVE_THE_RATE
    ) in f.detail
    assert _assumed_at_the_rate(figure) not in f.detail
    assert _at_the_rate(figure) not in f.detail
    assert "large enough for the effect" not in f.detail


@pytest.mark.parametrize("n, alpha, figure", [
    (19, 0.3, "95.4%"), (28, 0.1, "95.3%"),
])
def test_an_effect_equal_to_a_supplied_rate_reads_the_shipped_power(
    n, alpha, figure
):
    """The same eval with the rate supplied as 30% is large enough, as the
    tables give. Supplied as 31%, 35% or 40% the shipped test falls short
    at 30 points and the finding is critical."""
    exact = _trinomial_power(n, 0.3, 0.3, alpha)
    assert exact >= 0.95 and f"{100 * exact:.1f}%" == figure
    f = _one_system_power(n, alpha, 0.95, 0.3, discordance_rate=0.3)
    assert not f.result.discordance_assumed
    assert (f.severity, f.title) == ("info", _LARGE_ENOUGH_TITLE)
    assert _at_the_rate(figure) in f.detail
    assert "That rate was assumed" not in f.detail
    for rate in (0.31, 0.35, 0.4):
        assert _trinomial_power(n, rate, 0.3, alpha) < 0.95
        g = _one_system_power(n, alpha, 0.95, 0.3, discordance_rate=rate)
        assert g.severity == "critical", rate
        assert g.title != _LARGE_ENOUGH_TITLE


def test_no_assumed_rate_makes_an_effect_at_the_rate_large_enough():
    """Over levels, powers and sizes where Connor's formula puts the figure
    above an assumed 30%, an effect of 30 points is never called large
    enough. With 30% supplied it is, exactly where the shipped test reaches
    the power over every table. Where that test falls short both get the
    plain title. Changed in round seven. Where the test reaches the power,
    the assumed rate gets the warning in place of the critical finding."""
    from evalaudit import detectable_effect

    seen = {"reached": 0, "short": 0}
    for alpha in (0.3, 0.2, 0.1, 0.05):
        for power in (0.8, 0.9, 0.95):
            for n in range(6, 61):
                r = detectable_effect(n, alpha=alpha, power=power)
                assert r.discordance_assumed and r.discordance_rate == 0.3
                if r.attainable or not r.has_difference:
                    continue
                exact = _trinomial_power(n, 0.3, 0.3, alpha)
                if abs(exact - power) < 1e-9:
                    continue
                assumed = _one_system_power(n, alpha, power, 0.3)
                given = _one_system_power(n, alpha, power, 0.3,
                                          discordance_rate=0.3)
                key = (alpha, power, n, exact)
                shown = _rate(power)
                if exact > power:
                    seen["reached"] += 1
                    assert given.title == _LARGE_ENOUGH_TITLE, key
                    assert assumed.severity == "warning", key
                    assert assumed.title == _ASSUMED_TITLE, key
                    assert _assumed_reach(
                        _rate(exact), True) in assumed.detail, key
                else:
                    seen["short"] += 1
                    assert assumed.severity == "critical", key
                    assert given.title == _UNDER.format(power=shown), key
                    assert assumed.title == _UNDER.format(power=shown), key
                    assert "That rate was assumed" not in assumed.detail
    assert seen["reached"] > 0 and seen["short"] > 0


_NEAR_30 = [
    0.1 + 0.2,
    math.nextafter(0.3, 0.0),
    math.nextafter(math.nextafter(0.3, 1.0), 1.0),
]


@pytest.mark.parametrize("effect", _NEAR_30, ids=["0.1+0.2", "below", "two"])
def test_an_effect_a_rounding_error_from_a_supplied_rate_is_on_it(effect):
    """160 items at a supplied 30% rate. Each effect is within two ulps of
    0.3 and prints as 30 points, as the rate prints as 30%. Connor's power
    and the shipped test's at 30 points both clear 80%, so the eval is large
    enough, and the finding is the one an effect of exactly 0.3 gets."""
    assert effect != 0.3 and abs(effect - 0.3) <= 2 * math.ulp(0.3)
    assert _points(effect) == "30 points" and _rate(0.3) == "30%"
    assert _connor_power(160, 0.3, 0.3, 0.05) >= 0.8
    assert _trinomial_power(160, 0.3, 0.3, 0.05) >= 0.8
    on = _paired_power_finding(160, 0.3, 0.05, 0.8, 0.3)
    near = _paired_power_finding(160, 0.3, 0.05, 0.8, effect)
    assert (near.severity, near.title) == ("info", _LARGE_ENOUGH_TITLE)
    assert near.detail == on.detail
    assert "out of reach" not in near.detail


@pytest.mark.parametrize("step", [1, -1, 2])
def test_an_effect_a_rounding_error_from_the_rate_reads_the_shipped_power(
    step
):
    """220 pairs at a 5% rate and a 1% level, where only the shipped test
    reaches 80% at a difference equal to the rate. An effect an ulp or two
    from 0.05 gets that verdict, as 0.05 itself does."""
    effect = 0.05
    for _ in range(abs(step)):
        effect = math.nextafter(effect, 1.0 if step > 0 else 0.0)
    assert _trinomial_power(220, 0.05, 0.05, 0.01) >= 0.8
    f = _paired_power_finding(220, 0.05, 0.01, 0.8, effect)
    on = _paired_power_finding(220, 0.05, 0.01, 0.8, 0.05)
    assert (f.severity, f.title) == ("info", _LARGE_ENOUGH_TITLE)
    assert _at_the_rate("86.3%") in f.detail
    assert f.detail == on.detail


def test_an_effect_a_rounding_error_from_a_measured_rate_is_on_it():
    """160 paired items, 24 won by each system alone, so the measured rate
    is 48 / 160 = 30%. An effect of 0.1 + 0.2 gets the finding 0.3 gets."""
    new = np.array([1] * 80 + [0] * 80)
    old = new.copy()
    old[:24] = 0
    old[80:104] = 1
    assert np.mean(new != old) == 0.3

    def power_finding(effect):
        return _one(audit(scores={"new": new, "old": old}, config=dict(
            paired=True, effect_of_interest=effect, seed=0)), "power")

    on, near = power_finding(0.3), power_finding(0.1 + 0.2)
    assert (near.severity, near.title, near.detail) == (
        on.severity, on.title, on.detail)
    assert "cannot exceed" not in near.detail


@pytest.mark.parametrize("effect, shown", [
    (0.3 + 1e-9, "30.0000001"), (0.30000001, "30.000001"),
])
def test_an_effect_past_rounding_above_the_rate_prints_above_it(effect, shown):
    """An effect more than rounding above the rate stays out of reach. Both
    used to print as 30, so the sentence that the effect cannot exceed the
    rate read as false. The effect now prints to the place where it parts
    from the rate."""
    f = _paired_power_finding(160, 0.3, 0.05, 0.8, effect)
    assert f.title == "The effect at issue is out of reach for this design"
    assert (
        f"The effect at issue is {shown} points, as supplied in the config. "
        f"An effect of {shown} points is out of reach for this design. A "
        f"paired difference cannot exceed the discordance rate, which here "
        f"is 30%, so no number of items finds it."
    ) in f.detail


def test_a_widened_float32_effect_prints_above_the_rate():
    """float(np.float32(0.05)) is 0.05000000074505806, a float64 value
    7.5e-10 above 0.05, which is far more than float64 rounding. So it stays
    above a 5% rate. Times 100 it is 5.0000000745, which first parts from 5
    at seven places."""
    effect = float(np.float32(0.05))
    assert effect - 0.05 > 1e6 * math.ulp(0.05)
    f = _paired_power_finding(220, 0.05, 0.05, 0.8, effect)
    assert f.title == "The effect at issue is out of reach for this design"
    assert (
        "An effect of 5.0000001 points is out of reach for this design. A "
        "paired difference cannot exceed the discordance rate, which here is "
        "5%, so no number of items finds it."
    ) in f.detail


def test_a_supplied_rate_that_prints_as_the_effect_prints_apart():
    """A 4.99-point effect against a supplied 4.96% rate. Both print as 5 at
    one place, so both get two."""
    f = _paired_power_finding(300, 0.0496, 0.05, 0.8, 0.0499)
    assert _rate(0.0496) == "5%" and _points(0.0499) == "5 points"
    assert (
        "The effect at issue is 4.99 points, as supplied in the config. An "
        "effect of 4.99 points is out of reach for this design. A paired "
        "difference cannot exceed the discordance rate, which here is 4.96%, "
        "so no number of items finds it."
    ) in f.detail


def test_a_measured_rate_that_prints_as_the_effect_prints_apart():
    """1,250 paired items, 31 won by each system alone, so the measured rate
    is 62 / 1,250 = 4.96%. At one place it prints as 5%, beside an effect of
    5 points that it falls short of. The note gives it to two places."""
    new = np.array([1] * 625 + [0] * 625)
    old = new.copy()
    old[:31] = 0
    old[625:656] = 1
    assert np.mean(new != old) == 0.0496
    f = _one(audit(scores={"new": new, "old": old}, config=dict(
        paired=True, effect_of_interest=0.05, seed=0)), "power")
    assert (
        "The discordance rate was measured from these scores. It is 4.96%, "
        "62 discordant pairs out of 1,250, and a paired difference cannot "
        "exceed it."
    ) in f.detail
    assert "The effect at issue is 5 points, as supplied" in f.detail


def _baseline_power_finding(passed, n, effect):
    """One system with ``passed`` of n items passed, read as independent,
    so the baseline is passed / n."""
    scores = {"model": [1] * passed + [0] * (n - passed)}
    return _one(audit(scores=scores, config=dict(
        paired=False, effect_of_interest=effect, seed=0)), "power")


def _ulps_above(x, steps):
    for _ in range(steps):
        x = math.nextafter(x, 2.0)
    return x


@pytest.mark.parametrize("passed, n, on, near", [
    # 6 * 0.1 is 0.6000000000000001, one ulp above a 60% baseline. A drop
    # of 60 points from 60% lands on 0%.
    (6, 10, 0.6, 6 * 0.1),
    # Three ulps above 0.25. 75% plus that rounds above 1, and a rise of 25
    # points from 75% lands on 100%.
    (3, 4, 0.25, _ulps_above(0.25, 3)),
])
def test_an_independent_effect_a_rounding_error_from_a_limit_is_on_it(
    passed, n, on, near
):
    """The rise that fits on the baseline and the drop that fits are read up
    to float64 rounding too. Each near effect used to read as not fitting,
    and the finding said a rise or a drop that size would leave the 0 to
    100% range while the figures printed showed it landing on the end."""
    baseline = fractions.Fraction(passed, n)
    limit = fractions.Fraction(str(on))
    assert baseline == limit or baseline + limit == 1
    assert near != on and abs(near - on) <= 4 * math.ulp(1.0)
    assert _points(near) == _points(on)
    exact = _baseline_power_finding(passed, n, on)
    f = _baseline_power_finding(passed, n, near)
    assert (f.severity, f.title, f.detail) == (
        exact.severity, exact.title, exact.detail)
    assert "out of reach" not in f.detail


def test_an_independent_effect_past_rounding_prints_past_the_limit():
    """float(np.float32(0.6)) is 0.6000000238418579, above a 60% baseline by
    far more than rounding, so neither a rise nor a drop that size fits.
    Times 100 it first parts from 60 at six places."""
    f = _baseline_power_finding(6, 10, float(np.float32(0.6)))
    assert f.title == "The effect at issue is out of reach for this design"
    assert (
        "An effect of 60.000002 points is out of reach for this design. On a "
        "60% baseline a rise that large would put the other pass rate above "
        "100%, and a drop that large would put it below 0%."
    ) in f.detail


def test_an_independent_rise_that_prints_as_fitting_prints_apart():
    """A 74.96% baseline leaves room for a rise of 25.04 points. A rise of
    25.045 points does not fit, and at one place both print as 75 and 25.
    So the note gives the baseline and the rise to three places."""
    f = _baseline_power_finding(1874, 2500, 0.25045)
    assert _rate(0.7496) == "75%" and _points(0.25045) == "25 points"
    assert (
        "On a 74.96% baseline a rise of 25.045 points would put the other "
        "pass rate above 100%, so the effect is sized as a drop."
    ) in f.detail


def test_levels_a_rounding_error_from_adding_to_one_are_on_one_level():
    """Confidence two ulps above 0.95 and alpha one ulp above 0.05 add to 1
    up to float64 rounding, as Fractions of the two floats show, and print
    as 95% and 5%. Changed in round seven. Alpha and 1 minus confidence
    differ by more than an ulp of each, so they are two levels, and the note
    prints them to the place where they part. Alpha 0.1 beside 95%
    confidence still gets the note."""
    confidence = math.nextafter(math.nextafter(0.95, 1.0), 1.0)
    alpha = math.nextafter(0.05, 1.0)
    exact = fractions.Fraction(confidence) + fractions.Fraction(alpha)
    assert 0 < exact - 1 <= 4 * fractions.Fraction(math.ulp(1.0))
    assert confidence + alpha != 1 and 1 - alpha != confidence
    config = {"seed": 0, "effect_of_interest": 0.1}
    r = audit(scores=_paired_two_hundred(), config=dict(
        config, confidence=confidence, alpha=alpha))
    assert _rate(r.config.confidence) == "95%"
    assert _rate(r.config.alpha) == "5%"
    detail = _one(r, "power").detail
    assert DIFFERENT_LEVELS in detail
    assert (
        "The interval is at 95.00000000000002% confidence and the power is "
        "for a test at a 5% significance level"
    ) in detail
    off = audit(scores=_paired_two_hundred(), config=dict(config, alpha=0.1))
    assert DIFFERENT_LEVELS in _one(off, "power").detail


# --------------------------------------------------------------------------
# 0.7.0, round seven. The power finding called an eval large enough on
# Connor's formula alone. On 160 pairs at a supplied 20% rate it said so for
# 10 points at 80% power and a 5% level, and the shipped McNemar test has
# 77.7% there, summed over every table. 0.6.0 did the same. With no rate
# supplied it called an effect of 30 points large enough on 24 pairs at the
# assumed 30%, where that test has 77.1% at exactly 30%, and called 30% a
# conservative stand-in. Now no finding calls an eval large enough unless
# the shipped test reaches the power at the rate the finding reads, and no
# verdict of large enough rests on an assumed rate.
# --------------------------------------------------------------------------

def _leading_trinomial(n, rate, difference, alpha):
    """As _trinomial_power, counting only the tables where the test rejects
    with the first system ahead, b > c."""
    from scipy.special import gammaln, xlogy

    b, c = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    keep = (b + c <= n) & (b > c)
    b, c = b[keep], c[keep]
    m = b + c
    with np.errstate(divide="ignore"):
        log_p = (
            gammaln(n + 1) - gammaln(b + 1) - gammaln(c + 1)
            - gammaln(n - m + 1) + xlogy(b, (rate + difference) / 2)
            + xlogy(c, (rate - difference) / 2) + xlogy(n - m, 1 - rate)
        )
    p_value = np.ones(m.shape)
    small = m < 25
    p_value[small] = np.minimum(2 * scipy_stats.binom.cdf(
        c[small], m[small], 0.5), 1.0)
    large = m >= 25
    p_value[large] = scipy_stats.chi2.sf(
        (b[large] - c[large] - 1.0) ** 2 / m[large], 1)
    return float(np.exp(log_p)[p_value < alpha].sum())


def _short_sentence(figure, where, power="80%"):
    return (
        f" On the normal approximation this eval reaches {power} power at "
        f"the effect at issue, and the figures above are that "
        f"approximation's. Summed over the tables this eval could produce, "
        f"the test evalaudit runs has {figure} power there at {where}, so it "
        f"falls short of {power}."
    )


def _next_after_short(n):
    return (
        f" The size the summary quotes for the effect is the approximation's "
        f"as well, and the test evalaudit runs fell short at the {n:,} pairs "
        f"this eval ran. Size the next run with room above that figure "
        f"before grading anything."
    )


@pytest.mark.parametrize("n, rate, effect, figure", [
    (160, 0.2, 0.1, "77.7%"), (14, 0.5, 0.5, "78.8%"), (7, 0.8, 0.8, "57.7%"),
])
def test_an_eval_the_shipped_test_leaves_short_is_not_large_enough(
    n, rate, effect, figure
):
    """Connor's formula reaches 80% at each effect, so 0.6.0 and the round
    six tree said the eval was large enough. Summed over every table the
    shipped test has 77.7%, 78.8% and 57.7%."""
    from evalaudit import detectable_effect

    r = detectable_effect(n, discordance_rate=rate)
    assert r.attainable and r.difference <= effect
    assert _connor_power(n, rate, effect, 0.05) >= 0.8
    exact = _leading_trinomial(n, rate, effect, 0.05)
    assert exact < 0.8 and f"{100 * exact:.1f}%" == figure
    f = _paired_power_finding(n, rate, 0.05, 0.8, effect)
    assert (f.severity, f.title) == ("critical", _UNDER.format(power="80%"))
    assert _short_sentence(
        figure, f"the supplied rate of {_rate(rate)}") in f.detail
    assert _next_after_short(n) in f.detail
    assert "large enough" not in f.detail


def test_a_measured_rate_the_shipped_test_leaves_short_is_not_large_enough():
    """160 paired items, 20 won by new alone and 12 by old alone, so the
    measured rate is 20%. The interval on the margin runs past 10 points on
    new's side, so it does not answer the question."""
    f = _one(audit(scores=_paired_counts(20, 12, 64, 64), config=dict(
        paired=True, effect_of_interest=0.1, seed=0)), "power")
    exact = _leading_trinomial(160, 0.2, 0.1, 0.05)
    assert (f.severity, f.title) == ("critical", _UNDER.format(power="80%"))
    assert _short_sentence(
        f"{100 * exact:.1f}%", "the measured rate of 20%") in f.detail
    assert f.result.discordance_rate == 0.2


def test_an_interval_that_rules_the_effect_out_still_answers_it():
    """16 won each way. The interval stops short of 10 points both ways, so
    the data has answered the question power asks, as before."""
    f = _one(audit(scores=_paired_counts(16, 16, 64, 64), config=dict(
        paired=True, effect_of_interest=0.1, seed=0)), "power")
    assert (f.severity, f.title) == (
        "info", "The interval on the margin rules out the effect at issue")


_SHORT_GRID = dict(sizes=tuple(range(6, 41)) + (60, 100, 160, 220),
                   alphas=(0.3, 0.05, 0.01), powers=(0.5, 0.8),
                   rates=(0.05, 0.3, 0.8), shares=(0.5, 0.75, 1.0))


def test_no_supplied_rate_finding_is_large_enough_where_the_test_falls_short():
    """Over sizes, levels, powers, rates and effects up to the rate, every
    finding that calls the eval large enough has the shipped test at or
    above the power, summed over every table. Where the formula reaches the
    power and the test does not, the finding is critical and says so."""
    from evalaudit import detectable_effect

    seen = {"large": 0, "short": 0}
    g = _SHORT_GRID
    for alpha in g["alphas"]:
        for power in g["powers"]:
            for rate in g["rates"]:
                for n in g["sizes"]:
                    r = detectable_effect(n, discordance_rate=rate,
                                          alpha=alpha, power=power)
                    for share in g["shares"]:
                        effect = rate * share
                        f = _paired_power_finding(n, rate, alpha, power,
                                                  effect)
                        exact = _leading_trinomial(n, rate, effect, alpha)
                        key = (alpha, power, rate, n, effect, exact)
                        if f.title == _LARGE_ENOUGH_TITLE:
                            seen["large"] += 1
                            assert exact >= power - 1e-9, key
                        formula = (r.attainable and r.difference <= effect
                                   and _connor_power(n, rate, effect, alpha)
                                   >= power)
                        if formula and exact < power - 1e-9:
                            seen["short"] += 1
                            assert f.severity == "critical", key
                            assert f"falls short of {_rate(power)}." in \
                                f.detail, key
    assert seen["large"] > 100 and seen["short"] > 20


_ASSUMED_TITLE = (
    "The power figure for the effect at issue rests on an assumed "
    "discordance rate"
)


def _assumed_reach(figure, at_the_rate):
    one_way = ", where every discordant pair goes one way" if at_the_rate \
        else ""
    return (
        f"Summed over the tables this eval could produce, the test evalaudit "
        f"runs has {figure} power at the effect at issue at a discordance "
        f"rate of exactly 30%{one_way}. The power at the effect depends on "
        f"the rate, so this check does not call the eval large enough on an "
        f"assumed rate."
    )


_REAL_EFFECT = (
    " A real effect this size needs a true rate of at least 30%. At a higher "
    "rate some discordant pairs go the other way, and the figure no longer "
    "applies."
)
_GIVE_THE_RATE = (
    " Pass the discordance rate you expect as discordance_rate in the config "
    "to get a verdict."
)
_ASSUMED_SHORT = " That rate was assumed."
_LOWEST_RATE = (
    " A real effect this size needs a true rate of at least 30%, so the "
    "assumed rate is the lowest the effect allows."
)


@pytest.mark.parametrize("n, effect", [(25, 0.3), (1000, 0.1), (80, 0.2)])
def test_an_assumed_rate_the_test_reaches_gets_a_warning(n, effect):
    """The shipped test reaches 80% at each effect at a rate of exactly 30%,
    summed over every table. 30% was assumed, so the finding says so and
    does not call the eval large enough."""
    exact = _leading_trinomial(n, 0.3, effect, 0.05)
    assert exact >= 0.8
    f = _one_system_power(n, 0.05, 0.8, effect)
    assert f.result.discordance_assumed
    assert (f.severity, f.title) == ("warning", _ASSUMED_TITLE)
    assert _assumed_reach(_rate(exact), effect == 0.3) in f.detail
    assert (_REAL_EFFECT in f.detail) == (effect == 0.3)
    assert _GIVE_THE_RATE in f.detail
    assert "large enough for the effect" not in f.detail
    if effect == 0.3:
        assert "conservative" not in f.detail
        assert "30% was assumed. It is not a measurement." in f.detail


def test_an_assumed_rate_the_test_misses_stays_critical():
    """24 items, 30 points, no rate. Summed over every table the shipped
    test has 77.1% at a rate of exactly 30%, and a 30-point effect cannot
    happen below it. With 31% supplied it has 74.6%."""
    exact = _leading_trinomial(24, 0.3, 0.3, 0.05)
    assert f"{100 * exact:.1f}%" == "77.1%"
    f = _one_system_power(24, 0.05, 0.8, 0.3)
    assert (f.severity, f.title) == ("critical", _UNDER.format(power="80%"))
    assert (
        _short_sentence("77.1%", "a rate of exactly 30%") + _ASSUMED_SHORT
        + _LOWEST_RATE
    ) in f.detail
    assert "conservative" not in f.detail
    assert "large enough" not in f.title
    assert _leading_trinomial(24, 0.31, 0.3, 0.05) < 0.8
    g = _one_system_power(24, 0.05, 0.8, 0.3, discordance_rate=0.31)
    assert g.severity == "critical"
    # 60 items, 20 points. Connor's formula reaches 80% at 30%, and the
    # shipped test has 79.7% there. Below the rate the summary keeps its
    # other sentences. It no longer calls 30% a conservative stand-in, since
    # the finding prints the shipped test's power at exactly 30% and does
    # not check that power at every lower rate.
    exact = _leading_trinomial(60, 0.3, 0.2, 0.05)
    assert _connor_power(60, 0.3, 0.2, 0.05) >= 0.8 > exact
    h = _one_system_power(60, 0.05, 0.8, 0.2)
    assert (h.severity, h.title) == ("critical", _UNDER.format(power="80%"))
    assert (
        _short_sentence(f"{100 * exact:.1f}%", "a rate of exactly 30%")
        + _ASSUMED_SHORT + _next_after_short(60)
    ) in h.detail
    assert "conservative" not in h.detail
    assert h.detail.count("not a measurement") == 1


def test_no_assumed_rate_finding_calls_the_eval_large_enough():
    """Over levels, powers, sizes and effects at the assumed 30%, no finding
    is info. The warning comes only where the shipped test reaches the power
    at 30%, and it comes wherever the formula or the summary reaches it and
    the test does too."""
    from evalaudit import detectable_effect
    from evalaudit.power import _one_way_power

    seen = {"warning": 0, "critical": 0}
    for alpha in (0.3, 0.1, 0.05):
        for power in (0.5, 0.8, 0.95):
            for n in range(4, 61):
                r = detectable_effect(n, alpha=alpha, power=power)
                for effect in (0.1, 0.2, 0.3):
                    f = _one_system_power(n, alpha, power, effect)
                    exact = _leading_trinomial(n, 0.3, effect, alpha)
                    key = (alpha, power, n, effect, exact)
                    assert f.severity != "info", key
                    assert "large enough for the effect" not in f.title, key
                    if f.title == _ASSUMED_TITLE:
                        seen["warning"] += 1
                        assert f.severity == "warning", key
                        assert exact >= power - 1e-9, key
                    formula = (r.attainable and r.difference <= effect
                               and _connor_power(n, 0.3, effect, alpha)
                               >= power)
                    summary = (effect == 0.3 and not r.attainable
                               and r.has_difference
                               and _one_way_power(n, 0.3, alpha) >= power)
                    if (formula or summary) and exact >= power + 1e-9:
                        assert f.title == _ASSUMED_TITLE, key
                    if formula and exact < power - 1e-9:
                        seen["critical"] += 1
                        assert f.severity == "critical", key
    assert seen["warning"] > 50 and seen["critical"] > 5


def test_a_shipped_power_exactly_at_the_target_is_large_enough():
    """29 pairs at a supplied 50% rate, a level of 1e-4 and 50% power. With
    every discordant pair one way the test rejects on 15 or more of them,
    which has a chance of exactly a half."""
    exact = fractions.Fraction(
        sum(math.comb(29, k) for k in range(15, 30)), 2 ** 29)
    assert exact == fractions.Fraction(1, 2)
    assert 2 * 0.5 ** 15 < 1e-4 <= 2 * 0.5 ** 14
    f = _paired_power_finding(29, 0.5, 1e-4, 0.5, 0.5)
    assert (f.severity, f.title) == ("info", _LARGE_ENOUGH_TITLE)


def test_a_shipped_power_a_hair_low_reaches_and_one_further_does_not(
    monkeypatch
):
    """A power one float below the target is read as a tie, as the summary
    reads it. 1e-6 below is short, and prints to the place where it reads
    below 80%. 1,000 pairs at 30% reach 80% at 10 points on the formula."""
    import sys

    audit_module = sys.modules["evalaudit.audit"]
    assert _connor_power(1000, 0.3, 0.1, 0.05) >= 0.8
    monkeypatch.setattr(audit_module, "_shipped_power",
                        lambda n, rate, d, alpha: 0.8 - 2.0 ** -53)
    f = _paired_power_finding(1000, 0.3, 0.05, 0.8, 0.1)
    assert (f.severity, f.title) == ("info", _LARGE_ENOUGH_TITLE)
    monkeypatch.setattr(audit_module, "_shipped_power",
                        lambda n, rate, d, alpha: 0.8 - 1e-6)
    f = _paired_power_finding(1000, 0.3, 0.05, 0.8, 0.1)
    assert (f.severity, f.title) == ("critical", _UNDER.format(power="80%"))
    assert _short_sentence(
        "79.9999%", "the supplied rate of 30%") in f.detail


# --------------------------------------------------------------------------
# 0.7.0, round seven. The level note was dropped when alpha is near machine
# epsilon. alpha 2.2e-16 is half of 1 minus a confidence of
# 0.9999999999999996, and the sum of the two was within four ulps of 1. The
# note now compares alpha with 1 minus confidence, and reads them as one
# level only when they differ by no more than an ulp of each.
# --------------------------------------------------------------------------

def _level_figures(detail):
    found = re.search(
        r"The interval is at (\S+)% confidence and the power is for a test at "
        r"an? (\S+)% significance level", detail)
    assert found
    return Decimal(found.group(1)), Decimal(found.group(2))


@pytest.mark.parametrize("confidence, alpha", [
    (0.9999999999999996, 2.220446049250313e-16),
    (0.999999999999999, 5e-16),
    (math.nextafter(math.nextafter(0.95, 1.0), 1.0),
     math.nextafter(0.05, 1.0)),
])
def test_levels_apart_by_more_than_their_rounding_get_the_note(
    confidence, alpha
):
    """Each pair differs by more than an ulp of confidence and an ulp of
    alpha, measured exactly with Fractions. The note prints the two levels
    to the place where they no longer add to 100. A level under 0.05%
    prints to two significant figures, as the summary prints a rate."""
    gap = abs(fractions.Fraction(alpha) - (1 - fractions.Fraction(confidence)))
    assert gap > fractions.Fraction(math.ulp(confidence)) + \
        fractions.Fraction(math.ulp(alpha))
    r = audit(scores=_paired_two_hundred(), config=dict(
        seed=0, effect_of_interest=0.1, confidence=confidence, alpha=alpha,
        n_boot=0))
    detail = _one(r, "power").detail
    assert DIFFERENT_LEVELS in detail
    shown_confidence, shown_alpha = _level_figures(detail)
    assert shown_confidence + shown_alpha != 100
    for shown, value in ((shown_confidence, confidence), (shown_alpha, alpha)):
        assert abs(shown / 100 - Decimal(value)) <= Decimal(value) * \
            Decimal("0.05")


def test_decimal_levels_that_add_to_one_get_no_note():
    """Confidence and alpha typed as decimals that add to 1, or one worked
    out in floats as 1 minus the other, are one level."""
    from types import SimpleNamespace

    from evalaudit.audit import _level_note

    two = {"a": None, "b": None}
    checked = 0
    for places in (2, 3, 4):
        scale = 10 ** places
        for j in range(1, scale):
            confidence = float(Decimal(j) / scale)
            alpha = float(Decimal(scale - j) / scale)
            for pair in ((confidence, alpha), (1 - alpha, alpha),
                         (confidence, 1 - confidence)):
                cfg = SimpleNamespace(confidence=pair[0], alpha=pair[1])
                assert _level_note(two, cfg) == "", pair
                checked += 1
    assert checked > 30000
    cfg = SimpleNamespace(confidence=0.95, alpha=0.1)
    assert "at 95% confidence" in _level_note(two, cfg)


# --------------------------------------------------------------------------
# 0.7.0, round eight. A shipped power up to 1e-9 below the target counted as
# reaching it, so 160 pairs at a supplied 20% rate were called large enough
# at a power of 0.7999999995. A power that close is now settled in exact
# arithmetic. With no rate supplied, a finding that gives the shipped
# test's power at exactly 30% called 30% a conservative stand-in, and a
# lower true rate can give that test less power. Each assumed finding said
# twice that the rate is not a measurement. The direction sentence and the
# smallest difference had the faults the power summary had.
# --------------------------------------------------------------------------

def _exact_leading(n, rate, difference, alpha):
    """The power of compare_paired's McNemar test with the first system
    ahead, as a Fraction. The rate and the difference are read as the
    decimals they were written as, so 0.3 is 3/10, and the probabilities
    are worked out in whole numbers. The p-values are the test's own, the
    exact binomial below 25 discordant pairs, taken here as a fraction,
    and the corrected chi-square from 25. A difference at or above the rate
    puts every discordant pair one way."""
    r = fractions.Fraction(repr(rate))
    d = min(fractions.Fraction(repr(difference)), r)
    den = math.lcm(r.denominator, d.denominator)
    a = r.numerator * (den // r.denominator)
    e = d.numerator * (den // d.denominator)
    win, lose, tie = a + e, a - e, 2 * (den - a)
    level = fractions.Fraction(alpha)
    total = 0
    for m in range(1, n + 1):
        wins = range(m // 2 + 1, m + 1)
        if m < 25:
            rejects = [
                fractions.Fraction(
                    2 * sum(math.comb(m, j) for j in range(m - k + 1)), 2 ** m
                ) < level
                for k in wins
            ]
        else:
            split = np.arange(m // 2 + 1, m + 1)
            rejects = (scipy_stats.chi2.sf(
                (2 * split - m - 1.0) ** 2 / m, 1) < alpha).tolist()
        inner = sum(
            math.comb(m, k) * win ** k * lose ** (m - k)
            for k, keep in zip(wins, rejects) if keep
        )
        total += math.comb(n, m) * tie ** (n - m) * inner
    return fractions.Fraction(total, (2 * den) ** n)


def _on_the_points(value, places):
    """A Fraction times 100 at a number of places, half to even."""
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        x = decimal.Decimal(value.numerator) / decimal.Decimal(
            value.denominator) * 100
        return x.quantize(decimal.Decimal(1).scaleb(-places),
                          rounding=decimal.ROUND_HALF_EVEN)


def test_a_shortfall_under_a_billionth_is_not_large_enough():
    """160 pairs at a supplied 20% rate. At this effect the shipped test
    has a power 5e-10 under 80%, summed over every table in exact
    arithmetic. It was called large enough. The finding is now critical
    and prints the power to the place where it reads below 80%."""
    effect = 0.10249462644663045
    exact = _exact_leading(160, 0.2, effect, 0.05)
    target = fractions.Fraction(4, 5)
    assert target - fractions.Fraction(1, 10 ** 9) < exact < target
    assert _on_the_points(exact, 6) == decimal.Decimal("80.000000")
    assert _on_the_points(exact, 7) == decimal.Decimal("79.9999999")
    f = _paired_power_finding(160, 0.2, 0.05, 0.8, effect)
    assert (f.severity, f.title) == ("critical", _UNDER.format(power="80%"))
    assert _short_sentence(
        "79.9999999%", "the supplied rate of 20%") in f.detail


def test_a_shortfall_at_ninety_percent_is_not_large_enough():
    """400 pairs at a supplied 30% rate, 90% power. The shipped test is
    5e-10 short of 90% at this effect."""
    effect = 0.09020806301067615
    exact = _exact_leading(400, 0.3, effect, 0.05)
    target = fractions.Fraction(9, 10)
    assert target - fractions.Fraction(1, 10 ** 9) < exact < target
    f = _paired_power_finding(400, 0.3, 0.05, 0.9, effect)
    assert (f.severity, f.title) == ("critical", _UNDER.format(power="90%"))
    assert "large enough" not in f.detail


# The shipped test's power with every discordant pair one way, at 29 pairs,
# a 1e-4 level and this rate, is 5e-10 under a half.
_HAIR_UNDER_A_HALF = 0.4999999998846314


def test_a_one_way_shortfall_under_a_billionth_is_not_large_enough():
    """29 pairs at a 1e-4 level, where the test rejects on 15 or more
    pairs all one way. At a rate of exactly a half that has a chance of
    exactly a half, and the eval is large enough at 50% power for an
    effect equal to the rate. At a rate a hair lower the chance is 5e-10
    under a half, and the summary and the finding agree it falls short."""
    exact = _exact_leading(29, _HAIR_UNDER_A_HALF, _HAIR_UNDER_A_HALF, 1e-4)
    half = fractions.Fraction(1, 2)
    assert half - fractions.Fraction(1, 10 ** 9) < exact < half
    assert _exact_leading(29, 0.5, 0.5, 1e-4) == half
    f = _paired_power_finding(29, _HAIR_UNDER_A_HALF, 1e-4, 0.5,
                              _HAIR_UNDER_A_HALF)
    assert f.severity == "critical"
    assert "large enough" not in f.title
    assert "its power is" not in f.result.summary()
    g = _paired_power_finding(29, 0.5, 1e-4, 0.5, 0.5)
    assert (g.severity, g.title) == ("info", _LARGE_ENOUGH_TITLE)
    assert "its power is 50%." in g.result.summary()


def test_an_exact_tie_the_float_sum_puts_low_is_large_enough():
    """61 pairs at a 50% rate, at a level between the corrected
    chi-square's smallest p-values on 30 and 31 pairs. The test rejects on
    31 or more pairs all one way, which has a chance of exactly a half.
    The float sum gives a hair under that. A tie reaches the target."""
    low = scipy_stats.chi2.sf(30 ** 2 / 31, 1)
    high = scipy_stats.chi2.sf(29 ** 2 / 30, 1)
    alpha = (low + high) / 2
    assert low < alpha < high
    assert _exact_leading(61, 0.5, 0.5, alpha) == fractions.Fraction(1, 2)
    f = _paired_power_finding(61, 0.5, alpha, 0.5, 0.5)
    assert (f.severity, f.title) == ("info", _LARGE_ENOUGH_TITLE)


_STAND_IN = "That is a conservative stand-in"


@pytest.mark.parametrize("n, alpha, power, effect, figure", [
    (13, 0.25, 0.8, 0.291, "55.2%"), (13, 0.25, 0.75, 0.27, "48.9%"),
    (12, 0.25, 0.75, 0.291, "48.2%"),
])
def test_a_shipped_figure_at_an_assumed_rate_is_not_called_conservative(
    n, alpha, power, effect, figure
):
    """With no rate supplied the finding gives the shipped test's power at
    exactly 30%, and at the lowest rate the effect allows that test has
    less. So 30% does not err on the safe side for that figure, and the
    finding does not call it conservative. It says once that the rate is
    not a measurement."""
    at_30 = _exact_leading(n, 0.3, effect, alpha)
    lowest = _exact_leading(n, effect, effect, alpha)
    assert lowest < at_30
    assert f"{100 * float(at_30):.1f}%" == figure
    f = _one_system_power(n, alpha, power, effect)
    assert f.result.discordance_assumed
    assert f.severity == "critical"
    assert f"runs has {figure} power there at a rate of exactly 30%" \
        in f.detail
    assert "conservative" not in f.detail
    assert f.detail.count("not a measurement") == 1
    assert f.result.shipped_power == pytest.approx(float(at_30), abs=1e-12)


def test_no_assumed_finding_with_a_shipped_figure_calls_30_conservative():
    """Over sizes, levels, powers and effects at the assumed rate, every
    finding that gives the shipped test's power says once that 30% is not a
    measurement and never calls it conservative. A finding without that
    figure keeps the summary's sentence where the summary has it."""
    seen = {"with": 0, "without": 0}
    for alpha in (0.25, 0.05):
        for power in (0.6, 0.8):
            for n in range(8, 70, 3):
                for effect in (0.1, 0.2, 0.27, 0.3):
                    f = _one_system_power(n, alpha, power, effect)
                    key = (alpha, power, n, effect)
                    assert f.detail.count("not a measurement") <= 1, key
                    if "Summed over the tables" in f.detail:
                        seen["with"] += 1
                        assert "conservative" not in f.detail, key
                        assert f.result.shipped_power is not None, key
                    else:
                        seen["without"] += 1
                        assert f.result.shipped_power is None, key
                        assert (_STAND_IN in f.detail) == (
                            _STAND_IN in f.result.summary()), key
    assert seen["with"] > 40 and seen["without"] > 40


def test_the_power_functions_leave_the_shipped_figure_unset():
    from evalaudit import detectable_effect, min_sample_size

    assert detectable_effect(500).shipped_power is None
    assert min_sample_size(0.05).shipped_power is None
    assert _STAND_IN in detectable_effect(500).summary()


_SINCE_DIRECTION = (
    "since a lower rate needs fewer pairs and a higher one needs more."
)
_SINCE_DEPENDS = "since the figures here depend on it."


def test_an_assumed_finding_gives_no_direction_where_no_lower_rate_helps():
    """16 items, 60% power, 29.1 points. 17 pairs at every rate from 29.1%
    to 30%, so no lower rate needs fewer."""
    f = _one(audit(scores={"m": [1] * 8 + [0] * 8}, config=dict(
        paired=True, power=0.6, effect_of_interest=0.291, seed=0)), "power")
    assert f.result.n_for_reference == 17
    assert _SINCE_DIRECTION not in f.detail
    assert _SINCE_DEPENDS in f.detail


def _power_at(n, rate, effect):
    """One system on n items, paired at a supplied rate, no resampling."""
    scores = {"model": [1] * (n // 2) + [0] * (n - n // 2)}
    return _one(audit(scores=scores, config=dict(
        paired=True, discordance_rate=rate, effect_of_interest=effect,
        seed=0, n_boot=0)), "power")


def _figures(detail):
    lead = re.search(r"The effect at issue is (\S+) points?,", detail)
    smallest = re.search(
        r"the smallest difference it could have found is (\S+) points?\.",
        detail)
    return lead.group(1), smallest.group(1)


def test_the_effect_and_the_smallest_difference_part_where_they_differ():
    """94 pairs at a supplied 10% rate. The smallest difference is 9.02
    points, and an effect of 9 points was called short beside a smallest
    difference printed as 9 points. Each now prints to the place where
    they part, and the reference sentence prices the effect as the lead
    prints it."""
    from scipy import optimize

    z = scipy_stats.norm.ppf(0.975)
    z_beta = scipy_stats.norm.ppf(0.8)
    root = optimize.brentq(
        lambda d: math.sqrt(94) * d - z * math.sqrt(0.1)
        - z_beta * math.sqrt(0.1 - d * d), 1e-6, 0.1, xtol=1e-15)
    assert round(root * 100, 2) == 9.02
    f = _power_at(94, 0.1, 0.09)
    assert f.severity == "critical"
    assert _figures(f.detail) == ("9", "9.02")
    g = _power_at(94, 0.1, 0.0904)
    assert _figures(g.detail) == ("9.04", "9.02")
    assert "To find a 9.04-point difference" in g.detail


def test_the_effect_and_the_smallest_difference_never_read_the_same():
    """Over sizes and rates, effects at, an ulp from, and a little either
    side of the smallest difference print the same as it only when equal
    to it. The reference sentence prints the effect as the lead does."""
    from evalaudit import detectable_effect

    checked = parted = 0
    for n in range(40, 200, 9):
        for rate in (0.1, 0.3):
            d = detectable_effect(n, discordance_rate=rate).difference
            if not d <= rate:
                continue
            for effect in (d, math.nextafter(d, 0), math.nextafter(d, 1),
                           d * (1 - 1e-5), d * (1 + 1e-5), round(d, 3)):
                if not 0 < effect <= rate:
                    continue
                f = _power_at(n, rate, effect)
                lead, smallest = _figures(f.detail)
                checked += 1
                if effect == d:
                    assert lead == smallest, (n, rate)
                else:
                    assert lead != smallest, (n, rate, effect)
                    parted += "." in smallest and len(
                        smallest.partition(".")[2]) > 1
                if "To find a" in f.detail:
                    assert f"To find {_a_or_an(lead)} {lead}-point" in \
                        f.detail, (n, rate, effect)
    assert checked > 100 and parted > 30


def _a_or_an(figure):
    return "an" if figure.startswith("8") or figure.partition(".")[0] in (
        "11", "18") else "a"


def test_the_docs_give_the_rule_for_a_power_near_the_target():
    from evalaudit import PowerResult
    from evalaudit.power import _shipped_power

    audit_doc = " ".join(audit.__doc__.split())
    assert "An effect equal to the rate is then judged by that power, as " \
        "the summary judges it. An assumed rate gets the warning described " \
        "below." in audit_doc
    assert "worked out again in exact arithmetic" in audit_doc
    power_doc = " ".join(_shipped_power.__doc__.split())
    assert "So it cannot call an eval that falls short" not in power_doc
    result_doc = " ".join(PowerResult.__doc__.split())
    assert "so an effect equal to the rate is reached there" not in result_doc
    assert "An effect equal to a supplied or measured rate is reached " \
        "there, and one equal to an assumed rate gets a warning" in result_doc


def _below(exact, target):
    """The exact power on the points scale at the fewest places, from one,
    where it reads below the target, with trailing zeros trimmed."""
    goal = decimal.Decimal(repr(target)).scaleb(2)
    places = 1
    while _on_the_points(exact, places) >= goal:
        places += 1
    text = format(_on_the_points(exact, places), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def test_a_float_power_at_the_target_over_an_exact_shortfall_is_short():
    """12 pairs at a supplied 30% rate, a 25% level and 50% power. At this
    effect the float sum gives 0.5000000000000001, and the exact power is
    1.6e-16 under a half. The finding is critical and prints the exact
    power to the place where it reads below 50%. With the 1e-9 slack this
    was called large enough. Settled exactly but printed from the float,
    it raised InvalidOperation, since the float never reads below 50% and
    the places ran past what the decimal context holds."""
    from evalaudit.power import _shipped_power

    effect = 0.2973782591810865
    assert _shipped_power(12, 0.3, effect, 0.25) >= 0.5
    exact = _exact_leading(12, 0.3, effect, 0.25)
    assert fractions.Fraction(1, 2) - fractions.Fraction(1, 10 ** 15) \
        < exact < fractions.Fraction(1, 2)
    f = _paired_power_finding(12, 0.3, 0.25, 0.5, effect)
    assert (f.severity, f.title) == ("critical", _UNDER.format(power="50%"))
    assert _short_sentence(
        _below(exact, 0.5) + "%", "the supplied rate of 30%", "50%"
    ) in f.detail


def test_effects_at_the_crossing_get_the_verdict_the_exact_power_gives():
    """At the adjacent floats where the float sum crosses the target, and
    one float either side, no finding is large enough unless the exact
    power reaches the target, and every shipped figure a critical finding
    prints reads below the target and is a true shortfall."""
    from evalaudit.power import _shipped_power

    def crossing(n, rate, alpha, target):
        low, high = 0.0, math.nextafter(rate, 0)
        if not (_shipped_power(n, rate, low, alpha) < target
                <= _shipped_power(n, rate, high, alpha)):
            return None
        while True:
            middle = (low + high) / 2
            if middle in (low, high):
                return low, high
            if _shipped_power(n, rate, middle, alpha) < target:
                low = middle
            else:
                high = middle

    figure = re.compile(r"the test evalaudit runs has (\S+)% power there")
    seen = {"large": 0, "short": 0}
    for n in (12, 17, 23, 29, 40):
        for rate in (0.3, 0.6):
            for alpha in (0.25, 0.05):
                for target in (0.5, 0.8):
                    ends = crossing(n, rate, alpha, target)
                    if ends is None:
                        continue
                    low, high = ends
                    for effect in (math.nextafter(low, 0), low, high,
                                   math.nextafter(high, 1)):
                        exact = _exact_leading(n, rate, effect, alpha)
                        reaches = exact >= fractions.Fraction(repr(target))
                        f = _paired_power_finding(n, rate, alpha, target,
                                                  effect)
                        key = (n, rate, alpha, target, effect)
                        if f.title == _LARGE_ENOUGH_TITLE:
                            seen["large"] += 1
                            assert reaches, key
                        found = figure.search(f.detail)
                        if found and f.severity == "critical":
                            seen["short"] += 1
                            assert not reaches, key
                            assert decimal.Decimal(found.group(1)) < \
                                decimal.Decimal(repr(target)).scaleb(2), key
    assert seen["large"] > 10 and seen["short"] > 10


# ==========================================================================
# 0.7.0. A named slice no longer hides the line the report set. The slice
# finding says where the whole eval sits against that line, and a slice whose
# own interval sits wholly above it is no critical finding. The report
# summary names every pass below the conventional floor, the thin-slice
# warning included, and never a warning. The floor sentence is kept beside
# an unchecked or borderline margin. The position lead says its count once.
# ==========================================================================

WHOLE_EVAL_BELOW = (
    "Over the whole eval it also tracks them less closely than the {line} "
    "this report is holding it to."
)
WHOLE_EVAL_ABOVE = (
    "Over the whole eval the interval on its agreement with the humans sits "
    "wholly above the {line} this report is holding it to, and slice {name!r} "
    "does not clear that line."
)
REST_NOT_SHOWN = (
    "Having humans label that slice, or excluding it, does not show that the "
    "rest of the data clears the line. Run the audit again without that "
    "slice before the comparison is used to pick anything, and set "
    "judge_threshold from the decision the judge is used for."
)
SLICE_ACTION_ON_A_PASS = (
    "Any ranking that leans on slice {name!r} is unsupported, whatever the "
    "headline agreement says. Have humans label that slice, or exclude it "
    "and say so, before the comparison is used to pick anything."
)
JUDGE_ONLY_AGAINST = (
    "The judge passes only against the {line} line this report set, below "
    "the conventional floor of 0.667."
)


def _without_slices(data):
    return {"human": data["human"], "judge": data["judge"]}


def test_a_named_slice_beside_a_judge_below_the_set_line_names_that_line():
    """Two slices of 300 at 88% and one of 60 at 45%, held to 0.85. The
    whole eval sits wholly below 0.85. The slice finding never named 0.85,
    and its action said labelling or excluding the slice was enough."""
    data = _judge_parts(("a", 300, 0.88), ("b", 300, 0.88), ("hard", 60, 0.45))
    config = {"seed": 0, "judge_threshold": 0.85}
    f = _one(audit(judge=data, config=config), "judge")
    assert f.result.ci_high < 0.85
    assert (f.severity, f.title, f.result.worst_slice) == (
        "critical", SLICE_CRITICAL, "hard"
    )
    assert WHOLE_EVAL_BELOW.format(line="0.850") in f.detail
    assert (
        "This report sets the line at 0.850, above the conventional line of "
        "0.800. The summary that follows reads the interval against the "
        "conventional lines. The severity here reads the slice against the "
        "line this report set."
    ) in f.detail
    assert (
        "Any ranking that leans on slice 'hard' is unsupported, and over the "
        "whole eval the judge falls short of the line as well. "
        + REST_NOT_SHOWN
    ) in f.detail
    assert "or exclude it and say so" not in f.detail
    assert "whatever the headline agreement says" not in f.detail
    # The same labels without slices give the verdict the slice finding
    # names.
    plain = _one(audit(judge=_without_slices(data), config=config), "judge")
    assert plain.title == JUDGE_BELOW_TITLE


def test_a_named_slice_beside_a_judge_below_the_default_line():
    data = _judge_parts(("a", 150, 0.75), ("b", 150, 0.75), ("c", 150, 0.75),
                        ("hard", 60, 0.35))
    f = _one(audit(judge=data, config={"seed": 0}), "judge")
    assert f.result.ci_high < 0.667
    assert (f.severity, f.title) == ("critical", SLICE_CRITICAL)
    assert WHOLE_EVAL_BELOW.format(line="0.667") in f.detail
    assert "This report sets the line" not in f.detail
    assert REST_NOT_SHOWN in f.detail
    assert "or exclude it and say so" not in f.detail


def test_a_named_slice_beside_a_judge_the_data_cannot_place(
        judge_slice_failure):
    """The whole eval runs both sides of 0.667."""
    f = _one(audit(judge=judge_slice_failure, config={"seed": 3}), "judge")
    assert f.result.ci_low < 0.667 < f.result.ci_high
    assert (f.severity, f.title) == ("critical", SLICE_CRITICAL)
    assert (
        "The report holds the judge to 0.667, and over the whole eval the "
        "interval on its agreement with the humans runs both sides of it."
    ) in f.detail
    assert (
        "Any ranking that leans on slice 'close call' is unsupported, and "
        "over the whole eval the judge has not been shown to clear the line "
        "either. " + REST_NOT_SHOWN
    ) in f.detail
    assert "or exclude it and say so" not in f.detail
    assert f.result.summary() in f.detail


@pytest.mark.parametrize("threshold, line", [(None, "0.667"), (0.7, "0.700")])
def test_a_named_slice_beside_a_passing_judge_keeps_its_action(threshold,
                                                               line):
    config = {"seed": 0}
    if threshold is not None:
        config["judge_threshold"] = threshold
    f = _one(audit(judge=_judge_parts(*EASY_AND_HARD), config=config),
             "judge")
    assert f.result.ci_low > (threshold or 0.667)
    assert (f.severity, f.title) == ("critical", SLICE_CRITICAL)
    assert WHOLE_EVAL_ABOVE.format(line=line, name="hard") in f.detail
    assert f.detail.endswith(SLICE_ACTION_ON_A_PASS.format(name="hard"))
    assert ("This report sets the line" in f.detail) is (threshold is not None)


def _alternating(n=200):
    return ["pass", "fail"] * (n // 2)


def _one_slice_flipped(wrong):
    """Four slices of 200 alternating labels. The judge is right on every
    item of three, and gets the first ``wrong`` items of 'hard' wrong."""
    flipped = _alternating()
    for i in range(wrong):
        flipped[i] = "fail" if flipped[i] == "pass" else "pass"
    return _judge_parts(
        ("easy1", _alternating(), _alternating()),
        ("easy2", _alternating(), _alternating()),
        ("easy3", _alternating(), _alternating()),
        ("hard", _alternating(), flipped),
    )


def _named_row(result):
    table = result.by_slice
    return table[table["slice"] == result.worst_slice].iloc[0]


@pytest.mark.parametrize("wrong, threshold, title", [
    (10, 0.8, JUDGE_CLEARS_SET_TITLE),
    (12, 0.8, JUDGE_CLEARS_SET_TITLE),
    (10, None, "The judge tracks the humans"),
])
def test_a_slice_that_clears_the_set_line_is_not_critical(wrong, threshold,
                                                          title):
    """Slice 'hard' sits wholly below the overall interval, and its own
    interval sits wholly above the line. It was called critical and
    unsupported."""
    config = {"seed": 0}
    if threshold is not None:
        config["judge_threshold"] = threshold
    r = audit(judge=_one_slice_flipped(wrong), config=config)
    f = _one(r, "judge")
    assert f.result.slice_is_distinguishable
    assert f.result.worst_slice == "hard"
    low = float(_named_row(f.result)["ci_low"])
    assert low > (threshold or 0.667)
    assert (f.severity, f.answered, f.title) == ("info", True, title)
    assert (
        f"Slice 'hard' trails the rest of the data, and its own interval "
        f"starts at {low:.3f}, above that line too."
    ) in f.detail
    assert "unsupported" not in f.detail
    assert f.result.summary() in f.detail
    assert r.summary().startswith("No critical findings and no warnings.")


def test_a_slice_whose_interval_touches_or_crosses_the_set_line_is_critical():
    data = _one_slice_flipped(10)
    first = _one(audit(judge=data, config={"seed": 0}), "judge")
    low = float(_named_row(first.result)["ci_low"])
    high = float(_named_row(first.result)["ci_high"])
    for threshold in (low, 0.85):
        assert low <= threshold < high
        f = _one(audit(judge=data, config={
            "seed": 0, "judge_threshold": threshold,
        }), "judge")
        assert f.result.ci_low > threshold
        assert (f.severity, f.title) == ("critical", SLICE_CRITICAL), threshold
        assert "and slice 'hard' does not clear that line." in f.detail


def test_a_pass_that_rests_on_a_slice_below_the_floor_is_named():
    """28 of 200 wrong on 'hard'. Its interval clears 0.5 and runs both
    sides of 0.667, while the whole eval clears 0.800."""
    data = _one_slice_flipped(28)
    r = audit(judge=data, config={"seed": 0, "judge_threshold": 0.5})
    f = _one(r, "judge")
    low = float(_named_row(f.result)["ci_low"])
    assert 0.5 < low < 0.667 < 0.8 < f.result.ci_low
    assert (f.severity, f.title) == ("info", JUDGE_CLEARS_SET_TITLE)
    assert (
        "This clears the 0.500 line this report set and not the conventional "
        "0.667 floor."
    ) in f.detail
    assert "Nothing to do here" not in f.detail
    assert r.summary().count(JUDGE_ONLY_AGAINST.format(line="0.500")) == 1
    # At the conventional floor the slice does not clear the line.
    held = _one(audit(judge=data, config={"seed": 0}), "judge")
    assert (held.severity, held.title) == ("critical", SLICE_CRITICAL)


def test_a_pass_that_rests_on_a_slice_takes_its_title_from_that_slice():
    """24 of 200 wrong on 'hard'. Its interval clears 0.667 and not 0.800,
    so the pass is titled as clearing the floor for tentative conclusions,
    though the whole eval sits above 0.800."""
    r = audit(judge=_one_slice_flipped(24), config={"seed": 0})
    f = _one(r, "judge")
    low = float(_named_row(f.result)["ci_low"])
    assert 0.667 < low < 0.8 < f.result.ci_low
    assert (f.severity, f.title) == (
        "info",
        "Judge-human agreement clears the floor for tentative conclusions",
    )
    assert "Nothing to do here." in f.detail
    assert "passes only against" not in r.summary()


THIN_ON_A_LOW_LINE = [("a", 140, 0.9), ("b", 140, 0.9), ("thin", 20, 0.25)]


def test_a_thin_slice_beside_a_pass_on_a_low_line_is_named_in_the_summary():
    """A thin slice turns the pass into a warning. The summary stopped
    saying the pass rests on a line below the floor."""
    data = _judge_parts(*THIN_ON_A_LOW_LINE)
    config = {"seed": 0, "judge_threshold": 0.5}
    r = audit(judge=data, config=config)
    f = _one(r, "judge")
    assert 0.5 < f.result.ci_low < 0.667
    assert (f.severity, f.title) == ("warning", SLICE_PROVISIONAL)
    sentence = JUDGE_ONLY_AGAINST.format(line="0.500")
    assert r.summary().count(sentence) == 1
    plain = audit(judge=_without_slices(data), config=config)
    assert _one(plain, "judge").severity == "info"
    assert plain.summary().count(sentence) == 1


@pytest.mark.parametrize("check, data, config, title", [
    ("judge", "judge_mediocre", {"seed": 3, "judge_threshold": 0.5},
     JUDGE_NOT_SHOWN_TITLE),
    ("judge", "judge_poor", {"seed": 3, "judge_threshold": 0.55},
     JUDGE_BELOW_TITLE),
    ("agreement", "h", {"seed": 0, "agreement_threshold": 0.5},
     AGREEMENT_NOT_SHOWN_TITLE),
    ("agreement", "h", {"seed": 0, "agreement_threshold": 0.65},
     AGREEMENT_BELOW_TITLE),
], ids=["judge-open", "judge-below", "raters-open", "raters-below"])
def test_a_warning_on_a_line_below_the_floor_is_never_called_a_pass(
        request, check, data, config, title):
    """Only a pass on the line names it in the summary. A warning that the
    data cannot show the line is cleared, or that it sits below the line,
    never reads as passing it."""
    if check == "judge":
        r = audit(judge=request.getfixturevalue(data), config=config)
    else:
        r = audit(ratings=_h_ratings(), config=config)
    f = _one(r, check)
    assert (f.severity, f.title) == ("warning", title)
    assert f.result.ci_low <= 0.667
    assert "only against" not in r.summary()


def test_the_unchecked_direction_beside_a_judge_below_the_floor(judge_poor):
    r = audit(scores=NEW_LOSES, judge=judge_poor, config=CLAIM_WITHOUT_WINNER)
    assert _one(r, "compare").title == "The claimed direction was not checked"
    assert _one(r, "judge").result.ci_high < 0.667
    assert r.summary() == (
        "Claim under audit: new is better than old. No critical findings. "
        "2 warnings and 3 for context. The judge's agreement with the humans "
        "sits wholly below the conventional floor of 0.667, so the scores "
        "from this judge do not support firm conclusions. The claimed "
        "direction was not checked, so this report cannot say whether the "
        "margin supports the claim. Set claimed_winner to the system the "
        "claim says is better. Once the direction is checked, report the "
        "result with what the other warning says attached. 3 checks could "
        "not run for lack of data. They are listed at the end."
    )


@pytest.mark.parametrize("with_ratings, with_judge, floor", [
    (True, False,
     "Rater agreement sits wholly below the conventional floor of 0.667, so "
     "the scores from these raters do not support firm conclusions."),
    (False, True,
     "The judge's agreement with the humans sits wholly below the "
     "conventional floor of 0.667, so the scores from this judge do not "
     "support firm conclusions."),
    (True, True,
     "Rater agreement and the judge's agreement with the humans both sit "
     "wholly below the conventional floor of 0.667, so the scores from these "
     "raters and this judge do not support firm conclusions."),
], ids=["raters", "judge", "both"])
def test_a_borderline_margin_keeps_the_floor_sentence(
        ratings_poor, judge_poor, with_ratings, with_judge, floor):
    """39 against 23 discordant pairs of 200, with no direction claimed.
    The summary dropped the floor sentence beside the borderline margin."""
    a, b = _paired(39, 23, 0, 200)
    r = audit(
        scores={"new": a, "old": b},
        ratings=ratings_poor if with_ratings else None,
        judge=judge_poor if with_judge else None,
        config={"seed": 0, "paired": True, "claims_direction": False},
    )
    assert _one(r, "compare").title == "The headline margin is borderline"
    warnings = 2 + with_ratings + with_judge
    missing = 4 - with_ratings - with_judge
    assert r.summary() == (
        f"No critical findings. {warnings} warnings and 2 for context. "
        f"{floor} The headline margin is borderline, so its direction is not "
        f"settled. Do not report a direction from it, and report the result "
        f"with what the warnings say attached. {missing} checks could not "
        f"run for lack of data. They are listed at the end."
    )


POSITION_RANDOMISED_LEAD = (
    "This asks whether the judge is reading position rather than quality. "
    "It tests whether one position wins more than half of the judgements "
    "that picked a side. It cannot see a judge whose verdict on a pair would "
    "change with the order, which only running each pair both ways shows. "
)


def test_the_position_info_finding_says_each_pair_was_judged_once_once():
    """12 pairs judged once, 7 to position A. The lead and the module
    summary both opened "Each pair was judged once, so"."""
    rows = [(p, f"x{p}", f"y{p}", f"x{p}" if p < 7 else f"y{p}")
            for p in range(12)]
    frame = pd.DataFrame(rows, columns=["pair_id", "option_a", "option_b",
                                        "winner"])
    f = _one(audit(comparisons=frame, config={"seed": 0}), "position")
    assert f.severity == "info"
    assert f.detail.count("judged once") == 1
    assert f.detail.startswith(
        POSITION_RANDOMISED_LEAD + "Each pair was judged once, so this "
        "reports the position-A win rate."
    )


def test_the_position_info_finding_on_repeats_says_its_count_once(
        comparisons_clean):
    f = _one(audit(comparisons=_again(comparisons_clean, 3),
                   config={"seed": 1}), "position")
    assert f.severity == "info"
    assert "One judgement was counted" not in f.detail
    assert f.detail.count("one judgement from each pair") == 1
    assert f.detail.startswith(
        POSITION_RANDOMISED_LEAD + "This counts one judgement from each pair "
        "and reports the position-A win rate."
    )


def test_a_named_slice_beside_a_judge_that_ends_on_the_line():
    """The whole eval's interval ends exactly on the line, which is not
    clearing it, so the action does not offer excluding the slice."""
    data = _judge_parts(*EASY_AND_HARD)
    first = _one(audit(judge=data, config={"seed": 0}), "judge")
    threshold = float(first.result.ci_low)
    f = _one(audit(judge=data, config={
        "seed": 0, "judge_threshold": threshold,
    }), "judge")
    assert f.result.ci_low == threshold
    assert (f.severity, f.title) == ("critical", SLICE_CRITICAL)
    assert (
        "and over the whole eval the interval on its agreement with the "
        "humans ends exactly on it."
    ) in f.detail
    assert "has not been shown to clear the line either. " in f.detail
    assert "or exclude it and say so" not in f.detail


@pytest.mark.parametrize("low, high, clears", [
    (0.9, 0.95, True),
    (0.8, 0.95, False),
    (0.9, 0.9, False),
    (math.nan, math.nan, False),
], ids=["above", "touching", "no-width", "fixed"])
def test_only_a_slice_interval_with_width_above_the_line_clears_it(
        low, high, clears):
    """A slice read as fixed has no interval, and an interval with no width
    measures no sampling error, so neither clears a line of 0.8."""
    from evalaudit.audit import _slice_clears

    row = pd.Series({"slice": "s", "ci_low": low, "ci_high": high})
    assert _slice_clears(row, 0.8) is clears


def _built_judge_with_a_named_slice(low, high):
    """By hand. A whole-eval interval from ``low`` to ``high`` and a slice of
    40 items wholly below it."""
    table = pd.DataFrame({
        "slice": ["hard", "easy"], "n_items": [40, 400],
        "agreement": [0.2, 0.95], "ci_low": [0.0, 0.9],
        "ci_high": [0.4, 0.99], "accuracy": [0.6, 0.97], "note": ["", ""],
    })
    return JudgeValidation(
        agreement=low, ci_low=low, ci_high=high, accuracy=0.9, n_items=440,
        n_dropped=0, level="nominal", by_slice=table, n_boot=1000,
        n_boot_usable=1000,
    )


@pytest.mark.parametrize("threshold, says", [
    (0.8, "the interval on its agreement with the humans has no width, so "
          "it measures no sampling error."),
    (0.9, "the interval on its agreement with the humans ends exactly on "
          "it."),
], ids=["above-the-line", "on-the-line"])
def test_a_slice_finding_beside_a_whole_eval_with_no_width(threshold, says):
    """An interval of 0.900 to 0.900 is no pass, so the finding never calls
    the whole eval clear of the line, and never says it runs both sides."""
    from evalaudit.audit import _slice_finding

    result = _built_judge_with_a_named_slice(0.9, 0.9)
    assert result.worst_slice == "hard"
    f = _slice_finding(result, threshold)
    assert (f.severity, f.title) == ("critical", SLICE_CRITICAL)
    assert f"and over the whole eval {says}" in f.detail
    assert "has not been shown to clear the line either. " in f.detail
    assert "runs both sides" not in f.detail.split("Judge and human")[0]


# ==========================================================================
# 0.7.0. The judge finding reads every slice the rule counts against the
# line. Before, it read only the slice worst_slice names. A large slice
# with the lowest figure could clear the line while a smaller slice a
# little higher, with a wider interval, crossed it. The second slice made
# no finding and the audit read clean. Judge data given without its
# partner now names the key that went unused.
# ==========================================================================

def _flipped(name, n, wrong):
    """A slice of n alternating 0 and 1 labels. The judge gets the first
    ``wrong`` of them wrong and the rest right."""
    human = [i % 2 for i in range(n)]
    judge = [1 - h if i < wrong else h for i, h in enumerate(human)]
    return name, human, judge


def _hidden_slice(a_wrong, b_wrong):
    """Slice 'A' of 600 items, slice 'B' of 50 and 6,000 items the judge
    gets right."""
    return _judge_parts(_flipped("A", 600, a_wrong), _flipped("B", 50, b_wrong),
                        _flipped("rest", 6000, 0))


def _counted_by_hand(result):
    """The slices the rule counts, lowest figure first, read from by_slice
    directly. A slice counts when it holds 30 items or more and its
    interval, or its figure when it has none, sits below the lower end of
    the overall interval."""
    t = result.by_slice
    top = t["ci_high"].where(t["ci_high"].notna(), t["agreement"])
    counted = t[(t["n_items"] >= 30) & (top < result.ci_low)]
    return list(counted.sort_values("agreement", kind="stable")["slice"])


def _clears_by_hand(row, line):
    return bool(row["ci_low"] > line and row["ci_low"] < row["ci_high"])


def _fmt(x):
    return f"{float(x):.3f}"


@pytest.mark.parametrize("threshold, a_wrong, b_wrong", [
    (0.7, 60, 4),
    (None, 70, 5),
], ids=["set-line", "default-line"])
def test_a_slice_that_crosses_the_line_beside_a_lower_one_that_clears_it(
        threshold, a_wrong, b_wrong):
    """Slice 'A' has the lowest figure and its interval clears the line.
    Slice 'B', a little higher on fewer items, crosses it. Both sit below
    the overall interval on 30 items or more. Only 'A' was read, and the
    audit gave a pass."""
    line = 0.667 if threshold is None else threshold
    config = {"seed": 0}
    if threshold is not None:
        config["judge_threshold"] = threshold
    r = audit(judge=_hidden_slice(a_wrong, b_wrong), config=config)
    f = _one(r, "judge")
    t = f.result.by_slice.set_index("slice")
    a, b = t.loc["A"], t.loc["B"]
    assert _counted_by_hand(f.result) == ["A", "B"]
    assert f.result.worst_slice == "A"
    assert _clears_by_hand(a, line) and not _clears_by_hand(b, line)
    assert b["ci_low"] < line < b["ci_high"] < f.result.ci_low
    assert (f.severity, f.answered, f.title) == (
        "critical", True, SLICE_CRITICAL
    )
    assert WHOLE_EVAL_ABOVE.format(line=_fmt(line), name="B") in f.detail
    assert (
        f"Slice 'B' agrees at {_fmt(b['agreement'])} on 50 items, below the "
        f"overall interval, and its own interval runs from "
        f"{_fmt(b['ci_low'])} to {_fmt(b['ci_high'])}."
    ) in f.detail
    assert (
        f"Slice 'A' has the lowest figure, and its own interval starts at "
        f"{_fmt(a['ci_low'])}, above the line."
    ) in f.detail
    assert f.detail.endswith(SLICE_ACTION_ON_A_PASS.format(name="B"))
    assert "slice 'A' is unsupported" not in f.detail
    assert "trails the rest" not in f.detail
    assert not r.summary().startswith("No critical findings")


def test_making_the_lowest_slice_worse_never_hides_a_crossing_slice():
    """With slice 'A' as good as the rest, 'B' alone is named and the
    finding is critical. Making 'A' worse turned that into a pass."""
    for a_wrong in (0, 20, 40, 60):
        f = _one(audit(judge=_hidden_slice(a_wrong, 4),
                       config={"seed": 0, "judge_threshold": 0.7}), "judge")
        assert "B" in _counted_by_hand(f.result), a_wrong
        assert (f.severity, f.title) == ("critical", SLICE_CRITICAL), a_wrong
        assert (
            "Any ranking that leans on slice 'B' is unsupported" in f.detail
        ), a_wrong


def test_every_slice_that_falls_short_is_named_lowest_first():
    """Slice 'wrong' is read as fixed below the overall interval and slice
    'hard' sits below it on 80 items. Neither clears 0.667, and the whole
    eval runs both sides of it."""
    data = _judge_parts(*EASY_AND_HARD,
                        ("wrong", ["fail"] * 40, ["pass"] * 40))
    f = _one(audit(judge=data, config={"seed": 0}), "judge")
    hard = f.result.by_slice.set_index("slice").loc["hard"]
    assert _counted_by_hand(f.result) == ["wrong", "hard"]
    assert f.result.ci_low < 0.667 < f.result.ci_high
    assert (f.severity, f.title) == (
        "critical", "The judge comes apart on 2 slices of the data"
    )
    assert " Slices 'wrong' and 'hard' do not clear the line." in f.detail
    assert (
        f"Slice 'hard' agrees at {_fmt(hard['agreement'])} on 80 items, "
        f"below the overall interval, and its own interval runs from "
        f"{_fmt(hard['ci_low'])} to {_fmt(hard['ci_high'])}."
    ) in f.detail
    assert "The severity here reads the slices" not in f.detail
    assert (
        "Any ranking that leans on slices 'wrong' and 'hard' is unsupported, "
        "and over the whole eval the judge has not been shown to clear the "
        "line either. Having humans label those slices, or excluding them, "
        "does not show that the rest of the data clears the line. Run the "
        "audit again without those slices before the comparison is used to "
        "pick anything, and set judge_threshold from the decision the judge "
        "is used for."
    ) in f.detail
    # The module summary describes the slice worst_slice names, so the lead
    # does not describe it again.
    assert "Slice 'wrong' agrees at" not in f.detail.split("Judge and human")[0]


FIVE_SHORT = [("v", 6), ("w", 10), ("x", 8), ("y", 12), ("z", 7)]


def test_past_three_failing_slices_the_rest_are_counted():
    """Five slices of 40 items sit below an overall interval that clears
    the line, and none clears it. The finding names the three lowest and
    counts the other two."""
    data = _judge_parts(*[_flipped(name, 40, wrong) for name, wrong in
                          FIVE_SHORT], _flipped("rest", 2000, 0))
    r = audit(judge=data, config={"seed": 0, "judge_threshold": 0.7})
    f = _one(r, "judge")
    order = _counted_by_hand(f.result)
    t = f.result.by_slice.set_index("slice")
    assert order == ["y", "w", "x", "z", "v"]
    assert not any(_clears_by_hand(t.loc[s], 0.7) for s in order)
    assert f.result.ci_low > 0.7
    assert (f.severity, f.title) == (
        "critical", "The judge comes apart on 5 slices of the data"
    )
    assert (
        "sits wholly above the 0.700 this report is holding it to, and "
        "slices 'y', 'w', 'x' and 2 more do not clear that line."
    ) in f.detail
    for name in ("w", "x"):
        assert f"Slice {name!r} agrees at" in f.detail.split("Judge and")[0]
    assert "The severity here reads the slices against the line" in f.detail
    assert f.detail.endswith(
        "Any ranking that leans on slices 'y', 'w', 'x' and 2 more is "
        "unsupported, whatever the headline agreement says. Have humans label "
        "those slices, or exclude them and say so, before the comparison is "
        "used to pick anything."
    )
    assert "'z'" not in f.detail and "'v'" not in f.detail


def _unsorted_judge():
    """By hand. Two slices below an overall interval of 0.8 to 0.9, with
    the higher one first in the table."""
    table = pd.DataFrame({
        "slice": ["mid", "low", "easy"], "n_items": [40, 40, 400],
        "agreement": [0.3, 0.1, 0.95], "ci_low": [0.1, -0.1, 0.9],
        "ci_high": [0.5, 0.3, 0.99], "accuracy": [0.65, 0.55, 0.97],
        "note": ["", "", ""],
    })
    return JudgeValidation(
        agreement=0.85, ci_low=0.8, ci_high=0.9, accuracy=0.9, n_items=480,
        n_dropped=0, level="nominal", by_slice=table, n_boot=1000,
        n_boot_usable=1000,
    )


def test_failing_slices_are_named_by_figure_whatever_the_table_order():
    from evalaudit.audit import _slice_finding

    f = _slice_finding(_unsorted_judge(), 0.667)
    assert (f.severity, f.title) == (
        "critical", "The judge comes apart on 2 slices of the data"
    )
    assert "and slices 'low' and 'mid' do not clear that line." in f.detail
    assert "Slice 'mid' agrees at 0.300 on 40 items" in f.detail
    assert f.detail.endswith(
        "Any ranking that leans on slices 'low' and 'mid' is unsupported, "
        "whatever the headline agreement says. Have humans label those "
        "slices, or exclude them and say so, before the comparison is used "
        "to pick anything."
    )


def test_a_pass_beside_several_slices_rests_on_the_lowest_start():
    """Slices 'A' and 'B' both clear a line of 0.6. Only 'B' starts below
    0.667, and 'A' has the lower figure, so the pass read only 'A' and
    the summary did not say it rests on a line below the floor."""
    data = _judge_parts(_flipped("A", 800, 90), _flipped("B", 64, 6),
                        _flipped("rest", 8000, 0))
    r = audit(judge=data, config={"seed": 0, "judge_threshold": 0.6})
    f = _one(r, "judge")
    t = f.result.by_slice.set_index("slice")
    a, b = t.loc["A"], t.loc["B"]
    assert _counted_by_hand(f.result) == ["A", "B"]
    assert 0.6 < b["ci_low"] < 0.667 < a["ci_low"]
    assert (f.severity, f.title) == ("info", JUDGE_CLEARS_SET_TITLE)
    assert (
        f"Slices 'A' and 'B' trail the rest of the data, and each one's own "
        f"interval starts above that line too. The lowest start is "
        f"{_fmt(b['ci_low'])}, on slice 'B'."
    ) in f.detail
    assert (
        "This clears the 0.600 line this report set and not the conventional "
        "0.667 floor."
    ) in f.detail
    assert "Nothing to do here" not in f.detail
    assert "with items from slices 'A' and 'B' in it" in f.detail
    assert r.summary().count(JUDGE_ONLY_AGAINST.format(line="0.600")) == 1


def test_a_pass_beside_several_slices_takes_its_title_from_the_lowest_start():
    """'A' starts above 0.800 and 'B' between 0.667 and 0.800, so the pass
    is titled as clearing the floor for tentative conclusions."""
    data = _judge_parts(_flipped("A", 1000, 70), _flipped("B", 120, 8),
                        _flipped("rest", 6000, 0))
    r = audit(judge=data, config={"seed": 0})
    f = _one(r, "judge")
    t = f.result.by_slice.set_index("slice")
    assert _counted_by_hand(f.result) == ["A", "B"]
    assert 0.667 < t.loc["B", "ci_low"] < 0.8 < t.loc["A", "ci_low"]
    assert (f.severity, f.title) == (
        "info",
        "Judge-human agreement clears the floor for tentative conclusions",
    )
    assert "Nothing to do here." in f.detail
    assert "passes only against" not in r.summary()


@pytest.mark.parametrize("given, check, reason", [
    ({"slices": ["s1", "s2"] * 50}, "judge",
     "The judge mapping has slices and no human or judge labels. Pass human "
     "and judge label sequences for the same items beside the slices to run "
     "this check."),
    ({"human_preferences": [0, 1] * 50}, "length",
     "The judge mapping has human_preferences and no preferences or lengths. "
     "Pass the judge's preferences and lengths for the same pairs beside "
     "human_preferences to run this check."),
], ids=["slices", "human_preferences"])
def test_judge_data_without_its_partner_names_the_key(given, check, reason):
    """The check lacked the data it needs, so it still counts as one that
    had no data, the way a half of human and judge does."""
    r = audit(judge=given, config={"seed": 0})
    skipped = [s for s in r.not_run if s.check == check][0]
    assert skipped.reason == reason
    assert skipped.had_data is False


def test_slices_beside_length_data_are_named(length_clean):
    r = audit(judge={**length_clean, "slices": ["s1", "s2"] * 150},
              config={"seed": 0})
    assert _reason(r, "judge").startswith(
        "The judge mapping has slices and no human or judge labels."
    )
    assert _one(r, "length").check == "length"


def test_human_preferences_beside_judge_labels_are_named(judge_good):
    r = audit(judge={**judge_good, "human_preferences": [0, 1] * 100},
              config={"seed": 0})
    assert _reason(r, "length").startswith(
        "The judge mapping has human_preferences and no preferences or "
        "lengths."
    )
    assert _one(r, "judge").check == "judge"


def test_a_partner_key_set_to_none_is_not_named():
    r = audit(judge={"slices": None, "human_preferences": None},
              config={"seed": 0})
    assert _reason(r, "judge").startswith("No judge labels supplied.")
    assert _reason(r, "length").startswith(
        "No judge preferences and lengths supplied."
    )


@pytest.mark.parametrize("given, check, start", [
    ({"human": [0, 1] * 50, "slices": ["s1", "s2"] * 50}, "judge",
     "The judge mapping has human labels and no judge labels."),
    ({"judge": [0, 1] * 50, "slices": ["s1", "s2"] * 50}, "judge",
     "The judge mapping has judge labels and no human labels."),
    ({"preferences": [0, 1] * 50, "human_preferences": [0, 1] * 50},
     "length", "The judge mapping has preferences and no lengths."),
], ids=["human", "judge", "preferences"])
def test_a_half_beside_its_partner_key_still_names_the_missing_half(
        given, check, start):
    r = audit(judge=given, config={"seed": 0})
    assert _reason(r, check).startswith(start)


def test_three_failing_slices_are_all_named_and_a_fixed_one_says_why():
    """By hand. Slice 'b' is read as fixed below the overall interval, so
    it has no interval and cannot clear the line."""
    from evalaudit._types import _NOTE_SLICE_IDENTICAL
    from evalaudit.audit import _slice_finding

    table = pd.DataFrame({
        "slice": ["a", "b", "c", "easy"], "n_items": [40, 40, 40, 400],
        "agreement": [0.1, 0.2, 0.3, 0.95],
        "ci_low": [-0.1, math.nan, 0.1, 0.9],
        "ci_high": [0.3, math.nan, 0.5, 0.99],
        "accuracy": [0.55, 0.6, 0.65, 0.97],
        "note": ["", _NOTE_SLICE_IDENTICAL, "", ""],
    })
    result = JudgeValidation(
        agreement=0.85, ci_low=0.8, ci_high=0.9, accuracy=0.9, n_items=520,
        n_dropped=0, level="nominal", by_slice=table, n_boot=1000,
        n_boot_usable=1000,
    )
    f = _slice_finding(result, 0.667)
    assert (f.severity, f.title) == (
        "critical", "The judge comes apart on 3 slices of the data"
    )
    assert "and slices 'a', 'b' and 'c' do not clear that line." in f.detail
    assert (
        " Slice 'b' agrees at 0.200 on 40 items, below the overall interval. "
        "Every item in it carries the same two labels, so no resample can "
        "move that figure and it has no interval. Slice 'c' agrees at 0.300 "
        "on 40 items, below the overall interval, and its own interval runs "
        "from 0.100 to 0.500."
    ) in f.detail
    assert "Any ranking that leans on slices 'a', 'b' and 'c' is" in f.detail


def test_a_thin_slice_beside_a_counted_pass_is_not_read_as_its_low():
    """Slice 'A' clears a line of 0.6 from above 0.667. A thin slice of 20
    items also sits below the overall interval, so the finding is the
    warning on a thin slice. That slice is provisional and its interval is
    not one the pass rests on, so the summary does not say the pass rests
    on a line below the floor."""
    data = _judge_parts(_flipped("A", 600, 60), _flipped("thin", 20, 5),
                        _flipped("rest", 6000, 0))
    r = audit(judge=data, config={"seed": 0, "judge_threshold": 0.6})
    f = _one(r, "judge")
    t = f.result.by_slice.set_index("slice")
    assert _counted_by_hand(f.result) == ["A"]
    assert t.loc["thin", "ci_high"] < f.result.ci_low
    assert t.loc["thin", "ci_low"] < 0.6 < 0.667 < t.loc["A", "ci_low"]
    # Changed in 0.7.0. This read as an info pass with nothing to do, which
    # hid the thin slice only because 'A' was counted.
    assert (f.severity, f.title) == ("warning", SLICE_PROVISIONAL)
    assert "Nothing to do here" not in f.detail
    assert "passes only against" not in r.summary()


# ==========================================================================
# 0.7.0. A slice of fewer than 30 items below the overall interval is in the
# judge finding whatever the larger slices do. Before, one larger slice that
# sat below as well took it out. When that slice cleared the line the audit
# read as a clean pass, where 0.6.0 gave a critical finding.
# ==========================================================================

SEVERAL_THIN = "The judge may come apart on {} thin slices of the data"


def _thin_by_hand(result):
    """The slices of fewer than 30 items below the overall interval, lowest
    figure first, read from by_slice directly."""
    t = result.by_slice
    top = t["ci_high"].where(t["ci_high"].notna(), t["agreement"])
    thin = t[(t["n_items"] < 30) & (top < result.ci_low)]
    return list(thin.sort_values("agreement", kind="stable")["slice"])


def _label_more(*names):
    """The request the finding ends on for thin slices, by hand."""
    quoted = [repr(name) for name in names[:3]]
    if len(names) == 1:
        return (
            f"Have humans label more items from slice {quoted[0]} before any "
            f"ranking leans on it."
        )
    last = f"{len(names) - 3} more" if len(names) > 3 else quoted.pop()
    return (
        f"Have humans label more items from slices {', '.join(quoted)} and "
        f"{last} before any ranking leans on them."
    )


@pytest.mark.parametrize("a_wrong", [0, 20, 40, 60])
def test_a_larger_slice_that_clears_the_line_never_hides_a_thin_one(a_wrong):
    """With 'A' as good as the rest, the thin slice 'T' gave a warning.
    Making 'A' worse took 'T' out of the finding and left a clean pass."""
    data = _judge_parts(_flipped("A", 600, a_wrong), _flipped("T", 20, 5),
                        _flipped("rest", 6000, 0))
    r = audit(judge=data, config={"seed": 0, "judge_threshold": 0.7})
    f = _one(r, "judge")
    t = f.result.by_slice.set_index("slice")
    counted = _counted_by_hand(f.result)
    assert counted == (["A"] if a_wrong else [])
    assert _thin_by_hand(f.result) == ["T"]
    assert t.loc["T", "ci_low"] < 0.7
    assert (f.severity, f.answered, f.title) == (
        "warning", True, SLICE_PROVISIONAL
    )
    assert f.detail.startswith(
        "The interval on the judge's agreement with the humans sits wholly "
        "above the 0.700 this report is holding it to, and a thin slice of "
        "the data sits wholly below that interval. "
    )
    assert f.detail.endswith(
        " This finding is provisional, since it rests on a slice that thin. "
        + _label_more("T")
    )
    assert "Nothing to do here" not in f.detail
    if counted:
        assert (
            f"Slice 'T' agrees at {_fmt(t.loc['T', 'agreement'])} on 20 "
            f"items, below the overall interval, and its own interval runs "
            f"from {_fmt(t.loc['T', 'ci_low'])} to "
            f"{_fmt(t.loc['T', 'ci_high'])}."
        ) in f.detail
        assert (
            f"Slice 'A' trails the rest of the data, and its own interval "
            f"starts at {_fmt(t.loc['A', 'ci_low'])}, above that line too."
        ) in f.detail
    assert r.summary().startswith("No critical findings. 1 warning")


def test_a_critical_slice_never_hides_a_thin_one():
    """Slice 'B' crosses the line on 50 items and the finding is critical.
    Slice 'T' has a higher figure on 20 items and nothing named it."""
    data = _judge_parts(_flipped("B", 50, 20), _flipped("T", 20, 4),
                        _flipped("rest", 6000, 0))
    f = _one(audit(judge=data, config={"seed": 0, "judge_threshold": 0.7}),
             "judge")
    t = f.result.by_slice.set_index("slice")
    assert _counted_by_hand(f.result) == ["B"]
    assert _thin_by_hand(f.result) == ["T"]
    assert t.loc["B", "agreement"] < t.loc["T", "agreement"]
    assert (f.severity, f.title) == ("critical", SLICE_CRITICAL)
    assert "Any ranking that leans on slice 'B' is unsupported" in f.detail
    assert (
        f"Slice 'T' agrees at {_fmt(t.loc['T', 'agreement'])} on 20 items, "
        f"below the overall interval, and its own interval runs from "
        f"{_fmt(t.loc['T', 'ci_low'])} to {_fmt(t.loc['T', 'ci_high'])}."
    ) in f.detail
    assert f.detail.endswith(
        " Slice 'T' holds fewer than 30 items, so what this finding says of "
        "it is provisional. " + _label_more("T")
    )


def test_a_thin_slice_below_a_judge_that_falls_short_gets_the_same_request():
    data = _judge_parts(
        ("most", 400, 0.75), ("tiny", ["fail"] * 12, ["pass"] * 12)
    )
    f = _one(audit(judge=data, config={"seed": 0}), "judge")
    assert _thin_by_hand(f.result) == ["tiny"]
    assert (f.severity, f.title) == ("warning", JUDGE_BELOW_TITLE)
    assert f.detail.endswith(" " + _label_more("tiny"))


@pytest.mark.parametrize("counted", [False, True], ids=["alone", "beside-A"])
@pytest.mark.parametrize("count", [2, 3, 5])
def test_several_thin_slices_are_named_lowest_first_and_counted(count,
                                                                counted):
    """Up to three are named and the rest are counted, as with the slices
    of 30 items or more, and the title gives the count."""
    wrong = {"p": 8, "q": 5, "r": 7, "s": 4, "u": 6}
    names = list(wrong)[:count]
    data = _judge_parts(
        *[_flipped(name, 20, wrong[name]) for name in names],
        _flipped("A", 600, 40 if counted else 0), _flipped("rest", 6000, 0),
    )
    r = audit(judge=data, config={"seed": 0, "judge_threshold": 0.7})
    f = _one(r, "judge")
    order = sorted(names, key=lambda name: -wrong[name])
    assert _thin_by_hand(f.result) == order
    assert _counted_by_hand(f.result) == (["A"] if counted else [])
    assert (f.severity, f.title) == ("warning", SEVERAL_THIN.format(count))
    assert (
        f"and {count} thin slices of the data sit wholly below that interval."
    ) in f.detail
    assert f.detail.endswith(
        " This finding is provisional, since it rests on slices that thin. "
        + _label_more(*order)
    )
    for name in order[:3]:
        assert f"lice {name!r} agrees at" in f.detail
    for name in order[3:]:
        assert repr(name) not in f.detail


def _built_slices(*rows):
    """By hand. An overall interval of 0.9 to 0.95 and slices given as
    (name, items, figure, low, high). A low of None is a slice read as
    fixed, which has no interval."""
    from evalaudit._types import _NOTE_SLICE_IDENTICAL

    table = pd.DataFrame({
        "slice": [row[0] for row in rows],
        "n_items": [row[1] for row in rows],
        "agreement": [row[2] for row in rows],
        "ci_low": [math.nan if row[3] is None else row[3] for row in rows],
        "ci_high": [math.nan if row[3] is None else row[4] for row in rows],
        "accuracy": [0.9] * len(rows),
        "note": ["" if row[3] is not None else _NOTE_SLICE_IDENTICAL
                 for row in rows],
    })
    return JudgeValidation(
        agreement=0.93, ci_low=0.9, ci_high=0.95, accuracy=0.96,
        n_items=int(table["n_items"].sum()), n_dropped=0, level="nominal",
        by_slice=table, n_boot=1000, n_boot_usable=1000,
    )


def _finding_on(monkeypatch, result, threshold=0.7, **overall):
    """The judge finding audit gives on a result built by hand."""
    module = importlib.import_module("evalaudit.audit")
    result = dataclasses.replace(result, **overall)
    monkeypatch.setattr(
        module, "judge_validation", lambda *args, **kwargs: result
    )
    return module._judge_finding(
        {"human": [0, 1], "judge": [0, 1]},
        AuditConfig(judge_threshold=threshold),
    )


LARGE_ROWS = {
    "not below": ("A", 600, 0.92, 0.88, 0.96),
    "clears": ("A", 600, 0.80, 0.75, 0.85),
    "clears, lowest": ("A", 600, 0.74, 0.72, 0.76),
    "crosses": ("A", 60, 0.70, 0.55, 0.85),
    "falls short": ("A", 60, 0.10, -0.1, 0.30),
    "fixed": ("A", 60, -0.9, None, None),
}


@pytest.mark.parametrize("overall", [
    {}, {"agreement": 0.65, "ci_low": 0.62, "ci_high": 0.69},
    {"agreement": 0.68, "ci_low": 0.62, "ci_high": 0.75},
    {"agreement": 0.65, "ci_low": 0.65, "ci_high": 0.65},
    {"agreement": 0.9, "ci_low": 0.9, "ci_high": 0.9},
], ids=["clears", "below", "runs-both-sides", "no-width-below",
        "no-width-above"])
@pytest.mark.parametrize("large", LARGE_ROWS.values(), ids=list(LARGE_ROWS))
def test_what_is_said_of_a_thin_slice_never_depends_on_a_larger_one(
        monkeypatch, large, overall):
    """The request for more labels is the same whether slice 'A' is above
    the bound, clears the line, crosses it, falls short or is fixed, and
    wherever the whole eval sits against the line."""
    built = _built_slices(
        ("T", 20, 0.4, 0.2, 0.6), ("U", 12, -0.8, None, None), large,
        ("rest", 5000, 0.99, 0.97, 1.0),
    )
    f = _finding_on(monkeypatch, built, **overall)
    assert _thin_by_hand(f.result) == ["U", "T"]
    assert f.severity in ("warning", "critical")
    assert f.detail.endswith(" " + _label_more("U", "T"))
    if overall.get("ci_low") != 0.9:
        # No data gives an interval with no width above every slice, and
        # that finding gives no figure for a slice.
        assert "Slice 'U' agrees at -0.800 on 12 items" in f.detail


def test_the_order_of_the_slices_changes_nothing_the_finding_says(
        monkeypatch):
    """Two thin and two larger slices and the rest, in all 120 orders."""
    rows = [
        ("T", 20, 0.4, 0.2, 0.6), ("U", 12, 0.5, 0.3, 0.7),
        ("A", 600, 0.80, 0.75, 0.85), ("B", 60, 0.76, 0.72, 0.8),
        ("rest", 5000, 0.99, 0.97, 1.0),
    ]
    for third, severity in ((rows[3], "warning"),
                            (("B", 60, 0.76, 0.6, 0.8), "critical")):
        rows[3] = third
        said = {
            (f.severity, f.title, f.detail)
            for order in itertools.permutations(rows)
            for f in [_finding_on(monkeypatch, _built_slices(*order))]
        }
        assert len(said) == 1
        ((found, _, detail),) = said
        assert found == severity
        assert detail.endswith(" " + _label_more("T", "U"))


def test_a_larger_slice_is_called_the_lowest_only_when_it_is(monkeypatch):
    """Slice 'A' clears the line and is the one worst_slice names, since it
    holds 30 items. Slice 'T' has a lower figure on 20, so the finding does
    not say that 'A' has the lowest."""
    large = [("A", 600, 0.74, 0.72, 0.76), ("B", 60, 0.75, 0.6, 0.85),
             ("rest", 5000, 0.99, 0.97, 1.0)]
    f = _finding_on(monkeypatch, _built_slices(*large))
    assert (
        "Slice 'A' has the lowest figure, and its own interval starts at "
        "0.720, above the line."
    ) in f.detail
    f = _finding_on(
        monkeypatch, _built_slices(("T", 20, 0.4, 0.2, 0.6), *large)
    )
    assert (f.severity, f.title) == ("critical", SLICE_CRITICAL)
    assert "has the lowest figure" not in f.detail
    assert (
        "Slice 'A' sits below the overall interval too, and its own interval "
        "starts at 0.720, above the line."
    ) in f.detail


def test_a_fixed_thin_slice_beside_a_larger_one_says_why(monkeypatch):
    f = _finding_on(monkeypatch, _built_slices(
        ("U", 12, 0.5, None, None), ("A", 600, 0.80, 0.75, 0.85),
        ("rest", 5000, 0.99, 0.97, 1.0),
    ))
    assert (f.severity, f.title) == ("warning", SLICE_PROVISIONAL)
    assert (
        "Slice 'U' agrees at 0.500 on 12 items, below the overall interval. "
        "Every item in it carries the same two labels, so no resample can "
        "move that figure and it has no interval."
    ) in f.detail


def test_the_module_summary_counts_a_thin_slice_above_the_one_it_names():
    """The summary passed over a thin slice with a lower figure in words,
    and said nothing of one with a higher figure that sits below too."""
    large = [("A", 60, 0.3, 0.1, 0.5), ("rest", 5000, 0.99, 0.97, 1.0)]
    one = _built_slices(*large, ("T", 20, 0.4, 0.2, 0.6))
    assert (
        " Slice 'T' sits below that bound as well on 20 items, fewer than the "
        "30 a slice needs before it is named."
    ) in one.summary()
    two = _built_slices(*large, ("T", 20, 0.4, 0.2, 0.6),
                        ("U", 12, 0.5, 0.3, 0.7))
    assert (
        " 2 slices of fewer than 30 items sit below that bound as well."
    ) in two.summary()
    lower = _built_slices(*large, ("T", 20, 0.2, 0.0, 0.4),
                          ("U", 12, 0.5, 0.3, 0.7))
    assert (
        " Slice 'U' sits below that bound as well on 12 items, fewer than the "
        "30 a slice needs before it is named. Slice 'T' has a lower figure, "
        "0.200 on 20 items, and was passed over because it holds fewer than "
        "30 items."
    ) in lower.summary()
    above = _built_slices(*large, ("T", 20, 0.95, 0.8, 1.0))
    assert "'T'" not in above.summary()


def test_several_thin_slices_on_a_low_line_are_named_in_the_summary():
    """The report summary reads the finding as a pass on the line it set,
    as it does with one thin slice."""
    data = _judge_parts(("a", 200, 0.9), ("b", 200, 0.9),
                        ("thin", 20, 0.25), ("thinner", 20, 0.2))
    r = audit(judge=data, config={"seed": 0, "judge_threshold": 0.5})
    f = _one(r, "judge")
    assert 0.5 < f.result.ci_low < 0.667
    assert (f.severity, f.title) == ("warning", SEVERAL_THIN.format(2))
    assert r.summary().count(JUDGE_ONLY_AGAINST.format(line="0.500")) == 1


# ==========================================================================
# 0.7.0. The borderline finding names the test that disagreed. A winner on
# 0/1 scores is held to the method's own test and to an exact test, and the
# finding used to name one of them whichever had parted from the interval.
# ==========================================================================

OWN_TESTS = {
    (True, "mcnemar"): ("McNemar's test", "McNemar's test"),
    (True, "bootstrap"): (
        "the bootstrap p-value read from the same resamples",
        "The bootstrap test on the same resamples",
    ),
    (True, "wilcoxon"): ("the signed-rank test", "The signed-rank test"),
    (False, "score"): (
        "the pooled two-proportion z test", "The pooled two-proportion z test"
    ),
    (False, "bootstrap"): (
        "the bootstrap p-value read from the same resamples",
        "The bootstrap test on the same resamples",
    ),
    (False, "t"): ("Welch's t test", "Welch's t test"),
}
EXACT_TESTS = {
    (True, "bootstrap"): "McNemar's exact test",
    (False, "score"): "Fisher's exact test",
    (False, "bootstrap"): "Fisher's exact test",
}


def _borderline_detail(design, p_value, exact, binary, low=0.01):
    paired, method = design
    comparison = ComparisonResult(
        difference=0.2, ci_low=low, ci_high=0.39, p_value=p_value, n=60,
        method=method, binary=binary, paired=paired, exact_p_value=exact,
    )
    f = _compare_finding(comparison, dict.fromkeys(["new", "old"]),
                         AuditConfig(paired=paired))
    assert (f.severity, f.title) == ("critical", BORDERLINE_TITLE)
    return f.detail


@pytest.mark.parametrize("low, p_value", [(0.01, 0.06), (-0.01, 0.04)],
                         ids=["interval-alone", "test-alone"])
@pytest.mark.parametrize("exact", [None, 0.01, 0.2])
@pytest.mark.parametrize("design", OWN_TESTS, ids=str)
def test_a_borderline_finding_names_the_methods_own_test(design, exact, low,
                                                         p_value):
    """The method's own test and its interval part, so that is the test
    named, whatever the exact test beside them says."""
    lead, summary = OWN_TESTS[design]
    detail = _borderline_detail(
        design, p_value, exact, design in EXACT_TESTS, low
    )
    assert f" and its test is {lead}, two procedures" in detail
    assert f" {summary} gives p=" in detail
    assert "exact test" not in detail


@pytest.mark.parametrize("design", EXACT_TESTS, ids=str)
def test_a_borderline_finding_names_the_exact_test_that_disagreed(design):
    """The interval and the method's own test both name a winner, and the
    exact test on the same scores does not reject."""
    detail = _borderline_detail(design, 0.03, 0.2, True)
    assert f" and its test is {EXACT_TESTS[design]}, two procedures" in detail
    assert f" {EXACT_TESTS[design]} gives p=0.2000" in detail
    assert OWN_TESTS[design][0] not in detail


def test_the_borderline_lead_and_summary_name_one_test_on_real_scores():
    """The same rule on results the compare functions give."""
    from evalaudit import compare_independent, compare_paired

    for comparison, test in (
        (compare_independent([1] * 4, [1, 0, 0, 0], method="bootstrap",
                             seed=0), "Fisher's exact test"),
        (compare_independent([1, 1, 0, 0], [0] * 12), "Fisher's exact test"),
        (compare_paired([1] * 6 + [0], [0] * 6 + [1], method="bootstrap",
                        seed=0), "McNemar's exact test"),
    ):
        f = _compare_finding(comparison, dict.fromkeys(["new", "old"]),
                             AuditConfig(paired=comparison.paired))
        assert f.title == BORDERLINE_TITLE
        assert f" and its test is {test}, two procedures" in f.detail
        assert f" {test} gives p=" in f.detail


# ==========================================================================
# 0.7.0. None for a judge key is the same as leaving the key out.
# ==========================================================================

_JUDGE_PARTS = {
    "human": [0, 1, 0, 1, 1, 0] * 10,
    "judge": [0, 1, 0, 1, 1, 1] * 10,
    "slices": ["s1", "s2"] * 30,
    "preferences": [0, 1, 1, 0, 1, 0] * 10,
    "lengths": [(100 + 7 * i % 90, 90 + 5 * i % 70) for i in range(60)],
    "human_preferences": [0, 1, 0, 0, 1, 1] * 10,
}


def _said(judge):
    r = audit(judge=judge, config={"seed": 0})
    return (
        [(f.check, f.severity, f.title, f.detail) for f in r.findings],
        r.not_run, r.summary(),
    )


@pytest.mark.parametrize("given", [
    given for size in range(1, 6)
    for given in itertools.combinations(_JUDGE_PARTS, size)
], ids="+".join)
def test_a_judge_key_set_to_none_reads_as_not_given(given):
    """Every mix of the six keys, with the rest left out and set to None.
    A key set to None used to count as given for some keys, so the reason
    said the mapping had human labels where it had none."""
    left_out = {key: _JUDGE_PARTS[key] for key in given}
    as_none = {key: left_out.get(key) for key in _JUDGE_PARTS}
    assert _said(as_none) == _said(left_out)


@pytest.mark.parametrize("key", _JUDGE_PARTS)
def test_a_lone_judge_key_set_to_none_names_no_data(key):
    """A mapping of nothing but None has no data for either check. It still
    gives the report 0.6.0 gave for slices set to None."""
    r = audit(judge={key: None}, config={"seed": 0})
    assert r.findings == ()
    assert _reason(r, "judge").startswith("No judge labels supplied.")
    assert _reason(r, "length").startswith(
        "No judge preferences and lengths supplied."
    )
    assert not any(s.had_data for s in r.not_run)


@pytest.mark.parametrize("given, missing", [
    ({"human": [0, 1] * 5, "judge": None},
     "The judge mapping has human labels and no judge labels."),
    ({"human": None, "judge": [0, 1] * 5},
     "The judge mapping has judge labels and no human labels."),
    ({"preferences": [0, 1] * 5, "lengths": None},
     "The judge mapping has preferences and no lengths."),
    ({"preferences": None, "lengths": [(1, 2)] * 10},
     "The judge mapping has lengths and no preferences."),
], ids=["judge", "human", "lengths", "preferences"])
def test_a_half_whose_partner_is_none_names_the_missing_half(given, missing):
    r = audit(judge=given, config={"seed": 0})
    check = "judge" if "human" in given else "length"
    (skipped,) = [s for s in r.not_run if s.check == check]
    assert skipped.reason.startswith(missing)
    assert skipped.had_data is False
    assert not r.findings


def test_an_empty_judge_mapping_is_still_refused():
    with pytest.raises(ValueError, match="audit needs at least one of"):
        audit(judge={})


# ==========================================================================
# 0.7.0. A slice with a figure below the overall interval and no interval of
# its own stays in the judge finding whichever other slices sit below. Before,
# one that did took it out, or left it as part of a count with no name.
# ==========================================================================

def _missed_fails(name="U"):
    """40 items. The humans failed 2 and the judge passed all 40, so the
    figure is -0.013 and too many resamples hold no fail for an interval."""
    return name, [0] * 2 + [1] * 38, [1] * 40


UNPLACED_U = (
    " Slice 'U' agrees at -0.013 on 40 items and has no interval to place it "
    "with."
)


@pytest.mark.parametrize("beside, severity, said", [
    ([], "info", UNPLACED_U),
    ([("A", 60, 40)], "critical", UNPLACED_U),
    ([("T", 20, 16)], "warning", UNPLACED_U),
    ([("A", 60, 40), ("T", 20, 16)], "critical", UNPLACED_U),
    # Slice 'C' clears the line and has a higher figure than 'U'.
    ([("C", 600, 60)], "info",
     " Slice 'U' has a lower figure, -0.013 on 40 items, and was passed over "
     "because it has no interval."),
    # The module summary counts 'U' with 'T' here, so the lead names it.
    ([("C", 600, 60), ("T", 20, 16)], "warning",
     " Slice 'U' has a figure below the overall interval, -0.013 on 40 "
     "items, and no interval of its own."),
], ids=["alone", "beside-A", "beside-T", "beside-A-and-T", "beside-C",
        "beside-C-and-T"])
def test_a_slice_with_no_interval_never_drops_out_of_the_finding(
        beside, severity, said):
    data = _judge_parts(_missed_fails(), *[_flipped(*part) for part in beside],
                        _flipped("rest", 3000, 0))
    f = _one(audit(judge=data, config={"seed": 0, "judge_threshold": 0.7}),
             "judge")
    u = f.result.by_slice.set_index("slice").loc["U"]
    assert _fmt(u["agreement"]) == "-0.013" and math.isnan(u["ci_high"])
    assert f.severity == severity
    assert f.detail.count(said) == 1
    assert f.detail.count("Slice 'U'") == 1


@pytest.mark.parametrize("large", [None, ("A", 60, 40), ("C", 600, 60)],
                         ids=["alone", "beside-A", "beside-C"])
@pytest.mark.parametrize("count", [2, 3, 5])
def test_several_slices_with_no_interval_are_named_lowest_first(count, large):
    """The module summary only counts them, and the report holds no table of
    slices, so the lead names up to three."""
    # Two missed fails in n items give a figure of -1 / (2n - 2), which is
    # lower for a smaller slice.
    sizes = {"p": 80, "q": 60, "r": 100, "s": 50, "u": 120}
    names = list(sizes)[:count]
    data = _judge_parts(
        *[(name, [0] * 2 + [1] * (sizes[name] - 2), [1] * sizes[name])
          for name in names],
        *([_flipped(*large)] if large else []), _flipped("rest", 3000, 0),
    )
    f = _one(audit(judge=data, config={"seed": 0, "judge_threshold": 0.7}),
             "judge")
    t = f.result.by_slice.set_index("slice")
    order = sorted(names, key=sizes.get)
    figures = [t.loc[name, "agreement"] for name in order]
    assert figures == pytest.approx([-1 / (2 * sizes[n] - 2) for n in order])
    assert all(math.isnan(t.loc[name, "ci_high"]) for name in order)
    quoted = [repr(name) for name in order[:3]]
    last = f"{count - 3} more" if count > 3 else quoted.pop()
    assert f.severity == (
        "critical" if large and large[0] == "A" else "info"
    )
    lead = f.detail.split("Judge and human agree")[0]
    assert (
        f" Slices {', '.join(quoted)} and {last} have figures below the "
        f"overall interval and no interval of their own. The lowest is "
        f"{_fmt(figures[0])}, on slice {order[0]!r}."
    ) in lead
    for name in order[3:]:
        assert f"{name!r}" not in f.detail


def test_slices_with_no_interval_are_named_wherever_the_whole_eval_sits(
        monkeypatch):
    """By hand. The same sentence beside a pass, a warning on the line and a
    critical finding."""
    def built(*extra):
        r = _built_slices(
            ("V", 40, 0.3, None, None), ("W", 25, 0.2, None, None), *extra,
            ("rest", 5000, 0.99, 0.97, 1.0),
        )
        return dataclasses.replace(r, by_slice=r.by_slice.assign(note=""))

    said = (
        " Slices 'W' and 'V' have figures below the overall interval and no "
        "interval of their own. The lowest is 0.200, on slice 'W'."
    )
    for threshold, severity in ((0.7, "info"), (0.92, "warning"),
                                (0.99, "warning")):
        f = _finding_on(monkeypatch, built(), threshold)
        assert (f.severity, f.detail.count(said)) == (severity, 1), threshold
    for row, severity in ((("A", 60, 0.1, -0.1, 0.3), "critical"),
                          (("A", 600, 0.80, 0.75, 0.85), "info"),
                          (("T", 20, 0.1, -0.1, 0.3), "warning")):
        f = _finding_on(monkeypatch, built(row))
        assert (f.severity, f.detail.count(said)) == (severity, 1), row
    # A figure a hair under the overall lower bound of 0.9 never prints as it.
    near = built()
    near = dataclasses.replace(near, by_slice=near.by_slice.assign(
        agreement=[0.89997, 0.89996, 0.99]
    ))
    assert (
        "The lowest is 0.89996, on slice 'W'."
    ) in _finding_on(monkeypatch, near).detail


# ==========================================================================
# 0.7.0. A finding that reads a slice against the line gives both ends of
# that slice's interval. The one the module summary describes had only its
# figure and the top of its interval, which could both sit above a line the
# finding said it does not clear.
# ==========================================================================

def _own_interval(result, name):
    row = result.by_slice.set_index("slice").loc[name]
    return (
        f" The interval on slice {name!r} runs from {_fmt(row['ci_low'])} to "
        f"{_fmt(row['ci_high'])}."
    )


@pytest.mark.parametrize("wrong", [8, 40], ids=["crosses", "wholly-below"])
def test_the_critical_finding_gives_the_interval_it_reads(wrong):
    """Slice 'hard' has 60 items. With 8 wrong it agrees at 0.736 with an
    interval up to 0.899, both above 0.667, and starts at 0.537."""
    data = _judge_parts(_flipped("hard", 60, wrong), _flipped("rest", 3000, 0))
    f = _one(audit(judge=data, config={"seed": 0}), "judge")
    hard = f.result.by_slice.set_index("slice").loc["hard"]
    if wrong == 8:
        assert hard["ci_low"] < 0.667 < hard["agreement"] < hard["ci_high"]
    assert (f.severity, f.title) == ("critical", SLICE_CRITICAL)
    lead = f.detail.split("Judge and human agree")[0]
    assert (
        "and slice 'hard' does not clear that line."
        + _own_interval(f.result, "hard")
    ) in lead


def test_the_critical_finding_gives_every_interval_it_reads():
    """The three slices named, the lowest one included."""
    data = _judge_parts(*[_flipped(name, 40, wrong) for name, wrong in
                          FIVE_SHORT], _flipped("rest", 2000, 0))
    f = _one(audit(judge=data, config={"seed": 0, "judge_threshold": 0.7}),
             "judge")
    t = f.result.by_slice.set_index("slice")
    assert _own_interval(f.result, "y") in f.detail
    for name in ("w", "x"):
        assert (
            f"Slice {name!r} agrees at {_fmt(t.loc[name, 'agreement'])} on 40 "
            f"items, below the overall interval, and its own interval runs "
            f"from {_fmt(t.loc[name, 'ci_low'])} to "
            f"{_fmt(t.loc[name, 'ci_high'])}."
        ) in f.detail


@pytest.mark.parametrize("line", [0.3, 0.7])
def test_the_thin_slice_warning_gives_the_interval_of_the_lowest_one(line):
    """Slice 'T' has 29 items and 4 wrong. Its interval of 0.452 to 0.932
    sits wholly above a line of 0.3 and crosses 0.7."""
    data = _judge_parts(_flipped("T", 29, 4), _flipped("rest", 3000, 0))
    f = _one(audit(judge=data, config={"seed": 0, "judge_threshold": line}),
             "judge")
    row = f.result.by_slice.set_index("slice").loc["T"]
    assert 0.3 < row["ci_low"] < 0.7 < row["ci_high"] < f.result.ci_low
    assert (f.severity, f.title) == ("warning", SLICE_PROVISIONAL)
    lead = f.detail.split("Judge and human agree")[0]
    assert _own_interval(f.result, "T") in lead


def test_a_slice_interval_is_not_given_twice(monkeypatch):
    """A slice with no interval has none to give, and one that clears the
    line has its start given already."""
    fixed = _finding_on(monkeypatch, _built_slices(
        ("F", 60, -0.9, None, None), ("rest", 5000, 0.99, 0.97, 1.0),
    ))
    assert fixed.severity == "critical"
    assert "The interval on slice" not in fixed.detail
    clears = _finding_on(monkeypatch, _built_slices(
        ("A", 600, 0.74, 0.72, 0.76), ("B", 60, 0.75, 0.6, 0.85),
        ("rest", 5000, 0.99, 0.97, 1.0),
    ))
    assert clears.severity == "critical"
    assert "The interval on slice" not in clears.detail
    assert "its own interval starts at 0.720" in clears.detail


def test_a_slice_interval_with_no_width_says_why_it_clears_nothing(
        monkeypatch):
    """By hand. Both slices sit above 0.7 with an interval of no width. The
    finding is critical because that measures no sampling error, and it gave
    two figures above the line and no reason."""
    f = _finding_on(monkeypatch, _built_slices(
        ("A", 60, 0.75, 0.75, 0.75), ("B", 60, 0.8, 0.8, 0.8),
        ("rest", 5000, 0.99, 0.97, 1.0),
    ))
    assert (f.severity, f.title) == (
        "critical", "The judge comes apart on 2 slices of the data"
    )
    none = " That interval has no width, so it measures no sampling error."
    assert (
        " The interval on slice 'A' runs from 0.750 to 0.750." + none
        + " Slice 'B' agrees at 0.800 on 60 items, below the overall "
        "interval, and its own interval runs from 0.800 to 0.800." + none
    ) in f.detail


def test_a_slice_interval_never_prints_as_a_bound_it_misses(monkeypatch):
    """The slice tops out a hair under the overall lower bound of 0.9 and
    starts a hair under the line of 0.7."""
    f = _finding_on(monkeypatch, _built_slices(
        ("A", 60, 0.8, 0.69996, 0.89996), ("rest", 5000, 0.99, 0.97, 1.0),
    ))
    assert (
        " The interval on slice 'A' runs from 0.69996 to 0.89996."
    ) in f.detail


# ==========================================================================
# 0.7.0. The note on a line set away from 0.667 says what the title and
# severity rest on. It said they read the interval against the line in the
# warning on a thin slice, which comes from the slice, in a pass that reads
# the exact bound, and where there is no interval at all.
# ==========================================================================

READS_THE_INTERVAL = (
    " The summary that follows reads the interval against the conventional "
    "lines."
)
READS_IT_HERE = (
    " The title and severity here read it against the line this report set."
)


@pytest.mark.parametrize("line", [0.3, 0.5, 0.7, 0.9])
@pytest.mark.parametrize("count", [1, 2])
def test_the_thin_slice_note_says_the_slice_decides(line, count):
    """The judge clears all four lines and the warning is the same at each."""
    data = _judge_parts(*[_flipped(name, 20, 5) for name in "TU"[:count]],
                        _flipped("rest", 3000, 0))
    f = _one(audit(judge=data, config={"seed": 0, "judge_threshold": line}),
             "judge")
    assert f.severity == "warning" and f.result.ci_low > 0.9
    slices = "slice" if count == 1 else "slices"
    assert (
        READS_THE_INTERVAL + f" This finding reads it against the line this "
        f"report set, and takes its title and severity from the thin {slices} "
        f"below it."
    ) in f.detail
    assert READS_IT_HERE not in f.detail


def test_the_thin_slice_warning_says_when_an_end_prints_as_the_line(
        monkeypatch):
    """By hand. The whole eval clears a line of 0.9 at 0.90004, which the
    module summary prints as 0.900."""
    f = _finding_on(monkeypatch, _built_slices(
        ("T", 20, 0.4, 0.2, 0.6), ("rest", 5000, 0.99, 0.97, 1.0),
    ), threshold=0.9, ci_low=0.90004)
    assert (f.severity, f.title) == ("warning", SLICE_PROVISIONAL)
    assert (
        " The lower end of the interval is 0.90004, just above the line. The "
        "summary that follows prints it as 0.900."
    ) in f.detail


def _matching_judge(n=100):
    labels = [i % 2 for i in range(n)]
    return {"human": labels, "judge": list(labels)}


def _matching_ratings(n=100):
    return pd.DataFrame({
        "item_id": [i for i in range(n) for _ in range(2)],
        "rater_id": ["ana", "raj"] * n,
        "rating": [i % 2 for i in range(n) for _ in range(2)],
    })


@pytest.mark.parametrize("check, line", [
    ("judge", 0.5), ("judge", 0.8), ("agreement", 0.5), ("agreement", 0.8),
])
def test_a_pass_on_the_exact_bound_says_the_bound_decides(check, line):
    """100 items that all match. The interval is 1.000 to 1.000, the summary
    places the estimate, and the pass reads the exact bound."""
    given = (
        {"judge": _matching_judge()} if check == "judge"
        else {"ratings": _matching_ratings()}
    )
    f = _one(audit(**given, config={"seed": 0, f"{check}_threshold": line}),
             check)
    assert f.severity == "info" and f.lower_bound > line
    assert "The point estimate sits above 0.800" in f.result.summary()
    assert (
        " The summary that follows reads the point estimate against the "
        "conventional lines. The title and severity here read the exact "
        "bound against the line this report set."
    ) in f.detail
    assert READS_IT_HERE not in f.detail


def test_a_bound_pass_with_no_interval_says_there_is_none():
    """Two fails in 100 matching items leave over a tenth of the resamples
    with one label, so there is no interval and the bound is read."""
    labels = [0] * 2 + [1] * 98
    f = _one(audit(judge={"human": labels, "judge": list(labels)},
                   config={"seed": 0, "judge_threshold": 0.05}), "judge")
    assert not f.result.has_interval
    assert f.severity == "info" and f.lower_bound > 0.05
    assert (
        " The summary that follows has no interval to read against the "
        "conventional lines. The title and severity here read the exact "
        "bound against the line this report set."
    ) in f.detail


@pytest.mark.parametrize("check", ["judge", "agreement"])
def test_a_finding_with_no_interval_does_not_say_one_is_read(
        check, judge_good, ratings_good):
    given = (
        {"judge": judge_good} if check == "judge"
        else {"ratings": ratings_good}
    )
    f = _one(audit(**given, config={
        "seed": 1, "n_boot": 0, f"{check}_threshold": 0.7,
    }), check)
    assert f.severity == "warning" and not f.result.has_interval
    assert (
        " The summary that follows has no interval to read against the "
        "conventional lines. The title and severity here follow the line this "
        "report set."
    ) in f.detail
    assert READS_THE_INTERVAL not in f.detail
    assert READS_IT_HERE not in f.detail


@pytest.mark.parametrize("check", ["judge", "agreement"])
def test_a_fixed_figure_below_the_line_is_what_the_note_names(check):
    """Every item carries the same two labels, so there is no interval and
    both the summary and the finding read alpha itself."""
    given = (
        {"judge": {"human": [0] * 40, "judge": [1] * 40}} if check == "judge"
        else {"ratings": pd.DataFrame({
            "item_id": [i for i in range(40) for _ in range(2)],
            "rater_id": ["ana", "raj"] * 40, "rating": [0, 1] * 40,
        })}
    )
    f = _one(audit(**given, config={"seed": 0, f"{check}_threshold": 0.5}),
             check)
    assert f.severity == "warning" and not f.result.has_interval
    assert "The alpha itself sits below 0.667" in f.result.summary()
    assert (
        " The summary that follows reads alpha itself against the "
        "conventional lines." + READS_IT_HERE
    ) in f.detail


def test_an_interval_with_no_width_below_the_line_is_still_the_one_read(
        monkeypatch):
    """By hand. 0.650 to 0.650 against a line of 0.7. The summary reads that
    interval, and so does the finding."""
    f = _finding_on(
        monkeypatch, _built_slices(("a", 60, 0.9, 0.8, 1.0),
                                   ("b", 60, 0.9, 0.8, 1.0)),
        agreement=0.65, ci_low=0.65, ci_high=0.65,
    )
    assert (f.severity, f.title) == ("warning", JUDGE_BELOW_TITLE)
    assert "The whole interval sits below 0.667" in f.result.summary()
    assert READS_THE_INTERVAL + READS_IT_HERE in f.detail


def test_the_report_docstring_says_what_a_thin_slice_warning_does_below_the_floor():
    """2,000 items with 500 wrong and a line of 0.3. The whole interval sits
    below 0.667. With a thin slice below it the finding is a warning, and the
    summary says the scores do not support firm conclusions."""
    text = " ".join(AuditReport.__doc__.split())
    assert "counts as such a pass" not in text
    assert (
        "The judge warning on thin slices is given only when the judge clears "
        "its line, so the summary names the threshold and the floor there "
        "too. It is still a warning, so with its whole interval below the "
        "floor it does not keep that sentence."
    ) in text
    floor = (
        "The judge's agreement with the humans sits wholly below the "
        "conventional floor of 0.667, so the scores from this judge do not "
        "support firm conclusions."
    )
    for wrong, severity in ((5, "info"), (16, "warning")):
        r = audit(
            judge=_judge_parts(_flipped("rest", 2000, 500),
                               _flipped("T", 20, wrong)),
            config={"seed": 0, "judge_threshold": 0.3},
        )
        f = _one(r, "judge")
        assert f.severity == severity and f.result.ci_high < 0.667
        assert (floor in r.summary()) is (severity == "warning")
        assert UNSUPPORTED_ANYWAY not in r.summary()
        assert JUDGE_ONLY_AGAINST.format(line="0.300") in r.summary()


def test_the_audit_docstring_says_what_a_judge_finding_gives_of_a_slice():
    text = " ".join(audit.__doc__.split())
    assert (
        "The lead gives the interval of that slice, and the figure and "
        "interval of each other slice it names, or the reason it has none."
    ) in text
    assert (
        "A slice whose figure sits below the overall interval and that has "
        "no interval of its own is named too, whatever the other slices do."
    ) in text


# ==========================================================================
# 0.7.0. A judge finding names every kind of slice its module summary only
# counts. A slice with a figure as low as the named one and an interval that
# reaches the overall one was counted and never named, and so was a slice
# that clears the line beside several others below the overall interval.
# ==========================================================================

def _lead(finding):
    return finding.detail.split("Judge and human agree")[0]


def test_slices_passed_over_for_a_wide_interval_are_named_in_the_report():
    """'B' and 'C' hold 30 items with 3 wrong and agree at 0.803, lower than
    'A' on 600 items. Their intervals reach the overall one, so the report
    counted two slices with lower figures and named neither."""
    data = _judge_parts(_flipped("A", 600, 40), _flipped("B", 30, 3),
                        _flipped("C", 30, 3), _flipped("rest", 3000, 0))
    r = audit(judge=data, config={"seed": 0, "judge_threshold": 0.7})
    f = _one(r, "judge")
    t = f.result.by_slice.set_index("slice")
    for name in "BC":
        assert t.loc[name, "agreement"] < t.loc["A", "agreement"]
        assert t.loc[name, "ci_high"] > f.result.ci_low
    assert (f.severity, f.title) == ("info", JUDGE_CLEARS_SET_TITLE)
    assert (
        " 2 slices with figures as low or lower were passed over, because "
        "each has an interval that reaches that bound."
    ) in f.result.summary()
    said = (
        " Slices 'B' and 'C' have figures as low as that of slice 'A' or "
        "lower, and their own intervals reach the overall one. The lowest is "
        f"{_fmt(t.loc['B', 'agreement'])}, on both of them."
    )
    assert said in _lead(f)
    for shown in (r.to_markdown(), r.to_html()):
        assert re.search(r"Slices .{1,8}B.{1,14}C.{1,8} have figures as low",
                         shown)
    # With 'B' alone the module summary gives the name.
    alone = _one(audit(
        judge=_judge_parts(_flipped("A", 600, 40), _flipped("B", 30, 3),
                           _flipped("rest", 3000, 0)),
        config={"seed": 0, "judge_threshold": 0.7}), "judge")
    assert "Slice 'B' has a lower figure" in alone.detail
    assert alone.detail.count("'B'") == 1


WIDE = [("W1", 31, 0.24, -0.5, 0.95), ("W2", 25, 0.21, -0.5, 0.96),
        ("W3", 40, 0.22, -0.4, 0.97), ("W4", 12, 0.23, -0.4, 0.98),
        ("W5", 33, 0.20, -0.4, 0.99)]


@pytest.mark.parametrize("lead, severity", [
    (("A", 60, 0.25, 0.1, 0.4), "critical"),
    (("T", 20, 0.25, 0.1, 0.4), "warning"),
], ids=["large", "thin"])
@pytest.mark.parametrize("count, names, lowest", [
    (2, "'W2' and 'W1'", "0.210, on slice 'W2'"),
    (3, "'W2', 'W3' and 'W1'", "0.210, on slice 'W2'"),
    (5, "'W5', 'W2', 'W3' and 2 more", "0.200, on slice 'W5'"),
])
def test_up_to_three_passed_over_slices_are_named_lowest_first(
        monkeypatch, lead, severity, count, names, lowest):
    f = _finding_on(monkeypatch, _built_slices(
        lead, *WIDE[:count], ("rest", 5000, 0.99, 0.97, 1.0),
    ))
    assert f.severity == severity
    assert (
        f" Slices {names} have figures as low as that of slice {lead[0]!r} "
        f"or lower, and their own intervals reach the overall one. The "
        f"lowest is {lowest}."
    ) in _lead(f)


def test_one_wide_slice_counted_among_others_is_named_with_its_figure(
        monkeypatch):
    """By hand. Three slices are counted as passed over, each for its own
    reason, and each is named."""
    r = _built_slices(
        ("A", 60, 0.25, 0.1, 0.4), ("thin", 9, 0.2, 0.1, 0.3),
        ("wide", 31, 0.22, -0.5, 0.95), ("rare", 40, 0.1, None, None),
        ("rest", 5000, 0.99, 0.97, 1.0),
    )
    r = dataclasses.replace(r, by_slice=r.by_slice.assign(note=""))
    f = _finding_on(monkeypatch, r)
    assert " 3 slices with figures as low or lower were passed over" in f.detail
    lead = _lead(f)
    assert (
        " Slice 'wide' has a figure as low as that of slice 'A' or lower, "
        "0.220 on 31 items, and its own interval reaches the overall one."
    ) in lead
    assert " Slice 'rare' has a figure below the overall interval" in lead
    assert " Slice 'thin' agrees at 0.200 on 9 items" in lead


@pytest.mark.parametrize("clears, said", [
    ([("C", 900, 0.81, 0.77, 0.85)], None),
    ([("C", 900, 0.81, 0.77, 0.85), ("D", 800, 0.83, 0.78, 0.86)],
     " Slices 'C' and 'D' sit below the overall interval too, and their own "
     "intervals start above the line. The lowest start is 0.770, on slice "
     "'C'."),
    ([("C", 900, 0.81, 0.77, 0.85), ("D", 800, 0.83, 0.77, 0.86),
      ("E", 800, 0.84, 0.79, 0.87), ("F", 800, 0.84, 0.79, 0.87)],
     " Slices 'C', 'D', 'E' and 1 more sit below the overall interval too, "
     "and their own intervals start above the line. The lowest start is "
     "0.770, on 2 of them."),
], ids=["named-by-the-summary", "two", "four"])
def test_slices_that_clear_the_line_beside_one_that_does_not_are_named(
        monkeypatch, clears, said):
    """By hand. 'B' crosses the line. The module summary counts the others
    below the overall interval, and the finding named only 'B'."""
    f = _finding_on(monkeypatch, _built_slices(
        ("B", 60, 0.75, 0.6, 0.88), *clears, ("rest", 5000, 0.99, 0.97, 1.0),
    ))
    assert (f.severity, f.title) == ("critical", SLICE_CRITICAL)
    if said is None:
        assert "Slice 'C' sits below that bound too, on 900 items." in f.detail
        assert "'C'" not in _lead(f)
    else:
        assert said in _lead(f)
    assert f.detail.endswith(SLICE_ACTION_ON_A_PASS.format(name="B"))


def test_one_clearing_slice_the_summary_counts_is_named_with_its_start(
        monkeypatch):
    """By hand. 'A' has the lowest figure and clears the line, 'B' crosses
    it, and 'C' clears it with a higher figure than both."""
    f = _finding_on(monkeypatch, _built_slices(
        ("A", 900, 0.74, 0.72, 0.76), ("B", 60, 0.75, 0.6, 0.88),
        ("C", 900, 0.81, 0.77, 0.85), ("rest", 5000, 0.99, 0.97, 1.0),
    ))
    assert "2 other slices of at least 30 items sit below" in f.detail
    assert (
        " Slice 'A' has the lowest figure, and its own interval starts at "
        "0.720, above the line. Slice 'C' sits below the overall interval "
        "too, and its own interval starts at 0.770, above the line."
    ) in _lead(f)


_COUNTS = {
    "passed": r"(\d+) slices with figures as low or lower were passed over",
    "also": r"(\d+) other slices of (?:at least|fewer than) 30 items sit "
            r"below that bound too",
    "thin": r"(\d+) slices of fewer than 30 items sit below that bound as "
            r"well",
    "unplaced": r"(\d+)(?: other)? slices have a figure below",
}


def test_no_judge_finding_counts_a_slice_and_leaves_its_name_out(monkeypatch):
    """1,500 tables built at random, with every kind of row. Each slice a
    count in the module summary covers is named in the finding, or stands
    behind three named ones of its kind with a lower or equal figure and
    their "and N more"."""
    rng = np.random.default_rng(31)
    seen = dict.fromkeys(_COUNTS, 0)
    for case in range(1500):
        rows, notes = [], []
        for i in range(int(rng.integers(3, 12))):
            n = int(rng.choice([5, 12, 29, 30, 60, 600]))
            figure = float(rng.choice([0.2, 0.5, 0.75, 0.8, 0.85, 0.92]))
            low = figure - float(rng.choice([0.02, 0.1, 0.3]))
            high = figure + float(rng.choice([0.02, 0.05, 0.2]))
            kind = rng.choice(["interval", "interval", "fixed", "undefined"])
            if kind != "interval":
                low = high = None
            rows.append((f"s{i}", n, figure, low, high))
            notes.append(kind)
        r = _built_slices(*rows)
        r = dataclasses.replace(r, by_slice=r.by_slice.assign(note=[
            note if kind == "fixed" else ""
            for note, kind in zip(r.by_slice["note"], notes)
        ]))
        f = _finding_on(monkeypatch, r, float(rng.choice([0.5, 0.7, 0.92])))
        text = r.summary()
        t = r.by_slice
        top = t["ci_high"].where(
            t["ci_high"].notna(),
            t["agreement"].where(t["note"] != "", np.inf),
        )
        below, big = top < r.ci_low, t["n_items"] >= 30
        wide = t["ci_high"].notna() & ~below
        bare = t["ci_high"].isna() & (t["note"] == "") & (
            t["agreement"] < r.ci_low
        )
        counted = [k for k, words in _COUNTS.items() if re.search(words, text)]
        for key in counted:
            seen[key] += 1
        if not counted:
            continue
        picked = t[below & big] if (below & big).any() else t[below]
        low = picked["agreement"].min() if len(picked) else -np.inf
        groups = {
            "large below": t[below & big], "thin below": t[below & ~big],
            "no interval": t[bare],
            "wide": t[wide & (t["agreement"] <= low)],
        }
        for kind, group in groups.items():
            names = list(group["slice"])
            missing = [n for n in names if f"{n!r}" not in f.detail]
            if kind == "wide" and "passed" not in counted:
                missing = []
            assert not missing or (
                len(names) - len(missing) >= 3
                and re.search(r" and \d+ more ", f.detail)
            ), (case, kind, names, missing, f.detail)
    assert min(seen.values()) > 40, seen


# ==========================================================================
# 0.7.0. The lead names one slice as the lowest only when no other shares
# that figure. One missed fail always gives a figure of 0, so two slices
# with one each tie.
# ==========================================================================

@pytest.mark.parametrize("sizes, said", [
    ((60, 60), " Slices 'a' and 'b' have figures below the overall interval "
               "and no interval of their own. The lowest is 0.000, on both of "
               "them."),
    ((60, 80, 70), " Slices 'a', 'b' and 'c' have figures below the overall "
                   "interval and no interval of their own. The lowest is "
                   "0.000, on all 3 of them."),
])
def test_a_lowest_figure_several_slices_share_is_put_on_no_single_one(
        sizes, said):
    data = _judge_parts(
        *[(name, [0] + [1] * (n - 1), [1] * n)
          for name, n in zip("abc", sizes)], _flipped("rest", 3000, 0),
    )
    f = _one(audit(judge=data, config={"seed": 0, "judge_threshold": 0.7}),
             "judge")
    figures = f.result.by_slice.set_index("slice")["agreement"]
    assert all(figures[n] == 0 for n in "abc"[:len(sizes)])
    assert said in f.detail
    assert "on slice 'a'" not in f.detail


def test_some_of_several_slices_can_share_the_lowest_figure(monkeypatch):
    """By hand. Two of three slices with no interval tie, and so do two of
    three starts on a pass, one of them a few ulps from the other."""
    r = _built_slices(
        ("U", 40, 0.2, None, None), ("V", 40, 0.2, None, None),
        ("W", 40, 0.3, None, None), ("rest", 5000, 0.99, 0.97, 1.0),
    )
    r = dataclasses.replace(r, by_slice=r.by_slice.assign(note=""))
    assert (
        "no interval of their own. The lowest is 0.200, on 2 of them."
    ) in _finding_on(monkeypatch, r).detail
    f = _finding_on(monkeypatch, _built_slices(
        ("A", 600, 0.80, 0.75, 0.85), ("B", 600, 0.81, 0.78, 0.85),
        ("C", 600, 0.82, float(np.nextafter(0.75, 0)), 0.86),
        ("rest", 5000, 0.99, 0.97, 1.0),
    ))
    assert f.severity == "info"
    assert (
        "each one's own interval starts above that line too. The lowest "
        "start is 0.750, on 2 of them."
    ) in f.detail


# ==========================================================================
# 0.7.0. A finding that says it cannot place a slice asks for more labels
# from it, and a pass beside one does not say there is nothing to do.
# ==========================================================================

KEEP_LABELLING = (
    "Keep labelling a slice of items by hand each round, since a judge that "
    "drifts shows up nowhere else."
)


def test_a_pass_beside_a_slice_with_no_interval_asks_for_labels_from_it():
    """200 items. The humans failed 2 and the judge passed all of them. The
    pass said "has no interval to place it with" and "Nothing to do
    here."."""
    data = _judge_parts(("U", [0] * 2 + [1] * 198, [1] * 200),
                        _flipped("rest", 3000, 0))
    r = audit(judge=data, config={"seed": 0})
    f = _one(r, "judge")
    assert (f.severity, f.title) == ("info", "The judge tracks the humans")
    assert (
        "Slice 'U' agrees at -0.003 on 200 items and has no interval to place "
        "it with."
    ) in f.detail
    assert f.detail.endswith(
        " Have humans label more items from slice 'U' before any ranking "
        "leans on it. " + KEEP_LABELLING
    )
    assert "Nothing to do here" not in r.to_markdown()
    # Without that slice the action is as it was.
    plain = _one(audit(judge=_judge_parts(_flipped("other", 200, 0),
                                          _flipped("rest", 3000, 0)),
                       config={"seed": 0}), "judge")
    assert plain.detail.endswith(" Nothing to do here. " + KEEP_LABELLING)


UNPLACED_ROWS = [("U", 40, 0.2, None, None), ("V", 25, 0.3, None, None)]


@pytest.mark.parametrize("beside, threshold, severity, ending", [
    ([], 0.7, "info",
     " Have humans label more items from slices 'U' and 'V' before any "
     "ranking leans on them. " + KEEP_LABELLING),
    ([("A", 600, 0.80, 0.75, 0.85)], 0.7, "info",
     " Have humans label more items from slices 'U' and 'V' before any "
     "ranking leans on them. Keep labelling a slice of items by hand each "
     "round, with items from slice 'A' in it, since a judge that drifts "
     "shows up nowhere else."),
    ([("A", 600, 0.70, 0.60, 0.80)], 0.5, "info",
     "does not take this as a pass against it. Have humans label more items "
     "from slices 'U' and 'V' before any ranking leans on them. Keep "
     "labelling a slice of items by hand each round, with items from slice "
     "'A' in it, since a judge that drifts shows up nowhere else."),
    ([("T", 20, 0.1, -0.1, 0.3)], 0.7, "warning",
     " Have humans label more items from slice 'T' before any ranking leans "
     "on it. The same goes for slices 'U' and 'V', which have no interval."),
    ([("A", 60, 0.1, -0.1, 0.3)], 0.7, "critical",
     "before the comparison is used to pick anything. Have humans label more "
     "items from slices 'U' and 'V' before any ranking leans on them."),
    ([], 0.92, "warning",
     "from the decision the judge is used for. Have humans label more items "
     "from slices 'U' and 'V' before any ranking leans on them."),
    ([], 0.99, "warning",
     "and set judge_threshold from it. Have humans label more items from "
     "slices 'U' and 'V' before any ranking leans on them."),
], ids=["pass", "pass-beside-A", "low-line-beside-A", "thin", "critical",
        "open", "below"])
def test_every_judge_finding_asks_for_labels_from_a_slice_it_cannot_place(
        monkeypatch, beside, threshold, severity, ending):
    r = _built_slices(*UNPLACED_ROWS, *beside,
                      ("rest", 5000, 0.99, 0.97, 1.0))
    r = dataclasses.replace(r, by_slice=r.by_slice.assign(note=""))
    f = _finding_on(monkeypatch, r, threshold)
    assert f.severity == severity
    assert f.detail.endswith(ending), f.detail
    assert "Nothing to do here" not in f.detail


def test_a_pass_on_a_low_line_asks_for_labels_from_a_slice_it_cannot_place(
        monkeypatch):
    """By hand. The whole eval clears a line of 0.3 and not 0.667."""
    r = _built_slices(UNPLACED_ROWS[0], ("rest", 5000, 0.6, 0.5, 0.7))
    r = dataclasses.replace(r, by_slice=r.by_slice.assign(note=""))
    f = _finding_on(monkeypatch, r, 0.3, agreement=0.55, ci_low=0.45,
                    ci_high=0.65)
    assert f.severity == "info"
    assert f.detail.endswith(
        "does not take the summary above as the verdict. Have humans label "
        "more items from slice 'U' before any ranking leans on it. "
        + KEEP_LABELLING
    )


# ==========================================================================
# 0.7.0. The critical slice finding reads the overall interval against the
# line before it gives the interval of any slice. The sentences on "the
# interval" came after a slice's interval and read as if they were about it.
# ==========================================================================

@pytest.mark.parametrize("threshold, side", [(0.958, "below"), (0.957, "above")])
def test_the_critical_finding_places_the_overall_interval_first(threshold,
                                                                side):
    """'hard' has 60 items with 20 wrong and 'rest' 3,000 with 30 wrong. The
    overall interval starts at 0.95752 and the one on 'hard' runs from 0.101
    to 0.564."""
    data = _judge_parts(_flipped("hard", 60, 20), _flipped("rest", 3000, 30))
    f = _one(audit(judge=data, config={"seed": 0,
                                       "judge_threshold": threshold}), "judge")
    assert f.severity == "critical"
    assert f"{f.result.ci_low:.5f}" == "0.95752"
    lead = _lead(f)
    note = lead.index("The summary that follows reads the interval against")
    own = lead.index("The interval on slice 'hard' runs from 0.101 to 0.564.")
    assert lead.index(f"{threshold:.3f}") < note < own
    said = "The lower end of the interval on the whole eval is 0.95752, just "
    if side == "below":
        assert note < lead.index(said + "below the line.") < own
    else:
        # The module summary prints 0.958 there, off this line.
        assert "end of the interval" not in lead


# ==========================================================================
# 0.7.0. A line set in the config prints with the digits it was given, so a
# figure just off it is never on the wrong side of the line as printed.
# ==========================================================================

@pytest.mark.parametrize("threshold, shown", [
    (0.7125, "0.7125"), (0.70123, "0.70123"), (0.3, "0.300"), (0.95, "0.950"),
    (0.66604, "0.66604"), (0.700001, "0.700001"),
    # Worked out by the caller, so six places.
    (2 / 3, "0.666667"), (0.7123456789, "0.712346"),
    # A hair off a conventional line or the top of the scale.
    (0.6670000001, "0.6670000001"), (0.79999999, "0.79999999"),
    (0.99999999, "0.99999999"),
])
@pytest.mark.parametrize("check", ["judge", "agreement"])
def test_a_set_line_prints_with_the_digits_it_was_given(
        check, threshold, shown, judge_good, ratings_good):
    given = (
        {"judge": judge_good} if check == "judge"
        else {"ratings": ratings_good}
    )
    f = _one(audit(**given, config={
        "seed": 1, f"{check}_threshold": threshold,
    }), check)
    assert set(_threshold_figures(f)) == {shown}


def test_a_line_far_nearer_zero_than_its_places_reads_as_it_was_given():
    f = _one(audit(judge=_judge_parts(_flipped("rest", 200, 20)),
                   config={"seed": 0, "judge_threshold": 1e-30}), "judge")
    assert "wholly above the 1e-30 this report is holding it to" in f.detail


def test_a_slice_that_starts_just_under_the_line_prints_under_it(monkeypatch):
    """By hand. The line is 0.70123 and the slice starts at 0.70118. The
    line printed as 0.701, below the start of a slice it said falls short."""
    f = _finding_on(monkeypatch, _built_slices(
        ("A", 60, 0.75, 0.70118, 0.85), ("rest", 5000, 0.99, 0.97, 1.0),
    ), 0.70123)
    assert f.severity == "critical"
    assert "wholly above the 0.70123 this report is holding it to" in f.detail
    assert " The interval on slice 'A' runs from 0.70118 to 0.850." in f.detail


def test_an_end_just_off_a_worked_out_line_is_given_beside_that_line(
        monkeypatch):
    """By hand. The line has ten digits and prints at six places, as
    0.901235. An end that prints on its own side of that is given alone. One
    at 0.90123461 is above the line and would read as below it, so the line
    is given beside it, both to where they part."""
    for low, said, severity in (
        (0.9011987654, "0.90120, just below the line.", "warning"),
        (0.9012345321, "0.9012345, just below the line.", "warning"),
        (0.9012346101, "0.90123461, just above the line at 0.90123457.",
         "info"),
    ):
        f = _finding_on(monkeypatch, _built_slices(
            ("a", 60, 0.98, 0.96, 1.0), ("rest", 5000, 0.99, 0.97, 1.0),
        ), 0.9012345678, ci_low=low)
        assert f.severity == severity
        assert "This report sets the line at 0.901235, above" in f.detail
        assert (
            f" The lower end of the interval is {said} The summary that "
            f"follows prints it as 0.901."
        ) in f.detail


def test_the_report_summary_prints_the_line_it_was_given():
    r = audit(
        judge=_judge_parts(_flipped("rest", 2000, 500)),
        config={"seed": 0, "judge_threshold": 0.3125},
    )
    assert _one(r, "judge").severity == "info"
    assert JUDGE_ONLY_AGAINST.format(line="0.3125") in r.summary()


def test_the_audit_docstring_says_which_slices_it_names_and_asks_about():
    text = " ".join(audit.__doc__.split())
    assert (
        "The slices the module summary only counts are named in the lead as "
        "well, up to three of each kind."
    ) in text
    assert (
        "The action asks for more labels from it, and a pass beside one does "
        "not say there is nothing to do."
    ) in text


def test_a_slice_that_starts_on_the_line_prints_as_the_line(monkeypatch):
    """By hand. Touching the line is not clearing it, and the start of the
    slice prints with the digits of the line it sits on."""
    f = _finding_on(monkeypatch, _built_slices(
        ("A", 60, 0.75, 0.7125, 0.85), ("rest", 5000, 0.99, 0.97, 1.0),
    ), 0.7125)
    assert f.severity == "critical"
    assert "and slice 'A' does not clear that line." in f.detail
    assert " The interval on slice 'A' runs from 0.7125 to 0.850." in f.detail


@pytest.mark.parametrize("check, given", [
    ("judge", {"judge": _matching_judge()}),
    ("agreement", {"ratings": _matching_ratings()}),
])
def test_an_exact_bound_just_over_the_line_never_prints_as_it(check, given):
    """100 items that all match. The line is the bound cut to four places, so
    both round to one figure at three. The finding said alpha would still be
    0.941, above the 0.941 it is held to."""
    plain = _one(audit(**given, config={"seed": 0}), check)
    bound = plain.lower_bound
    assert f"alpha {bound:.3f}, above the 0.667" in plain.detail or (
        f"alpha would still be {bound:.3f}, above the 0.667" in plain.detail
    )
    line = math.floor(bound * 1e4) / 1e4
    assert f"{line:.3f}" == f"{bound:.3f}" and line < bound
    f = _one(audit(**given, config={"seed": 0, f"{check}_threshold": line}),
             check)
    assert f.severity == "info" and f.lower_bound == bound
    shown = re.search(
        r"alpha (?:would still be )?(\d\.\d+), above the (\d\.\d+) ", f.detail
    )
    figure, against = map(Decimal, shown.groups())
    assert against == Decimal(repr(line))
    assert against < figure
    assert figure == round(Decimal(bound), -figure.as_tuple().exponent)


@pytest.mark.parametrize("end, title", [
    (0.95, "Judge-human agreement is constant across resamples of 5085 "
           "items, and its interval has no width"),
    (0.65, JUDGE_BELOW_TITLE),
], ids=["above-the-line", "below-the-line"])
def test_an_interval_with_no_width_still_names_the_slices_it_counts(
        monkeypatch, end, title):
    """By hand. The two findings on an interval with no width name the
    slices the module summary counts, and ask for labels from them."""
    r = _built_slices(("T", 20, 0.25, 0.1, 0.4), ("W", 25, 0.22, -0.5, 0.96),
                      ("U", 40, 0.2, None, None), ("rest", 5000, 0.99, 0.97, 1.0))
    r = dataclasses.replace(r, by_slice=r.by_slice.assign(note=""))
    f = _finding_on(monkeypatch, r, ci_low=end, ci_high=end)
    assert (f.severity, f.title) == ("warning", title)
    assert " 2 slices with figures as low or lower were passed over" in f.detail
    lead = _lead(f)
    assert (
        " Slice 'W' has a figure as low as that of slice 'T' or lower, 0.220 "
        "on 25 items, and its own interval reaches the overall one. Slice "
        "'U' has a figure below the overall interval, 0.200 on 40 items, and "
        "no interval of its own."
    ) in lead
    assert f.detail.endswith(
        " Have humans label more items from slice 'T' before any ranking "
        "leans on it. The same goes for slice 'U', which has no interval."
    )


def test_a_slice_passed_over_with_no_interval_above_the_bound_is_named(
        monkeypatch):
    """By hand. The figure of 'A' sits above the top of its own interval,
    which can happen at a low confidence level. So 'F' and 'U' have figures
    as low as that of 'A' and above the overall lower bound of 0.9. The
    summary counted both and the finding named neither."""
    r = _built_slices(
        ("A", 60, 0.94, 0.7, 0.89), ("F", 40, 0.92, None, None),
        ("U", 40, 0.93, None, None), ("rest", 5000, 0.99, 0.97, 1.0),
    )
    r = dataclasses.replace(r, by_slice=r.by_slice.assign(note=[
        "", r.by_slice["note"][1], "", ""
    ]))
    f = _finding_on(monkeypatch, r, 0.6)
    assert (
        " 2 slices with figures as low or lower were passed over, because "
        "each has no interval."
    ) in f.detail
    assert (
        " Slices 'F' and 'U' have figures as low as that of slice 'A' or "
        "lower and cannot be placed below the overall interval. The lowest "
        "is 0.920, on slice 'F'."
    ) in _lead(f)
    one = r.by_slice.assign(
        ci_low=[0.7, 0.8, math.nan, 0.97], ci_high=[0.89, 0.85, math.nan, 1.0],
        n_items=[60, 9, 40, 5000],
    )
    f = _finding_on(monkeypatch, dataclasses.replace(r, by_slice=one), 0.6)
    assert (
        " Slice 'U' has a figure as low as that of slice 'A' or lower, 0.930 "
        "on 40 items, and cannot be placed below the overall interval."
    ) in _lead(f)


def test_passed_over_slices_are_never_all_said_to_have_an_interval(
        monkeypatch):
    """By hand. 'W' has an interval that reaches the overall one and 'U' has
    none. The sentence that names both holds for each of them."""
    r = _built_slices(
        ("A", 60, 0.94, 0.7, 0.89), ("W", 40, 0.92, 0.6, 0.99),
        ("U", 40, 0.93, None, None), ("rest", 5000, 0.99, 0.97, 1.0),
    )
    r = dataclasses.replace(r, by_slice=r.by_slice.assign(note=""))
    lead = _lead(_finding_on(monkeypatch, r, 0.6))
    assert (
        " Slices 'W' and 'U' have figures as low as that of slice 'A' or "
        "lower and cannot be placed below the overall interval. The lowest "
        "is 0.920, on slice 'W'."
    ) in lead
