"""Guards from the 0.7.0 mutation campaign on audit (wave 3b, M1).

Each test here kills a mutant that reintroduced a fixed defect and that the
rest of the suite let through. Each section header names the mutant and
the issue it guards. The tests check structure, such as the check, the
severity, the answered flag, counts and the shared title constants, so a
change to the audit wording does not break them.
"""

import importlib
import math

import numpy as np
import pandas as pd
import pytest

from evalaudit import (
    AuditConfig,
    ComparisonResult,
    InsufficientDataError,
    audit,
    min_sample_size,
)
from evalaudit import _types
from evalaudit.audit import _compare_finding


def _only(report, check):
    found = [f for f in report.findings if f.check == check]
    assert len(found) == 1, [f.check for f in report.findings]
    return found[0]


# --------------------------------------------------------------------------
# M10. A margin with no finite interval never reads as settled (EA-008)
# --------------------------------------------------------------------------

_SETTLED_TITLES = (
    _types._SUPPORTS_CLAIMED_WINNER,
    _types._CONTRADICTS_CLAIMED_WINNER,
    _types._MARGIN_BORDERLINE,
    _types._DIRECTION_NOT_CHECKED,
)


@pytest.mark.parametrize("ci_low, ci_high", [
    (math.nan, math.nan),
    (0.05, math.nan),
    (math.nan, -0.05),
    (0.05, math.inf),
    (-math.inf, -0.05),
])
@pytest.mark.parametrize("winner", [None, "new", "old"])
@pytest.mark.parametrize("p_value", [0.01, 0.5, math.nan])
def test_a_margin_without_a_finite_interval_is_untestable(
    ci_low, ci_high, winner, p_value
):
    """audit calls compare with method 'auto', which gives a finite
    interval or refuses the data, so a direct call is the way to reach this
    branch. A NaN fails every comparison. Without the guard a NaN bound read
    as clearing zero, and a NaN interval with a claimed winner read as
    supporting or contradicting it.
    """
    comparison = ComparisonResult(
        difference=0.1, ci_low=ci_low, ci_high=ci_high, p_value=p_value,
        n=100, method="bootstrap", binary=False, paired=False,
    )
    assert comparison.crosses_zero is True
    cfg = AuditConfig(claims_direction=True, claimed_winner=winner,
                      paired=False)
    f = _compare_finding(comparison, dict.fromkeys(["new", "old"]), cfg)
    assert f.check == "compare"
    assert f.answered is False
    assert f.severity == "critical"
    assert f.title == _types._MARGIN_UNTESTABLE
    assert f.title not in _SETTLED_TITLES


def test_a_margin_without_a_finite_interval_is_a_warning_without_a_claim():
    comparison = ComparisonResult(
        difference=0.1, ci_low=math.nan, ci_high=math.nan, p_value=0.01,
        n=100, method="bootstrap", binary=False, paired=False,
    )
    cfg = AuditConfig(claims_direction=False, paired=False)
    f = _compare_finding(comparison, dict.fromkeys(["new", "old"]), cfg)
    assert (f.severity, f.answered) == ("warning", False)
    assert f.title == _types._MARGIN_UNTESTABLE


# --------------------------------------------------------------------------
# M07. A length fit that did not converge is not a pass (EA-005)
# --------------------------------------------------------------------------

def _length_pairs(n=400, seed=70):
    rng = np.random.default_rng(seed)
    len_a = rng.normal(800, 200, n)
    len_b = rng.normal(800, 200, n)
    prefs = (rng.random(n) < 1 / (1 + np.exp(-0.004 * (len_a - len_b))))
    return prefs.astype(int), np.column_stack([len_a, len_b]), rng


def test_a_length_fit_that_did_not_converge_could_not_answer(monkeypatch):
    """This uses the step cap test_judge uses to stop the fit. The audit
    must report a check that had data and gave no answer, never the info
    finding that reads as a clean judge."""
    import evalaudit.judge as judge_module

    prefs, lengths, _ = _length_pairs()
    monkeypatch.setattr(judge_module, "_MAX_IRLS_STEPS", 1)
    r = audit(judge={"preferences": prefs, "lengths": lengths},
              config={"seed": 1})
    f = _only(r, "length")
    assert f.result.status == "not_converged"
    assert f.severity == "warning"
    assert f.answered is False
    assert r.unanswered == ("length",)
    assert r.severity_counts == {"critical": 0, "warning": 1, "info": 0}


def test_a_length_fit_that_did_not_converge_with_humans(monkeypatch):
    """Both fits stop. Neither can decide, so the check could not answer."""
    import evalaudit.judge as judge_module

    prefs, lengths, rng = _length_pairs()
    humans = (rng.random(len(prefs)) < 0.5).astype(int)
    monkeypatch.setattr(judge_module, "_MAX_IRLS_STEPS", 1)
    r = audit(judge={"preferences": prefs, "lengths": lengths,
                     "human_preferences": humans},
              config={"seed": 1})
    f = _only(r, "length")
    assert f.result.status == "not_converged"
    assert f.result.disagreement_status == "not_converged"
    assert (f.severity, f.answered) == ("warning", False)
    assert "length" in r.unanswered


# --------------------------------------------------------------------------
# M21. A module refusal at agreement or judge is never a pass (EA-030)
# --------------------------------------------------------------------------

_RATINGS = pd.DataFrame({
    "item_id": [1, 1, 2, 2],
    "rater_id": ["r1", "r2", "r1", "r2"],
    "rating": [1, 1, 0, 1],
})


@pytest.mark.parametrize("target, inputs, check", [
    ("rater_agreement", {"ratings": _RATINGS}, "agreement"),
    ("judge_validation", {"judge": {"human": [1, 0, 1], "judge": [1, 0, 0]}},
     "judge"),
])
def test_a_module_refusal_is_a_check_that_could_not_answer(
    monkeypatch, target, inputs, check
):
    """A stand-in refusal reaches the branch that turns InsufficientDataError
    into a finding on data the modules would otherwise accept. Since 0.7.0
    rater_agreement and judge_validation raise it themselves when no
    rating or label can be compared, and test_agreement.py and
    test_judge.py cover that through audit without a stand-in. Either way the finding is a check that could not give an
    answer, and it cannot read as a pass."""
    # The package exports the audit function under the module's name, so
    # the module is looked up by its full name.
    audit_module = importlib.import_module("evalaudit.audit")

    def refuse(*args, **kwargs):
        raise InsufficientDataError("stand-in refusal for this test")

    monkeypatch.setattr(audit_module, target, refuse)
    r = audit(**inputs, config={"seed": 1})
    f = _only(r, check)
    assert f.severity in ("warning", "critical")
    assert f.answered is False
    assert f.result is None
    assert "stand-in refusal for this test" in f.detail
    assert r.unanswered == (check,)
    assert r.severity_counts["info"] == 0


# --------------------------------------------------------------------------
# M21. Agreement or judge with no interval has not answered (EA-030)
# --------------------------------------------------------------------------

def _ratings(seed=11, n=80, noise=0.04):
    """Three raters on n binary items, each missing the truth at a rate."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        truth = int(rng.integers(0, 2))
        for rater in ("r1", "r2", "r3"):
            value = truth if rng.random() > noise else 1 - truth
            rows.append({"item_id": f"i{i}", "rater_id": rater,
                         "rating": value})
    return pd.DataFrame(rows)


def _judge(seed=22, n=200, flip=0.05):
    rng = np.random.default_rng(seed)
    human = rng.integers(0, 2, n)
    judge = human.copy()
    flipped = rng.random(n) < flip
    judge[flipped] = 1 - judge[flipped]
    return {"human": human, "judge": judge}


@pytest.mark.parametrize("inputs, check, estimate", [
    ({"ratings": _ratings()}, "agreement", "alpha"),
    ({"judge": _judge()}, "judge", "agreement"),
])
def test_a_defined_statistic_with_no_interval_has_not_answered(
    inputs, check, estimate
):
    """n_boot=0 leaves a defined alpha with no interval. Nothing places it
    against the line, so the finding is a warning that did not answer, and
    the report counts it among the checks that could not give an answer."""
    r = audit(**inputs, config={"seed": 1, "n_boot": 0})
    f = _only(r, check)
    assert not f.result.has_interval
    assert math.isfinite(getattr(f.result, estimate))
    assert f.severity == "warning"
    assert f.answered is False
    assert r.unanswered == (check,)
    assert r.severity_counts == {"critical": 0, "warning": 1, "info": 0}


# --------------------------------------------------------------------------
# X1. The borderline rule reads the test at 1 - confidence (EA-015)
# --------------------------------------------------------------------------

def _margin(p_value, confidence, ci_low=0.01, ci_high=0.2):
    return ComparisonResult(
        difference=(ci_low + ci_high) / 2, ci_low=ci_low, ci_high=ci_high,
        p_value=p_value, n=200, method="bootstrap", binary=False,
        paired=False, confidence=confidence,
    )


@pytest.mark.parametrize("confidence, p_value, borderline", [
    # A 90% interval that excludes zero, and a test that rejects at 10%.
    (0.90, 0.07, False),
    # A 99% interval that excludes zero, and a test that does not reject
    # at 1%, though it would at 5%.
    (0.99, 0.02, True),
    (0.99, 0.005, False),
    (0.95, 0.03, False),
    (0.95, 0.07, True),
])
def test_the_borderline_test_level_follows_the_confidence(
    confidence, p_value, borderline
):
    """A test level fixed at 0.05 agrees with the rule at 95% and nowhere
    else, so the cases away from 95% are the ones that catch it."""
    f = _compare_finding(
        _margin(p_value, confidence), dict.fromkeys(["new", "old"]),
        AuditConfig(confidence=confidence, paired=False),
    )
    assert (f.title == _types._MARGIN_BORDERLINE) is borderline


@pytest.mark.parametrize(
    "confidence, level", [(0.9, 0.1), (0.95, 0.05), (0.99, 0.01)]
)
def test_a_p_value_exactly_at_the_level_does_not_reject(confidence, level):
    """The rule in audit._borderline. The test rejects when the p-value is
    below 1 - confidence, worked out in decimal, so 0.95 gives 0.05. A
    p-value equal to it does not reject, so beside an interval that
    excludes zero the margin is borderline. One just below it rejects.
    In float, 1 - 0.95 is 0.050000000000000044, which read 0.05 as below
    the level."""
    names = dict.fromkeys(["new", "old"])
    cfg = AuditConfig(confidence=confidence, paired=False)
    at = _compare_finding(_margin(level, confidence), names, cfg)
    below = _compare_finding(
        _margin(np.nextafter(level, 0), confidence), names, cfg,
    )
    assert at.title == _types._MARGIN_BORDERLINE
    assert below.title != _types._MARGIN_BORDERLINE


# --------------------------------------------------------------------------
# X2. Integer system names and their text give the same report (EA-001)
# --------------------------------------------------------------------------

def _paired_scores(first_only, second_only, both, n):
    """Paired 0/1 scores with the discordant counts set exactly."""
    a = np.zeros(n, dtype=int)
    b = np.zeros(n, dtype=int)
    a[:first_only] = 1
    b[first_only:first_only + second_only] = 1
    start = first_only + second_only
    a[start:start + both] = 1
    b[start:start + both] = 1
    return a, b


def _shape(report):
    return [
        (f.check, f.severity, f.title, f.detail, f.answered)
        for f in report.findings
    ]


@pytest.mark.parametrize("counts", [
    (42, 4, 60, 200),    # the first system wins clearly
    (4, 42, 60, 200),    # the second system wins clearly
    (39, 23, 60, 200),   # borderline, McNemar p near 0.057
    (23, 39, 60, 200),   # borderline the other way
], ids=["first-wins", "second-wins", "borderline-first", "borderline-second"])
@pytest.mark.parametrize("winner", [1, 2])
@pytest.mark.parametrize("effect", [None, 0.05])
def test_integer_names_read_the_same_as_their_text(counts, winner, effect):
    """audit names every system with str(), so claimed_winner=1 on systems
    1 and 2 must give the report claimed_winner="1" gives on "1" and "2".
    The comparison, the borderline reading and the power finding each
    match the claimed winner, and each has to do it as text."""
    a, b = _paired_scores(*counts)
    config = {"claim": "a claim", "paired": True, "seed": 0,
              "effect_of_interest": effect}
    as_int = audit(scores={1: a, 2: b},
                   config={**config, "claimed_winner": winner})
    as_text = audit(scores={"1": a, "2": b},
                    config={**config, "claimed_winner": str(winner)})
    assert _shape(as_int) == _shape(as_text)
    assert as_int.summary() == as_text.summary()
    assert as_int.unanswered == as_text.unanswered


# --------------------------------------------------------------------------
# X3. Touching the judge threshold is not clearing it (EA-004)
# --------------------------------------------------------------------------

def _judge_at(judge, threshold):
    return _only(audit(judge=judge, config={
        "seed": 3, "judge_threshold": threshold}), "judge")


@pytest.mark.parametrize("end, step, state", [
    ("ci_low", 0, "straddles"),
    ("ci_low", -1, "passes"),
    ("ci_low", 1, "straddles"),
    ("ci_high", 0, "straddles"),
    ("ci_high", 1, "below"),
    ("ci_high", -1, "straddles"),
])
def test_a_judge_threshold_at_an_interval_end(end, step, state):
    """The judge threshold sits on an end of the interval, or one float
    either side. The expected state is read from thresholds well inside,
    well below and well above the interval, so the test pins which state
    each case lands in without pinning any title's wording."""
    judge = _judge(seed=0, n=200, flip=0.35)
    base = _judge_at(judge, 0.667).result
    assert base.has_interval and base.ci_high < 0.9
    reference = {
        "passes": _judge_at(judge, base.ci_low - 0.05),
        "straddles": _judge_at(judge, (base.ci_low + base.ci_high) / 2),
        "below": _judge_at(judge, base.ci_high + 0.05),
    }
    assert reference["passes"].severity == "info"
    assert len({f.title for f in reference.values()}) == 3
    at = getattr(base, end)
    threshold = at if step == 0 else float(
        np.nextafter(at, np.inf if step > 0 else -np.inf)
    )
    f = _judge_at(judge, threshold)
    assert getattr(f.result, end) == at
    assert f.title == reference[state].title
    assert f.severity == reference[state].severity


# --------------------------------------------------------------------------
# M15. An effect equal to the discordance rate is reachable (EA-017)
# --------------------------------------------------------------------------

def test_an_effect_equal_to_the_discordance_rate_gets_a_size():
    """10 of 100 pairs are discordant, all one way, so the paired
    difference is 0.1 and equals the discordance rate. A paired difference
    can reach the rate, so the size quoted is min_sample_size for that
    effect on the same design, never an out-of-reach refusal."""
    a, b = _paired_scores(10, 0, 50, 100)
    assert float(np.mean(a != b)) == 0.1
    r = audit(scores={"new": a, "old": b},
              config={"effect_of_interest": 0.1, "paired": True, "seed": 0})
    f = _only(r, "power")
    expected = min_sample_size(0.1, paired=True, discordance_rate=0.1,
                               power=0.8, alpha=0.05)
    assert f.result.discordance_rate == 0.1
    assert f.result.reference_difference == 0.1
    assert f.result.n_for_reference == expected.n


# --------------------------------------------------------------------------
# X7. Only InsufficientDataError becomes a finding
# --------------------------------------------------------------------------

@pytest.mark.parametrize("inputs", [
    {"ratings": pd.DataFrame({"item_id": [1, 1], "rater_id": ["a", "b"]})},
    {"ratings": pd.DataFrame({
        "item_id": [1, 1, 2, 2], "rater_id": ["a", "b", "a", "b"],
        "rating": ["x", 1, "y", 2],
    })},
    {"judge": {"human": [1, 0, 1], "judge": [1, 0]}},
    {"judge": {"human": ["a", 1, "b"], "judge": ["a", "b", 1]}},
], ids=["no-rating-column", "mixed-ratings", "unequal-judge", "mixed-judge"])
def test_invalid_ratings_or_judge_labels_raise_rather_than_report(inputs):
    """Input the caller has to fix propagates as a ValueError. Catching it
    would turn a malformed frame into a finding about thin data."""
    with pytest.raises(ValueError) as refused:
        audit(**inputs, config={"seed": 1})
    assert not isinstance(refused.value, InsufficientDataError)


@pytest.mark.parametrize("scores", [
    # Each system has an interval, and a - b overflows in compare.
    {"a": [8e307, 7e307], "b": [-8e307, -7e307]},
    # One system, whose own interval overflows in score_ci.
    {"a": [1e308, 1e308, -1e308, 3.0]},
], ids=["comparison-overflows", "score-overflows"])
def test_scores_that_overflow_raise_rather_than_report(scores):
    """The modules refuse scores too large to compute with as a ValueError
    that is not InsufficientDataError, so audit lets it through."""
    with np.errstate(all="ignore"), pytest.raises(ValueError) as refused:
        audit(scores=scores, config={"seed": 0})
    assert not isinstance(refused.value, InsufficientDataError)


# --------------------------------------------------------------------------
# The report summary says agreement sits wholly below the floor only on a
# finite interval, or on a value that no resample can move. Built by hand,
# so the rule is checked apart from the data that reaches it.
# --------------------------------------------------------------------------

def _agreement_result(alpha, low, high, identical=False):
    from evalaudit import AgreementResult

    return AgreementResult(
        alpha=alpha, ci_low=low, ci_high=high, n_items=10, n_raters=2,
        n_overlapping_items=10, level="nominal",
        item_disagreement=pd.DataFrame(), rater_dropout=pd.DataFrame(),
        n_boot=1000, n_boot_usable=1000, identical_items=identical,
    )


@pytest.mark.parametrize("low, high, identical, answered, says", [
    (0.1, 0.5, False, True, True),
    (math.nan, math.nan, False, False, False),
    (math.nan, math.nan, True, True, True),
    (math.nan, math.nan, True, False, False),
    (0.5, 0.7, False, True, False),
    (0.3, 0.3, False, True, True),
])
def test_the_summary_reads_wholly_below_only_on_firm_ground(
        low, high, identical, answered, says):
    from evalaudit import AuditReport, Finding

    finding = Finding(
        check="agreement", severity="warning", title="t", detail="d",
        result=_agreement_result(0.3, low, high, identical),
        answered=answered,
    )
    report = AuditReport(findings=(finding,), not_run=(),
                         config=AuditConfig())
    assert ("wholly below" in report.summary()) is says


@pytest.mark.parametrize("bound, named", [
    (0.6, True), (0.667, True), (0.7, False), (None, False),
])
def test_a_pass_on_the_bound_below_the_floor_is_named(bound, named):
    """A perfect record has an interval of 1.000 to 1.000, so the summary
    reads the bound the pass rested on, not that interval."""
    from evalaudit import AuditReport, Finding

    finding = Finding(
        check="agreement", severity="info", title="t", detail="d",
        result=_agreement_result(1.0, 1.0, 1.0), lower_bound=bound,
    )
    report = AuditReport(findings=(finding,), not_run=(),
                         config=AuditConfig(agreement_threshold=0.5))
    assert ("passes only against" in report.summary()) is named


# --------------------------------------------------------------------------
# A bound on a perfect record that lands on the threshold has not cleared it
# --------------------------------------------------------------------------

def _hundred_agreeing(check):
    """100 items, half of them 1, with two labels on each that agree."""
    labels = [i % 2 for i in range(100)]
    if check == "judge":
        return {"judge": {"human": labels, "judge": labels}}
    return {"ratings": pd.DataFrame({
        "item_id": np.repeat(np.arange(100), 2),
        "rater_id": ["r1", "r2"] * 100,
        "rating": np.repeat(labels, 2),
    })}


@pytest.mark.parametrize("check", ["agreement", "judge"])
def test_a_bound_exactly_on_the_threshold_does_not_pass(check):
    """With no disagreement on 100 items, the one-sided 95% bound on the
    share that could disagree is 1 - 0.05 ** (1 / 100). Chance disagreement
    is 2 * 100 * 100 / (200 * 199) = 100 / 199. Touching the line is not
    clearing it, so a line set on the bound gets the warning that gave no
    answer, and a line one float lower is cleared."""
    inputs = _hundred_agreeing(check)

    def at(threshold):
        return _only(audit(**inputs, config={
            "seed": 0, f"{check}_threshold": threshold}), check)

    bound = at(0.667).lower_bound
    expected = 1 - (1 - 0.05 ** (1 / 100)) / (100 / 199)
    assert bound == pytest.approx(expected, abs=1e-12)
    on_it = at(bound)
    assert on_it.lower_bound == bound
    assert (on_it.severity, on_it.answered) == ("warning", False)
    under_it = at(float(np.nextafter(bound, 0)))
    assert (under_it.severity, under_it.answered) == ("info", True)


# --------------------------------------------------------------------------
# Judge inputs in different item orders are refused when no check reads them
# --------------------------------------------------------------------------

def _judge_inputs_by_id():
    ids = [f"q{i}" for i in range(12)]
    return {
        "human": pd.Series([1, 0] * 6, index=ids),
        "judge": pd.Series([1, 0, 0] * 4, index=ids),
        "slices": pd.Series(["easy"] * 6 + ["hard"] * 6, index=ids),
        "preferences": pd.Series([1, 1, 0] * 4, index=ids),
        "human_preferences": pd.Series([0, 1] * 6, index=ids),
        "lengths": pd.DataFrame({"a": range(50, 62), "b": range(70, 58, -1)},
                                index=ids),
    }


@pytest.mark.parametrize("first, second, check", [
    ("human", "slices", "judge"),
    ("judge", "slices", "judge"),
    ("lengths", "human_preferences", "length"),
    ("preferences", "human_preferences", "length"),
])
def test_misordered_judge_inputs_are_refused_with_a_half_missing(
    first, second, check
):
    """Each pair here lacks the other input its check needs, so the check
    does not run and no module sees the two. They still describe the same
    items in two orders, and audit says so in place of reporting only that
    an input is missing. In one order they are no error."""
    inputs = _judge_inputs_by_id()
    pair = {first: inputs[first], second: inputs[second]}
    ran = audit(judge=pair, config={"seed": 0})
    assert check in [s.check for s in ran.not_run]
    pair[second] = pair[second].iloc[::-1]
    with pytest.raises(ValueError) as refused:
        audit(judge=pair, config={"seed": 0})
    assert str(refused.value).startswith(
        f"{first} and {second} must list the items in the same order"
    )


# --------------------------------------------------------------------------
# Too few judgements to test show no position effect
# --------------------------------------------------------------------------

@pytest.mark.parametrize("design", ["randomised", "both_orders"])
@pytest.mark.parametrize("n, effect", [(5, False), (6, True)])
def test_a_built_position_result_needs_enough_judgements(design, n, effect):
    """All n to the first position. The exact two-sided p-value is
    2 * 0.5 ** n, which is 0.0625 at five and 0.03125 at six, so five
    cannot reject a half at 95%. A Wilson interval is clear of a half at
    both, from 0.566 at five. A result built by hand with that interval
    still works out from its counts whether the test could be made."""
    from evalaudit import PositionBias

    wilson_low = n / (n + 1.959963984540054 ** 2)
    assert wilson_low > 0.5
    r = PositionBias(
        design=design, estimate=1.0, ci_low=wilson_low, ci_high=1.0,
        p_value=2 * 0.5 ** n, position_a_rate=1.0, n_a_wins=n, n_decisive=n,
        consistency_rate=0.0, n_pairs=n, n_pairs_scored=n,
        n_judgements=n if design == "randomised" else 2 * n,
        n_both_orders=0 if design == "randomised" else n, n_ties=0,
        position_a_ci_low=wilson_low, position_a_ci_high=1.0,
    )
    assert r.has_position_effect is effect
    assert ("could not test" in r.summary()) is not effect


# --------------------------------------------------------------------------
# A slope one way beside a longer-pick share the other way names no side
# --------------------------------------------------------------------------

@pytest.mark.parametrize("toward", ["longer", "shorter"])
def test_a_slope_that_the_pick_share_contradicts_names_no_side(toward):
    """100 pairs. On 60 the two lengths differ by 10 to 16 characters and
    the judge picks one side on 9. On 40 they differ by 200 or more and it
    picks that side on 36. The slope runs toward that side, and the judge
    picked it on 45 of 100 pairs. "Tends to pick the longer answer" would
    sit beside a share of 45%, so the finding names neither side."""
    gap = np.concatenate([10 + 0.1 * np.arange(60), np.linspace(200, 600, 40)])
    gap *= np.where(np.arange(100) % 2 == 0, 1, -1)
    lengths = np.column_stack([1000 + gap / 2, 1000 - gap / 2])
    that_side = np.concatenate([np.arange(60) < 9, np.arange(40) < 36])
    assert that_side.sum() == 45
    picks_longer = that_side if toward == "longer" else ~that_side
    picks_a = np.where(picks_longer, gap > 0, gap < 0).astype(int)
    r = audit(judge={"preferences": picks_a, "lengths": lengths},
              config={"seed": 0})
    f = _only(r, "length")
    if toward == "longer":
        assert f.result.ci_low > 0
        assert f.result.longer_rate == pytest.approx(0.45)
    else:
        assert f.result.ci_high < 0
        assert f.result.longer_rate == pytest.approx(0.55)
    assert f.severity == "warning"
    assert "longer answers" not in f.title
    assert "shorter answers" not in f.title
    assert "tends to pick" not in f.detail


# --------------------------------------------------------------------------
# Power beside a borderline margin is read as it is beside a null one
# --------------------------------------------------------------------------

@pytest.mark.parametrize("first_only, settled", [(39, False), (40, True)])
def test_a_borderline_margin_leaves_the_power_question_open(
    first_only, settled
):
    """200 pairs, 23 for the second system. McNemar's corrected statistic
    is (39 - 23 - 1) ** 2 / 62 = 3.63 at 39 for the first system, short of
    the 3.84 a 5% test needs, and (40 - 23 - 1) ** 2 / 63 = 4.06 at 40.
    The interval excludes zero at both. This eval finds about 11 points at
    80% power, so it could not be counted on to find 5. Beside the
    borderline margin that is critical, as it is beside a null one. Beside
    the settled margin the effect has been seen, and power is context."""
    statistic = (first_only - 23 - 1) ** 2 / (first_only + 23)
    assert (statistic > 1.959963984540054 ** 2) is settled
    a, b = _paired_scores(first_only, 23, 60, 200)
    r = audit(scores={"new": a, "old": b},
              config={"effect_of_interest": 0.05, "paired": True, "seed": 0})
    margin = _only(r, "compare")
    assert margin.result.ci_low > 0
    assert (margin.title == _types._MARGIN_BORDERLINE) is not settled
    power = _only(r, "power")
    assert 0.10 < power.result.difference < 0.12
    assert power.severity == ("info" if settled else "critical")


# --------------------------------------------------------------------------
# Agreement that no resample moves is held to the line the config sets
# --------------------------------------------------------------------------

_BELOW_TITLES = {
    "agreement": "Rater agreement is below the working threshold",
    "judge": "Judge-human agreement is below the working threshold",
}


def _always_opposed(check, line):
    """The finding on ten items whose two labels always differ, with five
    items each way round, held to ``line``."""
    first = [i % 2 for i in range(10)]
    second = [1 - x for x in first]
    if check == "judge":
        r = audit(judge={"human": first, "judge": second},
                  config={"seed": 0, "judge_threshold": line})
    else:
        rows = [(i, rater, labels[i]) for i in range(10)
                for rater, labels in (("r1", first), ("r2", second))]
        frame = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
        r = audit(ratings=frame,
                  config={"seed": 0, "agreement_threshold": line})
    return _only(r, check)


@pytest.mark.parametrize("check", ["agreement", "judge"])
@pytest.mark.parametrize("line, below", [
    (-0.95, False), (-0.85, True), (0.0, True), (0.73, True), (0.9, True),
])
def test_fixed_agreement_is_below_only_the_lines_above_it(check, line, below):
    """Ten items, 20 labels, ten of each. Every item disagrees, so D_o is 1.
    D_e is 2 * 10 * 10 / (20 * 19) = 10 / 19, and alpha is 1 - 19 / 10 =
    -0.9 in every resample. That is below a line at -0.85 or higher. It is
    above a line at -0.95, and no interval was drawn, so there the check
    has not answered."""
    f = _always_opposed(check, line)
    estimate = f.result.alpha if check == "agreement" else f.result.agreement
    assert estimate == pytest.approx(-0.9, abs=1e-12)
    assert not f.result.has_interval
    assert f.severity == "warning"
    assert (f.title == _BELOW_TITLES[check]) is below
    assert f.answered is below


@pytest.mark.parametrize("check", ["agreement", "judge"])
def test_fixed_agreement_below_the_line_quotes_the_line_that_was_set(check):
    """0.73 is neither of the conventional lines, 0.667 and 0.800, which the
    module summary names whatever the config says. So 0.730 in the finding
    can only be the configured line, and it has to be the first line the
    finding quotes."""
    detail = _always_opposed(check, 0.73).detail
    assert "0.730" in detail
    assert detail.index("0.730") < detail.index("0.667")


def test_a_judge_that_passes_a_line_below_the_floor_is_not_said_to_clear_it():
    """Twelve items, six of each label, and the judge right on all twelve.
    The exact one-sided 95% bound on the share it could miss is
    1 - 0.05 ** (1 / 12) = 0.2209. D_e is 2 * 12 * 12 / (24 * 23), so alpha
    is at least 1 - 0.2209 * 23 / 12 = 0.577. That clears a line set at 0.5
    and falls short of the conventional floor of 0.667."""
    labels = [i % 2 for i in range(12)]
    f = _only(audit(judge={"human": labels, "judge": labels},
                    config={"seed": 0, "judge_threshold": 0.5}), "judge")
    least = 1 - (1 - 0.05 ** (1 / 12)) * 23 / 12
    assert 0.5 < least < 0.667
    assert f.lower_bound == pytest.approx(least, abs=1e-12)
    assert (f.severity, f.answered) == ("info", True)
    assert "floor" not in f.title
    assert "0.500" in f.detail


@pytest.mark.parametrize("check, data, setting", [
    ("judge", {"judge": {"human": [1] * 10, "judge": [1] * 10}},
     "judge_threshold"),
    ("agreement", {"ratings": pd.DataFrame({
        "item_id": [i // 2 for i in range(20)],
        "rater_id": ["r1", "r2"] * 10,
        "rating": [1] * 20,
    })}, "agreement_threshold"),
])
def test_undefined_agreement_quotes_the_line_that_was_set(
    check, data, setting
):
    """Every label is 1, so there is no chance disagreement to divide by
    and alpha is undefined. The finding still says which line the report
    holds it to."""
    f = _only(audit(**data, config={"seed": 0, setting: 0.73}), check)
    estimate = f.result.alpha if check == "agreement" else f.result.agreement
    assert math.isnan(estimate)
    assert (f.severity, f.answered) == ("warning", False)
    assert "0.730" in f.detail
