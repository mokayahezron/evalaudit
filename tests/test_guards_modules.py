"""Guards added by the 0.7.0 mutation campaign on the statistical modules.

Each test here kills a mutant that the rest of the suite let through. The
docstring names the mutant and what it changed. The assertions read
structure and numbers, such as whether a call is refused, which column the
refusal names, counts and interval bounds. They do not pin sentences, so a
change of wording elsewhere does not break them.
"""

import numpy as np
import pandas as pd
import pytest

from evalaudit import bradley_terry, fleiss_kappa, pairwise, rater_agreement


# --------------------------------------------------------------------------
# Missing ids when the ids are numbers (mutant M14a)
#
# The existing id tests use string ids. A hole in a string column also mixes
# strings with a non-string, so the mixed-type refusal fires even when the
# missing-id check is gone. With integer ids nothing else stands in the way.
# --------------------------------------------------------------------------

def _numeric_id_frame():
    """Three raters on ten items, every rater on every item, ratings 1 to 3.
    Item and rater ids are integers."""
    values = np.random.default_rng(419).choice([1.0, 2.0, 3.0], size=(3, 10))
    rows = [
        (item, rater, values[rater, item])
        for rater in range(3)
        for item in range(10)
    ]
    return pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])


@pytest.mark.parametrize("column", ["item_id", "rater_id"])
@pytest.mark.parametrize("hole", [None, np.nan, pd.NA], ids=["None", "NaN", "NA"])
def test_a_missing_numeric_id_is_refused(column, hole):
    """M14a removed the missing-id check in agreement._check_ids. With integer
    ids, alpha and Fleiss kappa then ran with an unnamed rater, or dropped
    the rows of an unnamed item, and said nothing.

    The holes sit on rows 2 (rater 0, item 2) and 17 (rater 1, item 7), so
    the two holed rows never share a rater and item and the duplicate-pair
    refusal cannot stand in for the missing-id one.
    """
    df = _numeric_id_frame().astype({column: object})
    df.loc[[2, 17], column] = hole
    for call in (
        lambda: rater_agreement(df, bootstrap_ci=False),
        lambda: fleiss_kappa(df, n_boot=50, seed=0),
    ):
        with pytest.raises(ValueError) as refused:
            call()
        message = str(refused.value)
        assert column in message
        assert "missing" in message


def test_numeric_ids_with_no_hole_still_compute():
    """The guard above must not pass because numeric ids are refused."""
    r = rater_agreement(_numeric_id_frame(), bootstrap_ci=False)
    assert np.isfinite(r.alpha)
    assert r.n_raters == 3
    assert r.n_items == 10


# --------------------------------------------------------------------------
# Unconverged Bradley-Terry resamples and a reported interval (mutant M17c)
#
# The existing test of unconverged resamples (test_pairwise.py) runs at a cap
# where about 40% of resamples fail to converge. The interval is then
# refused, so its check on the bounds never runs. Here only the tails fail,
# about 2.4% of resamples, and the interval is reported.
# --------------------------------------------------------------------------

def _two_model_record(wins, losses):
    rows = [("a", "b", "a")] * wins + [("a", "b", "b")] * losses
    return pd.DataFrame(
        [
            {"item_id": f"q{i}", "model_a": a, "model_b": b, "winner": w}
            for i, (a, b, w) in enumerate(rows)
        ]
    )


def test_unconverged_resamples_never_reach_a_reported_interval(monkeypatch):
    """M17c kept the unconverged resamples in the percentiles while
    n_boot_usable and n_boot_unconverged still counted them as set aside.

    Two models, a wins 22 of 30, Newton capped at 5 steps. A two-model fit
    that converged gives a gap of log(W / (30 - W)) for the W its resample
    drew. So the draws, and which records converge under the cap, fix the
    interval exactly. The resample draws are rebuilt from the seed, the same
    way test_unconverged_resamples_are_counted_and_set_aside rebuilds them.
    """
    n, wins_a, n_boot, seed = 30, 22, 2000, 3
    data = _two_model_record(wins_a, n - wins_a)
    monkeypatch.setattr(pairwise, "_MAX_NEWTON", 5)
    r = bradley_terry(data, n_boot=n_boot, seed=seed, resample="comparisons")

    assert r.converged is True
    assert r.has_interval
    assert r.n_boot_unconverged > 0

    a_won = (data["winner"] == "a").to_numpy()
    draws = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    wins = a_won[draws].sum(axis=1)

    def converges(w):
        credit = np.array([[0.0, w], [n - w, 0.0]])
        return bool(pairwise._fit(credit[None])[1][0])

    settles = {w: converges(w) for w in range(1, n)}
    defined = (wins > 0) & (wins < n)
    kept = np.array([w for w in wins[defined] if settles[w]], dtype=float)
    unsettled = int(sum(not settles[w] for w in wins[defined]))

    # The fixture has to be the case the existing test cannot reach.
    assert unsettled > 0
    assert kept.size >= 0.9 * n_boot

    assert r.n_boot_unconverged == unsettled
    assert r.n_boot_usable == kept.size

    gaps = np.log(kept / (n - kept))
    low, high = np.percentile(gaps, [2.5, 97.5])
    row = r.pairs.iloc[0]
    assert (row["model_a"], row["model_b"]) == ("a", "b")
    assert row["ci_low"] == pytest.approx(low, abs=1e-7)
    assert row["ci_high"] == pytest.approx(high, abs=1e-7)


# --------------------------------------------------------------------------
# A float32 score beside a float64 copy of it (mutant MA-13-one-value)
#
# The tests of scores that are all the same use one type at a time. A list
# that mixes np.float32(0.1) with the float 0.1 holds one score, since 0.1
# stored as float32 gives that float32 value. As stored the two differ by
# about 1.5e-9, which is far more than float64 rounding. So without the step
# that makes them one value, the list reads as varying.
# --------------------------------------------------------------------------

from scipy import stats as _stats  # noqa: E402

from evalaudit import InsufficientDataError, compare_independent, score_ci  # noqa: E402


def _one_score_in_two_types(value, each):
    """``each`` copies of ``value`` as float32, then ``each`` as a float."""
    return [np.float32(value)] * each + [float(value)] * each


def test_a_float32_score_and_its_float64_copy_are_one_score():
    """MA-13-one-value made _one_value_per_score return the scores as stored.
    score_ci then gave a list of float32 0.1 and float 0.1 a bootstrap
    interval from 0.1000000003 to 0.1000000012 and a t interval as narrow.
    compare_independent did the same for two such groups. Scores that are
    all one value are refused by both methods.
    """
    same = _one_score_in_two_types(0.1, 5)
    other = _one_score_in_two_types(0.3, 4)

    # The case, checked directly. As stored, each float32 value and the
    # float beside it differ by more than a thousand float64 ulps, so the
    # float64 rule for rounding cannot make them one value on its own.
    for value in (0.1, 0.3):
        gap = abs(float(np.float32(value)) - float(value))
        assert gap > 1000 * np.spacing(float(value))

    with pytest.raises(InsufficientDataError):
        score_ci(same, method="bootstrap", n_boot=2000, seed=0)
    with pytest.raises(InsufficientDataError):
        score_ci(same, method="t")
    with pytest.raises(InsufficientDataError):
        compare_independent(same, other, method="bootstrap", n_boot=2000, seed=0)
    with pytest.raises(InsufficientDataError):
        compare_independent(same, other, method="t")


def test_a_float32_score_beside_a_different_float_still_varies():
    """The guard above must not pass because mixed types are refused. Here
    the float 0.2 does not cast to the float32 0.1, so the list has two
    scores, and the t interval is the textbook one on the stored values."""
    stored = [float(np.float32(0.1))] * 5 + [0.2] * 5
    r = score_ci([np.float32(0.1)] * 5 + [0.2] * 5, method="t")
    mean = np.mean(stored)
    half = _stats.t.ppf(0.975, df=9) * np.std(stored, ddof=1) / np.sqrt(10)
    assert r.estimate == pytest.approx(mean, abs=1e-12)
    assert r.ci_low == pytest.approx(mean - half, abs=1e-12)
    assert r.ci_high == pytest.approx(mean + half, abs=1e-12)


# --------------------------------------------------------------------------
# The thin-slice judge finding on a line the caller set (mutant
# MA-06-thin-slice)
#
# The thin-slice tests in test_audit.py read the opening sentence only at the
# default line of 0.667, where a finding held to 0.667 says the same thing.
# The one test there on a set line checks the note that names the line.
# --------------------------------------------------------------------------

from evalaudit import audit  # noqa: E402


def _thin_slice_judge_data():
    """600 items the judge gets right about 98% of the time, then a slice of
    12 that the humans fail and the judge passes."""
    rng = np.random.default_rng(0)
    human = rng.choice(["pass", "fail"], 600)
    judge = human.copy()
    flip = rng.random(600) > 0.98
    judge[flip] = np.where(human[flip] == "pass", "fail", "pass")
    return {
        "human": list(human) + ["fail"] * 12,
        "judge": list(judge) + ["pass"] * 12,
        "slices": ["most"] * 600 + ["tiny"] * 12,
    }


@pytest.mark.parametrize("line", [0.5, 0.7])
def test_the_thin_slice_finding_quotes_the_line_that_was_set(line):
    """MA-06-thin-slice passed 0.667 to _thin_slice_finding in place of
    judge_threshold. The finding then opened by saying the interval sits
    wholly above 0.667, the line this report was not holding the judge to.
    The opening sentence must quote the line that was set, to three places.
    """
    report = audit(judge=_thin_slice_judge_data(),
                   config={"seed": 0, "judge_threshold": line})
    f = next(x for x in report.findings if x.check == "judge")
    assert f.severity == "warning"
    assert f.result.worst_slice is None
    assert f.result._provisional_slice["slice"] == "tiny"
    assert f.result.ci_low > line
    opening = f.detail.split(". ")[0]
    assert f"{line:.3f}" in opening
    assert "0.667" not in opening
