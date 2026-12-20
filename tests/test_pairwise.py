"""Tests for evalaudit.pairwise.

Written before the implementation. Make these pass.

The Bradley-Terry fit is checked four ways. Against ``choix`` on PyPI, a
package that does nothing but fit this model. Against a logistic regression
in statsmodels, since Bradley-Terry with one item fixed at zero is exactly a
logit model on the sign-coded design matrix, and that equivalence is in every
treatment of the model. Against a slow reference in this file that builds the
log-likelihood by looping over comparison rows and hands it to a general
optimiser. And against the score equations, which say that at the maximum
every model's credit equals the credit its fitted rating predicts. The last
check needs no optimiser at all, so it is the one that survives if all three
implementations share a bug.

No published worked example is asserted. The obvious candidate is a league
table, and the fitted values for the ``BASEBALL`` fixture here were computed
from the win matrix rather than copied out of a book, so asserting on them
would test a memory rather than a source. The two-model closed form
``log(wins / losses)`` is in print everywhere and is asserted directly
instead, along with the balanced and cyclic designs whose answers are forced
by symmetry.

Ties are checked with the doubling trick. Splitting a tie gives half credit
to each side, so doubling every count turns the credits into whole
comparisons without moving the maximum. That lets choix and statsmodels,
which only take whole comparisons, check the split policy exactly.

The intervals are on each rating measured against the average of the field,
then displayed against whichever model was named as the reference. That keeps
their widths from turning on whoever the reference is, and the coverage test
targets that quantity rather than the gap to the reference.

Separability is read off a second interval, on the gap between two ratings,
taken from the same resamples. A pair separates when that interval excludes
zero. Two rating intervals that overlap establish nothing about the gap, and
the tests below include a pair built to show it. The gap interval is checked
three ways. Against the binomial quantiles it reduces to with two models,
which is exact. Against Woolf's closed-form interval on a log-odds, which it
should approach. And against a bootstrap that refits every resample with a
general optimiser, on the same draws, which is also exact.

The bootstrap resamples items by default, keeping every comparison made on an
item together. The fixtures built by ``frame`` give every row its own item,
so for them resampling items and resampling comparisons draw the same
resamples, and the tests that check the resampling unit build their own
grouped data.
"""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.optimize import minimize

import statsmodels.api as sm

try:
    import choix
except ImportError:  # choix needs 3.10, and this package supports 3.9
    choix = None

import evalaudit
from evalaudit import BTResult
from evalaudit.pairwise import bradley_terry, to_elo


# Where choix cannot be installed the fit is still checked against
# statsmodels, against the slow reference, and against the score equations,
# so the loss is one of four independent checks rather than all of them.
needs_choix = pytest.mark.skipif(choix is None, reason="choix is not installed")


LOG10 = math.log(10.0)

# The share of bootstrap resamples that has to come back usable before an
# interval is reported. Spelled out rather than imported, because a test that
# imported it would pass whatever the number was later changed to.
MIN_USABLE_SHARE = 0.90


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def frame(rows):
    """A comparisons frame from (model_a, model_b, winner) triples.

    Item ids are invented here. Nothing in the fit reads them and the
    library still asks for the column, so every fixture has to carry one.
    """
    return pd.DataFrame(
        [
            {"item_id": f"q{i}", "model_a": a, "model_b": b, "winner": w}
            for i, (a, b, w) in enumerate(rows)
        ]
    )


def from_matrix(wins, names):
    """Long comparisons from a wins matrix. ``wins[i][j]`` is i beating j."""
    rows = []
    size = len(names)
    for i in range(size):
        for j in range(size):
            if i != j:
                rows += [(names[i], names[j], names[i])] * int(wins[i][j])
    return frame(rows)


def simulate(true_ratings, n_per_pair, tie_rate=0.0, seed=0):
    """A round robin generated from the model itself.

    ``true_ratings`` maps model name to a rating on the natural log-odds
    scale, so a gap of 1.0 means the better model takes about 73% of the
    decisive comparisons.
    """
    rng = np.random.default_rng(seed)
    names = list(true_ratings)
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            p = 1.0 / (1.0 + math.exp(-(true_ratings[a] - true_ratings[b])))
            for _ in range(n_per_pair):
                if rng.random() < tie_rate:
                    rows.append((a, b, "tie"))
                else:
                    rows.append((a, b, a if rng.random() < p else b))
    rng.shuffle(rows)
    return frame(rows)


def is_tie(winner):
    return not isinstance(winner, str) or winner.strip().lower() == "tie"


def all_models(comparisons):
    return sorted(set(comparisons["model_a"]) | set(comparisons["model_b"]))


def tally(comparisons, ties="split"):
    """Credits and pair counts, built by looping over rows.

    Returns ``(models, credit, n)`` where ``credit[i][j]`` is what model i
    earned against model j and ``n[i][j]`` is how much of a comparison the
    pair carried. A split tie puts half a win in each direction.
    """
    models = all_models(comparisons)
    index = {m: k for k, m in enumerate(models)}
    size = len(models)
    credit = [[0.0] * size for _ in range(size)]
    for a, b, w in zip(
        comparisons["model_a"], comparisons["model_b"], comparisons["winner"]
    ):
        i, j = index[a], index[b]
        if is_tie(w):
            if ties == "drop":
                continue
            credit[i][j] += 0.5
            credit[j][i] += 0.5
        elif w == a:
            credit[i][j] += 1.0
        else:
            credit[j][i] += 1.0
    n = [
        [credit[i][j] + credit[j][i] for j in range(size)]
        for i in range(size)
    ]
    return models, credit, n


def score_residuals(ratings, comparisons, ties="split"):
    """How far the fitted ratings are from solving the score equations.

    At the maximum of the Bradley-Terry likelihood every model's credit
    equals the sum over its opponents of the credit the ratings predict.
    That characterisation is the model, and it goes nowhere near an
    optimiser, so it catches a fit that converged to the wrong place.
    """
    models, credit, n = tally(comparisons, ties)
    out = {}
    for i, m in enumerate(models):
        earned = sum(credit[i])
        expected = 0.0
        for j, other in enumerate(models):
            if i == j or n[i][j] == 0:
                continue
            expected += n[i][j] / (1.0 + math.exp(-(ratings[m] - ratings[other])))
        out[m] = earned - expected
    return out


def used_rows(comparisons, ties):
    rows = []
    for a, b, w in zip(
        comparisons["model_a"], comparisons["model_b"], comparisons["winner"]
    ):
        tie = is_tie(w)
        if tie and ties == "drop":
            continue
        rows.append((a, b, None if tie else w))
    return rows


def slow_fit(comparisons, ties="split", reference=None):
    """Bradley-Terry by handing the log-likelihood to a general optimiser.

    Written from the definition. The likelihood is summed one comparison at
    a time with no matrices anywhere, so it disagrees with the shipped code
    about everything except the answer.
    """
    models = all_models(comparisons)
    reference = reference or models[0]
    free = [m for m in models if m != reference]
    index = {m: k for k, m in enumerate(free)}
    rows = used_rows(comparisons, ties)

    def rating_of(theta, m):
        return 0.0 if m == reference else theta[index[m]]

    def nll(theta):
        total = 0.0
        for a, b, w in rows:
            gap = rating_of(theta, a) - rating_of(theta, b)
            p_a = 1.0 / (1.0 + math.exp(-gap))
            p_a = min(max(p_a, 1e-15), 1 - 1e-15)
            if w is None:
                total -= 0.5 * math.log(p_a) + 0.5 * math.log(1 - p_a)
            elif w == a:
                total -= math.log(p_a)
            else:
                total -= math.log(1 - p_a)
        return total

    fit = minimize(
        nll, np.zeros(len(free)), method="BFGS",
        options={"gtol": 1e-10, "maxiter": 5000},
    )
    out = {reference: 0.0}
    for m in free:
        out[m] = float(fit.x[index[m]])
    return out


def choix_fit(comparisons, ties="split", reference=None):
    """The same fit from choix, an independent Bradley-Terry package.

    choix takes whole (winner, loser) comparisons and cannot express half
    credit, so every decisive comparison goes in twice and every split tie
    once in each direction. That doubles all the credits, which leaves the
    maximum exactly where it was.
    """
    models = all_models(comparisons)
    reference = reference or models[0]
    index = {m: k for k, m in enumerate(models)}

    data = []
    for a, b, w in zip(
        comparisons["model_a"], comparisons["model_b"], comparisons["winner"]
    ):
        if is_tie(w):
            if ties == "drop":
                continue
            data.append((index[a], index[b]))
            data.append((index[b], index[a]))
        elif w == a:
            data += [(index[a], index[b])] * 2
        else:
            data += [(index[b], index[a])] * 2

    params = choix.opt_pairwise(
        len(models), data, alpha=1e-9, method="BFGS", tol=1e-12
    )
    params = params - params[index[reference]]
    return {m: float(params[index[m]]) for m in models}


def statsmodels_fit(comparisons, ties="split", reference=None):
    """The same fit as the logistic regression it is.

    Sign-code the design matrix, drop the reference column, fit a binomial
    logit with no intercept, and the coefficients are the ratings. Ties get
    the same doubling trick choix gets.
    """
    models = all_models(comparisons)
    reference = reference or models[0]
    free = [m for m in models if m != reference]
    index = {m: k for k, m in enumerate(free)}
    design, outcome = [], []

    def add(a, b, y):
        row = [0.0] * len(free)
        if a in index:
            row[index[a]] += 1.0
        if b in index:
            row[index[b]] -= 1.0
        design.append(row)
        outcome.append(y)

    for a, b, w in zip(
        comparisons["model_a"], comparisons["model_b"], comparisons["winner"]
    ):
        if is_tie(w):
            if ties == "drop":
                continue
            add(a, b, 1.0)
            add(a, b, 0.0)
        else:
            y = 1.0 if w == a else 0.0
            add(a, b, y)
            add(a, b, y)

    fit = sm.GLM(
        np.array(outcome), np.array(design), family=sm.families.Binomial()
    ).fit(tol=1e-12, maxiter=200)
    out = {reference: 0.0}
    for m in free:
        out[m] = float(fit.params[index[m]])
    return out


def ratings_dict(result):
    return dict(zip(result.ratings["model"], result.ratings["rating"]))


# Seven models in a full round robin, thirteen comparisons per pair. Shaped
# after a league table so the fit meets the spread and the lopsidedness that
# leaderboard data has, rather than the tidy symmetry of a generated one.
BASEBALL_NAMES = ["mistral", "gemini", "llama", "qwen", "gpt", "phi", "olmo"]
BASEBALL_WINS = [
    [0, 7, 9, 7, 7, 9, 11],
    [6, 0, 7, 9, 8, 9, 9],
    [4, 6, 0, 7, 7, 8, 12],
    [6, 4, 6, 0, 6, 10, 9],
    [6, 5, 6, 7, 0, 7, 12],
    [4, 4, 5, 3, 6, 0, 6],
    [2, 4, 1, 4, 1, 7, 0],
]


def baseball():
    return from_matrix(BASEBALL_WINS, BASEBALL_NAMES)


def thin_four():
    """Four models a hair apart, ten comparisons per pair. Nothing separates."""
    return simulate(
        {"a": 0.3, "b": 0.1, "c": -0.1, "d": -0.3}, n_per_pair=10, seed=5
    )


def two_islands():
    """Two groups of models that never met."""
    return frame(
        [("alpha", "beta", "alpha")] * 5
        + [("beta", "alpha", "beta")] * 3
        + [("gamma", "delta", "gamma")] * 5
        + [("delta", "gamma", "delta")] * 3
    )


def undefeated_alpha():
    """Everyone played everyone. Alpha never lost."""
    return frame(
        [("alpha", "beta", "alpha")] * 5
        + [("alpha", "gamma", "alpha")] * 5
        + [("beta", "gamma", "beta")] * 4
        + [("beta", "gamma", "gamma")] * 3
    )


def winless_gamma():
    """Everyone played everyone. Gamma never won."""
    return frame(
        [("alpha", "gamma", "alpha")] * 5
        + [("beta", "gamma", "beta")] * 5
        + [("alpha", "beta", "alpha")] * 4
        + [("alpha", "beta", "beta")] * 3
    )


def tiny_cycle():
    """Three comparisons in a ring. The smallest data with a maximum."""
    return frame([("a", "b", "a"), ("b", "c", "b"), ("c", "a", "c")])


def double_cycle():
    """The same ring with two comparisons an edge. Six items, enough for the
    item bootstrap to run, and still few enough that about a quarter of the
    resamples lose an edge."""
    return frame([("a", "b", "a"), ("b", "c", "b"), ("c", "a", "c")] * 2)


# --------------------------------------------------------------------------
# The references check out against each other
# --------------------------------------------------------------------------

@needs_choix
def test_slow_reference_matches_choix():
    slow = slow_fit(baseball())
    ref = choix_fit(baseball())
    for m in BASEBALL_NAMES:
        assert slow[m] == pytest.approx(ref[m], abs=1e-4)


def test_slow_reference_matches_statsmodels():
    slow = slow_fit(baseball())
    ref = statsmodels_fit(baseball())
    for m in BASEBALL_NAMES:
        assert slow[m] == pytest.approx(ref[m], abs=1e-4)


def _split_tie_fixture():
    return simulate(
        {"a": 1.0, "b": 0.3, "c": -0.4, "d": -1.1},
        n_per_pair=40, tie_rate=0.4, seed=7,
    )


def test_slow_reference_matches_statsmodels_on_split_ties():
    data = _split_tie_fixture()
    slow = slow_fit(data, ties="split")
    ref = statsmodels_fit(data, ties="split")
    for m in "abcd":
        assert slow[m] == pytest.approx(ref[m], abs=1e-4)


@needs_choix
def test_slow_reference_matches_choix_on_split_ties():
    data = _split_tie_fixture()
    slow = slow_fit(data, ties="split")
    ref = choix_fit(data, ties="split")
    for m in "abcd":
        assert slow[m] == pytest.approx(ref[m], abs=1e-4)


# --------------------------------------------------------------------------
# The fit
# --------------------------------------------------------------------------

@needs_choix
def test_matches_choix():
    got = ratings_dict(bradley_terry(baseball(), n_boot=0, reference="olmo"))
    ref = choix_fit(baseball(), reference="olmo")
    for m in BASEBALL_NAMES:
        assert got[m] == pytest.approx(ref[m], abs=1e-3)


def test_matches_statsmodels():
    got = ratings_dict(bradley_terry(baseball(), n_boot=0, reference="olmo"))
    ref = statsmodels_fit(baseball(), reference="olmo")
    for m in BASEBALL_NAMES:
        assert got[m] == pytest.approx(ref[m], abs=1e-4)


def test_matches_the_slow_reference():
    got = ratings_dict(bradley_terry(baseball(), n_boot=0, reference="olmo"))
    ref = slow_fit(baseball(), reference="olmo")
    for m in BASEBALL_NAMES:
        assert got[m] == pytest.approx(ref[m], abs=1e-4)


@needs_choix
@pytest.mark.parametrize("ties", ["split", "drop"])
def test_matches_choix_on_simulated_data(ties):
    data = simulate(
        {"a": 1.2, "b": 0.5, "c": 0.0, "d": -0.6, "e": -1.3},
        n_per_pair=30, tie_rate=0.25, seed=3,
    )
    got = ratings_dict(
        bradley_terry(data, ties=ties, n_boot=0, reference="c")
    )
    ref = choix_fit(data, ties=ties, reference="c")
    for m in "abcde":
        assert got[m] == pytest.approx(ref[m], abs=1e-3)


@pytest.mark.parametrize("ties", ["split", "drop"])
def test_solves_the_score_equations(ties):
    """The definition of the maximum, checked without an optimiser."""
    data = simulate(
        {"a": 1.2, "b": 0.5, "c": 0.0, "d": -0.6, "e": -1.3},
        n_per_pair=30, tie_rate=0.3, seed=11,
    )
    r = bradley_terry(data, ties=ties, n_boot=0)
    residuals = score_residuals(ratings_dict(r), data, ties)
    assert max(abs(v) for v in residuals.values()) < 1e-6


def test_two_models_match_the_closed_form():
    """With two models the maximum is log(wins / losses), in closed form."""
    data = frame([("a", "b", "a")] * 30 + [("a", "b", "b")] * 10)
    got = ratings_dict(bradley_terry(data, n_boot=0, reference="b"))
    assert got["b"] == 0.0
    assert got["a"] == pytest.approx(math.log(30 / 10), abs=1e-8)


def test_two_models_closed_form_with_split_ties():
    """Half credit each way moves the closed form to log(35 / 15)."""
    data = frame(
        [("a", "b", "a")] * 25
        + [("a", "b", "b")] * 5
        + [("a", "b", "tie")] * 20
    )
    got = ratings_dict(
        bradley_terry(data, ties="split", n_boot=0, reference="b")
    )
    assert got["a"] == pytest.approx(math.log(35 / 15), abs=1e-8)


def test_a_symmetric_cycle_gives_every_model_the_same_rating():
    """Nobody is better. The fit has to say so rather than pick a winner."""
    data = frame(
        [("a", "b", "a")] * 5
        + [("b", "c", "b")] * 5
        + [("c", "a", "c")] * 5
    )
    r = bradley_terry(data, n_boot=0)
    for value in r.ratings["rating"]:
        assert value == pytest.approx(0.0, abs=1e-8)


def test_a_balanced_round_robin_gives_every_model_the_same_rating():
    rows = []
    for a, b in [("a", "b"), ("a", "c"), ("b", "c")]:
        rows += [(a, b, a)] * 10 + [(a, b, b)] * 10
    r = bradley_terry(frame(rows), n_boot=0)
    for value in r.ratings["rating"]:
        assert value == pytest.approx(0.0, abs=1e-8)


def test_the_better_model_gets_the_higher_rating():
    data = simulate(
        {"strong": 1.5, "middle": 0.0, "weak": -1.5}, n_per_pair=200, seed=5
    )
    r = bradley_terry(data, n_boot=0)
    assert list(r.ratings["model"]) == ["strong", "middle", "weak"]


def test_ratings_recover_the_generating_values():
    truth = {"a": 1.4, "b": 0.6, "c": -0.2, "d": -1.0}
    data = simulate(truth, n_per_pair=800, seed=2)
    got = ratings_dict(bradley_terry(data, n_boot=0, reference="d"))
    for m in truth:
        assert got[m] == pytest.approx(truth[m] - truth["d"], abs=0.12)


# --------------------------------------------------------------------------
# Return type
# --------------------------------------------------------------------------

def test_returns_a_btresult():
    assert isinstance(bradley_terry(baseball(), n_boot=0), BTResult)


def test_btresult_is_frozen():
    r = bradley_terry(baseball(), n_boot=0)
    with pytest.raises(Exception):
        r.reference = "gpt"


def test_exported_from_the_package():
    assert evalaudit.bradley_terry is bradley_terry
    assert evalaudit.to_elo is to_elo
    assert evalaudit.BTResult is BTResult


def test_summary_is_a_string():
    r = bradley_terry(baseball(), n_boot=200, seed=0)
    assert isinstance(r.summary(), str)
    assert len(r.summary()) > 50


def test_no_em_dashes_anywhere():
    r = bradley_terry(baseball(), n_boot=200, seed=0)
    assert "—" not in r.summary()
    assert "—" not in to_elo(r).summary()
    assert "—" not in bradley_terry(two_islands(), n_boot=0).summary()
    assert "—" not in bradley_terry(undefeated_alpha(), n_boot=0).summary()


# --------------------------------------------------------------------------
# The ratings table
# --------------------------------------------------------------------------

def test_ratings_has_the_columns_the_docstring_promises():
    r = bradley_terry(baseball(), n_boot=200, seed=0)
    assert list(r.ratings.columns) == [
        "model", "rating", "ci_low", "ci_high", "n_comparisons"
    ]


def test_ratings_lists_every_model_once():
    r = bradley_terry(baseball(), n_boot=0)
    assert sorted(r.ratings["model"]) == sorted(BASEBALL_NAMES)
    assert r.n_models == 7


def test_ratings_sorted_by_rating_descending():
    values = list(bradley_terry(baseball(), n_boot=0).ratings["rating"])
    assert values == sorted(values, reverse=True)


def test_ratings_reports_the_comparison_count_per_model():
    r = bradley_terry(baseball(), n_boot=0)
    counts = dict(zip(r.ratings["model"], r.ratings["n_comparisons"]))
    for m in BASEBALL_NAMES:
        assert counts[m] == 78  # six opponents, thirteen comparisons each


def test_comparison_counts_are_unequal_when_the_design_is():
    data = frame(
        [("a", "b", "a")] * 20
        + [("b", "c", "b")] * 5
        + [("a", "c", "c")] * 5
    )
    r = bradley_terry(data, n_boot=0)
    counts = dict(zip(r.ratings["model"], r.ratings["n_comparisons"]))
    assert counts == {"a": 25, "b": 25, "c": 10}


def test_totals_describe_the_frame():
    data = simulate(
        {"a": 0.5, "b": 0.0, "c": -0.5}, n_per_pair=20, tie_rate=0.5, seed=4
    )
    r = bradley_terry(data, ties="split", n_boot=0)
    assert r.n_comparisons == 60
    assert r.n_ties > 0
    assert r.n_dropped == 0
    assert r.n_items == 60
    assert r.n_pairs == 3


def test_dropping_ties_shrinks_the_comparison_count():
    data = simulate(
        {"a": 0.5, "b": 0.0, "c": -0.5}, n_per_pair=20, tie_rate=0.5, seed=4
    )
    split = bradley_terry(data, ties="split", n_boot=0)
    drop = bradley_terry(data, ties="drop", n_boot=0)
    assert drop.n_comparisons == split.n_comparisons - split.n_ties
    assert drop.n_dropped == split.n_ties
    assert drop.n_ties == split.n_ties


# --------------------------------------------------------------------------
# The win matrix
# --------------------------------------------------------------------------

def test_win_matrix_is_the_model_probability():
    r = bradley_terry(baseball(), n_boot=0)
    got = ratings_dict(r)
    for a in BASEBALL_NAMES:
        for b in BASEBALL_NAMES:
            if a == b:
                continue
            expected = 1.0 / (1.0 + math.exp(-(got[a] - got[b])))
            assert r.win_matrix.loc[a, b] == pytest.approx(expected, abs=1e-9)


def test_win_matrix_rows_and_columns_are_the_models_in_rating_order():
    r = bradley_terry(baseball(), n_boot=0)
    order = list(r.ratings["model"])
    assert list(r.win_matrix.index) == order
    assert list(r.win_matrix.columns) == order


def test_win_matrix_complements_to_one():
    r = bradley_terry(baseball(), n_boot=0)
    for a in BASEBALL_NAMES:
        for b in BASEBALL_NAMES:
            if a != b:
                total = r.win_matrix.loc[a, b] + r.win_matrix.loc[b, a]
                assert total == pytest.approx(1.0, abs=1e-12)


def test_win_matrix_diagonal_is_not_a_number():
    r = bradley_terry(baseball(), n_boot=0)
    assert np.isnan(np.diag(r.win_matrix.to_numpy())).all()


def test_win_matrix_is_half_when_the_models_are_level():
    data = frame(
        [("a", "b", "a")] * 5
        + [("b", "c", "b")] * 5
        + [("c", "a", "c")] * 5
    )
    r = bradley_terry(data, n_boot=0)
    off = ~np.eye(3, dtype=bool)
    assert r.win_matrix.to_numpy()[off] == pytest.approx(0.5, abs=1e-8)


# --------------------------------------------------------------------------
# Separability, which is the point
# --------------------------------------------------------------------------

def test_separable_pairs_has_the_columns_the_docstring_promises():
    r = bradley_terry(baseball(), n_boot=400, seed=0)
    assert list(r.separable_pairs.columns) == PAIR_COLUMNS


# The columns of separable_pairs. ci_low and ci_high are the interval on
# ``difference``, the gap from model_a down to model_b.
PAIR_COLUMNS = [
    "model_a", "model_b", "difference", "ci_low", "ci_high",
    "p_a_beats_b", "n_head_to_head",
]


def test_an_empty_pairs_table_still_has_every_column():
    """No interval, and no fit, both leave the table empty. A reader who
    selects ci_low from it should get an empty column, not a KeyError."""
    for r in (
        bradley_terry(baseball(), n_boot=0),
        bradley_terry(two_islands(), n_boot=200, seed=0),
    ):
        assert r.separable_pairs.empty
        assert list(r.separable_pairs.columns) == PAIR_COLUMNS


# ``pairs`` is every pair of models, and separable_pairs is its separable
# rows. The summary talks about the pairs that did not separate, so their
# intervals have to be somewhere a reader can see them.
PAIRS_COLUMNS = PAIR_COLUMNS + ["separable"]


def test_pairs_lists_every_pair_once_with_the_higher_rated_model_first():
    r = bradley_terry(baseball(), n_boot=400, seed=0)
    assert list(r.pairs.columns) == PAIRS_COLUMNS
    assert len(r.pairs) == r.n_pairs == 21
    assert {
        frozenset(pair) for pair in zip(r.pairs["model_a"], r.pairs["model_b"])
    } == {
        frozenset((x, y))
        for i, x in enumerate(BASEBALL_NAMES) for y in BASEBALL_NAMES[i + 1:]
    }
    got = ratings_dict(r)
    for _, row in r.pairs.iterrows():
        assert got[row["model_a"]] >= got[row["model_b"]]
        assert row["difference"] == pytest.approx(
            got[row["model_a"]] - got[row["model_b"]], abs=1e-12
        )
        assert row["ci_low"] < row["ci_high"]
        assert row["separable"] == (row["ci_low"] > 0 or row["ci_high"] < 0)
    gaps = list(r.pairs["difference"])
    assert gaps == sorted(gaps, reverse=True)


def test_separable_pairs_are_the_separable_rows_of_pairs():
    r = bradley_terry(baseball(), n_boot=400, seed=0)
    expected = (
        r.pairs[r.pairs["separable"]]
        .drop(columns="separable")
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(r.separable_pairs, expected)
    assert r.n_separable == int(r.pairs["separable"].sum())


def test_pairs_without_an_interval_still_carry_the_gaps():
    """No resamples, so no interval and nothing separates. The gaps and the
    head-to-head counts are still the fit's, and a reader can see them."""
    r = bradley_terry(baseball(), n_boot=0)
    assert len(r.pairs) == 21
    assert r.pairs["ci_low"].isna().all()
    assert r.pairs["ci_high"].isna().all()
    assert not r.pairs["separable"].any()
    assert (r.pairs["difference"] >= 0).all()
    assert (r.pairs["n_head_to_head"] == 13).all()


def test_pairs_is_empty_without_a_fit():
    for r in (
        bradley_terry(two_islands(), n_boot=200, seed=0),
        bradley_terry(undefeated_alpha(), n_boot=200, seed=0),
    ):
        assert r.pairs.empty
        assert list(r.pairs.columns) == PAIRS_COLUMNS


def test_n_pairs_is_every_pair_of_models():
    assert bradley_terry(baseball(), n_boot=200, seed=0).n_pairs == 21


def direct_refit(credit, reference):
    """Maximum likelihood on one tallied credit matrix, by a general optimiser.

    The reference is pinned at zero, which is a different parameterisation
    from the package's centred one, and the likelihood goes to BFGS with its
    analytic gradient rather than to Newton's method.
    """
    m = credit.shape[0]
    n = credit + credit.T
    earned = credit.sum(axis=1)
    free = [k for k in range(m) if k != reference]

    def objective(theta):
        r = np.zeros(m)
        r[free] = theta
        gap = r[:, None] - r[None, :]
        p = 1.0 / (1.0 + np.exp(-gap))
        loglik = -np.sum(credit * np.logaddexp(0.0, -gap))
        gradient = earned - (n * p).sum(axis=1)
        return -loglik, -gradient[free]

    fit = minimize(
        objective, np.zeros(m - 1), jac=True, method="BFGS",
        options={"gtol": 1e-11, "maxiter": 2000},
    )
    r = np.zeros(m)
    r[free] = fit.x
    return r


def refit_bootstrap_gaps(comparisons, n_boot, seed, confidence=0.95):
    """Percentile intervals on every gap, refitting each resample from scratch.

    Nothing from the package is used. Rows are tallied with np.add.at, each
    resample is fitted by ``direct_refit``, and the gap on a resample is a
    difference of two pinned ratings. Returns ``{(i, j): (low, high)}`` for
    every pair of models in sorted order, on rating i minus rating j.

    The resamples themselves are the same ones the package draws. Every item
    in these fixtures carries one comparison, so resampling items is
    resampling rows, and the draw follows the house convention for bootstrap
    index matrices, ``rng.integers(0, n, size=(n_boot, n))``. That makes this
    an exact check rather than one within Monte Carlo error. If the package
    ever changes how it consumes its generator, this fails first, and the fix
    belongs in the draw here and not in the tolerance.
    """
    models = all_models(comparisons)
    index = {name: k for k, name in enumerate(models)}
    m = len(models)
    a = comparisons["model_a"].map(index).to_numpy()
    b = comparisons["model_b"].map(index).to_numpy()
    tie = np.array([is_tie(w) for w in comparisons["winner"]])
    a_won = (comparisons["winner"] == comparisons["model_a"]).to_numpy()
    credit_a = np.where(tie, 0.5, a_won.astype(float))
    n_rows = len(comparisons)

    draws = np.random.default_rng(seed).integers(
        0, n_rows, size=(n_boot, n_rows)
    )
    fits = []
    for rows in draws:
        credit = np.zeros((m, m))
        np.add.at(credit, (a[rows], b[rows]), credit_a[rows])
        np.add.at(credit, (b[rows], a[rows]), 1.0 - credit_a[rows])
        fits.append(direct_refit(credit, 0))
    fits = np.array(fits)

    tail = 100 * (1 - confidence) / 2
    out = {}
    for i in range(m):
        for j in range(i + 1, m):
            gap = fits[:, i] - fits[:, j]
            out[(models[i], models[j])] = (
                float(np.percentile(gap, tail)),
                float(np.percentile(gap, 100 - tail)),
            )
    return out


def oriented(gaps, top, bottom):
    """The reference interval on top minus bottom, whichever way it is keyed."""
    if (top, bottom) in gaps:
        return gaps[(top, bottom)]
    low, high = gaps[(bottom, top)]
    return -high, -low


def clear_of_zero(gaps):
    """The pairs whose reference interval excludes zero, as frozensets."""
    return {
        frozenset(pair) for pair, (low, high) in gaps.items()
        if low > 0 or high < 0
    }


def listed(result):
    return {
        frozenset((row["model_a"], row["model_b"]))
        for _, row in result.separable_pairs.iterrows()
    }


def overlapping_rating_intervals_rule(result):
    """The pairs the old definition called separable. Used only to show a
    fixture tells the two definitions apart."""
    lo = dict(zip(result.ratings["model"], result.ratings["ci_low"]))
    hi = dict(zip(result.ratings["model"], result.ratings["ci_high"]))
    models = list(result.ratings["model"])
    return {
        frozenset((x, y))
        for i, x in enumerate(models) for y in models[i + 1:]
        if hi[x] < lo[y] or hi[y] < lo[x]
    }


def test_separable_pairs_are_exactly_the_gaps_a_refit_puts_clear_of_zero():
    """The definition, against a bootstrap that shares nothing with the
    package but the draws.

    The fixture also has to tell the new definition from the old one, or a
    return to non-overlapping rating intervals would pass. On this data the
    two disagree, and the last assertion says so.
    """
    r = bradley_terry(baseball(), n_boot=400, seed=0)
    assert r.n_boot_usable == 400
    gaps = refit_bootstrap_gaps(baseball(), n_boot=400, seed=0)

    expected = clear_of_zero(gaps)
    assert listed(r) == expected
    assert r.n_separable == len(expected)
    assert 0 < len(expected) < r.n_pairs
    assert len(r.pairs) == len(gaps)
    for _, row in r.pairs.iterrows():
        low, high = oriented(gaps, row["model_a"], row["model_b"])
        assert row["ci_low"] == pytest.approx(low, abs=1e-6)
        assert row["ci_high"] == pytest.approx(high, abs=1e-6)

    assert overlapping_rating_intervals_rule(r) != expected


def small_trio():
    """Three models, twenty comparisons per pair. a takes 12 of 20 from b, b
    takes 12 of 20 from c, and a takes 16 of 20 from c."""
    return frame(
        [("a", "b", "a")] * 12 + [("a", "b", "b")] * 8
        + [("b", "c", "b")] * 12 + [("b", "c", "c")] * 8
        + [("a", "c", "a")] * 16 + [("a", "c", "c")] * 4
    )


def test_gap_intervals_match_a_direct_refit_on_a_small_case():
    """Sixty comparisons, three hundred resamples, every one refitted by
    BFGS. a over c clears zero and the two adjacent pairs do not. All three
    intervals have to be the reference's to six places, the two that
    include zero as well as the one that does not."""
    r = bradley_terry(small_trio(), n_boot=300, seed=2)
    assert r.n_boot_usable == 300
    gaps = refit_bootstrap_gaps(small_trio(), n_boot=300, seed=2)

    assert listed(r) == clear_of_zero(gaps) == {frozenset(("a", "c"))}
    assert len(r.pairs) == 3
    for _, row in r.pairs.iterrows():
        low, high = oriented(gaps, row["model_a"], row["model_b"])
        assert row["ci_low"] == pytest.approx(low, abs=1e-6)
        assert row["ci_high"] == pytest.approx(high, abs=1e-6)


@pytest.mark.parametrize("resample", ["items", "comparisons"])
def test_two_model_gap_interval_is_the_binomial_quantile(resample):
    """With two models the gap is log(W / (n - W)) in closed form, where W
    is a's wins. Resampling n comparisons, or n items holding one each, makes
    W binomial at the observed rate. The logit is monotone, so the
    percentiles of the gap are the logits of the binomial quantiles.

    Resamples with W at 0 or n have no maximum and are dropped, so the
    quantiles are of the binomial with both ends cut off. At 22 of 26 that
    removes about 1.3% of them, which this exercises.

    22 of 26 is chosen so both quantiles sit well inside one step of that
    binomial's CDF. The nearest step edge is 4.9 standard errors of an
    empirical quantile away at 4000 resamples, so each percentile lands on
    the lattice point itself and the comparison is exact. The design is
    lopsided on purpose. At 8 of 16 the interval is symmetric about zero and
    a gap reported the wrong way round would pass.
    """
    n, w = 26, 22
    data = frame([("a", "b", "a")] * w + [("a", "b", "b")] * (n - w))
    r = bradley_terry(data, n_boot=4000, seed=3, resample=resample)

    k = np.arange(1, n)
    pmf = stats.binom.pmf(k, n, w / n)
    cdf = np.cumsum(pmf / pmf.sum())
    k_low = int(k[np.searchsorted(cdf, 0.025)])
    k_high = int(k[np.searchsorted(cdf, 0.975)])

    assert r.n_boot_usable / r.n_boot == pytest.approx(
        1 - stats.binom.pmf(n, n, w / n) - stats.binom.pmf(0, n, w / n),
        abs=0.005,
    )
    row = r.separable_pairs.set_index(["model_a", "model_b"]).loc[("a", "b")]
    assert row["difference"] == pytest.approx(math.log(w / (n - w)), abs=1e-8)
    assert row["ci_low"] == pytest.approx(
        math.log(k_low / (n - k_low)), abs=1e-9
    )
    assert row["ci_high"] == pytest.approx(
        math.log(k_high / (n - k_high)), abs=1e-9
    )


def test_two_model_gap_interval_agrees_with_woolfs_interval():
    """Woolf's closed-form interval on a log-odds, log(w / l) plus or minus
    z * sqrt(1/w + 1/l), is what the percentile interval approaches as the
    comparisons grow.

    At 1000 comparisons with 700 wins Woolf's half-width is 0.135. Over
    forty seeds at 2000 resamples each end of the bootstrap interval sat
    within 0.012 of Woolf's, with a spread of 0.004. At 3000 resamples the
    spread is smaller again, so 0.02 is about six spreads. This is here to
    catch a wrong scale, a factor like sqrt(2) or a z for the wrong level,
    which moves an end by 0.05 or more. The binomial test above is the exact
    one.
    """
    n, w = 1000, 700
    data = frame([("a", "b", "a")] * w + [("a", "b", "b")] * (n - w))
    r = bradley_terry(data, n_boot=3000, seed=4)
    row = r.separable_pairs.set_index(["model_a", "model_b"]).loc[("a", "b")]

    centre = math.log(w / (n - w))
    half = stats.norm.ppf(0.975) * math.sqrt(1 / w + 1 / (n - w))
    assert row["ci_low"] == pytest.approx(centre - half, abs=0.02)
    assert row["ci_high"] == pytest.approx(centre + half, abs=0.02)


def test_a_pair_whose_rating_intervals_overlap_can_still_separate():
    """The case the old definition got wrong.

    a and b met 300 times and a took 180 of them. Each met c only eight
    times. The gap between a and b is measured well, with an interval near
    0.18 to 0.63. Each rating on its own is measured against the average of
    the field, and that average moves with c, which is barely measured. So
    both rating intervals are wide, and they overlap.

    Overlapping rating intervals establish nothing about the gap. Reading
    them as a pair that cannot be ordered was the old error, and a return to
    that rule fails here.
    """
    data = frame(
        [("a", "b", "a")] * 180 + [("a", "b", "b")] * 120
        + [("a", "c", "a")] * 4 + [("a", "c", "c")] * 4
        + [("b", "c", "b")] * 4 + [("b", "c", "c")] * 4
    )
    r = bradley_terry(data, n_boot=1000, seed=0)
    table = r.ratings.set_index("model")
    assert table.loc["b", "ci_high"] > table.loc["a", "ci_low"], (
        "the fixture no longer has overlapping rating intervals for a and b"
    )

    pairs = r.separable_pairs.set_index(["model_a", "model_b"])
    assert ("a", "b") in pairs.index
    row = pairs.loc[("a", "b")]
    assert 0 < row["ci_low"] < row["difference"] < row["ci_high"]


def test_every_separable_pair_carries_a_gap_interval_clear_of_zero():
    """Higher-rated model first, so every interval in the table sits above
    zero and brackets the gap it is on."""
    r = bradley_terry(baseball(), n_boot=600, seed=1)
    assert not r.separable_pairs.empty
    for _, row in r.separable_pairs.iterrows():
        assert 0 < row["ci_low"] <= row["difference"] <= row["ci_high"]


def test_separable_pairs_names_the_higher_rated_model_first():
    r = bradley_terry(baseball(), n_boot=600, seed=1)
    got = ratings_dict(r)
    for _, row in r.separable_pairs.iterrows():
        assert got[row["model_a"]] > got[row["model_b"]]
        assert row["difference"] > 0


def test_separable_pairs_reports_the_gap_and_the_head_to_head_count():
    r = bradley_terry(baseball(), n_boot=600, seed=1)
    got = ratings_dict(r)
    for _, row in r.separable_pairs.iterrows():
        a, b = row["model_a"], row["model_b"]
        assert row["difference"] == pytest.approx(got[a] - got[b], abs=1e-12)
        assert row["p_a_beats_b"] == pytest.approx(
            r.win_matrix.loc[a, b], abs=1e-12
        )
        assert row["n_head_to_head"] == 13


def test_separable_pairs_sorted_by_gap_descending():
    gaps = list(
        bradley_terry(baseball(), n_boot=600, seed=1).separable_pairs["difference"]
    )
    assert gaps == sorted(gaps, reverse=True)


def test_thin_data_separates_nothing():
    r = bradley_terry(thin_four(), n_boot=400, seed=0)
    assert r.has_interval is True
    assert r.n_separable == 0
    assert r.separable_pairs.empty


def test_wide_gaps_and_plenty_of_data_separate_everything():
    data = simulate(
        {"a": 3.0, "b": 1.0, "c": -1.0, "d": -3.0}, n_per_pair=600, seed=8
    )
    r = bradley_terry(data, n_boot=400, seed=0)
    assert r.n_separable == r.n_pairs == 6


def test_a_six_model_leaderboard_reports_how_many_pairs_are_distinguishable():
    """The finding. Fifteen pairs, and most of them cannot be ordered."""
    truth = {"a": 0.55, "b": 0.35, "c": 0.15, "d": -0.05, "e": -0.3, "f": -0.7}
    r = bradley_terry(simulate(truth, n_per_pair=40, seed=12), n_boot=600, seed=0)
    assert r.n_pairs == 15
    assert 0 < r.n_separable < 15
    assert f"{r.n_separable} of 15 pairs" in r.summary()
    assert "separable" in r.summary().lower()


def test_summary_says_when_nothing_separates():
    r = bradley_terry(thin_four(), n_boot=400, seed=0)
    assert "0 of 6 pairs" in r.summary()


# What separable means, and what not separating means, as the summary puts
# them. Copied out by hand. The old summary said pairs that did not separate
# "cannot be ordered", and that a board ranking them reports "an order the
# data does not carry". Both say the data rules an order out. A gap interval
# that includes zero rules nothing out. What the data fails to do is
# establish the order, so the summary says that and says the models are not
# thereby shown level.
SEPARABLE_MEANS = (
    "meaning the interval on the gap between the two ratings excludes zero."
)
NOT_SHOWN_LEVEL = "That does not mean the models are level."
OLD_OVERREACH = ("do not overlap", "cannot be ordered", "does not carry", "noise")


def test_summary_says_separable_means_the_gap_interval_excludes_zero():
    truth = {"a": 0.55, "b": 0.35, "c": 0.15, "d": -0.05, "e": -0.3, "f": -0.7}
    r = bradley_terry(simulate(truth, n_per_pair=40, seed=12), n_boot=600, seed=0)
    text = r.summary()
    assert f"{r.n_separable} of 15 pairs are separable at 95%, {SEPARABLE_MEANS}" in text
    for phrase in OLD_OVERREACH:
        assert phrase not in text


def test_summary_says_what_the_unseparated_pairs_lack():
    r = bradley_terry(baseball(), n_boot=600, seed=1)
    rest = r.n_pairs - r.n_separable
    assert rest > 1
    text = r.summary()
    assert (
        f"For the other {rest} pairs the interval includes zero, so this data "
        f"does not establish an order for those pairs in either direction. "
        f"{NOT_SHOWN_LEVEL} More comparisons could separate them. A "
        f"leaderboard that puts those models in a line is showing an order "
        f"this data has not established."
    ) in text
    for phrase in OLD_OVERREACH:
        assert phrase not in text


def test_summary_for_one_unseparated_pair_is_singular():
    """Two wide gaps and one narrow one. The narrow pair is the only one
    left, and the sentence has to be about that pair."""
    data = simulate({"a": 2.0, "b": 0.0, "c": -0.05}, n_per_pair=200, seed=3)
    r = bradley_terry(data, n_boot=600, seed=0)
    assert r.n_pairs - r.n_separable == 1, "the fixture stopped leaving one pair"
    assert (
        "For the other 1 pair the interval includes zero, so this data does "
        "not establish an order for that pair in either direction."
    ) in r.summary()


def test_summary_when_nothing_separates_does_not_call_the_order_noise():
    """The old sentence called a ranking on this data "a ranking of noise".
    The data does not show the order is noise. It fails to establish it."""
    text = bradley_terry(thin_four(), n_boot=400, seed=0).summary()
    assert (
        "0 of 6 pairs are separable at 95%, " + SEPARABLE_MEANS
        + " This data does not establish an order for any pair. A ranking "
        "built on it puts the models in a line this data has not established. "
        + NOT_SHOWN_LEVEL + " More comparisons could separate them."
    ) in text
    for phrase in OLD_OVERREACH:
        assert phrase not in text


def test_more_comparisons_separate_more_pairs():
    truth = {"a": 0.6, "b": 0.3, "c": 0.0, "d": -0.3, "e": -0.6}
    thin = bradley_terry(
        simulate(truth, n_per_pair=25, seed=13), n_boot=500, seed=0
    )
    thick = bradley_terry(
        simulate(truth, n_per_pair=400, seed=13), n_boot=500, seed=0
    )
    assert thick.n_separable > thin.n_separable


def test_no_pair_is_separable_without_an_interval():
    r = bradley_terry(baseball(), n_boot=0)
    assert r.has_interval is False
    assert r.n_separable == 0
    assert r.separable_pairs.empty
    assert "no interval" in r.summary().lower()


# --------------------------------------------------------------------------
# The reference model
# --------------------------------------------------------------------------

def test_the_reference_model_reads_zero():
    r = bradley_terry(baseball(), n_boot=0, reference="qwen")
    assert r.reference == "qwen"
    assert ratings_dict(r)["qwen"] == 0.0


def test_default_reference_is_the_most_compared_model():
    data = frame(
        [("a", "b", "a")] * 3
        + [("b", "c", "b")] * 3
        + [("c", "a", "c")] * 3
        + [("b", "c", "c")] * 20
    )
    assert bradley_terry(data, n_boot=0).reference == "b"


def test_default_reference_breaks_ties_alphabetically():
    data = frame([("z", "a", "z")] * 5 + [("a", "z", "a")] * 5)
    assert bradley_terry(data, n_boot=0).reference == "a"


def test_changing_the_reference_shifts_every_rating_by_one_constant():
    first = ratings_dict(bradley_terry(baseball(), n_boot=0, reference="olmo"))
    second = ratings_dict(bradley_terry(baseball(), n_boot=0, reference="gpt"))
    shifts = [first[m] - second[m] for m in BASEBALL_NAMES]
    for s in shifts:
        assert s == pytest.approx(shifts[0], abs=1e-12)
    assert shifts[0] != 0.0


def test_changing_the_reference_leaves_the_win_matrix_alone():
    first = bradley_terry(baseball(), n_boot=0, reference="olmo")
    second = bradley_terry(baseball(), n_boot=0, reference="gpt")
    pd.testing.assert_frame_equal(first.win_matrix, second.win_matrix, atol=1e-12)


def test_changing_the_reference_leaves_separability_alone():
    first = bradley_terry(baseball(), n_boot=600, seed=1, reference="olmo")
    second = bradley_terry(baseball(), n_boot=600, seed=1, reference="gpt")
    assert first.n_separable == second.n_separable > 0
    pd.testing.assert_frame_equal(
        first.separable_pairs, second.separable_pairs, atol=1e-12
    )


def test_changing_the_reference_leaves_every_gap_interval_alone():
    """A gap is a difference of two ratings, so the constant a new reference
    adds to both cancels on every resample. The interval on it cannot move,
    for the pairs that separate and for the ones that do not."""
    first = bradley_terry(baseball(), n_boot=600, seed=1, reference="olmo")
    second = bradley_terry(baseball(), n_boot=600, seed=1, reference="gpt")
    assert len(first.pairs) == 21
    pd.testing.assert_frame_equal(first.pairs, second.pairs, atol=1e-12)


def test_changing_the_reference_shifts_the_intervals_by_the_same_constant():
    """Otherwise the separable count would turn on an arbitrary choice."""
    a = bradley_terry(
        baseball(), n_boot=600, seed=1, reference="olmo"
    ).ratings.set_index("model")
    b = bradley_terry(
        baseball(), n_boot=600, seed=1, reference="gpt"
    ).ratings.set_index("model")
    shift = a.loc["gpt", "rating"] - b.loc["gpt", "rating"]
    for m in BASEBALL_NAMES:
        for column in ("rating", "ci_low", "ci_high"):
            assert a.loc[m, column] - b.loc[m, column] == pytest.approx(
                shift, abs=1e-12
            )


def test_the_reference_model_still_gets_an_interval():
    """Its rating is fixed by convention. Its standing is not known exactly."""
    row = bradley_terry(
        baseball(), n_boot=600, seed=1, reference="olmo"
    ).ratings.set_index("model").loc["olmo"]
    assert row["rating"] == 0.0
    assert row["ci_low"] < 0.0 < row["ci_high"]


def test_summary_says_the_ratings_are_only_differences():
    text = bradley_terry(
        baseball(), n_boot=200, seed=0, reference="olmo"
    ).summary().lower()
    assert "olmo" in text
    assert "difference" in text


def test_docstring_says_the_ratings_are_only_differences():
    assert "difference" in bradley_terry.__doc__.lower()


def test_unknown_reference_is_refused():
    with pytest.raises(ValueError, match="reference"):
        bradley_terry(baseball(), reference="claude", n_boot=0)


# --------------------------------------------------------------------------
# Ties
# --------------------------------------------------------------------------

def test_split_gives_half_credit_to_each_side():
    """Two wins each way plus four ties is a dead heat under split."""
    data = frame(
        [("a", "b", "tie")] * 4
        + [("a", "b", "a")] * 2
        + [("a", "b", "b")] * 2
    )
    r = bradley_terry(data, ties="split", n_boot=0)
    assert list(r.ratings["rating"]) == pytest.approx([0.0, 0.0], abs=1e-9)


def test_drop_discards_ties():
    with_ties = frame(
        [("a", "b", "a")] * 20
        + [("a", "b", "b")] * 10
        + [("a", "b", "tie")] * 40
    )
    without = frame([("a", "b", "a")] * 20 + [("a", "b", "b")] * 10)
    dropped = bradley_terry(with_ties, ties="drop", n_boot=0, reference="b")
    clean = bradley_terry(without, ties="drop", n_boot=0, reference="b")
    assert ratings_dict(dropped)["a"] == pytest.approx(
        ratings_dict(clean)["a"], abs=1e-9
    )


def test_the_tie_policy_materially_changes_the_ratings():
    """Not a cosmetic switch. Splitting ties pulls every model toward level.

    The bar is the sampling error rather than a chosen constant. With 60% of
    the comparisons drawn as ties, the two policies have to put the top
    model further apart than the width of both intervals put together,
    which is to say further apart than the data can explain as noise.
    """
    truth = {"a": 1.5, "b": 0.5, "c": -0.5, "d": -1.5}
    data = simulate(truth, n_per_pair=120, tie_rate=0.6, seed=17)
    split = bradley_terry(data, ties="split", n_boot=400, seed=0, reference="d")
    drop = bradley_terry(data, ties="drop", n_boot=400, seed=0, reference="d")

    s = split.ratings.set_index("model").loc["a"]
    d = drop.ratings.set_index("model").loc["a"]
    spans = (s["ci_high"] - s["ci_low"]) + (d["ci_high"] - d["ci_low"])
    assert abs(d["rating"] - s["rating"]) > spans


def test_split_ratings_are_closer_to_level_than_dropped_ones():
    truth = {"a": 1.5, "b": 0.5, "c": -0.5, "d": -1.5}
    data = simulate(truth, n_per_pair=120, tie_rate=0.6, seed=17)
    split = bradley_terry(data, ties="split", n_boot=0)
    drop = bradley_terry(data, ties="drop", n_boot=0)
    assert np.ptp(split.ratings["rating"].to_numpy()) < np.ptp(
        drop.ratings["rating"].to_numpy()
    )


def test_ties_reported_on_the_result():
    data = simulate(
        {"a": 0.5, "b": 0.0, "c": -0.5}, n_per_pair=30, tie_rate=0.4, seed=6
    )
    assert bradley_terry(data, ties="split", n_boot=0).ties == "split"
    assert bradley_terry(data, ties="drop", n_boot=0).ties == "drop"


def test_summary_names_the_tie_policy():
    data = simulate(
        {"a": 0.5, "b": 0.0, "c": -0.5}, n_per_pair=30, tie_rate=0.4, seed=6
    )
    assert "split" in bradley_terry(data, n_boot=100, seed=0).summary().lower()
    assert "drop" in bradley_terry(
        data, ties="drop", n_boot=100, seed=0
    ).summary().lower()


def test_a_missing_winner_counts_as_a_tie():
    """Spreadsheets record a tie by leaving the cell empty."""
    literal = frame([("a", "b", "tie")] * 4 + [("a", "b", "a")] * 6)
    blank = frame([("a", "b", None)] * 4 + [("a", "b", "a")] * 6)
    first = bradley_terry(literal, n_boot=0, reference="b")
    second = bradley_terry(blank, n_boot=0, reference="b")
    assert first.n_ties == second.n_ties == 4
    assert ratings_dict(first)["a"] == pytest.approx(
        ratings_dict(second)["a"], abs=1e-12
    )


def test_tie_is_matched_without_regard_to_case():
    data = frame([("a", "b", "TIE")] * 4 + [("a", "b", "a")] * 6)
    assert bradley_terry(data, n_boot=0).n_ties == 4


def test_davidson_is_named_as_the_principled_treatment_and_not_built():
    with pytest.raises(NotImplementedError, match="Davidson"):
        bradley_terry(baseball(), ties="davidson", n_boot=0)


def test_the_docstring_points_at_davidson():
    assert "davidson" in bradley_terry.__doc__.lower()


def test_unknown_tie_policy_is_refused():
    with pytest.raises(ValueError, match="ties"):
        bradley_terry(baseball(), ties="ignore", n_boot=0)


def test_dropping_every_row_is_refused():
    with pytest.raises(ValueError, match="tie"):
        bradley_terry(frame([("a", "b", "tie")] * 10), ties="drop", n_boot=0)


# --------------------------------------------------------------------------
# Disconnected comparison graphs
# --------------------------------------------------------------------------

def test_disconnected_graph_yields_no_ratings():
    r = bradley_terry(two_islands(), n_boot=200, seed=0)
    assert r.connected is False
    assert r.has_fit is False
    assert r.ratings["rating"].isna().all()
    assert r.ratings["ci_low"].isna().all()
    assert r.ratings["ci_high"].isna().all()


def test_disconnected_graph_yields_no_win_matrix_and_no_pairs():
    r = bradley_terry(two_islands(), n_boot=200, seed=0)
    assert r.win_matrix.isna().to_numpy().all()
    assert r.separable_pairs.empty
    assert r.n_separable == 0


def test_disconnected_graph_names_the_groups():
    r = bradley_terry(two_islands(), n_boot=0)
    groups = {frozenset(g) for g in r.comparable_groups}
    assert groups == {
        frozenset({"alpha", "beta"}), frozenset({"gamma", "delta"})
    }


def test_disconnected_summary_refuses_to_rank():
    text = bradley_terry(two_islands(), n_boot=200, seed=0).summary().lower()
    assert "never met" in text
    for m in ("alpha", "beta", "gamma", "delta"):
        assert m in text
    assert "rank" in text


def test_disconnected_graph_still_reports_the_comparison_counts():
    r = bradley_terry(two_islands(), n_boot=0)
    counts = dict(zip(r.ratings["model"], r.ratings["n_comparisons"]))
    assert counts == {"alpha": 8, "beta": 8, "gamma": 8, "delta": 8}


def test_a_connected_graph_has_one_group():
    r = bradley_terry(baseball(), n_boot=0)
    assert r.connected is True
    assert len(r.comparable_groups) == 1
    assert set(r.comparable_groups[0]) == set(BASEBALL_NAMES)


def test_three_islands_are_all_named():
    data = frame(
        [
            ("alpha", "beta", "alpha"), ("beta", "alpha", "beta"),
            ("gamma", "delta", "gamma"), ("delta", "gamma", "delta"),
            ("epsilon", "zeta", "epsilon"), ("zeta", "epsilon", "zeta"),
        ]
    )
    assert len(bradley_terry(data, n_boot=0).comparable_groups) == 3


def test_no_resamples_are_drawn_when_there_is_no_fit():
    r = bradley_terry(two_islands(), n_boot=500, seed=0)
    assert r.n_boot_usable == 0
    assert r.has_interval is False


# --------------------------------------------------------------------------
# Connected, and still no maximum. Ford's condition.
# --------------------------------------------------------------------------

def test_an_undefeated_model_has_no_finite_rating():
    r = bradley_terry(undefeated_alpha(), n_boot=200, seed=0)
    assert r.connected is True
    assert r.has_fit is False
    assert r.undefeated == ("alpha",)
    assert r.ratings["rating"].isna().all()


def test_an_undefeated_model_is_named_in_the_summary():
    text = bradley_terry(undefeated_alpha(), n_boot=0).summary().lower()
    assert "never lost" in text
    assert "alpha" in text


def test_a_winless_model_has_no_finite_rating():
    r = bradley_terry(winless_gamma(), n_boot=0)
    assert r.connected is True
    assert r.has_fit is False
    assert r.winless == ("gamma",)
    text = r.summary().lower()
    assert "never won" in text
    assert "gamma" in text


def test_a_perfectly_transitive_round_robin_has_no_maximum():
    """The case people hit first. A clean sweep is not a rating."""
    order = ["a", "b", "c", "d"]
    rows = []
    for i, better in enumerate(order):
        for worse in order[i + 1:]:
            rows += [(better, worse, better)] * 3
    assert bradley_terry(frame(rows), n_boot=0).has_fit is False


def test_a_split_tie_can_restore_the_maximum():
    """Half credit runs both ways, so a tie connects the graph both ways."""
    data = frame(
        list(zip(
            undefeated_alpha()["model_a"],
            undefeated_alpha()["model_b"],
            undefeated_alpha()["winner"],
        ))
        + [("alpha", "beta", "tie")] * 2
    )
    assert bradley_terry(data, ties="split", n_boot=0).has_fit is True
    assert bradley_terry(data, ties="drop", n_boot=0).has_fit is False


def test_a_healthy_fit_reports_no_separation():
    r = bradley_terry(baseball(), n_boot=0)
    assert r.has_fit is True
    assert r.undefeated == ()
    assert r.winless == ()


# --------------------------------------------------------------------------
# The bootstrap
# --------------------------------------------------------------------------

def test_bootstrap_is_deterministic_under_a_seed():
    first = bradley_terry(baseball(), n_boot=200, seed=42)
    second = bradley_terry(baseball(), n_boot=200, seed=42)
    pd.testing.assert_frame_equal(first.ratings, second.ratings)


def test_different_seeds_give_different_intervals():
    first = bradley_terry(baseball(), n_boot=200, seed=1)
    second = bradley_terry(baseball(), n_boot=200, seed=2)
    assert not np.allclose(
        first.ratings["ci_low"].to_numpy(), second.ratings["ci_low"].to_numpy()
    )


def test_bootstrap_brackets_the_estimate():
    r = bradley_terry(baseball(), n_boot=500, seed=0)
    assert (r.ratings["ci_low"] <= r.ratings["rating"]).all()
    assert (r.ratings["rating"] <= r.ratings["ci_high"]).all()


def test_intervals_narrow_with_more_comparisons():
    truth = {"a": 1.0, "b": 0.0, "c": -1.0}
    thin = bradley_terry(
        simulate(truth, n_per_pair=30, seed=21), n_boot=400, seed=0
    )
    thick = bradley_terry(
        simulate(truth, n_per_pair=600, seed=21), n_boot=400, seed=0
    )
    thin_span = (thin.ratings["ci_high"] - thin.ratings["ci_low"]).mean()
    thick_span = (thick.ratings["ci_high"] - thick.ratings["ci_low"]).mean()
    assert thick_span < thin_span / 2


def test_confidence_level_widens_the_interval():
    narrow = bradley_terry(baseball(), n_boot=800, seed=0, confidence=0.80)
    wide = bradley_terry(baseball(), n_boot=800, seed=0, confidence=0.99)
    n = (narrow.ratings["ci_high"] - narrow.ratings["ci_low"]).mean()
    w = (wide.ratings["ci_high"] - wide.ratings["ci_low"]).mean()
    assert w > n
    assert wide.confidence == 0.99


def test_every_model_gets_a_positive_width():
    data = frame([("a", "b", "a")] * 20 + [("a", "b", "b")] * 20)
    r = bradley_terry(data, n_boot=300, seed=0)
    assert ((r.ratings["ci_high"] - r.ratings["ci_low"]) > 0).all()


def test_n_boot_zero_means_no_interval():
    r = bradley_terry(baseball(), n_boot=0)
    assert r.n_boot == 0
    assert r.n_boot_usable == 0
    assert r.ratings["ci_low"].isna().all()
    assert r.ratings["ci_high"].isna().all()
    assert r.has_interval is False


def test_an_interval_never_asked_for_reads_differently_from_a_refused_one():
    never = bradley_terry(baseball(), n_boot=0).summary().lower()
    refused = bradley_terry(double_cycle(), n_boot=500, seed=0).summary().lower()
    assert "no interval" in never and "requested" in never
    assert "no interval" in refused and "resample" in refused
    assert "requested" not in refused


def test_undefined_resamples_are_counted_and_the_interval_refused():
    """Two comparisons on each edge of a ring. A resample missing an edge has
    no maximum.

    All three edges have to be drawn for the ring to close. Six draws hit
    all three edges in 540 of the 729 equally likely ways, so about three
    quarters of the resamples survive. That is below the share this reports
    through.
    """
    r = bradley_terry(double_cycle(), n_boot=2000, seed=0)
    assert r.has_fit is True
    assert r.n_boot == 2000
    assert r.n_boot_usable / r.n_boot == pytest.approx(540 / 729, abs=0.05)
    assert r.has_interval is False
    assert r.ratings["ci_low"].isna().all()
    assert r.n_separable == 0


def test_a_thin_share_of_undefined_resamples_passes_through():
    """The same ring with three comparisons per edge.

    An edge goes missing from a resample with probability (2/3) ** 9 and
    there are three edges, so about 92% of resamples survive. That clears
    the 90% floor, the interval is reported, and the shortfall is still
    recorded.
    """
    data = frame(
        [("a", "b", "a")] * 3
        + [("b", "c", "b")] * 3
        + [("c", "a", "c")] * 3
    )
    r = bradley_terry(data, n_boot=4000, seed=0)
    share = r.n_boot_usable / r.n_boot
    assert share == pytest.approx(0.922, abs=0.02)
    assert MIN_USABLE_SHARE < share < 1.0
    assert r.has_interval is True
    assert r.ratings["ci_low"].notna().all()


def test_healthy_data_uses_every_resample():
    r = bradley_terry(baseball(), n_boot=300, seed=0)
    assert r.n_boot_usable == 300
    assert r.has_interval is True


def test_a_refused_interval_says_how_many_resamples_failed():
    r = bradley_terry(double_cycle(), n_boot=2000, seed=0)
    assert "2000" in r.summary()
    assert str(r.n_boot - r.n_boot_usable) in r.summary()


def test_negative_n_boot_is_refused():
    with pytest.raises(ValueError, match="n_boot"):
        bradley_terry(baseball(), n_boot=-1)


def test_confidence_outside_the_unit_interval_is_refused():
    with pytest.raises(ValueError, match="confidence"):
        bradley_terry(baseball(), confidence=1.5, n_boot=0)


def test_bootstrap_covers_at_the_claimed_rate():
    """Simulation, against the quantity the interval is actually about.

    Each interval is on a rating measured against the average of the field,
    displayed against the reference. So the thing that should land inside it
    95% of the time is the true rating less the true average, moved onto the
    reported scale by the mean of the reported ratings.

    Trials are independent and the five ratings inside a trial are not, so
    the standard error is clustered on the trial. At 120 trials it is about
    0.012. These seeds give 0.923. An implementation with intervals half
    the right width lands near 0.70.

    Band arithmetic. examples/coverage_validation_study.py ran 1,200 trials
    of this design on seed 2416 and measured 0.9440, clustered standard
    error 0.0032. So 0.923 here is a low draw, about 1.8 errors under it.
    An earlier version of this docstring called 0.92 the expected coverage
    at 120 comparisons per pair, and the longer run does not bear that out.
    The band is 0.9440 plus or minus 3.29 times sqrt(0.0116 ** 2 + 0.0032
    ** 2) = 0.0397, so 0.904 to 0.984, a false-alarm rate of 0.001 under a
    normal approximation. The high edge stays at the old 0.98. Power
    against a true coverage moved by 3 and 1.5 points down and 1.5 and 3
    up: 0.24, 0.03, 0.02, 0.23.
    """
    truth = {"a": 1.0, "b": 0.5, "c": 0.0, "d": -0.5, "e": -1.0}
    centre = np.mean(list(truth.values()))
    covered = total = 0
    for k in range(120):
        data = simulate(truth, n_per_pair=120, seed=7000 + k)
        r = bradley_terry(data, n_boot=200, seed=k, reference="c")
        table = r.ratings.set_index("model")
        shift = table["rating"].mean()
        for m in truth:
            total += 1
            target = truth[m] - centre + shift
            if table.loc[m, "ci_low"] <= target <= table.loc[m, "ci_high"]:
                covered += 1
    assert 0.904 <= covered / total <= 0.98


# --------------------------------------------------------------------------
# Resampling items
#
# Supplying item_id says which comparisons were made on the same prompt, and
# judgements of one prompt are correlated. Resampling single comparisons
# treats them as independent. The default resamples whole items, which is the
# cluster bootstrap, and the old behaviour is resample="comparisons".
# --------------------------------------------------------------------------

def spread_over_items(comparisons, n_items):
    """The same comparisons, dealt round-robin onto ``n_items`` item ids."""
    out = comparisons.copy()
    out["item_id"] = [f"p{k % n_items}" for k in range(len(out))]
    return out


def beta_binomial_items(n_items, per_item, icc, rate, seed):
    """Two models, and every item has its own rate for a beating b.

    Item rates are drawn from a beta with mean ``rate`` and with alpha plus
    beta equal to 1 / icc - 1, which makes ``icc`` the intraclass correlation
    between two judgements of the same item. Each item then carries
    ``per_item`` judgements at its own rate. Returns the frame and a's wins
    per item.
    """
    rng = np.random.default_rng(seed)
    total = 1.0 / icc - 1.0
    rates = rng.beta(rate * total, (1 - rate) * total, size=n_items)
    wins = rng.binomial(per_item, rates)
    rows = []
    for k, won in enumerate(wins):
        rows += [(f"p{k}", "a", "b", "a")] * int(won)
        rows += [(f"p{k}", "a", "b", "b")] * int(per_item - won)
    data = pd.DataFrame(rows, columns=["item_id", "model_a", "model_b", "winner"])
    return data, wins


def gap_row(result, top="a", bottom="b"):
    pairs = result.pairs.set_index(["model_a", "model_b"])
    assert (top, bottom) in pairs.index, f"{top} is not rated above {bottom}"
    return pairs.loc[(top, bottom)]


def gap_width(result, top="a", bottom="b"):
    row = gap_row(result, top, bottom)
    return row["ci_high"] - row["ci_low"]


def test_the_default_resamples_items():
    assert bradley_terry(baseball(), n_boot=0).resample == "items"
    assert bradley_terry(
        baseball(), n_boot=0, resample="comparisons"
    ).resample == "comparisons"


def test_unknown_resample_is_refused():
    with pytest.raises(ValueError, match="resample"):
        bradley_terry(baseball(), resample="rows", n_boot=0)


def test_the_item_interval_widens_by_the_square_root_of_the_design_effect():
    """How much wider, and why.

    Eighty items with 32 judgements each, which is the shape of MT-Bench's
    human judgements, and an intraclass correlation of 0.1 between two
    judgements of the same item. The design effect for a mean over clusters
    is 1 + (m - 1) * icc, here 1 + 31 * 0.1 = 4.1. Resampling single
    comparisons treats it as 1. The gap between two models is the logit of
    their win rate, so its standard error scales with the square root of
    that factor, and the item interval should come out about
    sqrt(4.1) = 2.02 times as wide as the comparison interval.

    The design effect this sample realised differs from 4.1 by how the
    eighty item rates happened to fall. So the test measures it from the
    data, as the item count times the spread of the item win rates over the
    binomial variance, and holds the width ratio to within 10% of its square
    root. Across thirty seeds of this design the ratio over that square root
    averaged 0.997 with a spread of 0.025, so 10% is four spreads.
    Weighting rows one at a time instead of by item puts the ratio near 1,
    and drawing items without replacement gives the item interval width
    zero.
    """
    per_item = 32
    data, wins = beta_binomial_items(80, per_item, icc=0.1, rate=0.6, seed=1003)
    items = bradley_terry(data, n_boot=2000, seed=0)
    single = bradley_terry(data, n_boot=2000, seed=1, resample="comparisons")

    rate = wins.sum() / (len(wins) * per_item)
    item_rates = wins / per_item
    design_effect = (
        per_item * np.mean((item_rates - rate) ** 2) / (rate * (1 - rate))
    )
    ratio = gap_width(items) / gap_width(single)

    assert ratio > 1.5
    assert ratio == pytest.approx(math.sqrt(design_effect), rel=0.10)


def test_one_comparison_per_item_gives_the_same_interval_either_way():
    """With one comparison on every item, resampling items is resampling
    comparisons, so the two intervals differ by Monte Carlo error alone.

    The two runs take different seeds. Under one seed they would draw the
    same resamples and the check would say nothing.

    The bounds come from measuring that error. Over fifty data sets of this
    shape at 3000 resamples, two runs on different seeds put the average
    relative difference in gap width across the ten pairs at a spread of
    0.010, never past 0.024, and no single pair differed by more than 0.072.
    The test allows 0.05 on the average, about five spreads, and 0.12 on any
    one pair. Drawing items without replacement gives every resample the
    full data and every interval width zero, a relative difference of 1.
    """
    truth = {"a": 1.2, "b": 0.6, "c": 0.0, "d": -0.6, "e": -1.2}
    data = simulate(truth, n_per_pair=150, seed=41)
    items = bradley_terry(data, n_boot=3000, seed=10)
    single = bradley_terry(data, n_boot=3000, seed=11, resample="comparisons")

    def widths(result):
        table = result.pairs.set_index(["model_a", "model_b"])
        return (table["ci_high"] - table["ci_low"]).sort_index()

    relative = widths(items) / widths(single) - 1.0
    assert len(relative) == 10
    assert abs(relative.mean()) < 0.05
    assert relative.abs().max() < 0.12


def clustered_benchmark(theta, n_items, per_item, tau, seed):
    """Comparisons where every item shifts each model's strength.

    Each item draws one shift per model from a normal with spread ``tau`` on
    the log-odds scale, and every comparison made on that item uses those
    shifts. So comparisons sharing an item are correlated, and more so as
    ``tau`` grows. The pair for each comparison is drawn uniformly.
    """
    rng = np.random.default_rng(seed)
    m = len(theta)
    names = np.array([f"m{k}" for k in range(m)])
    pairs = np.array([(i, j) for i in range(m) for j in range(i + 1, m)])
    items = np.repeat(np.arange(n_items), per_item)
    pick = rng.integers(0, len(pairs), n_items * per_item)
    a, b = pairs[pick, 0], pairs[pick, 1]
    shift = rng.normal(0.0, tau, size=(n_items, m))
    strength = theta[a] + shift[items, a] - theta[b] - shift[items, b]
    a_won = rng.random(len(a)) < 1.0 / (1.0 + np.exp(-strength))
    return pd.DataFrame({
        "item_id": [f"p{k}" for k in items],
        "model_a": names[a],
        "model_b": names[b],
        "winner": np.where(a_won, names[a], names[b]),
    })


def fitted_limit_gaps(theta, tau):
    """Where the fit settles on endless data from ``clustered_benchmark``.

    That is not theta. The chance a beats b on a random item is the logistic
    of the true gap plus a normal with variance 2 * tau ** 2, averaged over
    that normal, and the averaging pulls every win rate toward a half. The
    fit converges to the ratings that reproduce the averaged rates. With
    every pair equally likely, those are the fit to a credit matrix of the
    averaged rates, which Gauss-Hermite quadrature computes and
    ``direct_refit`` fits.
    """
    nodes, weights = np.polynomial.hermite_e.hermegauss(80)
    m = len(theta)
    credit = np.zeros((m, m))
    for i in range(m):
        for j in range(m):
            if i != j:
                shift = theta[i] - theta[j] + math.sqrt(2.0) * tau * nodes
                credit[i, j] = np.sum(
                    weights / (1.0 + np.exp(-shift))
                ) / math.sqrt(2.0 * math.pi)
    r = direct_refit(credit, 0)
    names = [f"m{k}" for k in range(m)]
    return {
        (names[i], names[j]): r[i] - r[j]
        for i in range(m) for j in range(m) if i != j
    }


def test_item_gap_intervals_cover_at_the_claimed_rate_on_clustered_data():
    """Simulation, on data where items make comparisons correlated.

    Five models, 60 items, 20 comparisons per item, and every item shifts
    each model by a normal draw with spread 0.7 on the log-odds scale. The
    target is ``fitted_limit_gaps``, where the fit settles on endless data
    from that process.

    Measured over 150 trials on these seeds the item interval covered 0.930,
    with a standard error of 0.009 clustered on the trial, since the ten
    gaps in a trial are not independent. A percentile bootstrap on 60
    clusters runs a little short of 95%. On the same data the comparison
    bootstrap covered 0.848, with intervals about 78% as wide. That
    shortfall is what the item default exists to fix, and it falls outside
    the band.

    Band arithmetic. examples/coverage_validation_study.py ran 1,500 trials
    of this design on seed 2417 and measured 0.9325, clustered standard
    error 0.0027. The band is 0.9325 plus or minus 3.29 times
    sqrt(0.0090 ** 2 + 0.0027 ** 2) = 0.0310, so 0.901 to 0.964, a
    false-alarm rate of 0.001 under a normal approximation. It replaces 0.89
    to 0.97. Power against a true coverage moved by 3 and 1.5 points down
    and 1.5 and 3 up: 0.44, 0.05, 0.02, 0.41.
    """
    theta = np.array([0.8, 0.4, 0.0, -0.4, -0.8])
    target = fitted_limit_gaps(theta, 0.7)
    covered = total = 0
    for k in range(150):
        data = clustered_benchmark(theta, 60, 20, 0.7, seed=7000 + k)
        r = bradley_terry(data, n_boot=200, seed=k)
        for low, high, a, b in zip(
            r.pairs["ci_low"], r.pairs["ci_high"],
            r.pairs["model_a"], r.pairs["model_b"],
        ):
            total += 1
            if low <= target[(a, b)] <= high:
                covered += 1
    assert total == 150 * 10
    assert 0.901 <= covered / total <= 0.964


def test_copies_of_one_comparison_add_nothing_when_items_are_resampled():
    """The limit of within-item correlation, where every judgement of an item
    is the same judgement.

    Each of 400 items carries nine identical copies of one comparison.
    Resampling items draws the copies together, so it sees 400 comparisons
    with weight nine each, and Bradley-Terry does not move when every credit
    is scaled by the same amount. The item interval on the copies is then the
    comparison interval on the 400 originals. Both draw 400 indices from the
    same seed, so they agree as far as the fit resolves.

    Resampling single comparisons treats the 3600 copies as independent and
    comes out sqrt(9) = 3 times too narrow. Across thirty seeds of this
    design the ratio averaged 2.99 with a spread of 0.08 and stayed inside
    2.82 to 3.15, so the test holds it within 10% of 3. Weighting rows one at
    a time instead of by item makes the item interval the narrow one, a ratio
    of 1.
    """
    won = np.random.default_rng(5).random(400) < 0.62
    originals = pd.DataFrame({
        "item_id": [f"p{k}" for k in range(400)],
        "model_a": "a",
        "model_b": "b",
        "winner": np.where(won, "a", "b"),
    })
    copies = originals.loc[originals.index.repeat(9)].reset_index(drop=True)

    items = bradley_terry(copies, n_boot=2000, seed=7)
    once = bradley_terry(originals, n_boot=2000, seed=7, resample="comparisons")
    single = bradley_terry(copies, n_boot=2000, seed=8, resample="comparisons")

    for column in ("difference", "ci_low", "ci_high"):
        assert gap_row(items)[column] == pytest.approx(
            gap_row(once)[column], abs=1e-8
        )
    assert gap_width(items) / gap_width(single) == pytest.approx(3.0, rel=0.10)


def test_one_item_cannot_carry_an_item_bootstrap():
    """Every comparison was made on the same prompt. Resampling items would
    draw that one item every time, every resample would be the full data,
    and the interval would have width zero. That claims certainty from a
    design with nothing to resample, so it is refused.

    Without resamples the unit does not matter and the fit goes ahead. Asking
    for comparisons to be resampled goes ahead too, since that is a choice
    the caller made with the item id in front of them.
    """
    data = baseball().assign(item_id="only-prompt")
    with pytest.raises(ValueError, match="one item"):
        bradley_terry(data, n_boot=200, seed=0)
    assert bradley_terry(data, n_boot=0).has_fit
    assert bradley_terry(
        data, n_boot=200, seed=0, resample="comparisons"
    ).has_interval


def test_a_missing_item_id_is_refused_by_the_item_bootstrap():
    """A row with no item cannot be kept with the rest of its item, so the
    item bootstrap refuses rather than guess which item it belongs to."""
    data = baseball()
    data.loc[3, "item_id"] = None
    with pytest.raises(ValueError, match="item_id"):
        bradley_terry(data, n_boot=200, seed=0)
    assert bradley_terry(data, n_boot=0).has_fit
    assert bradley_terry(
        data, n_boot=200, seed=0, resample="comparisons"
    ).has_interval


# The sentence the summary adds when comparisons were resampled one at a time
# on data where items carry several. Copied out by hand.
COMPARISONS_RESAMPLED = (
    "The intervals resample single comparisons, and these 273 comparisons "
    "share 26 items."
)


def test_summary_says_when_comparisons_were_resampled_over_shared_items():
    grouped = spread_over_items(baseball(), 26)
    flagged = bradley_terry(grouped, n_boot=300, seed=0, resample="comparisons")
    assert COMPARISONS_RESAMPLED in flagged.summary()
    assert "can run narrow" in flagged.summary()

    by_item = bradley_terry(grouped, n_boot=300, seed=0)
    assert "resample single comparisons" not in by_item.summary()

    one_each = bradley_terry(baseball(), n_boot=300, seed=0, resample="comparisons")
    assert "resample single comparisons" not in one_each.summary()


def test_summary_says_nothing_about_shared_items_when_there_are_no_item_ids():
    """With every item id missing there is nothing to say which comparisons
    share a prompt, and "these 273 comparisons share 0 items" is not a
    sentence anyone should read."""
    data = baseball().assign(item_id=None)
    r = bradley_terry(data, n_boot=300, seed=0, resample="comparisons")
    assert r.has_interval
    assert "resample single comparisons" not in r.summary()
    assert "share 0 items" not in r.summary()


def test_summary_claims_no_shared_items_when_one_item_id_is_missing():
    """Every labelled comparison has an item of its own, and one has no id.

    No two comparisons share anything here. Counting ids against rows gave
    272 items for 273 comparisons, and the summary said "these 273
    comparisons share 272 items".
    """
    data = baseball()
    data.loc[3, "item_id"] = None
    r = bradley_terry(data, n_boot=300, seed=0, resample="comparisons")
    assert r.has_interval
    assert r.n_missing_item_ids == 1
    assert r.n_items == r.n_comparisons - 1
    assert "resample single comparisons" not in r.summary()
    assert "comparisons share" not in r.summary()


def test_summary_counts_only_labelled_comparisons_as_sharing_items():
    grouped = spread_over_items(baseball(), 26)
    grouped.loc[3, "item_id"] = None
    r = bradley_terry(grouped, n_boot=300, seed=0, resample="comparisons")
    assert r.n_missing_item_ids == 1
    assert (
        "The intervals resample single comparisons, and the 272 comparisons "
        "that carry an item id share 26 items."
    ) in r.summary()


def test_to_elo_carries_the_missing_item_id_count():
    data = baseball()
    data.loc[3, "item_id"] = None
    r = bradley_terry(data, n_boot=0, resample="comparisons")
    assert r.n_missing_item_ids == 1
    assert to_elo(r).n_missing_item_ids == 1


def test_to_elo_carries_the_resampling_unit():
    r = bradley_terry(baseball(), n_boot=0, resample="comparisons")
    assert to_elo(r).resample == "comparisons"
    assert to_elo(bradley_terry(baseball(), n_boot=0)).resample == "items"


# --------------------------------------------------------------------------
# Elo
# --------------------------------------------------------------------------

def test_to_elo_rescales_the_ratings():
    r = bradley_terry(baseball(), n_boot=400, seed=0, reference="olmo")
    a = r.ratings.set_index("model")
    b = to_elo(r).ratings.set_index("model")
    for m in BASEBALL_NAMES:
        assert b.loc[m, "rating"] == pytest.approx(
            1500 + a.loc[m, "rating"] * 400 / LOG10, abs=1e-9
        )


def test_to_elo_carries_the_intervals_through():
    r = bradley_terry(baseball(), n_boot=400, seed=0, reference="olmo")
    a = r.ratings.set_index("model")
    b = to_elo(r).ratings.set_index("model")
    for m in BASEBALL_NAMES:
        for column in ("ci_low", "ci_high"):
            assert b.loc[m, column] == pytest.approx(
                1500 + a.loc[m, column] * 400 / LOG10, abs=1e-9
            )


def test_a_four_hundred_point_elo_gap_is_a_ten_to_one_favourite():
    """The definition of the scale, and the reason 400 is the default."""
    data = simulate({"a": LOG10, "b": 0.0}, n_per_pair=4000, seed=31)
    e = to_elo(bradley_terry(data, n_boot=0, reference="b"))
    gap = e.ratings.set_index("model").loc["a", "rating"] - 1500
    assert gap == pytest.approx(400, abs=40)


def test_to_elo_accepts_another_scale_and_base():
    r = bradley_terry(baseball(), n_boot=200, seed=0, reference="olmo")
    e = to_elo(r, scale=200, base=1000)
    assert e.elo_scale == 200
    assert e.elo_base == 1000
    assert e.ratings.set_index("model").loc["gpt", "rating"] == pytest.approx(
        1000 + r.ratings.set_index("model").loc["gpt", "rating"] * 200 / LOG10,
        abs=1e-9,
    )


def test_the_reference_model_reads_the_base():
    e = to_elo(bradley_terry(baseball(), n_boot=200, seed=0, reference="olmo"))
    assert e.ratings.set_index("model").loc["olmo", "rating"] == 1500


def test_to_elo_leaves_the_win_matrix_alone():
    r = bradley_terry(baseball(), n_boot=200, seed=0)
    pd.testing.assert_frame_equal(to_elo(r).win_matrix, r.win_matrix)


def test_to_elo_leaves_separability_alone():
    r = bradley_terry(baseball(), n_boot=600, seed=1)
    e = to_elo(r)
    assert e.n_separable == r.n_separable > 0
    assert list(e.separable_pairs["model_a"]) == list(r.separable_pairs["model_a"])
    assert list(e.separable_pairs["model_b"]) == list(r.separable_pairs["model_b"])


def test_to_elo_rescales_the_pair_gaps():
    r = bradley_terry(baseball(), n_boot=600, seed=1)
    e = to_elo(r)
    for before, after in zip(
        r.separable_pairs["difference"], e.separable_pairs["difference"]
    ):
        assert after == pytest.approx(before * 400 / LOG10, abs=1e-9)


def test_to_elo_rescales_the_gap_intervals():
    """The interval on a gap is in the gap's units, so it stretches with it.
    A positive factor keeps every interval on the side of zero it was on."""
    r = bradley_terry(baseball(), n_boot=600, seed=1)
    e = to_elo(r)
    for table in ("separable_pairs", "pairs"):
        for column in ("difference", "ci_low", "ci_high"):
            for before, after in zip(
                getattr(r, table)[column], getattr(e, table)[column]
            ):
                assert after == pytest.approx(before * 400 / LOG10, abs=1e-9)
    assert (e.separable_pairs["ci_low"] > 0).all()
    assert list(e.pairs["separable"]) == list(r.pairs["separable"])


def test_to_elo_keeps_the_head_to_head_numbers():
    r = bradley_terry(baseball(), n_boot=600, seed=1)
    e = to_elo(r)
    assert list(e.separable_pairs["p_a_beats_b"]) == pytest.approx(
        list(r.separable_pairs["p_a_beats_b"])
    )
    assert list(e.ratings["n_comparisons"]) == list(r.ratings["n_comparisons"])


def test_natural_ratings_are_not_marked_as_elo():
    r = bradley_terry(baseball(), n_boot=0)
    assert r.elo_scale is None
    assert r.elo_base is None
    assert r.is_elo is False
    assert to_elo(r).is_elo is True


def test_elo_summary_names_the_scale_and_the_anchor():
    text = to_elo(
        bradley_terry(baseball(), n_boot=400, seed=0, reference="olmo")
    ).summary()
    assert "Elo" in text
    assert "400" in text
    assert "olmo" in text
    assert "difference" in text.lower()


def test_elo_summary_still_reports_separability():
    r = bradley_terry(baseball(), n_boot=600, seed=1)
    assert f"{r.n_separable} of {r.n_pairs} pairs" in to_elo(r).summary()


def test_converting_twice_is_refused():
    e = to_elo(bradley_terry(baseball(), n_boot=0))
    with pytest.raises(ValueError, match="Elo"):
        to_elo(e)


def test_a_nonpositive_scale_is_refused():
    with pytest.raises(ValueError, match="scale"):
        to_elo(bradley_terry(baseball(), n_boot=0), scale=0)


def test_to_elo_carries_a_failed_fit_through_without_inventing_numbers():
    e = to_elo(bradley_terry(two_islands(), n_boot=0))
    assert e.has_fit is False
    assert e.ratings["rating"].isna().all()
    assert "never met" in e.summary().lower()


def test_to_elo_wants_a_btresult():
    with pytest.raises(ValueError, match="BTResult"):
        to_elo({"a": 1.0})


# --------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------

def test_comparisons_must_be_a_frame():
    with pytest.raises(ValueError, match="DataFrame"):
        bradley_terry([("a", "b", "a")], n_boot=0)


def test_missing_columns_are_named():
    with pytest.raises(ValueError, match="winner"):
        bradley_terry(baseball().drop(columns=["winner"]), n_boot=0)


def test_empty_frame_is_refused():
    data = pd.DataFrame(columns=["item_id", "model_a", "model_b", "winner"])
    with pytest.raises(ValueError, match="empty"):
        bradley_terry(data, n_boot=0)


def test_a_model_against_itself_is_refused():
    with pytest.raises(ValueError, match="itself"):
        bradley_terry(frame([("a", "a", "a"), ("a", "b", "a")]), n_boot=0)


def test_a_winner_that_was_not_on_offer_is_refused():
    with pytest.raises(ValueError, match="not on offer"):
        bradley_terry(frame([("a", "b", "c"), ("a", "b", "a")]), n_boot=0)


def test_a_model_called_tie_is_refused():
    """The word is reserved, so no model can answer to it."""
    with pytest.raises(ValueError, match="tie"):
        bradley_terry(frame([("tie", "b", "tie")] * 5), n_boot=0)


def test_extra_columns_are_ignored():
    data = baseball()
    data["judge"] = "gpt"
    assert bradley_terry(data, n_boot=0).n_models == 7


def test_the_input_frame_is_not_modified():
    data = baseball()
    before = data.copy()
    bradley_terry(data, n_boot=200, seed=0)
    pd.testing.assert_frame_equal(data, before)


def test_row_order_does_not_change_the_fit():
    data = baseball()
    shuffled = data.sample(frac=1.0, random_state=3).reset_index(drop=True)
    a = bradley_terry(data, n_boot=0, reference="olmo")
    b = bradley_terry(shuffled, n_boot=0, reference="olmo")
    pd.testing.assert_frame_equal(a.ratings, b.ratings, atol=1e-10)


# --------------------------------------------------------------------------
# Counts of one
# --------------------------------------------------------------------------

def test_two_models_make_one_pair_in_the_singular():
    """Two models with three wins each and two ties. It said "0 of 1 pairs
    is separable"."""
    r = bradley_terry(record(3, 3, 2), seed=0)
    assert (r.n_pairs, r.n_separable) == (1, 0)
    assert r.has_interval
    assert r.summary() == (
        "Bradley-Terry ratings for 2 models from 8 comparisons (ties split, 2 "
        "of them). 0 of 1 pair is separable at 95%, meaning the interval on "
        "the gap between the two ratings excludes zero. This data does not "
        "establish an order for any pair. A ranking built on it puts the "
        "models in a line this data has not established. That does not mean "
        "the models are level. More comparisons could separate them. The "
        "intervals resample the 8 items, so 8 is the sample size behind "
        "them. Ratings "
        "are anchored on a at 0. Only differences between models mean "
        "anything, and adding the same amount to every rating would change "
        "nothing about the fit or about which pairs separate."
    )


def test_one_separable_pair_takes_a_singular_verb():
    """Three models, six comparisons a pair. b beats a all six times, c
    beats b all six, and a and c split three each, so only c over a
    separates. It said "1 of 3 pairs are separable". The verb follows the
    count of separable pairs, and the noun follows the count of pairs."""
    rows = (
        [("a", "b", "b")] * 6 + [("b", "c", "c")] * 6
        + [("a", "c", "a")] * 3 + [("a", "c", "c")] * 3
    )
    r = bradley_terry(frame(rows), seed=0)
    assert (r.n_pairs, r.n_separable) == (3, 1)
    ordered = r.pairs[r.pairs["separable"]]
    assert list(zip(ordered["model_a"], ordered["model_b"])) == [("c", "a")]
    assert r.summary() == (
        "Bradley-Terry ratings for 3 models from 18 comparisons (ties split). "
        "1 of 3 pairs is separable at 95%, meaning the interval on the gap "
        "between the two ratings excludes zero. Each pair's interval is read "
        "on its own, so across 3 pairs some separations can come from chance. "
        "For the other 2 pairs the "
        "interval includes zero, so this data does not establish an order for "
        "those pairs in either direction. That does not mean the models are "
        "level. More comparisons could separate them. A leaderboard that puts "
        "those models in a line is showing an order this data has not "
        "established. The intervals resample the 18 items, so 18 is the "
        "sample size behind them. Ratings are anchored on a at 0. Only "
        "differences "
        "between models mean anything, and adding the same amount to every "
        "rating would change nothing about the fit or about which pairs "
        "separate."
    )


SEED_WITHOUT_THE_LAST = 3


def test_one_resample_is_counted_in_the_singular():
    """Six comparisons, five one way, and one resample. At this seed it
    misses the sixth comparison and leaves a model unbeaten. It said "1 of 1
    resamples"."""
    assert 5 not in np.random.default_rng(SEED_WITHOUT_THE_LAST).integers(0, 6, 6)
    r = bradley_terry(record(5, 1, 0), n_boot=1, seed=SEED_WITHOUT_THE_LAST)
    assert (r.n_boot, r.n_boot_usable) == (1, 0)
    assert r.summary() == (
        "Bradley-Terry ratings for 2 models from 6 comparisons (ties split). "
        "There is no interval. 1 of 1 resample came back undefined, above the "
        "10% this reports through. A resample that misses a comparison can leave a "
        "model unbeaten inside it, and those resamples are the ones with the "
        "widest ratings, so percentiles of the rest would understate the "
        "spread. Without an interval no pair can be called separable. Ratings "
        "are anchored on a at 0. Only differences between models mean "
        "anything, and adding the same amount to every rating would change "
        "nothing about the fit or about which pairs separate."
    )


@pytest.mark.parametrize("seed", range(3))
def test_one_usable_resample_is_not_counted_as_undefined(seed):
    """Ten comparisons on ten items, five won by a, one by b and four tied,
    and one resample. The resample came back usable, and the interval was
    dropped because a percentile interval needs at least two. The summary
    said "0 of 1 resample came back undefined, above the 10%"."""
    r = bradley_terry(record(5, 1, 4), n_boot=1, seed=seed)
    assert (r.n_boot, r.n_boot_usable, r.has_interval) == (1, 1, False)
    text = r.summary()
    assert "came back undefined" not in text
    assert text.startswith(
        "Bradley-Terry ratings for 2 models from 10 comparisons (ties split, "
        "4 of them). There is no interval. 1 of 1 resample came back usable, "
        "and a percentile interval needs at least two. Run this again with "
        "more resamples, such as 1000. Without an interval no pair can be "
        "called separable. "
    )


def test_the_count_of_undefined_resamples_is_true_for_every_n_boot():
    """Two small records, n_boot from 1 to 12 and ten seeds each. Five wins
    and one loss leave a model unbeaten in some resamples, and five wins,
    one loss and four ties do not. Every count of undefined resamples the
    summary gives is the count of resamples left out, at least one, and
    more than 10% of those drawn. A summary that says one came back usable
    is one where it did and there was only one."""
    import re

    undefined = re.compile(
        r"(\d+) of (\d+) resamples? came back undefined, above the 10%"
    )
    usable = re.compile(r"(\d+) of (\d+) resamples? came back usable")
    counted = 0
    for ties in (0, 4):
        for n_boot in range(1, 13):
            for seed in range(10):
                r = bradley_terry(record(5, 1, ties), n_boot=n_boot, seed=seed)
                text = r.summary()
                for k, n in undefined.findall(text):
                    counted += 1
                    k, n = int(k), int(n)
                    assert (n, k) == (n_boot, n_boot - r.n_boot_usable)
                    assert k >= 1 and 10 * k > n
                for k, n in usable.findall(text):
                    assert (int(k), int(n), r.n_boot_usable) == (1, 1, 1)
                    assert not r.has_interval
    assert counted > 0


def test_a_missing_item_id_on_the_only_comparison_is_singular():
    """One tied comparison with no item id. A tie credits both models, so
    the fit exists and the item bootstrap is reached. It said "1 of 1
    comparisons"."""
    data = pd.DataFrame(
        [(None, "a", "b", "tie")],
        columns=["item_id", "model_a", "model_b", "winner"],
    )
    with pytest.raises(ValueError) as excinfo:
        bradley_terry(data, n_boot=10)
    assert str(excinfo.value) == (
        "item_id is missing on 1 of 1 comparison, the one between 'a' and "
        "'b'. The bootstrap resamples whole items, so it needs to know which "
        "item every comparison belongs to. Fill in the item ids, or pass "
        "resample='comparisons' to resample comparisons one at a time, which "
        "treats every judgement as independent."
    )


def test_one_missing_item_id_among_two_comparisons_is_the_one():
    """One win each way, so the fit exists and the item bootstrap is
    reached. The second comparison has no item id. It said "the first
    between", which points at one of several when only one is missing."""
    data = pd.DataFrame(
        [("q1", "a", "b", "a"), (None, "a", "b", "b")],
        columns=["item_id", "model_a", "model_b", "winner"],
    )
    with pytest.raises(ValueError) as excinfo:
        bradley_terry(data, n_boot=10)
    assert str(excinfo.value) == (
        "item_id is missing on 1 of 2 comparisons, the one between 'a' and "
        "'b'. The bootstrap resamples whole items, so it needs to know which "
        "item every comparison belongs to. Fill in the item ids, or pass "
        "resample='comparisons' to resample comparisons one at a time, which "
        "treats every judgement as independent."
    )


def test_two_missing_item_ids_name_the_first():
    data = pd.DataFrame(
        [(None, "a", "b", "a"), (None, "a", "b", "b")],
        columns=["item_id", "model_a", "model_b", "winner"],
    )
    with pytest.raises(ValueError) as excinfo:
        bradley_terry(data, n_boot=10)
    assert str(excinfo.value) == (
        "item_id is missing on 2 of 2 comparisons, the first between 'a' and "
        "'b'. The bootstrap resamples whole items, so it needs to know which "
        "item every comparison belongs to. Fill in the item ids, or pass "
        "resample='comparisons' to resample comparisons one at a time, which "
        "treats every judgement as independent."
    )


# --------------------------------------------------------------------------
# 0.7.0 regressions
#
# Each test below was run against the 0.6.0 code before the fix, and the
# failures are recorded in outputs/release-0.7.0/evidence/wave1-D.md. Every
# reference value comes from code in this file written from the definition,
# from scipy, or from a closed form. None comes from the function under test.
# --------------------------------------------------------------------------

import evalaudit.pairwise as pairwise  # noqa: E402
from scipy.sparse import csr_matrix  # noqa: E402
from scipy.sparse.csgraph import (  # noqa: E402
    breadth_first_order,
    connected_components,
)


def traversal_reach(adjacency):
    """Reachability by breadth-first search from every node, one at a time.

    scipy's traversal on a sparse graph, with no matrix products anywhere,
    so it shares nothing with the package's closure but the answer. A node
    always reaches itself.
    """
    m = len(adjacency)
    graph = csr_matrix(np.asarray(adjacency, dtype=np.int8))
    out = np.zeros((m, m), dtype=bool)
    for start in range(m):
        found = breadth_first_order(
            graph, start, directed=True, return_predecessors=False
        )
        out[start, found] = True
    return out


def hub_adjacency(m):
    """Two hubs, 0 and m - 1, that each played all m - 2 spokes and never
    played each other. Hub to hub runs through exactly m - 2 spokes, so at
    m = 258 the number of two-step paths between the hubs is 256."""
    adj = np.zeros((m, m), dtype=bool)
    adj[0, 1:m - 1] = adj[1:m - 1, 0] = True
    adj[m - 1, 1:m - 1] = adj[1:m - 1, m - 1] = True
    return adj


def hub_names(m):
    return [f"m{k:03d}" for k in range(m)]


def hub_frame(m):
    """The hub design as comparisons. Every spoke splits one win each way
    with each hub, so every model has a finite rating."""
    names = hub_names(m)
    rows = []
    for s in names[1:m - 1]:
        for h in (names[0], names[m - 1]):
            rows += [(h, s, h), (h, s, s)]
    return frame(rows)


def ring_frame(m):
    """The first hub beat every spoke, every spoke beat the last hub, and the
    last hub beat the first. Every model reaches every other through wins,
    so the maximum exists. The first hub reaches the last through exactly
    m - 2 spokes."""
    names = hub_names(m)
    first, last = names[0], names[m - 1]
    rows = [(first, s, first) for s in names[1:m - 1]]
    rows += [(s, last, s) for s in names[1:m - 1]]
    rows += [(last, first, last)]
    return frame(rows)


@pytest.mark.parametrize("m", [255, 256, 257, 258, 514])
def test_reachability_matches_a_traversal_at_and_past_256_models(m):
    """EA-020. The closure multiplied uint8 matrices, which count modulo 256.

    A count of two-step paths that lands on a multiple of 256 wrapped to
    zero and read as no path. Below 258 models no count between two models
    that are not yet joined can reach 256, so 255, 256 and 257 were already
    right and are kept as guards. 258 and 514 put exactly 256 and 512 paths
    between the hubs.
    """
    adj = hub_adjacency(m)
    expected = traversal_reach(adj)
    assert expected.all()
    n_groups, _ = connected_components(adj, directed=False)
    assert n_groups == 1
    reach = pairwise._reachable(adj[None])[0]
    assert np.array_equal(reach, expected)


def test_a_258_model_hub_is_one_connected_group():
    """EA-020 through the public function. It said 2 groups that never met."""
    data = hub_frame(258)
    played = np.zeros((258, 258), dtype=bool)
    index = {name: k for k, name in enumerate(hub_names(258))}
    for a, b in zip(data["model_a"], data["model_b"]):
        played[index[a], index[b]] = played[index[b], index[a]] = True
    assert connected_components(played, directed=False)[0] == 1

    r = bradley_terry(data, n_boot=0)
    assert r.connected is True
    assert len(r.comparable_groups) == 1
    assert r.has_fit is True
    assert "never met" not in r.summary()


def test_a_258_model_ring_of_wins_meets_fords_condition():
    """EA-020 in Ford's condition. Every model reaches every other through
    wins, which scipy confirms, and the fit has to exist. It named all 258
    models as never having lost."""
    data = ring_frame(258)
    names = hub_names(258)
    index = {name: k for k, name in enumerate(names)}
    beat = np.zeros((258, 258), dtype=bool)
    for a, b, w in zip(data["model_a"], data["model_b"], data["winner"]):
        loser = b if w == a else a
        beat[index[w], index[loser]] = True
    assert connected_components(beat, directed=True, connection="strong")[0] == 1

    r = bradley_terry(data, n_boot=0)
    assert r.connected is True
    assert r.undefeated == ()
    assert r.winless == ()
    assert r.has_fit is True


def test_the_resample_check_sees_a_258_model_hub_as_usable():
    """EA-020 in the bootstrap. The usability check runs the same closure
    on a stack of resamples, and the hub design called every one unusable."""
    adj = hub_adjacency(258).astype(float)
    stack = np.stack([adj, adj * 2.0, adj])
    assert pairwise._usable(stack).all()


def random_graphs(m, seed):
    """A stack of directed graphs of one size, of the shapes that matter.

    Sparse, dense, split into two blocks, one with a model that never won (a
    zero row) and one with a model that never lost (a zero column).
    """
    rng = np.random.default_rng(seed)
    sparse = rng.random((m, m)) < 1.5 / m
    dense = rng.random((m, m)) < 0.5
    split = rng.random((m, m)) < 0.3
    half = m // 2
    split[:half, half:] = False
    split[half:, :half] = False
    no_win = rng.random((m, m)) < 0.2
    no_win[0, :] = False
    no_loss = rng.random((m, m)) < 0.2
    no_loss[:, 1] = False
    stack = np.stack([sparse, dense, split, no_win, no_loss])
    for g in stack:
        np.fill_diagonal(g, False)
    return stack


@pytest.mark.parametrize("m,seed", [(3, 0), (7, 1), (40, 2), (260, 3), (300, 4)])
def test_reachability_matches_a_traversal_on_assorted_graphs(m, seed):
    """EA-020. The closure on a whole stack at once, the shape the bootstrap
    hands it, against a traversal of each graph on its own."""
    stack = random_graphs(m, seed)
    reach = pairwise._reachable(stack)
    assert reach.shape == stack.shape
    for k, graph in enumerate(stack):
        assert np.array_equal(reach[k], traversal_reach(graph)), k


def test_reachability_in_a_long_chain_needs_every_squaring():
    """A path through all m models is the longest any closure has to find."""
    m = 300
    chain = np.zeros((m, m), dtype=bool)
    chain[np.arange(m - 1), np.arange(1, m)] = True
    reach = pairwise._reachable(chain[None])[0]
    assert np.array_equal(reach, np.triu(np.ones((m, m), dtype=bool)))


def forced_newton_cap(monkeypatch, steps):
    monkeypatch.setattr(pairwise, "_MAX_NEWTON", steps)


def test_a_fit_that_runs_out_of_newton_steps_is_refused(monkeypatch):
    """EA-021. With one Newton step allowed, the full-data fit cannot reach
    the maximum on the baseball table. It used to hand back the one-step
    numbers as if they were the ratings."""
    forced_newton_cap(monkeypatch, 1)
    r = bradley_terry(baseball(), n_boot=50, seed=0)
    assert r.converged is False
    assert r.has_fit is False
    assert r.ratings["rating"].isna().all()
    assert r.pairs.empty
    assert r.n_boot_usable == 0
    text = r.summary()
    assert text.startswith("No ratings.")
    assert "did not converge" in text
    assert to_elo(r).converged is False


def test_a_converged_fit_says_so():
    r = bradley_terry(baseball(), n_boot=0)
    assert r.converged is True
    assert r.has_fit is True
    assert to_elo(r).converged is True


def two_model_record(wins, losses):
    return frame([("a", "b", "a")] * wins + [("a", "b", "b")] * losses)


def test_unconverged_resamples_are_counted_and_set_aside(monkeypatch):
    """EA-021 in the bootstrap. Two models, a takes 33 of 40.

    The full fit lands on log(33 / 7) and the cap is set just high enough
    for it. A resample is undefined when a won all 40 or none, which is
    counted here from the draws with no fitting. Resamples with a more
    lopsided record than the data need more Newton steps than the cap allows.
    Every resample has to be one of usable, undefined or unconverged, and
    the unconverged ones must not reach the percentiles. They are under a
    tenth of the resamples, so there is an interval to check.
    """
    data = two_model_record(33, 7)
    steps = 0
    while True:
        steps += 1
        forced_newton_cap(monkeypatch, steps)
        if bradley_terry(data, n_boot=0).converged:
            break
    r = bradley_terry(data, n_boot=2000, seed=3, resample="comparisons")
    assert r.converged is True

    a_won = (data["winner"] == "a").to_numpy()
    draws = np.random.default_rng(3).integers(0, 40, size=(2000, 40))
    wins = a_won[draws].sum(axis=1)
    undefined = int(((wins == 0) | (wins == 40)).sum())

    assert r.n_boot_unconverged > 0
    assert r.n_boot_usable + r.n_boot_unconverged + undefined == 2000
    assert "did not converge" in r.summary()

    # Every kept resample solved its own score equation, so its gap is the
    # closed form log(W / (n - W)). The further that is from zero the more
    # steps it takes, so the ones set aside are the most lopsided.
    defined = (wins > 0) & (wins < 40)
    gaps = np.log(wins[defined] / (40 - wins[defined]))
    kept = gaps[np.argsort(np.abs(gaps))][:r.n_boot_usable]
    low, high = np.percentile(kept, [2.5, 97.5])
    assert high < np.percentile(gaps, 97.5) - 0.1
    assert r.has_interval
    row = r.pairs.iloc[0]
    assert row["ci_low"] == pytest.approx(low, abs=1e-7)
    assert row["ci_high"] == pytest.approx(high, abs=1e-7)


def test_the_default_cap_converges_every_resample_on_ordinary_data():
    r = bradley_terry(baseball(), n_boot=300, seed=0)
    assert r.n_boot_unconverged == 0
    assert r.n_boot_usable == 300
    assert "did not converge" not in r.summary()


@pytest.mark.parametrize("wins", [10, 1000, 100000])
def test_a_lopsided_two_model_record_converges_to_the_closed_form(wins):
    """Hard but convergent. a beats b wins times and loses once, and the
    gap is log(wins) exactly."""
    r = bradley_terry(two_model_record(wins, 1), n_boot=0, reference="b")
    assert r.converged is True
    assert ratings_dict(r)["a"] == pytest.approx(math.log(wins), abs=1e-9)


def chain_credit(m, big):
    """Each model beats the next ``big`` times and loses to it once."""
    credit = np.zeros((m, m))
    for k in range(m - 1):
        credit[k, k + 1] = big
        credit[k + 1, k] = 1.0
    return credit


def dense_credit(m, per_pair, seed):
    """Expected credits for a round robin of ``per_pair`` comparisons a pair
    at random true ratings. Big enough that the absolute gradient tolerance
    sits below what double precision can resolve."""
    theta = np.random.default_rng(seed).normal(size=m)
    p = 1.0 / (1.0 + np.exp(-(theta[:, None] - theta[None, :])))
    credit = per_pair * p
    np.fill_diagonal(credit, 0.0)
    return credit


@pytest.mark.parametrize(
    "credit",
    [
        chain_credit(10, 1e5),
        chain_credit(10, 1e6),
        dense_credit(20, 1e5, 0),
        dense_credit(100, 1e4, 1),
    ],
    ids=["chain-1e5", "chain-1e6", "dense-20x1e5", "dense-100x1e4"],
)
def test_hard_but_convergent_designs_converge(credit):
    """Hard but convergent, checked against BFGS on the same credits.

    The two dense boards are the shape of a large public arena. On them the
    gradient never gets under 1e-11, because the credits are millions and
    double precision resolves them to about 1e-10. The fit is at the maximum
    all the same, and it has to say so. Each chain is a
    run of near sweeps, with gaps of log(1e5) and log(1e6) between
    neighbours.
    """
    r, ok = pairwise._fit(credit[None])
    assert ok.tolist() == [True]
    rating = r[0] - r[0][0]
    if credit.shape[0] == 10:
        steps = np.log(credit[np.arange(9), np.arange(1, 10)])
        expected = -np.concatenate([[0.0], np.cumsum(steps)])
        assert rating == pytest.approx(expected, abs=1e-6)
    else:
        reference = direct_refit(credit / credit.max(), 0)
        assert rating == pytest.approx(reference, abs=1e-5)


def test_a_record_double_precision_cannot_resolve_is_flagged():
    """Three models, each beating the next 1e60 times to once. The maximum
    exists, 138 log-odds apart. The Hessian entries are of order 1e59, so
    the 1/m that fills in its flat direction is lost to rounding beside
    them, and the matrix stays singular. The first Newton step has no
    solution, and the fit has to report that it did not converge rather
    than hand back where it stopped. Running out of Newton steps is tested
    through forced_newton_cap.
    """
    r, ok = pairwise._fit(chain_credit(3, 1e60)[None])
    assert ok.tolist() == [False]


def test_a_chain_of_trillion_to_one_sweeps_reaches_its_maximum():
    """At those odds a win probability is one to within 1e-12. Subtracting
    wins from expected wins lost the answer in rounding, and the fit was
    reported as not converged. The maximum is log(1e12) between
    neighbours."""
    r, ok = pairwise._fit(chain_credit(3, 1e12)[None])
    assert ok.tolist() == [True]
    assert -np.diff(r[0]) == pytest.approx([math.log(1e12)] * 2, abs=1e-9)


def test_one_resample_that_never_settles_does_not_hold_up_the_rest():
    """A block mixing an unresolvable record with an ordinary one. The
    ordinary one converges and gives the same ratings it gives alone."""
    easy = chain_credit(3, 3.0)
    hard = chain_credit(3, 1e60)
    alone, ok_alone = pairwise._fit(easy[None])
    mixed, ok = pairwise._fit(np.stack([hard, easy]))
    assert ok.tolist() == [False, True]
    assert ok_alone.tolist() == [True]
    assert mixed[1] == pytest.approx(alone[0], abs=1e-12)


# EA-022. What item_id is.

def test_docstring_says_item_id_is_the_sampling_cluster():
    doc = " ".join(bradley_terry.__doc__.split())
    assert "sampling cluster" in doc
    assert "resampled together" in doc
    assert "no comparison id" in doc


def clustered_frame(seed=0):
    return clustered_benchmark(
        np.array([0.6, 0.2, -0.2, -0.6]), n_items=40, per_item=12, tau=0.5,
        seed=seed,
    )


def test_reordered_rows_leave_the_point_fit_identical():
    data = clustered_frame()
    shuffled = data.sample(frac=1.0, random_state=11).reset_index(drop=True)
    a = bradley_terry(data, n_boot=200, seed=0)
    b = bradley_terry(shuffled, n_boot=200, seed=0)
    pd.testing.assert_frame_equal(
        a.ratings[["model", "rating", "n_comparisons"]],
        b.ratings[["model", "rating", "n_comparisons"]],
        atol=1e-10,
    )


def first_appearance_order(data):
    return list(dict.fromkeys(data["item_id"]))


def test_rows_shuffled_inside_the_item_order_give_identical_intervals():
    """Items are numbered in the order they first appear. Moving rows around
    without changing that order leaves every draw the same, so the
    intervals agree to rounding."""
    data = clustered_frame()
    order = first_appearance_order(data)
    shuffled = data.sample(frac=1.0, random_state=5)
    rank = {item: k for k, item in enumerate(order)}
    regrouped = shuffled.assign(
        _rank=shuffled["item_id"].map(rank)
    ).sort_values("_rank", kind="mergesort").drop(columns="_rank")
    assert first_appearance_order(regrouped) == order
    assert not regrouped.index.equals(data.index)

    a = bradley_terry(data, n_boot=300, seed=4)
    b = bradley_terry(regrouped.reset_index(drop=True), n_boot=300, seed=4)
    for column in ("difference", "ci_low", "ci_high"):
        assert np.allclose(a.pairs[column], b.pairs[column], atol=1e-9)


def test_reordering_the_items_moves_intervals_by_monte_carlo_error_only():
    """Shuffling rows renumbers the items, so a seed draws different items
    and the intervals move by Monte Carlo error.

    The bounds come from measuring that error. Over 30 data sets of this
    shape at 2000 resamples, a shuffled copy against the original on one
    seed put the average relative difference in gap width across the six
    pairs at a spread of 0.017, never past 0.035, and no single pair
    differed by more than 0.100. The test allows 0.06 on the average, about
    3.5 spreads, and 0.15 on any one pair. A change that made the item
    numbering feed into the fit would move the point estimates, which the
    test above pins exactly."""
    data = clustered_frame(seed=2)
    shuffled = data.sample(frac=1.0, random_state=9).reset_index(drop=True)
    assert first_appearance_order(shuffled) != first_appearance_order(data)
    a = bradley_terry(data, n_boot=2000, seed=1)
    b = bradley_terry(shuffled, n_boot=2000, seed=1)

    def widths(result):
        table = result.pairs.set_index(["model_a", "model_b"])
        return (table["ci_high"] - table["ci_low"]).sort_index()

    relative = widths(b) / widths(a) - 1.0
    assert len(relative) == 6
    assert abs(relative.mean()) < 0.06
    assert relative.abs().max() < 0.15


def test_duplicate_rows_are_counted_as_separate_judgements():
    """There is no comparison id, so two identical rows are two judgements.
    Doubling every row doubles the counts and leaves the fit where it was,
    and with items resampled the intervals are the same draws on doubled
    credits."""
    data = clustered_frame()
    doubled = pd.concat([data, data], ignore_index=True)
    a = bradley_terry(data, n_boot=300, seed=6)
    b = bradley_terry(doubled, n_boot=300, seed=6)
    assert b.n_comparisons == 2 * a.n_comparisons
    assert b.n_items == a.n_items
    assert list(b.ratings["n_comparisons"]) == [
        2 * n for n in a.ratings["n_comparisons"]
    ]
    for column in ("difference", "ci_low", "ci_high"):
        assert np.allclose(a.pairs[column], b.pairs[column], atol=1e-8)


def strongly_connected(credit):
    beat = credit > 0
    return traversal_reach(beat).all()


def item_bootstrap_by_hand(comparisons, n_boot, seed, confidence=0.95):
    """A cluster bootstrap written from the definition.

    Items are numbered in order of first appearance, each resample draws
    that many item numbers with the house draw, every row of a drawn item is
    tallied once per draw by a loop, undefined resamples are dropped by a
    traversal, and each kept one is fitted by BFGS.
    """
    models = all_models(comparisons)
    index = {name: k for k, name in enumerate(models)}
    m = len(models)
    items = first_appearance_order(comparisons)
    rows_of = {item: [] for item in items}
    for item, a, b, w in zip(
        comparisons["item_id"], comparisons["model_a"],
        comparisons["model_b"], comparisons["winner"],
    ):
        share = 0.5 if is_tie(w) else float(w == a)
        rows_of[item].append((index[a], index[b], share))

    draws = np.random.default_rng(seed).integers(
        0, len(items), size=(n_boot, len(items))
    )
    fits = []
    for picks in draws:
        credit = np.zeros((m, m))
        for k in picks:
            for i, j, share in rows_of[items[k]]:
                credit[i, j] += share
                credit[j, i] += 1.0 - share
        if strongly_connected(credit):
            fits.append(direct_refit(credit, 0))
    fits = np.array(fits)

    tail = 100 * (1 - confidence) / 2
    out = {}
    for i in range(m):
        for j in range(i + 1, m):
            gap = fits[:, i] - fits[:, j]
            out[(models[i], models[j])] = (
                float(np.percentile(gap, tail)),
                float(np.percentile(gap, 100 - tail)),
            )
    return out, len(fits)


def test_unbalanced_items_match_a_cluster_bootstrap_written_by_hand():
    """Items carrying 1 to 60 comparisons each. The package's intervals have
    to be the hand-written cluster bootstrap's on the same draws."""
    rng = np.random.default_rng(12)
    sizes = [1, 1, 2, 3, 5, 8, 13, 21, 34, 60, 2, 4, 9, 17, 1, 40]
    theta = {"a": 0.5, "b": 0.0, "c": -0.4}
    names = list(theta)
    rows = []
    for k, size in enumerate(sizes):
        for _ in range(size):
            i, j = rng.choice(3, size=2, replace=False)
            a, b = names[i], names[j]
            p = 1.0 / (1.0 + math.exp(-(theta[a] - theta[b])))
            rows.append((f"item{k}", a, b, a if rng.random() < p else b))
    data = pd.DataFrame(rows, columns=["item_id", "model_a", "model_b", "winner"])

    r = bradley_terry(data, n_boot=200, seed=8)
    gaps, kept = item_bootstrap_by_hand(data, n_boot=200, seed=8)
    assert r.n_boot_usable == kept
    assert r.has_interval
    for _, row in r.pairs.iterrows():
        low, high = oriented(gaps, row["model_a"], row["model_b"])
        assert row["ci_low"] == pytest.approx(low, abs=1e-6)
        assert row["ci_high"] == pytest.approx(high, abs=1e-6)


@pytest.mark.parametrize("missing", [None, float("nan"), pd.NA])
def test_every_kind_of_missing_item_id_is_refused_with_the_count(missing):
    data = baseball().astype({"item_id": object})
    data.loc[[3, 7], "item_id"] = missing
    with pytest.raises(ValueError) as excinfo:
        bradley_terry(data, n_boot=10, seed=0)
    message = str(excinfo.value)
    assert message.startswith("item_id is missing on 2 of 273 comparisons")
    assert "resample='comparisons'" in message


# EA-026. Resample counts and the Elo scale.

@pytest.mark.parametrize("n_boot", [True, False, 10.5, 200.0, "200"])
def test_n_boot_that_is_not_a_whole_number_is_refused(n_boot):
    with pytest.raises(ValueError, match="n_boot must be"):
        bradley_terry(baseball(), n_boot=n_boot, seed=0)


def test_n_boot_as_a_numpy_integer_is_accepted():
    r = bradley_terry(baseball(), n_boot=np.int64(50), seed=0)
    assert r.n_boot == 50
    assert type(r.n_boot) is int


@pytest.mark.parametrize("scale", [float("nan"), float("inf"), -400.0, 0.0])
def test_a_scale_that_is_not_a_finite_positive_number_is_refused(scale):
    with pytest.raises(ValueError, match="scale must be"):
        to_elo(bradley_terry(baseball(), n_boot=0), scale=scale)


@pytest.mark.parametrize("base", [float("nan"), float("inf")])
def test_a_base_that_is_not_finite_is_refused(base):
    with pytest.raises(ValueError, match="base must be"):
        to_elo(bradley_terry(baseball(), n_boot=0), base=base)


# NEW-06. Model names.

@pytest.mark.parametrize("missing", [None, float("nan")])
@pytest.mark.parametrize("column", ["model_a", "model_b"])
def test_a_missing_model_name_is_refused(column, missing):
    data = baseball().astype({column: object})
    data.loc[5, column] = missing
    with pytest.raises(ValueError) as excinfo:
        bradley_terry(data, n_boot=0)
    message = str(excinfo.value)
    assert message.startswith(f"{column} must name a model on every row")
    assert "1 of 273 rows" in message


def test_mixed_types_of_model_name_are_refused():
    data = frame([(1, "b", 1), ("b", 1, "b")])
    with pytest.raises(ValueError) as excinfo:
        bradley_terry(data, n_boot=0)
    message = str(excinfo.value)
    assert message.startswith("model names must all be text or all be numbers")
    assert "astype(str)" in message


def test_booleans_mixed_with_numbers_are_refused():
    """True equals 1 in Python, so the two would merge into one model."""
    data = frame([(True, 2, True), (2, True, 2), (1, 2, 1)])
    with pytest.raises(ValueError, match="model names must all be"):
        bradley_terry(data, n_boot=0)


def test_numbered_models_are_fine():
    data = frame([(1, 2, 1), (2, 3, 2), (3, 1, 3), (1, 2, 2)])
    r = bradley_terry(data, n_boot=0)
    assert r.has_fit
    assert sorted(r.ratings["model"]) == [1, 2, 3]


# EA-025. A blank winner.

def test_docstring_says_a_blank_winner_is_read_as_a_tie():
    doc = " ".join(bradley_terry.__doc__.split())
    assert "A missing winner is read as a tie" in doc


def test_summary_counts_the_rows_with_no_winner():
    blank = frame([("a", "b", None)] * 3 + [("a", "b", "a")] * 6
                  + [("a", "b", "b")] * 2 + [("a", "b", "tie")])
    r = bradley_terry(blank, n_boot=0)
    assert r.n_ties == 4
    assert r.n_missing_winners == 3
    assert (
        "3 rows had no winner recorded and were counted as ties. If a blank "
        "means the judgement was never made, drop those rows before fitting."
    ) in r.summary()
    assert to_elo(r).n_missing_winners == 3


def test_one_blank_winner_is_singular():
    r = bradley_terry(
        frame([("a", "b", float("nan"))] + [("a", "b", "a")] * 2
              + [("a", "b", "b")]),
        n_boot=0,
    )
    assert r.n_missing_winners == 1
    assert "1 row had no winner recorded and was counted as a tie." in r.summary()


def test_no_blank_winners_adds_no_sentence():
    r = bradley_terry(baseball(), n_boot=0)
    assert r.n_missing_winners == 0
    assert "no winner recorded" not in r.summary()


# NEW-07. Every separately unbeaten group is named.

def source_groups(beat, models, incoming=True):
    """Strong components with no arrow in (or out), from scipy."""
    n, labels = connected_components(beat, directed=True, connection="strong")
    out = []
    for c in range(n):
        inside = labels == c
        edges = beat[~inside][:, inside] if incoming else beat[inside][:, ~inside]
        if not edges.any():
            out.append(tuple(models[k] for k in np.flatnonzero(inside)))
    return sorted(out)


def beat_matrix(data):
    models = all_models(data)
    index = {name: k for k, name in enumerate(models)}
    beat = np.zeros((len(models), len(models)), dtype=bool)
    for a, b, w in zip(data["model_a"], data["model_b"], data["winner"]):
        if is_tie(w):
            beat[index[a], index[b]] = beat[index[b], index[a]] = True
        else:
            loser = b if w == a else a
            beat[index[w], index[loser]] = True
    return beat, models


def test_every_separately_unbeaten_model_is_named():
    """a and b each beat c three times and never met. c and d split. Both a
    and b never lost, and it named only a."""
    data = frame(
        [("a", "c", "a")] * 3 + [("b", "c", "b")] * 3
        + [("c", "d", "c")] * 2 + [("c", "d", "d")] * 2
    )
    beat, models = beat_matrix(data)
    assert source_groups(beat, models) == [("a",), ("b",)]

    r = bradley_terry(data, n_boot=0)
    assert r.has_fit is False
    assert r.undefeated == ("a", "b")
    assert r.undefeated_groups == (("a",), ("b",))
    text = r.summary()
    assert "a and b each never lost a comparison" in text


def test_every_separately_winless_model_is_named():
    data = frame(
        [("a", "c", "a")] * 3 + [("a", "d", "a")] * 3
        + [("a", "b", "a")] * 2 + [("a", "b", "b")] * 2
        + [("b", "c", "b")] * 2 + [("b", "d", "b")] * 2
    )
    beat, models = beat_matrix(data)
    assert source_groups(beat, models, incoming=False) == [("c",), ("d",)]
    r = bradley_terry(data, n_boot=0)
    assert r.winless == ("c", "d")
    assert r.winless_groups == (("c",), ("d",))
    assert r.undefeated_groups == (("a", "b"),)


def test_several_unbeaten_groups_are_each_named():
    data = frame(
        [("a", "b", "a"), ("a", "b", "b")] + [("a", "e", "a")] * 2
        + [("c", "d", "c"), ("c", "d", "d")] + [("c", "e", "c")] * 2
    )
    beat, models = beat_matrix(data)
    assert source_groups(beat, models) == [("a", "b"), ("c", "d")]
    r = bradley_terry(data, n_boot=0)
    assert r.undefeated_groups == (("a", "b"), ("c", "d"))
    text = r.summary()
    assert "a and b; c and d" in text


UNDEFEATED_ALPHA_SUMMARY = (
    "No ratings. Every model was compared, and the fit still does not exist. "
    "alpha never lost a comparison, so the likelihood keeps rising as its "
    "rating goes up and there is no maximum to report. A rating needs every "
    "model reachable from every other through a chain of wins, which a clean "
    "sweep breaks. Report the record directly, or add comparisons that close "
    "the chain."
)

WINLESS_GAMMA_SUMMARY = (
    "No ratings. Every model was compared, and the fit still does not exist. "
    "gamma never won a comparison, so the likelihood keeps rising as its "
    "rating goes down and there is no maximum to report. A rating needs "
    "every model reachable from every other through a chain of wins, which a "
    "clean sweep breaks. Report the record directly, or add comparisons that "
    "close the chain."
)


def test_the_single_unbeaten_sentences_are_unchanged():
    """Guards for NEW-07. Copied from the 0.6.0 output by hand."""
    assert bradley_terry(undefeated_alpha(), n_boot=0).summary() == (
        UNDEFEATED_ALPHA_SUMMARY
    )
    assert bradley_terry(winless_gamma(), n_boot=0).summary() == (
        WINLESS_GAMMA_SUMMARY
    )


def test_a_single_unbeaten_group_keeps_its_sentence():
    """a and b split and both swept c and d, which split too. One unbeaten
    group of two, one winless group of two."""
    data = frame(
        [("a", "b", "a"), ("a", "b", "b"), ("c", "d", "c"), ("c", "d", "d")]
        + [(x, y, x) for x in "ab" for y in "cd"]
    )
    r = bradley_terry(data, n_boot=0)
    assert r.undefeated == ("a", "b")
    assert r.winless == ("c", "d")
    assert (
        "No model outside a and b ever beat a model inside it, so that "
        "group's ratings run away from the rest and there is no maximum to "
        "report."
    ) in r.summary()


# NEW-15. The block budget.

def test_bootstrap_blocks_respect_the_budget_on_many_rows(monkeypatch):
    """The block size read only the model count, so a long frame put every
    resample in one block whatever the budget said."""
    shapes = []
    original = pairwise._Rows.credits

    def spy(self, weights):
        shapes.append(weights.shape)
        return original(self, weights)

    monkeypatch.setattr(pairwise._Rows, "credits", spy)
    monkeypatch.setattr(pairwise, "_BLOCK_BUDGET", 20_000)
    data = baseball()
    bradley_terry(data, n_boot=300, seed=0, resample="comparisons")
    boot = shapes[1:]
    assert sum(s[0] for s in boot) == 300
    assert all(s[0] * s[1] <= 20_000 for s in boot)


def test_the_block_size_does_not_change_the_intervals(monkeypatch):
    """Blocks are drawn one after another from one generator, so cutting the
    run into more of them draws the same resamples."""
    whole = bradley_terry(baseball(), n_boot=300, seed=0)
    monkeypatch.setattr(pairwise, "_BLOCK_BUDGET", 5_000)
    cut = bradley_terry(baseball(), n_boot=300, seed=0)
    for column in ("difference", "ci_low", "ci_high"):
        assert np.allclose(whole.pairs[column], cut.pairs[column], atol=1e-12)
    assert whole.n_boot_usable == cut.n_boot_usable


# EA-029. The frames on a result.

def test_result_frames_share_no_memory_with_the_input_or_each_other():
    data = baseball()
    r = bradley_terry(data, n_boot=200, seed=0)
    e = to_elo(r)
    frames = [r.ratings, r.win_matrix, r.pairs, r.separable_pairs,
              e.ratings, e.win_matrix, e.pairs, e.separable_pairs]
    arrays = [data[c].to_numpy() for c in data.columns]
    for k, f in enumerate(frames):
        for column in f.columns:
            values = f[column].to_numpy()
            for other in frames[k + 1:]:
                for c in other.columns:
                    assert not np.shares_memory(values, other[c].to_numpy())
            for source in arrays:
                assert not np.shares_memory(values, source)


def test_editing_a_result_frame_leaves_the_input_and_the_elo_copy_alone():
    data = baseball()
    before = data.copy()
    r = bradley_terry(data, n_boot=200, seed=0)
    e = to_elo(r)
    elo_before = e.ratings.copy()
    r.ratings.loc[0, "rating"] = 99.0
    r.pairs.loc[0, "ci_low"] = 99.0
    pd.testing.assert_frame_equal(data, before)
    pd.testing.assert_frame_equal(e.ratings, elo_before)


def test_editing_the_input_after_the_fit_leaves_the_result_alone():
    data = baseball()
    r = bradley_terry(data, n_boot=0)
    kept = r.ratings.copy()
    data.loc[:, "winner"] = "tie"
    pd.testing.assert_frame_equal(r.ratings, kept)


def test_docstring_says_the_freeze_is_top_level():
    doc = " ".join(BTResult.__doc__.split())
    assert "frozen" in doc
    assert "in place" in doc


# EA-023. Pointwise intervals.

def test_docstrings_say_each_gap_interval_is_pointwise():
    for doc in (BTResult.__doc__, bradley_terry.__doc__):
        text = " ".join(doc.split())
        assert "pointwise" in text
        assert "no adjustment for the number of pairs" in text


# --------------------------------------------------------------------------
# 0.7.0 wave 3b, E2E-07. The separable count is pointwise, and the summary
# says so beside the count. "22 of 28 pairs are separable at 95%" read as a
# claim about the board as a whole.
# --------------------------------------------------------------------------

POINTWISE = (
    "Each pair's interval is read on its own, so across {n} pairs some "
    "separations can come from chance."
)


def test_the_separable_count_says_it_is_read_pair_by_pair():
    truth = {"a": 0.55, "b": 0.35, "c": 0.15, "d": -0.05, "e": -0.3, "f": -0.7}
    r = bradley_terry(simulate(truth, n_per_pair=40, seed=12), n_boot=600, seed=0)
    assert 0 < r.n_separable < r.n_pairs == 15
    text = r.summary()
    assert (
        f"{r.n_separable} of 15 pairs are separable at 95%, {SEPARABLE_MEANS} "
        + POINTWISE.format(n=15)
    ) in text


def test_a_board_where_every_pair_separates_still_says_it():
    data = simulate({"a": 2.0, "b": 0.0, "c": -2.0}, n_per_pair=200, seed=3)
    r = bradley_terry(data, n_boot=400, seed=0)
    assert r.n_separable == r.n_pairs == 3
    assert POINTWISE.format(n=3) in r.summary()


def test_nothing_is_said_about_chance_when_no_pair_separates():
    r = bradley_terry(thin_four(), n_boot=400, seed=0)
    assert r.n_separable == 0
    assert "come from chance" not in r.summary()


def test_nothing_is_said_about_chance_with_one_pair():
    """One pair. Its interval is the whole family, so pointwise and
    family-wise are the same thing."""
    rows = [("a", "b", "a")] * 30 + [("a", "b", "b")] * 5
    r = bradley_terry(frame(rows), seed=0)
    assert (r.n_pairs, r.n_separable) == (1, 1)
    assert "come from chance" not in r.summary()


def test_the_docstring_cites_the_measured_false_separation_rate_and_its_design():
    text = " ".join(BTResult.__doc__.split())
    assert "38% to 43%" in text
    assert "examples/simultaneous_coverage_study.py" in text
    assert "six models" in text and "fifteen pairs" in text


# --------------------------------------------------------------------------
# 0.7.0 wave 5. Frames with pandas extension dtypes are read as plain values
# (INP-04). A nullable string frame with a missing winner raised a raw
# TypeError from float(), and categorical columns whose categories differ
# raised "Categoricals can only be compared".
# --------------------------------------------------------------------------

def _extension_frame():
    return pd.DataFrame({
        "item_id": [1, 2, 3, 4, 5, 6, 7, 8],
        "model_a": ["A", "B", "A", "C", "B", "C", "A", "B"],
        "model_b": ["B", "C", "C", "A", "A", "B", "B", "C"],
        "winner": ["A", "B", None, "A", "B", "C", "B", "tie"],
    })


@pytest.mark.parametrize("convert", [
    lambda f: f.convert_dtypes(),
    lambda f: f.astype("category"),
    lambda f: f.astype({"model_a": "category", "model_b": "category",
                        "winner": "category"}),
    lambda f: f.astype({"winner": "string"}),
], ids=["convert_dtypes", "all-category", "model-category", "string-winner"])
@pytest.mark.parametrize("ties", ["split", "drop"])
def test_extension_dtypes_fit_like_plain_columns(convert, ties):
    plain = bradley_terry(_extension_frame(), ties=ties, n_boot=50, seed=1)
    r = bradley_terry(convert(_extension_frame()), ties=ties, n_boot=50, seed=1)
    pd.testing.assert_frame_equal(
        r.ratings.astype({"model": object}),
        plain.ratings.astype({"model": object}),
    )
    assert (r.n_ties, r.n_missing_winners, r.n_dropped) == (
        plain.n_ties, plain.n_missing_winners, plain.n_dropped
    )
    assert r.summary() == plain.summary()


def test_a_nullable_missing_winner_is_a_tie_like_none():
    data = _extension_frame().convert_dtypes()
    assert data["winner"].isna().sum() == 1
    r = bradley_terry(data, n_boot=0)
    assert r.n_missing_winners == 1
    assert r.n_ties == 2


# --------------------------------------------------------------------------
# 0.7.0 wave 5. The summary says when the intervals' tails hold fewer than
# one resample each (AUD-C8, INP-07 module side).
# --------------------------------------------------------------------------

def test_a_fit_from_ten_resamples_says_its_tails_are_empty():
    data = simulate({"a": 1.0, "b": 0.0, "c": -1.0}, n_per_pair=60, seed=5)
    thin = bradley_terry(data, n_boot=10, seed=0)
    enough = bradley_terry(data, n_boot=40, seed=0)
    assert thin.has_interval and enough.has_interval
    assert (
        " 10 resamples leave fewer than one in each tail of a 95% interval, "
        "so the bounds sit at or near the most extreme resamples drawn and do "
        "not estimate a 95% interval. Use at least 40 resamples, and 1000 or "
        "more for anything you report."
    ) in thin.summary()
    assert "fewer than one in each tail" not in enough.summary()
    # Elo carries the same intervals, so it says the same.
    assert "fewer than one in each tail" in to_elo(thin).summary()


# --------------------------------------------------------------------------
# 0.7.0 wave 5. A level check on the gap intervals that does not depend on
# a coverage band (TESTS-1). The coverage test above passes a 99% interval
# often enough that it cannot tell 95% from 99%. Here the bootstrap gap
# interval on a large round robin is held against the Wald interval from
# the Fisher information of a fit written out with scipy.
# --------------------------------------------------------------------------

def _wald_gaps(data, names, confidence=0.95):
    """Gaps and Wald intervals for every pair, from a direct fit."""
    index = {m: k for k, m in enumerate(names)}
    a = data["model_a"].map(index).to_numpy()
    b = data["model_b"].map(index).to_numpy()
    a_won = (data["winner"] == data["model_a"]).to_numpy(dtype=float)

    def nll(free):
        theta = np.r_[0.0, free]
        z = theta[a] - theta[b]
        return float(np.sum(np.logaddexp(0.0, -z) * a_won
                            + np.logaddexp(0.0, z) * (1 - a_won)))

    fit = minimize(nll, np.zeros(len(names) - 1), method="BFGS",
                   options={"gtol": 1e-10})
    theta = np.r_[0.0, fit.x]
    p = 1.0 / (1.0 + np.exp(-(theta[a] - theta[b])))
    information = np.zeros((len(names), len(names)))
    for i, j, w in zip(a, b, p * (1 - p)):
        information[i, i] += w
        information[j, j] += w
        information[i, j] -= w
        information[j, i] -= w
    covariance = np.linalg.pinv(information)
    z = stats.norm.ppf(0.5 + confidence / 2)
    out = {}
    for i, hi in enumerate(names):
        for j, lo in enumerate(names):
            if i == j:
                continue
            gap = theta[i] - theta[j]
            se = math.sqrt(covariance[i, i] + covariance[j, j]
                           - 2 * covariance[i, j])
            out[(hi, lo)] = (gap, gap - z * se, gap + z * se, se)
    return out


def test_gap_intervals_match_the_wald_interval_on_a_large_round_robin():
    """4,000 resamples of 3,000 comparisons. The tolerance is a quarter of
    the Wald standard error. The Monte Carlo error of a 2.5% percentile
    from 4,000 draws is about 0.04 standard errors, and the two methods
    differ by less than that on this much data. A 99% interval sits 0.62
    standard errors outside each Wald bound and a 90% one 0.32 inside, so
    either fails here."""
    truth = {"a": 0.0, "b": 0.3, "c": 0.6, "d": 1.0}
    data = simulate(truth, n_per_pair=500, seed=23)
    r = bradley_terry(data, n_boot=4000, seed=29, resample="comparisons")
    reference = _wald_gaps(data, list(truth))
    for row in r.pairs.itertuples(index=False):
        gap, low, high, se = reference[(row.model_a, row.model_b)]
        assert row.difference == pytest.approx(gap, abs=1e-6)
        assert row.ci_low == pytest.approx(low, abs=0.25 * se)
        assert row.ci_high == pytest.approx(high, abs=0.25 * se)


# --------------------------------------------------------------------------
# 0.7.0. A required column given twice is refused, and messages print plain
# values (INP-10, INP-19)
#
# A second 'winner' column raised "AttributeError: 'DataFrame' object has
# no attribute 'dtype'". Ids and names read out of a frame are numpy
# scalars, and the messages printed them as numpy reprs, such as "item
# np.int64(0) names 'b', which is neither np.str_('B') nor np.str_('C')".
# --------------------------------------------------------------------------

def _three_comparisons():
    return pd.DataFrame({
        "item_id": ["q1", "q2", "q3"],
        "model_a": ["x", "y", "x"],
        "model_b": ["y", "x", "y"],
        "winner": ["x", "x", "y"],
    })


@pytest.mark.parametrize("column", ["model_a", "winner"])
def test_a_required_column_given_twice_is_refused(column):
    frame = _three_comparisons()
    frame.insert(4, "extra", frame[column])
    frame.columns = [*frame.columns[:4], column]
    with pytest.raises(ValueError) as refused:
        bradley_terry(frame, n_boot=0)
    assert str(refused.value) == (
        f"comparisons has 2 columns named {column!r}. Each required column "
        f"must appear once, since nothing here can tell which copy to read. "
        f"Drop or rename the extra one"
    )


def _numpy_frame(**columns):
    """A frame whose object columns hold numpy scalars, as a frame built
    from numpy values or read back from one does."""
    return pd.DataFrame({
        name: pd.Series(list(values), dtype=object)
        for name, values in columns.items()
    })


def test_a_winner_not_on_offer_prints_plain_values():
    frame = _numpy_frame(
        item_id=np.array([0, 1]), model_a=np.array(["B", "A"]),
        model_b=np.array(["C", "B"]), winner=np.array(["b", "A"]),
    )
    with pytest.raises(ValueError) as refused:
        bradley_terry(frame, n_boot=0)
    assert str(refused.value) == (
        "comparisons has a winner that was not on offer: item 0 names 'b', "
        "which is neither 'B' nor 'C'. Use 'tie' or leave it empty to record "
        "a tie."
    )


def test_a_winner_not_on_offer_quotes_long_names_briefly():
    """A column of whole answers passed as model names put three answers of
    3,028 characters into the refusal. Each is cut to 40 characters, the
    last three of them dots, as the judge refusals cut them, and so is a
    long item id."""
    names = [f"Answer {i} from the ward log. " + "more text " * 300
             for i in range(3)]
    item = "Item from the ward log. " + "more text " * 300
    comparisons = pd.DataFrame([
        {"item_id": item, "model_a": names[0], "model_b": names[1],
         "winner": names[2]},
    ])
    with pytest.raises(ValueError) as refused:
        bradley_terry(comparisons, n_boot=0)
    message = str(refused.value)
    assert message == (
        "comparisons has a winner that was not on offer: item 'Item from the "
        "ward log. more text mor...' names 'Answer 2 from the ward log. "
        "more text...', which is neither 'Answer 0 from the ward log. more "
        "text...' nor 'Answer 1 from the ward log. more text...'. Use 'tie' "
        "or leave it empty to record a tie."
    )
    assert len(message) < 300


def test_a_winner_that_reads_like_a_model_once_cut_is_told_apart():
    """Three names share their first 51 characters, so cut to 40 all three
    read 'gpt-like-model-2024-08-06, long syste...'. They differ at index
    51, 17 past which is inside what the cut left out, so each is shown on
    from index 37, where its cut ended. That shows each name whole."""
    names = [f"gpt-like-model-2024-08-06, long system prompt, run {k}"
             for k in (1, 2, 3)]
    assert len(names[0]) == 52
    comparisons = pd.DataFrame([
        {"item_id": "q0", "model_a": names[0], "model_b": names[1],
         "winner": names[2]},
    ])
    with pytest.raises(ValueError) as refused:
        bradley_terry(comparisons, n_boot=0)
    assert str(refused.value) == (
        f"comparisons has a winner that was not on offer: item 'q0' names "
        f"{names[2]!r}, which is neither {names[0]!r} nor {names[1]!r}. Use "
        f"'tie' or leave it empty to record a tie."
    )


def test_long_names_that_part_deep_inside_are_shown_where_they_part():
    """Names of 3,026 characters. The winner is model_a with the space at
    index 1,500 changed to X. Each of the two is shown as its first 37
    characters, dots, 37 characters from index 1,483, which is 17 before
    the change, and dots. model_b reads differently once cut, so it is cut
    as usual."""
    base = "Answer from the ward log. " + "more text " * 300
    assert (len(base), base[1500]) == (3026, " ")
    winner = base[:1500] + "X" + base[1501:]
    other = "Another answer entirely. " + "more text " * 300
    comparisons = pd.DataFrame([
        {"item_id": "q0", "model_a": base, "model_b": other,
         "winner": winner},
    ])
    with pytest.raises(ValueError) as refused:
        bradley_terry(comparisons, n_boot=0)

    def shown(text):
        return text[:37] + "..." + text[1483:1520] + "..."

    message = str(refused.value)
    assert message == (
        f"comparisons has a winner that was not on offer: item 'q0' names "
        f"{shown(winner)!r}, which is neither {shown(base)!r} nor "
        f"{other[:37] + '...'!r}. Use 'tie' or leave it empty to record a "
        f"tie."
    )
    assert "X" in shown(winner) and shown(winner) != shown(base)
    assert len(message) < 400


def test_a_model_against_itself_quotes_a_long_item_and_name_briefly():
    """A prompt's whole text used as its item id, and an answer passed as a
    model name, are each cut to 40 characters in this refusal too."""
    item = "Item from the ward log. " + "more text " * 300
    name = "Answer 0 from the ward log. " + "more text " * 300
    comparisons = pd.DataFrame([
        {"item_id": item, "model_a": name, "model_b": name, "winner": name},
    ])
    with pytest.raises(ValueError) as refused:
        bradley_terry(comparisons, n_boot=0)
    assert str(refused.value) == (
        "comparisons pits a model against itself on item 'Item from the ward "
        "log. more text mor...', where both sides are 'Answer 0 from the ward "
        "log. more text...'. There is no rating to learn from that."
    )


def test_a_long_name_cut_at_the_end_of_a_sentence_gets_no_fourth_dot():
    """Model names that are tuples of 100 numbers are cut to 37 characters
    and three dots. Where a cut name ends a sentence, the dots end it, so
    no run of four dots is printed."""
    a, b, w = tuple(range(100)), tuple(range(1, 101)), tuple(range(2, 102))
    offer = pd.DataFrame([
        {"item_id": "q0", "model_a": a, "model_b": b, "winner": w},
    ])
    with pytest.raises(ValueError) as refused:
        bradley_terry(offer, n_boot=0)
    message = str(refused.value)
    assert "...." not in message
    assert message == (
        "comparisons has a winner that was not on offer: item 'q0' names "
        "(2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, ..., which is neither "
        "(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11... nor "
        "(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1... Use 'tie' or leave it "
        "empty to record a tie."
    )

    itself = pd.DataFrame([
        {"item_id": "q0", "model_a": a, "model_b": a, "winner": a},
    ])
    with pytest.raises(ValueError) as refused:
        bradley_terry(itself, n_boot=0)
    message = str(refused.value)
    assert "...." not in message
    assert message == (
        "comparisons pits a model against itself on item 'q0', where both "
        "sides are (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11... There is no "
        "rating to learn from that."
    )


def test_a_model_against_itself_prints_plain_values():
    frame = _numpy_frame(
        item_id=np.array([3, 4]), model_a=np.array(["A", "B"]),
        model_b=np.array(["A", "A"]), winner=np.array(["A", "A"]),
    )
    with pytest.raises(ValueError) as refused:
        bradley_terry(frame, n_boot=0)
    assert str(refused.value) == (
        "comparisons pits a model against itself on item 3, where both sides "
        "are 'A'. There is no rating to learn from that."
    )


def test_mixed_model_names_print_plain_values():
    frame = _numpy_frame(
        item_id=np.array(["q1", "q2"]), model_a=["A", np.int64(1)],
        model_b=["B", np.int64(2)], winner=["A", np.int64(1)],
    )
    with pytest.raises(ValueError) as refused:
        bradley_terry(frame, n_boot=0)
    assert str(refused.value).startswith(
        "model names must all be text or all be numbers, got text such as "
        "'A' and number such as 1."
    )


def test_comparisons_on_one_item_print_a_plain_item_id():
    frame = _three_comparisons().assign(item_id=np.int64(5))
    with pytest.raises(ValueError) as refused:
        bradley_terry(frame, n_boot=20, seed=0)
    assert str(refused.value).startswith(
        "every comparison was made on one item, 5. The bootstrap resamples "
        "whole items"
    )


def test_a_missing_item_id_prints_plain_model_names():
    frame = _numpy_frame(
        item_id=["q1", None, "q3"], model_a=np.array(["x", "y", "x"]),
        model_b=np.array(["y", "x", "y"]), winner=np.array(["x", "x", "y"]),
    )
    with pytest.raises(ValueError) as refused:
        bradley_terry(frame, n_boot=20, seed=0)
    assert str(refused.value).startswith(
        "item_id is missing on 1 of 3 comparisons, the one between 'y' and "
        "'x'. "
    )


# --------------------------------------------------------------------------
# 0.7.0. The fit reaches the maximum on lopsided boards, and one resample it
# cannot solve does not end the call
#
# The full Newton step overshot on boards like these. The weights underflowed
# to zero and numpy raised "LinAlgError: Singular matrix", so the caller lost
# the ratings as well as the intervals.
# --------------------------------------------------------------------------

# Five models and 406 comparisons, with a finite maximum. Some resamples of
# it overshot. The full data did not.
LOPSIDED_FIVE = [
    [0, 1, 0, 0, 2],
    [0, 0, 2, 100, 0],
    [100, 100, 0, 0, 0],
    [0, 0, 0, 0, 1],
    [100, 0, 0, 0, 0],
]

# Boards where the fit on the full data overshot, found by drawing random
# boards with counts of 0, 1 and one larger number.
OVERSHOT_BOARDS = {
    "six-models-156": [
        [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 30], [30, 30, 0, 1, 0, 1],
        [0, 0, 0, 0, 30, 0], [1, 0, 1, 0, 0, 0], [0, 0, 1, 30, 0, 0],
    ],
    "six-models-186": [
        [0, 0, 30, 30, 1, 30], [1, 0, 0, 0, 1, 0], [0, 0, 0, 30, 0, 1],
        [0, 30, 0, 0, 0, 0], [0, 1, 0, 0, 0, 30], [0, 0, 0, 0, 1, 0],
    ],
    "six-models-254": [
        [0, 1, 0, 50, 0, 0], [0, 0, 0, 1, 0, 0], [0, 50, 0, 0, 50, 0],
        [0, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 50], [50, 0, 0, 0, 0, 0],
    ],
}


def worst_score_residual(credit, rating):
    """The largest miss on the score equations, written without cancellation.

    Each pair adds the losses times the chance of a win, less the wins times
    the chance of a loss, so a pair at odds of a million to one is not lost
    against its own count.
    """
    gap = rating[:, None] - rating[None, :]
    win = 1.0 / (1.0 + np.exp(-gap))
    loss = 1.0 / (1.0 + np.exp(gap))
    return float(np.abs((credit.T * win - credit * loss).sum(axis=1)).max())


@pytest.mark.parametrize("name", list(OVERSHOT_BOARDS))
def test_a_lopsided_board_with_a_maximum_reaches_it(name):
    credit = np.array(OVERSHOT_BOARDS[name], dtype=float)
    assert strongly_connected(credit)
    names = list("ABCDEF")
    r = bradley_terry(from_matrix(credit, names), n_boot=0, reference="A")
    assert r.converged is True
    rating = np.array([ratings_dict(r)[m] for m in names])
    assert rating == pytest.approx(direct_refit(credit, 0), abs=1e-6)
    assert worst_score_residual(credit, rating) < 1e-9


def test_a_resample_that_overshoots_does_not_end_the_call():
    """20 of 20 seeds raised at the default number of resamples. Which
    resamples have a maximum is counted here by a traversal of who beat
    whom, with no fitting."""
    credit = np.array(LOPSIDED_FIVE, dtype=float)
    data = from_matrix(credit, list("ABCDE"))
    n = len(data)
    assert n == 406
    r = bradley_terry(data, n_boot=200, seed=0)
    assert r.converged is True
    rating = np.array([ratings_dict(r)[m] for m in "ABCDE"])
    assert rating - rating[0] == pytest.approx(direct_refit(credit, 0), abs=1e-6)

    a = data["model_a"].map("ABCDE".index).to_numpy()
    b = data["model_b"].map("ABCDE".index).to_numpy()
    draws = np.random.default_rng(0).integers(0, n, size=(200, n))
    has_maximum = 0
    for rows in draws:
        tallied = np.zeros((5, 5))
        np.add.at(tallied, (a[rows], b[rows]), 1.0)
        has_maximum += strongly_connected(tallied)
    assert 0 < has_maximum < 200
    assert r.n_boot_usable + r.n_boot_unconverged == has_maximum
    # Every one of them has a maximum, and the fit finds it.
    assert r.n_boot_unconverged == 0
    assert "came back undefined" in r.summary()


@pytest.mark.parametrize("seed", range(5))
def test_the_default_call_returns_on_the_lopsided_board(seed):
    r = bradley_terry(from_matrix(LOPSIDED_FIVE, list("ABCDE")), seed=seed)
    assert r.has_fit
    assert np.isfinite(r.ratings["rating"]).all()


def test_a_matrix_that_cannot_be_solved_is_flagged_and_the_rest_are_fitted():
    """A model that never lost has no maximum, so its rating climbs until
    the weights vanish and the linear system has no solution. The bootstrap
    screens those out. If one gets through, it alone is flagged."""
    sweep = np.array([[0.0, 5.0], [0.0, 0.0]])
    easy = np.array([[0.0, 3.0], [1.0, 0.0]])
    rating, ok = pairwise._fit(np.stack([easy, sweep, easy]))
    assert ok.tolist() == [True, False, True]
    for k in (0, 2):
        assert rating[k][0] - rating[k][1] == pytest.approx(math.log(3), abs=1e-12)


def test_the_newton_step_is_missing_only_where_the_system_is_singular():
    rng = np.random.default_rng(0)
    half = rng.normal(size=(4, 3, 3))
    systems = half @ np.transpose(half, (0, 2, 1)) + np.eye(3)
    systems[2] = 0.0
    sides = rng.normal(size=(4, 3))
    steps = pairwise._newton_steps(systems, sides)
    assert np.isnan(steps[2]).all()
    for k in (0, 1, 3):
        assert steps[k] == pytest.approx(np.linalg.inv(systems[k]) @ sides[k])


@pytest.mark.parametrize("seed", range(6))
def test_random_lopsided_boards_all_reach_their_maximum(seed):
    """Random boards with counts of 0, 1 and one larger number, kept when
    every model reaches every other through wins, which is when a maximum
    exists. scipy does the keeping. Every fit has to converge, and the score
    equations say whether it is at the maximum."""
    rng = np.random.default_rng(seed)
    size = int(rng.integers(3, 8))
    big = float(rng.choice([5, 15, 30, 50]))
    there = rng.random((3000, size, size)) < 0.4
    large = rng.random((3000, size, size)) < 0.5
    boards = np.where(there, np.where(large, big, 1.0), 0.0)
    boards[:, np.arange(size), np.arange(size)] = 0.0
    boards = np.array([
        c for c in boards
        if connected_components(c > 0, directed=True, connection="strong")[0] == 1
    ])
    assert len(boards) > 50
    rating, ok = pairwise._fit(boards)
    assert ok.all()
    assert max(worst_score_residual(c, r) for c, r in zip(boards, rating)) < 1e-9


# --------------------------------------------------------------------------
# 0.7.0. A gap that is zero up to rounding is zero
#
# On a balanced board many resamples tie two models exactly. The solver
# returned the tie as a gap of a few 1e-17, and a pair whose lower bound was
# 5.6e-17 was called separable.
# --------------------------------------------------------------------------

def balanced_board(n_items, seed, names="abcd"):
    """Every pair judged once on every item, by a fair coin."""
    rng = np.random.default_rng(seed)
    rows = [
        (f"p{k}", names[i], names[j], names[i] if rng.random() < 0.5 else names[j])
        for k in range(n_items)
        for i in range(len(names)) for j in range(i + 1, len(names))
    ]
    return pd.DataFrame(rows, columns=["item_id", "model_a", "model_b", "winner"])


def wins_per_resample(data, n_boot, seed, names="abcd"):
    """Whole wins of each model in each resample, and which resamples have a
    maximum. Counting only. No fit."""
    items = first_appearance_order(data)
    size = len(names)
    beat = np.zeros((len(items), size, size), dtype=int)
    for item, a, b, w in data.itertuples(index=False):
        loser = b if w == a else a
        beat[items.index(item), names.index(w), names.index(loser)] += 1
    draws = np.random.default_rng(seed).integers(
        0, len(items), size=(n_boot, len(items))
    )
    tallied = beat[draws].sum(axis=1)
    usable = np.array([
        connected_components(t > 0, directed=True, connection="strong")[0] == 1
        for t in tallied
    ])
    return tallied.sum(axis=2)[usable]


def test_a_tied_resample_counts_as_a_gap_of_zero():
    """On a board where every pair meets equally often, the model with more
    wins has the higher rating and two models with equal wins tie. So the
    sign of a bound follows from whole numbers. With 201 usable resamples
    the 2.5% and 97.5% points are the 6th smallest and largest gaps, with no
    interpolation."""
    names = "abcd"
    zero_bounds = 0
    for seed in range(60):
        data = balanced_board(12, seed)
        wins = wins_per_resample(data, 201, seed)
        r = bradley_terry(data, n_boot=201, seed=seed)
        assert r.n_boot_usable == len(wins)
        if len(wins) != 201:
            continue
        elo = to_elo(r)
        for table in (r.pairs, elo.pairs):
            for row in table.itertuples(index=False):
                ahead = np.sort(
                    wins[:, names.index(row.model_a)]
                    - wins[:, names.index(row.model_b)]
                )
                low, high = ahead[5], ahead[-6]
                assert np.sign(row.ci_low) == np.sign(low)
                assert np.sign(row.ci_high) == np.sign(high)
                assert row.separable == (low > 0 or high < 0)
                zero_bounds += (low == 0) + (high == 0)
    # The case has to come up, or this checks nothing about ties.
    assert zero_bounds > 20


def test_models_level_on_wins_have_a_gap_of_zero():
    """Eight prompts, three models, every pair once a prompt. a and b win
    nine each and c wins six, so a and b have the same rating by symmetry of
    the score equations."""
    rows = (
        [("a", "b", "a")] * 4 + [("a", "b", "b")] * 4
        + [("a", "c", "a")] * 5 + [("a", "c", "c")] * 3
        + [("b", "c", "b")] * 5 + [("b", "c", "c")] * 3
    )
    data = frame(rows)
    for r in (bradley_terry(data, n_boot=0), to_elo(bradley_terry(data, n_boot=0))):
        row = r.pairs[r.pairs["difference"] == 0.0]
        assert set(row[["model_a", "model_b"]].iloc[0]) == {"a", "b"}
        assert row["p_a_beats_b"].tolist() == [0.5]


def test_a_gap_above_the_fit_tolerance_is_kept():
    """Only rounding is read as zero. Two models at 500,001 wins to 500,000
    are 2e-6 apart."""
    credit = np.array([[0.0, 500_001.0], [500_000.0, 0.0]])
    rating, ok = pairwise._fit(credit[None])
    pairs = pairwise._pairs(
        rating[0], np.repeat(rating, 50, axis=0), credit + credit.T,
        ["a", "b"], 0.95,
    )
    expected = math.log(500_001 / 500_000)
    row = pairs.iloc[0]
    assert row["difference"] == pytest.approx(expected, rel=1e-6)
    assert row["ci_low"] == pytest.approx(expected, rel=1e-6)
    assert bool(row["separable"]) is True


# --------------------------------------------------------------------------
# 0.7.0. An interval needs enough items with a decisive result
#
# Four wins, no losses and six ties read "Every pair is ordered by this
# data", where the sign test gives p = 0.125 and compare_paired refuses the
# same record. Four equal models on two prompts were ordered on 42% of pairs.
# --------------------------------------------------------------------------

def record(wins, losses, ties):
    return frame(
        [("a", "b", "a")] * wins + [("a", "b", "b")] * losses
        + [("a", "b", "tie")] * ties
    )


def least_decisive(confidence):
    """The fewest decisive items at which an exact sign test can reject,
    found by running the test."""
    m = 1
    while stats.binomtest(m, m).pvalue >= round(1 - confidence, 10):
        m += 1
    return m


def assert_no_interval(r):
    assert r.has_fit
    assert not r.has_interval
    for column in ("ci_low", "ci_high"):
        assert r.ratings[column].isna().all()
        assert r.pairs[column].isna().all()
    assert not r.pairs["separable"].any()
    assert r.n_separable == 0
    assert r.separable_pairs.empty
    assert "separable at" not in r.summary()
    assert "Every pair is ordered" not in r.summary()


@pytest.mark.parametrize("wins", [3, 4, 5])
def test_a_record_with_few_decisive_games_orders_nothing(wins):
    data = record(wins, 0, 10 - wins)
    r = bradley_terry(data, seed=0)
    assert_no_interval(r)
    # The ratings are still there. Each tie is half a win.
    won = wins + (10 - wins) / 2
    assert abs(r.pairs["difference"].iloc[0]) == pytest.approx(
        math.log(won / (10 - won)), abs=1e-9
    )
    assert (r.n_resampled, r.n_decisive, r.n_decisive_needed) == (10, wins, 6)
    assert r.n_boot == 1000
    assert r.n_boot_usable == 0
    text = r.summary()
    assert f"There is no interval. {wins} of the 10 items" in text
    assert "needs at least 6" in text
    assert "Compare the models on more items." in text
    elo = to_elo(r)
    assert_no_interval(elo)
    assert "needs at least 6" in elo.summary()


@pytest.mark.parametrize("confidence", [0.90, 0.95, 0.99])
def test_the_minimum_is_the_one_the_sign_test_has(confidence):
    need = least_decisive(confidence)
    assert need == {0.90: 5, 0.95: 6, 0.99: 8}[confidence]
    short = bradley_terry(
        record(need - 1, 0, 8), confidence=confidence, seed=0
    )
    assert_no_interval(short)
    assert f"needs at least {need}." in short.summary()
    enough = bradley_terry(record(need, 0, 8), confidence=confidence, seed=0)
    assert enough.has_interval
    assert enough.n_separable == 1


@pytest.mark.parametrize("confidence", [0.90, 0.95, 0.99])
def test_two_models_are_refused_exactly_where_compare_paired_refuses(confidence):
    """One judgement an item is a paired comparison of 1, 0.5 and 0."""
    for wins in range(2, 10):
        for losses in range(0, 3):
            data = record(wins, losses, 8)
            a = [1.0] * wins + [0.0] * losses + [0.5] * 8
            b = [0.0] * wins + [1.0] * losses + [0.5] * 8
            try:
                evalaudit.compare_paired(
                    a, b, confidence=confidence, seed=0, method="bootstrap"
                )
                allowed = True
            except evalaudit.InsufficientDataError:
                allowed = False
            r = bradley_terry(data, confidence=confidence, seed=0)
            assert r.has_interval == allowed, (wins, losses)


@pytest.mark.parametrize("n_items, allowed", [(2, False), (5, False), (6, True)])
def test_five_judgements_an_item_do_not_stand_in_for_items(n_items, allowed):
    """Four models, every pair judged five times on each prompt. Five is an
    odd number, so every prompt has a decisive result for some model."""
    rng = np.random.default_rng(4)
    names = "abcd"
    rows = [
        (f"p{k}", names[i], names[j], names[i] if rng.random() < 0.5 else names[j])
        for k in range(n_items) for i in range(4) for j in range(i + 1, 4)
        for _ in range(5)
    ]
    data = pd.DataFrame(rows, columns=["item_id", "model_a", "model_b", "winner"])
    r = bradley_terry(data, n_boot=400, seed=0)
    assert r.has_interval == allowed
    assert r.n_resampled == n_items
    if not allowed:
        assert_no_interval(r)
        assert f"{n_items} of the {n_items} items" in r.summary()


def test_an_item_whose_results_cancel_is_not_decisive():
    """Four prompts go to a twice. On the other twenty each model wins once,
    which is the same credit as two ties. The record is 4, 0 and 20, judged
    twice."""
    rows = []
    for k in range(24):
        second = "a" if k < 4 else "b"
        rows += [(f"p{k}", "a", "b", "a"), (f"p{k}", "a", "b", second)]
    data = pd.DataFrame(rows, columns=["item_id", "model_a", "model_b", "winner"])
    r = bradley_terry(data, seed=0)
    assert (r.n_resampled, r.n_decisive) == (24, 4)
    assert_no_interval(r)


def test_a_cycle_on_one_item_is_not_decisive():
    """Every model wins one and loses one on each prompt, so no prompt says
    which is stronger."""
    cycle = [("a", "b", "a"), ("b", "c", "b"), ("a", "c", "c")]
    data = pd.DataFrame(
        [(f"p{k}", *row) for k in range(30) for row in cycle],
        columns=["item_id", "model_a", "model_b", "winner"],
    )
    r = bradley_terry(data, seed=0)
    assert r.n_decisive == 0
    assert_no_interval(r)
    assert "None of the 30 items" in r.summary()


def test_dropped_ties_are_not_items():
    """With ties dropped, an item that held only a tie is gone before
    anything is resampled."""
    r = bradley_terry(record(4, 1, 9), ties="drop", seed=0)
    assert (r.n_resampled, r.n_decisive) == (5, 5)
    assert_no_interval(r)
    assert "5 of the 5 items" in r.summary()


def test_resampling_comparisons_counts_decisive_comparisons():
    """The unit drawn is then one comparison, so the minimum is read on
    comparisons. Two prompts with many judgements still get an interval that
    way, since the caller asked to treat them as independent."""
    short = bradley_terry(record(4, 0, 6), seed=0, resample="comparisons")
    assert_no_interval(short)
    assert "4 of the 10 comparisons" in short.summary()
    assert "Add more comparisons." in short.summary()

    two_prompts = baseball()
    two_prompts["item_id"] = [k % 2 for k in range(len(two_prompts))]
    assert_no_interval(bradley_terry(two_prompts, n_boot=200, seed=0))
    single = bradley_terry(
        two_prompts, n_boot=200, seed=0, resample="comparisons"
    )
    assert single.has_interval
    assert single.n_resampled == single.n_decisive == 273


def test_asking_for_no_resamples_reads_as_that_and_counts_nothing():
    r = bradley_terry(record(4, 0, 6), n_boot=0)
    assert "No interval was requested" in r.summary()
    assert "needs at least" not in r.summary()
    assert (r.n_resampled, r.n_decisive, r.n_decisive_needed) == (None,) * 3


def test_the_summary_gives_the_number_of_items_resampled():
    grouped = spread_over_items(baseball(), 26)
    r = bradley_terry(grouped, n_boot=300, seed=0)
    assert r.has_interval
    sentence = (
        " The intervals resample the 26 items, so 26 is the sample size "
        "behind them."
    )
    assert sentence in r.summary()
    assert sentence in to_elo(r).summary()
    one_each = bradley_terry(
        baseball(), n_boot=300, seed=0, resample="comparisons"
    )
    assert (
        " The intervals resample the 273 comparisons one at a time, so 273 "
        "is the sample size behind them."
    ) in one_each.summary()
    # Over shared items the warning already gives both counts.
    shared = bradley_terry(
        grouped, n_boot=300, seed=0, resample="comparisons"
    ).summary()
    assert "is the sample size behind them" not in shared
    assert "these 273 comparisons share 26 items" in shared


def test_the_docstrings_give_the_minimum_and_the_measured_rates():
    for doc in (bradley_terry.__doc__, BTResult.__doc__):
        text = " ".join(doc.split())
        assert "6 at 95%" in text
        assert "decisive result" in text
    text = " ".join(bradley_terry.__doc__.split())
    for n_items in (6, 8, 12, 20, 40):
        assert f"{n_items} items" in text
    assert "examples/pairwise_few_items_study.py" in text


# --------------------------------------------------------------------------
# 0.7.0. Item ids that mix 7 and '7' are refused
#
# Two files for the same 60 prompts, one read with whole-number ids and one
# with text ids, counted as 120 prompts. The intervals came out too narrow
# and a pair that did not separate did.
# --------------------------------------------------------------------------

def two_files(first_ids, second_ids):
    winner = np.where(np.arange(60) < 36, "a", "b")
    parts = [
        pd.DataFrame({
            "item_id": pd.Series(list(ids), dtype=object), "model_a": "a",
            "model_b": "b", "winner": winner,
        })
        for ids in (first_ids, second_ids)
    ]
    return pd.concat(parts, ignore_index=True)


@pytest.mark.parametrize("kwargs", [
    dict(seed=0), dict(n_boot=0),
    dict(seed=0, resample="comparisons"),
], ids=["items", "no-resamples", "comparisons"])
def test_item_ids_that_mix_text_and_numbers_are_refused(kwargs):
    data = two_files(range(60), [str(k) for k in range(60)])
    with pytest.raises(ValueError) as refused:
        bradley_terry(data, **kwargs)
    assert str(refused.value) == (
        "item_id must not mix strings with other types, got '0' (str) and 0 "
        "(int). Convert the column to one type, so that the same id cannot "
        "end up as two different ones."
    )


def test_item_ids_of_one_type_still_run():
    ints = bradley_terry(two_files(range(60), range(60)), seed=0)
    text = bradley_terry(
        two_files(*[[str(k) for k in range(60)]] * 2), seed=0
    )
    mixed_numbers = bradley_terry(
        two_files(range(60), np.arange(60, dtype=float)), seed=0
    )
    for r in (ints, text, mixed_numbers):
        assert r.n_items == 60
        assert r.n_resampled == 60
        assert not r.pairs["separable"].any()


def test_a_missing_item_id_is_not_a_second_type():
    """A missing id is no type at all. Resampling comparisons allows one."""
    data = baseball().astype({"item_id": object})
    data.loc[[3, 7], "item_id"] = [None, float("nan")]
    r = bradley_terry(data, n_boot=200, seed=0, resample="comparisons")
    assert r.n_missing_item_ids == 2
