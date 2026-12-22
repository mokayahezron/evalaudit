"""Tests for evalaudit.agreement.

Written before the implementation. Make these pass.

Krippendorff's alpha is checked three ways. Against the ``krippendorff``
package on PyPI as an independent implementation, against Krippendorff's own
published worked examples where the answers are in print, and against a slow
reference written straight from the definition in this file. The slow
reference is the one that catches vectorisation bugs, since the shipped code
builds coincidence matrices in one pass and the definition builds them by
looping over pairs.

Cohen's and Fleiss' kappa are checked against statsmodels, the same way the
McNemar tests in test_compare.py are.
"""

import re

import numpy as np
import pandas as pd
import pytest

import krippendorff as kref
from scipy import stats
from statsmodels.stats.inter_rater import cohens_kappa as sm_cohens_kappa
from statsmodels.stats.inter_rater import fleiss_kappa as sm_fleiss_kappa

from evalaudit import AgreementResult, InsufficientDataError, KappaResult
from evalaudit.agreement import cohens_kappa, fleiss_kappa, rater_agreement


LEVELS = ["nominal", "ordinal", "interval"]

# The four reasons a leave-one-out alpha can come back undefined. They are
# spelled out here rather than imported, because the point of the note column
# is that a reader learns which of the four happened, and a test that
# imported the strings would pass however they were assigned.
NOTE_SINGLE_RATER = "only one rater left, nothing to compare"
NOTE_NO_OVERLAP = "no item left with two or more ratings"
NOTE_NO_VARIANCE = "remaining raters agreed everywhere, so alpha has no denominator"
NOTE_ONE_ITEM = "only one item left with two or more ratings"

# How the summary opened the sentence that named a rater, before 0.4.0. Since
# 0.4.0 it lists the leave-one-out alphas and names nobody, so tests assert
# this never appears. They assert on this rather than on a bare rater id,
# because "r0" is a substring of plenty of things a summary legitimately
# contains, and a test that fails because an item got called "essay-r05" is a
# test failing for the wrong reason.
NAMES_A_RATER = "Dropping "

# The two things the dropout sentence can say. When every leave-one-out
# alpha is undefined there is nothing to list. Otherwise it lists them and
# says it judges none of them. It used to name a rater when the largest shift
# beat half the width of the interval on alpha, and to explain each refusal.
# That rule named raters on noise, so 0.4.0 withdrew it, and the two
# sentences that explained a refusal went with it.
REFUSES_A_RATER_ALL_UNDEFINED = (
    "Every leave-one-out alpha is undefined, so the data cannot show that any "
    "one rater is pulling alpha down."
)
NO_DROPOUT_VERDICT = (
    "The package does not judge whether any of these shifts is larger than "
    "noise, so it names no rater. A rater near the top of this list is a lead "
    "to check rather than a finding."
)
LISTS_THE_DROPOUT = " Leaving one rater out at a time gives alpha of "


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def to_long(matrix, rater_names=None, item_names=None):
    """Turn a (raters x items) matrix with NaN holes into a long frame.

    The reference package wants the wide matrix. This library wants long
    format, so every cross-check goes through here.
    """
    arr = np.asarray(matrix, dtype=float)
    n_raters, n_items = arr.shape
    raters = rater_names or [f"r{i}" for i in range(n_raters)]
    items = item_names or [f"u{j}" for j in range(n_items)]
    rows = []
    for i in range(n_raters):
        for j in range(n_items):
            if not np.isnan(arr[i, j]):
                rows.append((items[j], raters[i], arr[i, j]))
    return pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])


def mostly_unanimous(n_items, n_split, n_raters=3):
    """Items everyone agreed on, plus a few they split over.

    Built so the share of undefined bootstrap resamples is known in advance.
    A resample is undefined when it draws no split item, because then every
    pairable rating is identical and alpha has no denominator. That happens
    with probability ((n_items - n_split) / n_items) ** n_items, which is
    near e**-n_split and barely moves with n_items.
    """
    split = [1.0, 5.0, 3.0, 2.0, 4.0][:n_raters]
    rows = []
    for j in range(n_items):
        vals = split if j < n_split else [3.0] * n_raters
        for i, v in enumerate(vals):
            rows.append((f"u{j}", f"r{i}", v))
    return pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])


def with_solo_items(df, n_solo, rater="r0"):
    """Bolt ungraded-by-anyone-else items onto a frame.

    The shape real grading arrives in. A few hundred items graded once, a
    handful graded twice, and every claim about agreement resting on the
    handful.
    """
    extra = pd.DataFrame(
        [(f"solo{i}", rater, 1.0) for i in range(n_solo)],
        columns=["item_id", "rater_id", "rating"],
    )
    return pd.concat([df, extra], ignore_index=True)


def random_matrix(rng, n_raters, n_items, values, missing=0.25):
    """A ragged rating matrix. Real grading is never fully crossed."""
    arr = rng.choice(values, size=(n_raters, n_items)).astype(float)
    holes = rng.random((n_raters, n_items)) < missing
    arr[holes] = np.nan
    # every unit keeps at least two raters, so the design stays connected
    for j in range(n_items):
        if np.sum(~np.isnan(arr[:, j])) < 2:
            fill = rng.choice(n_raters, size=2, replace=False)
            for i in fill:
                arr[i, j] = rng.choice(values)
    return arr


# --------------------------------------------------------------------------
# A slow reference implementation, written straight from the definition
# --------------------------------------------------------------------------

def slow_alpha(df, level):
    """Krippendorff's alpha the obvious way, looping over pairs.

    Kept deliberately naive. It is the control for the vectorised version,
    so it must not share any of its shortcuts.
    """
    units = _slow_units(df)
    if not units:
        return float("nan")

    coincidence, domain = _slow_coincidence(units)
    marginals = coincidence.sum(axis=1)
    n = marginals.sum()
    dist = _slow_distances(domain, marginals, level)
    size = len(domain)

    d_o = sum(
        coincidence[c, k] * dist[c][k] for c in range(size) for k in range(size)
    )
    d_e = sum(
        marginals[c] * marginals[k] * dist[c][k]
        for c in range(size)
        for k in range(size)
    ) / (n - 1)

    if d_e == 0:
        return float("nan")
    return 1.0 - d_o / d_e


def _slow_units(df):
    """Ratings per item, keeping only items graded twice or more."""
    units = {}
    for item, group in df.groupby("item_id", sort=True):
        vals = list(group["rating"])
        if len(vals) >= 2:
            units[item] = vals
    return units


def _slow_coincidence(units):
    """The coincidence matrix, built one ordered pair at a time."""
    domain = sorted({v for vals in units.values() for v in vals})
    index = {v: i for i, v in enumerate(domain)}
    coincidence = np.zeros((len(domain), len(domain)))
    for vals in units.values():
        m = len(vals)
        for i in range(m):
            for j in range(m):
                if i != j:
                    coincidence[index[vals[i]], index[vals[j]]] += 1.0 / (m - 1)
    return coincidence, domain


def _slow_distances(domain, marginals, level):
    """The three metrics, written out as nested lists."""
    size = len(domain)
    dist = [[0.0] * size for _ in range(size)]
    for c in range(size):
        for k in range(size):
            if level == "nominal":
                dist[c][k] = 0.0 if c == k else 1.0
            elif level == "interval":
                dist[c][k] = (domain[c] - domain[k]) ** 2
            else:  # ordinal
                lo, hi = min(c, k), max(c, k)
                run = sum(marginals[g] for g in range(lo, hi + 1))
                dist[c][k] = (run - (marginals[c] + marginals[k]) / 2) ** 2
    return dist


def slow_item_disagreement(df, level):
    """Mean squared distance between two ratings of the same item.

    The normalisation the table promises. An item graded four times and an
    item graded twice with the same spread of ratings land on the same
    number, because both average over ordered pairs rather than summing.
    """
    units = _slow_units(df)
    coincidence, domain = _slow_coincidence(units)
    index = {v: i for i, v in enumerate(domain)}
    dist = _slow_distances(domain, coincidence.sum(axis=1), level)

    out = {}
    for item, vals in units.items():
        m = len(vals)
        total = sum(
            dist[index[vals[i]]][index[vals[j]]]
            for i in range(m)
            for j in range(m)
            if i != j
        )
        out[item] = total / (m * (m - 1))
    return out


def slow_bootstrap_ci(df, level, n_boot, seed, confidence=0.95):
    """The bootstrap written as a loop, one resample at a time.

    Draws the index matrix the way every bootstrap in this package does,
    then rebuilds a frame per resample and calls ``slow_alpha`` on it. Each
    drawn copy of an item becomes its own unit, which is what sampling items
    with replacement means.

    For ordinal this is the test that matters. The ordinal distance depends
    on the marginals, so it has to be rebuilt from each resample rather than
    computed once from the full sample. Here that happens for free, because
    ``slow_alpha`` derives the distances from whatever frame it is handed.
    """
    items = [i for i, n in df["item_id"].value_counts().items() if n >= 2]
    items = [i for i in dict.fromkeys(df["item_id"]) if i in set(items)]
    blocks = {i: df[df["item_id"] == i] for i in items}

    n_units = len(items)
    idx = np.random.default_rng(seed).integers(0, n_units, size=(n_boot, n_units))

    alphas = []
    for row in idx:
        parts = []
        for copy, pick in enumerate(row):
            block = blocks[items[pick]].copy()
            block["item_id"] = f"{items[pick]}#copy{copy}"
            parts.append(block)
        alphas.append(slow_alpha(pd.concat(parts, ignore_index=True), level))

    good = np.array(alphas)[np.isfinite(alphas)]
    tail = (1 - confidence) / 2
    return (
        float(np.percentile(good, 100 * tail)),
        float(np.percentile(good, 100 * (1 - tail))),
        int(good.size),
    )


def varied_items(n_items=12, n_raters=3, seed=0):
    """A ragged frame where every item carries real disagreement.

    Every item keeps at least two ratings and at least two distinct values,
    so no resample can come back undefined and the usable count is always
    the full one. That keeps the reference comparison about the arithmetic
    rather than about which resamples got dropped.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for j in range(n_items):
        # zero-padded so first-appearance order and sorted order agree
        item = f"u{j:02d}"
        keep = sorted(rng.choice(n_raters, size=rng.integers(2, n_raters + 1),
                                 replace=False))
        vals = rng.choice([1.0, 2.0, 3.0, 4.0, 5.0], size=len(keep), replace=False)
        for i, v in zip(keep, vals):
            rows.append((item, f"r{i}", float(v)))
    return pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])


def test_slow_reference_matches_the_package():
    """The control has to be right before it can control anything."""
    rng = np.random.default_rng(0)
    arr = random_matrix(rng, 4, 25, [1, 2, 3, 4, 5])
    df = to_long(arr)
    for level in LEVELS:
        assert slow_alpha(df, level) == pytest.approx(
            kref.alpha(reliability_data=arr, level_of_measurement=level), abs=1e-9
        )


# --------------------------------------------------------------------------
# Krippendorff's published worked examples
# --------------------------------------------------------------------------

# Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability".
# Four observers, twelve units, missing values throughout. The paper prints
# alpha for each level of measurement.
PUBLISHED_4_OBSERVER = [
    [1, 2, 3, 3, 2, 1, 4, 1, 2, np.nan, np.nan, np.nan],
    [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, np.nan, 3],
    [np.nan, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, np.nan],
    [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, np.nan],
]

# The three-observer, fifteen-unit example that runs through Krippendorff's
# Content Analysis and the alpha entry it is quoted in.
PUBLISHED_3_OBSERVER = [
    [np.nan, np.nan, np.nan, np.nan, np.nan, 3, 4, 1, 2, 1, 1, 3, 3, np.nan, 3],
    [1, np.nan, 2, 1, 3, 3, 4, 3, np.nan, np.nan, np.nan, np.nan, np.nan,
     np.nan, np.nan],
    [np.nan, np.nan, 2, 1, 3, 4, 4, np.nan, 2, 1, 1, 3, 3, np.nan, 4],
]


@pytest.mark.parametrize(
    "level, expected",
    [("nominal", 0.743), ("ordinal", 0.815), ("interval", 0.849)],
)
def test_published_four_observer_example(level, expected):
    """The printed answers, to the three decimals the paper prints."""
    df = to_long(PUBLISHED_4_OBSERVER)
    r = rater_agreement(df, level=level, bootstrap_ci=False)
    assert r.alpha == pytest.approx(expected, abs=5e-4)


@pytest.mark.parametrize(
    "level, expected", [("nominal", 0.691358), ("interval", 0.810845)]
)
def test_published_three_observer_example(level, expected):
    df = to_long(PUBLISHED_3_OBSERVER)
    r = rater_agreement(df, level=level, bootstrap_ci=False)
    assert r.alpha == pytest.approx(expected, abs=1e-6)


def test_published_examples_have_missing_data():
    """Guard the guard. These fixtures are only worth anything ragged."""
    for fixture in (PUBLISHED_4_OBSERVER, PUBLISHED_3_OBSERVER):
        assert np.isnan(np.asarray(fixture, dtype=float)).any()


# --------------------------------------------------------------------------
# External check against the krippendorff package
# --------------------------------------------------------------------------

@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize(
    "n_raters, n_items, values, missing",
    [
        (3, 40, [1, 2, 3, 4, 5], 0.3),
        (5, 60, [1, 2, 3], 0.4),
        (2, 80, [0, 1], 0.2),
        (4, 30, [1, 2, 4, 5], 0.35),      # a domain with a gap in it
        (6, 50, [1, 2, 3, 4, 5, 6, 7], 0.5),
    ],
    ids=["3x40", "5x60", "2x80-binary", "gapped-domain", "6x50-sparse"],
)
def test_alpha_matches_reference_package(level, n_raters, n_items, values, missing):
    """Same numbers as the reference implementation, missing data included."""
    rng = np.random.default_rng(n_raters * 1000 + n_items)
    arr = random_matrix(rng, n_raters, n_items, values, missing)
    df = to_long(arr)

    r = rater_agreement(df, level=level, bootstrap_ci=False)
    expected = kref.alpha(reliability_data=arr, level_of_measurement=level)
    assert r.alpha == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("level", LEVELS)
def test_alpha_matches_reference_on_continuous_ratings(level):
    """Non-integer ratings, where the value domain is nearly all distinct."""
    rng = np.random.default_rng(7)
    arr = np.round(rng.normal(3.0, 1.0, size=(3, 40)), 2)
    arr[rng.random(arr.shape) < 0.2] = np.nan
    for j in range(arr.shape[1]):
        if np.sum(~np.isnan(arr[:, j])) < 2:
            arr[:2, j] = np.round(rng.normal(3.0, 1.0, 2), 2)
    df = to_long(arr)

    r = rater_agreement(df, level=level, bootstrap_ci=False)
    expected = kref.alpha(reliability_data=arr, level_of_measurement=level)
    assert r.alpha == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("level", LEVELS)
def test_alpha_matches_slow_reference(level):
    """And the definition, looped over pairs."""
    rng = np.random.default_rng(11)
    arr = random_matrix(rng, 4, 35, [1, 2, 3, 4], missing=0.3)
    df = to_long(arr)
    r = rater_agreement(df, level=level, bootstrap_ci=False)
    assert r.alpha == pytest.approx(slow_alpha(df, level), abs=1e-9)


def test_levels_are_not_interchangeable():
    """A test suite that passes with the distance function ignored is no
    test suite. Ordered data has to move when the level changes."""
    rng = np.random.default_rng(5)
    arr = random_matrix(rng, 4, 40, [1, 2, 3, 4, 5], missing=0.3)
    df = to_long(arr)
    alphas = {
        level: rater_agreement(df, level=level, bootstrap_ci=False).alpha
        for level in LEVELS
    }
    assert len({round(a, 6) for a in alphas.values()}) == 3


def test_perfect_agreement_is_one():
    arr = np.array([[1, 2, 3, 4, 5, 1, 2], [1, 2, 3, 4, 5, 1, 2]], dtype=float)
    for level in LEVELS:
        r = rater_agreement(to_long(arr), level=level, bootstrap_ci=False)
        assert r.alpha == pytest.approx(1.0)


# --------------------------------------------------------------------------
# Counts
# --------------------------------------------------------------------------

def test_counts_report_the_design():
    arr = np.array([
        [1, 2, 3, np.nan, np.nan],
        [1, 2, np.nan, 4, np.nan],
        [np.nan, np.nan, np.nan, np.nan, 5],
    ], dtype=float)
    r = rater_agreement(to_long(arr), bootstrap_ci=False)
    assert r.n_items == 5
    assert r.n_raters == 3
    # u0 and u1 have two raters each, u2 u3 u4 have one
    assert r.n_overlapping_items == 2


def test_overlapping_count_ignores_singly_graded_items():
    """Five hundred items graded once are five hundred items of nothing."""
    rows = [(f"solo{i}", "r0", 1.0) for i in range(500)]
    rows += [("shared", "r0", 1.0), ("shared", "r1", 2.0)]
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    r = rater_agreement(df, bootstrap_ci=False)
    assert r.n_items == 501
    assert r.n_overlapping_items == 1


# --------------------------------------------------------------------------
# item_disagreement
# --------------------------------------------------------------------------

@pytest.mark.parametrize("level", LEVELS)
def test_item_disagreement_matches_the_definition(level):
    rng = np.random.default_rng(13)
    arr = random_matrix(rng, 4, 30, [1, 2, 3, 4, 5], missing=0.3)
    df = to_long(arr)
    r = rater_agreement(df, level=level, bootstrap_ci=False)

    expected = slow_item_disagreement(df, level)
    table = r.item_disagreement.set_index("item_id")
    assert set(table.index) == set(expected)
    for item, value in expected.items():
        assert table.loc[item, "disagreement"] == pytest.approx(value, abs=1e-9)


def test_item_disagreement_has_the_columns_the_docstring_promises():
    rng = np.random.default_rng(2)
    df = to_long(random_matrix(rng, 3, 20, [1, 2, 3]))
    table = rater_agreement(df, bootstrap_ci=False).item_disagreement
    assert list(table.columns) == [
        "item_id", "n_ratings", "disagreement", "vs_chance"
    ]


def test_item_disagreement_sorted_descending():
    rng = np.random.default_rng(4)
    df = to_long(random_matrix(rng, 4, 40, [1, 2, 3, 4, 5]))
    table = rater_agreement(df, bootstrap_ci=False).item_disagreement
    values = table["disagreement"].to_numpy()
    assert np.all(np.diff(values) <= 1e-12)


def test_item_disagreement_reports_the_grading_count():
    """So a reader can tell a score built on ten ratings from one built on
    two."""
    rows = [
        ("thin", "r0", 1.0), ("thin", "r1", 2.0),
        ("thick", "r0", 1.0), ("thick", "r1", 2.0),
        ("thick", "r2", 1.0), ("thick", "r3", 2.0),
    ]
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    table = rater_agreement(df, bootstrap_ci=False).item_disagreement
    counts = dict(zip(table["item_id"], table["n_ratings"]))
    assert counts == {"thin": 2, "thick": 4}


def test_item_disagreement_does_not_punish_being_graded_more():
    """The normalisation is the whole point of this table.

    Both items are split half and half between two ratings. One was graded
    twice, the other eight times. An unnormalised contribution would put the
    eight-rating item four times higher for the same amount of confusion.
    """
    rows = [("thin", "r0", 1.0), ("thin", "r1", 2.0)]
    for i in range(8):
        rows.append(("thick", f"g{i}", float(1 + i % 2)))
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    table = rater_agreement(
        df, bootstrap_ci=False
    ).item_disagreement.set_index("item_id")

    thin = table.loc["thin", "disagreement"]
    thick = table.loc["thick", "disagreement"]
    # 2 ratings, always different: every ordered pair disagrees, so 1.0
    assert thin == pytest.approx(1.0)
    # 8 ratings, 4 and 4: 32 of 56 ordered pairs disagree
    assert thick == pytest.approx(32 / 56)
    assert thick < thin


def test_item_disagreement_is_zero_when_raters_agree():
    rows = [
        ("clean", "r0", 3.0), ("clean", "r1", 3.0), ("clean", "r2", 3.0),
        ("messy", "r0", 1.0), ("messy", "r1", 5.0), ("messy", "r2", 3.0),
    ]
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    table = rater_agreement(
        df, bootstrap_ci=False
    ).item_disagreement.set_index("item_id")
    assert table.loc["clean", "disagreement"] == pytest.approx(0.0)
    assert table.loc["messy", "disagreement"] > 0


def test_item_disagreement_excludes_singly_graded_items():
    rows = [("shared", "r0", 1.0), ("shared", "r1", 2.0), ("solo", "r0", 1.0)]
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    table = rater_agreement(df, bootstrap_ci=False).item_disagreement
    assert list(table["item_id"]) == ["shared"]


def test_vs_chance_is_one_at_chance_level():
    """vs_chance divides by the expected disagreement, so the average item
    in data with alpha near zero sits near one."""
    rng = np.random.default_rng(17)
    arr = rng.choice([1, 2, 3, 4, 5], size=(4, 400)).astype(float)
    df = to_long(arr)
    r = rater_agreement(df, bootstrap_ci=False)
    assert abs(r.alpha) < 0.05
    assert r.item_disagreement["vs_chance"].mean() == pytest.approx(1.0, abs=0.05)


# --------------------------------------------------------------------------
# rater_dropout
# --------------------------------------------------------------------------

def test_rater_dropout_has_the_columns_the_docstring_promises():
    rng = np.random.default_rng(6)
    df = to_long(random_matrix(rng, 4, 30, [1, 2, 3]))
    table = rater_agreement(df, bootstrap_ci=False).rater_dropout
    assert list(table.columns) == [
        "rater_id", "n_ratings", "alpha_without", "delta", "note"
    ]


@pytest.mark.parametrize("level", LEVELS)
def test_rater_dropout_recomputes_alpha_without_each_rater(level):
    rng = np.random.default_rng(19)
    df = to_long(random_matrix(rng, 5, 40, [1, 2, 3, 4], missing=0.3))
    r = rater_agreement(df, level=level, bootstrap_ci=False)

    for row in r.rater_dropout.itertuples():
        kept = df[df["rater_id"] != row.rater_id]
        expected = rater_agreement(kept, level=level, bootstrap_ci=False).alpha
        assert row.alpha_without == pytest.approx(expected, abs=1e-9)
        assert row.delta == pytest.approx(expected - r.alpha, abs=1e-9)


def test_rater_dropout_sorted_by_improvement():
    """The rater whose removal helps most comes first."""
    rng = np.random.default_rng(23)
    arr = np.zeros((5, 60))
    truth = rng.choice([1, 2, 3, 4, 5], size=60)
    for i in range(4):
        arr[i] = truth
    arr[4] = rng.choice([1, 2, 3, 4, 5], size=60)   # the odd one out
    df = to_long(arr)
    table = rater_agreement(df, bootstrap_ci=False).rater_dropout

    assert table.iloc[0]["rater_id"] == "r4"
    deltas = table["delta"].to_numpy()
    assert np.all(np.diff(deltas) <= 1e-12)


def test_rater_dropout_reports_the_grading_count():
    """A rater with three items out of five hundred must not top the table
    on noise alone, so the count is there to be read."""
    rows = []
    truth = np.random.default_rng(29).choice([1, 2, 3], size=500)
    for j, v in enumerate(truth):
        rows.append((f"u{j}", "heavy_a", float(v)))
        rows.append((f"u{j}", "heavy_b", float(v)))
    for j in range(3):
        rows.append((f"u{j}", "tourist", 5.0))
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])

    table = rater_agreement(
        df, bootstrap_ci=False
    ).rater_dropout.set_index("rater_id")
    assert table.loc["tourist", "n_ratings"] == 3
    assert table.loc["heavy_a", "n_ratings"] == 500
    assert table.loc["heavy_b", "n_ratings"] == 500


def test_rater_dropout_with_two_raters_is_undefined_not_perfect():
    """Removing one of two raters leaves nobody to disagree with.

    That is undefined, not perfect agreement, and the table has to say so
    rather than hand back a number somebody will quote.
    """
    rng = np.random.default_rng(31)
    df = to_long(random_matrix(rng, 2, 40, [1, 2, 3]))
    table = rater_agreement(df, bootstrap_ci=False).rater_dropout

    assert len(table) == 2
    assert table["alpha_without"].isna().all()
    assert table["delta"].isna().all()
    assert (table["note"] == NOTE_SINGLE_RATER).all()
    assert not table["note"].str.contains("1.0").any()


def test_rater_dropout_note_is_empty_when_alpha_is_computable():
    rng = np.random.default_rng(37)
    df = to_long(random_matrix(rng, 4, 30, [1, 2, 3]))
    table = rater_agreement(df, bootstrap_ci=False).rater_dropout
    assert (table["note"] == "").all()


def test_rater_dropout_handles_a_rater_whose_removal_breaks_the_overlap():
    """Three raters, but one of them is the only one who ever pairs up with
    anyone. Remove them and nothing is left to compare.

    Removing either of the other two leaves one shared item on which the two
    survivors happened to agree, which is undefined for the other reason.
    All three rows are NaN and no two of them are NaN for the same cause.
    """
    rows = [
        ("u0", "hub", 1.0), ("u0", "a", 1.0),
        ("u1", "hub", 2.0), ("u1", "b", 2.0),
    ]
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    table = rater_agreement(
        df, bootstrap_ci=False
    ).rater_dropout.set_index("rater_id")

    assert table["alpha_without"].isna().all()
    assert table.loc["hub", "note"] == NOTE_NO_OVERLAP
    assert table.loc["a", "note"] == NOTE_NO_VARIANCE
    assert table.loc["b", "note"] == NOTE_NO_VARIANCE


def test_rater_dropout_sorts_undefined_rows_last():
    """A rater with a number ranks above raters with no number at all.

    Dropping c leaves a and b on three shared items. Dropping either a or b
    leaves nothing comparable behind, so those two rows are undefined and
    belong at the bottom where nobody reads them as a ranking.
    """
    rows = [
        ("u0", "a", 1.0), ("u0", "b", 2.0),
        ("u1", "a", 2.0), ("u1", "b", 1.0),
        ("u2", "a", 1.0), ("u2", "b", 1.0),
        ("u3", "a", 3.0), ("u3", "c", 3.0),
    ]
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    table = rater_agreement(df, bootstrap_ci=False).rater_dropout

    assert table.iloc[0]["rater_id"] == "c"
    assert not np.isnan(table.iloc[0]["alpha_without"])
    assert table["alpha_without"].isna().sum() == 2
    assert table["alpha_without"].iloc[1:].isna().all()


def test_the_two_reasons_for_an_undefined_dropout_get_different_notes():
    """One NaN means there was nothing left to compare. The other means the
    comparison happened and came back with no variance to normalise by.

    They are the same value in the alpha column and opposite findings. The
    first says the grading design fell apart when that rater left. The
    second says the graders who remain agreed, which is the outcome a client
    is paying to hear about. A note rule keyed on the overlapping-item count
    gets the first right and the second exactly backwards.

    Same frame as the sort test above. Dropping "a" leaves b and c sharing
    no item at all. Dropping "b" leaves a and c sharing u3, where both said
    3, so alpha divides by zero.
    """
    rows = [
        ("u0", "a", 1.0), ("u0", "b", 2.0),
        ("u1", "a", 2.0), ("u1", "b", 1.0),
        ("u2", "a", 1.0), ("u2", "b", 1.0),
        ("u3", "a", 3.0), ("u3", "c", 3.0),
    ]
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    table = rater_agreement(
        df, bootstrap_ci=False
    ).rater_dropout.set_index("rater_id")

    assert np.isnan(table.loc["a", "alpha_without"])
    assert np.isnan(table.loc["b", "alpha_without"])

    assert table.loc["a", "note"] == NOTE_NO_OVERLAP
    assert table.loc["b", "note"] == NOTE_NO_VARIANCE
    assert table.loc["c", "note"] == ""

    # the wrong rule, spelled out. "fewer than two overlapping items" is
    # true of both rows and would collapse them onto one message.
    assert table.loc["a", "note"] != table.loc["b", "note"]


def test_the_three_undefined_notes_are_distinct_strings():
    """Three of the four causes, three sentences. If any two coincide the
    column has stopped carrying the one thing it is for. The fourth note,
    NOTE_ONE_ITEM, is checked in
    test_dropout_says_when_a_removal_leaves_one_item_rather_than_none and
    test_all_four_undefined_notes_are_distinct_and_reachable."""
    notes = {NOTE_SINGLE_RATER, NOTE_NO_OVERLAP, NOTE_NO_VARIANCE}
    assert len(notes) == 3
    assert "" not in notes

    # and each is reachable, so none is dead text
    two_raters = rater_agreement(
        pd.DataFrame(
            [("u0", "a", 1.0), ("u0", "b", 2.0), ("u1", "a", 2.0), ("u1", "b", 1.0)],
            columns=["item_id", "rater_id", "rating"],
        ),
        bootstrap_ci=False,
    ).rater_dropout
    reached = set(two_raters["note"])

    three_raters = rater_agreement(
        pd.DataFrame(
            [
                ("u0", "a", 1.0), ("u0", "b", 2.0),
                ("u1", "a", 2.0), ("u1", "b", 1.0),
                ("u2", "a", 1.0), ("u2", "b", 1.0),
                ("u3", "a", 3.0), ("u3", "c", 3.0),
            ],
            columns=["item_id", "rater_id", "rating"],
        ),
        bootstrap_ci=False,
    ).rater_dropout
    reached |= set(three_raters["note"])

    assert notes <= reached


# --------------------------------------------------------------------------
# The bootstrap interval
# --------------------------------------------------------------------------

def test_bootstrap_is_deterministic_under_a_seed():
    rng = np.random.default_rng(43)
    df = to_long(random_matrix(rng, 4, 40, [1, 2, 3, 4]))
    a = rater_agreement(df, n_boot=300, seed=1)
    b = rater_agreement(df, n_boot=300, seed=1)
    c = rater_agreement(df, n_boot=300, seed=2)
    assert a.ci_low == b.ci_low and a.ci_high == b.ci_high
    assert (a.ci_low, a.ci_high) != (c.ci_low, c.ci_high)


def test_bootstrap_can_be_switched_off():
    rng = np.random.default_rng(47)
    df = to_long(random_matrix(rng, 3, 30, [1, 2, 3]))
    r = rater_agreement(df, bootstrap_ci=False)
    assert np.isnan(r.ci_low) and np.isnan(r.ci_high)
    assert not np.isnan(r.alpha)


def test_bootstrap_brackets_the_estimate():
    rng = np.random.default_rng(53)
    df = to_long(random_matrix(rng, 4, 60, [1, 2, 3, 4]))
    r = rater_agreement(df, n_boot=500, seed=3)
    assert r.ci_low <= r.alpha <= r.ci_high


def test_bootstrap_interval_narrows_with_more_items():
    rng = np.random.default_rng(59)
    small = to_long(random_matrix(rng, 3, 25, [1, 2, 3, 4, 5]))
    large = to_long(random_matrix(rng, 3, 800, [1, 2, 3, 4, 5]))
    r_small = rater_agreement(small, n_boot=500, seed=4)
    r_large = rater_agreement(large, n_boot=500, seed=4)
    assert (r_large.ci_high - r_large.ci_low) < (r_small.ci_high - r_small.ci_low)


def test_bootstrap_respects_the_confidence_level():
    rng = np.random.default_rng(61)
    df = to_long(random_matrix(rng, 4, 60, [1, 2, 3, 4]))
    narrow = rater_agreement(df, confidence=0.80, n_boot=800, seed=5)
    wide = rater_agreement(df, confidence=0.99, n_boot=800, seed=5)
    assert (wide.ci_high - wide.ci_low) > (narrow.ci_high - narrow.ci_low)
    assert narrow.confidence == 0.80


def test_bootstrap_resamples_items_not_ratings():
    """Resampling ratings would break items apart and destroy the very
    structure alpha measures. Resampling items keeps each item whole.

    With perfect agreement every resample is still perfect, so the interval
    collapses onto 1.0. Resampling individual ratings would not do that.
    """
    truth = np.random.default_rng(67).choice([1, 2, 3, 4, 5], size=50)
    arr = np.vstack([truth, truth]).astype(float)
    r = rater_agreement(to_long(arr), n_boot=300, seed=6)
    assert r.ci_low == pytest.approx(1.0)
    assert r.ci_high == pytest.approx(1.0)


# --------------------------------------------------------------------------
# Designs where the bootstrap runs out of overlap
#
# The interval resamples the items that were graded twice or more, not every
# item in the frame. Solo items contribute nothing to alpha and nothing to
# its sampling error, so resampling them would let the double-grading rate,
# which is a scheduling decision, leak into a statistic about raters.
#
# That choice moves the problem. It does not make it go away. A resample can
# still come back undefined, because if it happens to draw only items every
# rater agreed on then the expected disagreement is zero and alpha is 0/0.
# Undefined resamples are not missing at random. They are exactly the
# unanimous ones, so dropping them shaves the top off the distribution and
# drags the upper bound down. That is tolerable in small doses and dishonest
# in large ones, so there is a floor on how many may be dropped.
# --------------------------------------------------------------------------

def test_bootstrap_resamples_the_overlapping_items():
    """Five hundred solo items must not move the interval by a hair.

    They carry no information about agreement. If they change the bounds,
    the bootstrap is resampling the wrong thing.
    """
    rng = np.random.default_rng(211)
    df = to_long(random_matrix(rng, 3, 30, [1, 2, 3]))
    padded = with_solo_items(df, 500)

    lean = rater_agreement(df, n_boot=500, seed=20)
    fat = rater_agreement(padded, n_boot=500, seed=20)

    assert fat.n_items == lean.n_items + 500
    assert fat.n_overlapping_items == lean.n_overlapping_items
    assert fat.alpha == pytest.approx(lean.alpha, abs=1e-12)
    assert fat.ci_low == pytest.approx(lean.ci_low, abs=1e-12)
    assert fat.ci_high == pytest.approx(lean.ci_high, abs=1e-12)


def test_one_overlapping_item_yields_no_alpha_and_no_interval():
    """The frame the README opens with. Five hundred graded once, one graded
    twice.

    The arithmetic does return a value at this size, and that is the trap.
    One item cannot carry a reliability estimate, and it cannot be resampled
    into a distribution either, so both the number and the width around it
    would be artefacts. A reader skimming a report quotes whatever number is
    in front of them, so there must not be one.
    """
    df = with_solo_items(
        pd.DataFrame(
            [("shared", "r0", 1.0), ("shared", "r1", 2.0)],
            columns=["item_id", "rater_id", "rating"],
        ),
        500,
    )
    r = rater_agreement(df, n_boot=1000, seed=21)

    assert r.n_overlapping_items == 1
    assert np.isnan(r.alpha)
    assert np.isnan(r.ci_low) and np.isnan(r.ci_high)

    text = r.summary().lower()
    assert "1 of 501 items" in r.summary()
    assert "undefined" in text
    assert "no interval" in text
    # Two raters, so 0.7.0 says why there is no leave-one-out alpha (E2E-12c).
    assert (
        "Leaving one rater out needs at least three raters, since dropping "
        "one of two leaves nobody to compare."
    ) in r.summary()
    # the withheld value must not appear anywhere in the prose
    assert "0.000" not in r.summary()


def test_the_two_reasons_for_no_alpha_read_differently():
    """One item is a scheduling problem. No variance is a finding.

    Both come back NaN and the summary has to separate them, the same way
    the dropout notes do, and in the same order.
    """
    thin = rater_agreement(
        pd.DataFrame(
            [("shared", "r0", 1.0), ("shared", "r1", 2.0)],
            columns=["item_id", "rater_id", "rating"],
        ),
        bootstrap_ci=False,
    )
    agreed = rater_agreement(
        pd.DataFrame(
            [(f"u{i}", r, 1.0) for i in range(20) for r in ("r0", "r1")],
            columns=["item_id", "rater_id", "rating"],
        ),
        bootstrap_ci=False,
    )

    assert np.isnan(thin.alpha) and np.isnan(agreed.alpha)
    assert thin.summary() != agreed.summary()
    assert "one item cannot carry" in thin.summary().lower()
    assert "nobody varied" in agreed.summary().lower()


def test_the_no_variance_summary_is_in_plain_sentences():
    """The sentence used to read "That is not perfect agreement, it is a
    scale nobody varied." That construction is banned in this codebase. The
    meaning has two halves and both stay. The cause is a scale nobody varied,
    and the result is not perfect agreement."""
    agreed = rater_agreement(
        pd.DataFrame(
            [(f"u{i}", r, 1.0) for i in range(20) for r in ("r0", "r1")],
            columns=["item_id", "rater_id", "rating"],
        ),
        bootstrap_ci=False,
    )
    text = agreed.summary()
    assert (
        "This comes from a scale nobody varied. It is not perfect agreement."
        in text
    )
    assert "not perfect agreement, it is" not in text


def test_two_overlapping_items_is_the_floor_not_one():
    """Two is where a number starts being reported. Pin both sides of it so
    the threshold cannot drift."""
    rows = [("a", "r0", 1.0), ("a", "r1", 2.0)]
    one = rater_agreement(
        pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"]),
        bootstrap_ci=False,
    )
    two = rater_agreement(
        pd.DataFrame(
            rows + [("b", "r0", 2.0), ("b", "r1", 1.0)],
            columns=["item_id", "rater_id", "rating"],
        ),
        bootstrap_ci=False,
    )
    assert one.n_overlapping_items == 1 and np.isnan(one.alpha)
    assert two.n_overlapping_items == 2 and not np.isnan(two.alpha)


def test_dropout_says_when_a_removal_leaves_one_item_rather_than_none():
    """A fourth reason a leave-one-out alpha goes missing, distinct from the
    other three. Dropping c leaves a and b sharing only u0, which has real
    disagreement on it, so this is neither an empty overlap nor a scale
    nobody varied. It is one item, and one item is not enough.
    """
    rows = [
        ("u0", "a", 1.0), ("u0", "b", 2.0),
        ("u1", "a", 2.0), ("u1", "c", 1.0),
        ("u2", "b", 1.0), ("u2", "c", 3.0),
    ]
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    table = rater_agreement(
        df, bootstrap_ci=False
    ).rater_dropout.set_index("rater_id")

    assert table.loc["c", "note"] == NOTE_ONE_ITEM
    assert np.isnan(table.loc["c", "alpha_without"])
    assert NOTE_ONE_ITEM not in (NOTE_SINGLE_RATER, NOTE_NO_OVERLAP, NOTE_NO_VARIANCE)


def test_bootstrap_drops_a_thin_share_of_undefined_resamples():
    """Four split items in forty. About 1.5% of resamples draw none of them
    and come back undefined. Drop those, keep the interval, say how many
    survived."""
    df = mostly_unanimous(n_items=40, n_split=4)
    r = rater_agreement(df, n_boot=1000, seed=22)

    assert not np.isnan(r.ci_low) and not np.isnan(r.ci_high)
    assert r.n_boot == 1000
    assert r.n_boot_usable < 1000            # some really were dropped
    assert r.n_boot_usable >= 900            # but nowhere near the floor
    assert r.ci_low <= r.alpha <= r.ci_high


def test_bootstrap_refuses_when_too_many_resamples_are_undefined():
    """One split item in six. A third of resamples miss it entirely.

    Percentiles of the two thirds that survive are percentiles of a
    conditional distribution, conditioned on the resample having enough
    disagreement to define alpha at all. That is not the interval anybody
    thinks they are reading.
    """
    df = mostly_unanimous(n_items=6, n_split=1)
    r = rater_agreement(df, n_boot=1000, seed=23)

    assert not np.isnan(r.alpha)
    assert r.n_boot_usable < 900
    assert np.isnan(r.ci_low) and np.isnan(r.ci_high)

    text = r.summary().lower()
    assert "no interval" in text
    assert "undefined" in text
    assert NO_DROPOUT_VERDICT in r.summary()
    assert NAMES_A_RATER not in r.summary()


def test_the_undefined_resample_floor_is_ninety_percent():
    """The threshold, pinned. Nine hundred usable resamples in a thousand.

    Where the boundary itself falls is checked by the test below. This one
    only asserts that the interval appears and disappears with the count.
    """
    seen = []
    for n_items, n_split in [(40, 4), (40, 3), (40, 2), (6, 1), (30, 5)]:
        r = rater_agreement(
            mostly_unanimous(n_items, n_split), n_boot=1000, seed=24
        )
        has_interval = not np.isnan(r.ci_low)
        assert has_interval is (r.n_boot_usable >= 900), (
            f"{n_items}/{n_split}: usable={r.n_boot_usable} "
            f"interval={has_interval}"
        )
        seen.append(has_interval)

    # the sweep has to straddle the floor, or it pins nothing
    assert True in seen and False in seen


def test_the_floor_is_inclusive_at_exactly_nine_hundred():
    """Land on the boundary and check which side it belongs to.

    The other floor test sweeps 993, 980, 948, 845 and 671 usable resamples.
    Nothing there lands near 900, so ">= 900" and "> 900" behave identically
    across all of it and the boundary goes unchecked.

    Partial splits do not help. An item either carries two distinct ratings
    or it does not, and a resample is undefined only when every item in it
    is unanimous on the same value, so splitting two of three raters instead
    of all three moves nothing. The knob that does move in fine steps is the
    item count. The undefined share is ((n - k) / n) ** n, which for k=2
    walks 0.0878, 0.0949, 0.1001, 0.1042 as n goes 6, 7, 8, 9. Eight items
    put it at 0.100113, so the usable count lands within a few of 900 and
    both sides of the boundary come up across seeds.
    """
    df = mostly_unanimous(n_items=8, n_split=2)
    landed = {}

    for seed in range(400):
        r = rater_agreement(df, n_boot=1000, seed=seed)
        usable = r.n_boot_usable
        has_interval = not np.isnan(r.ci_low)
        assert has_interval is (usable >= 900), f"seed {seed}: usable={usable}"
        landed.setdefault(usable, has_interval)
        if 900 in landed and 899 in landed:
            break

    assert 900 in landed, "no seed landed on the floor, boundary unchecked"
    assert 899 in landed, "no seed landed just under the floor"
    assert landed[900] is True, "exactly 900 usable must keep the interval"
    assert landed[899] is False, "899 usable must lose it"


def test_n_boot_usable_is_the_full_count_on_healthy_data():
    rng = np.random.default_rng(227)
    df = to_long(random_matrix(rng, 4, 60, [1, 2, 3, 4, 5]))
    r = rater_agreement(df, n_boot=800, seed=25)
    assert r.n_boot_usable == 800
    assert r.n_boot == 800


def test_no_resamples_are_drawn_when_the_bootstrap_is_off():
    rng = np.random.default_rng(229)
    df = to_long(random_matrix(rng, 3, 30, [1, 2, 3]))
    r = rater_agreement(df, bootstrap_ci=False, n_boot=1000)
    assert r.n_boot == 0
    assert r.n_boot_usable == 0
    assert np.isnan(r.ci_low) and np.isnan(r.ci_high)


def test_a_refused_interval_reads_differently_from_one_never_asked_for():
    """Turning the bootstrap off and having it refuse are different events
    and must not produce the same sentence."""
    refused = rater_agreement(
        mostly_unanimous(n_items=6, n_split=1), n_boot=1000, seed=26
    ).summary()
    never_asked = rater_agreement(
        mostly_unanimous(n_items=6, n_split=1), bootstrap_ci=False
    ).summary()
    assert refused != never_asked
    assert "undefined" in refused.lower()
    assert "not requested" in never_asked.lower()


# --------------------------------------------------------------------------
# The bootstrap at every level of measurement
#
# Nominal and interval reach the denominator through closed forms and never
# build a distance matrix. Ordinal cannot, because its distances are read off
# the marginals, so they have to be rebuilt for every resample. That is a
# whole code path, and a suite that only ever bootstraps at the default level
# never runs it.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("level", LEVELS)
def test_bootstrap_runs_at_every_level(level):
    df = varied_items(n_items=40, seed=1)
    r = rater_agreement(df, level=level, n_boot=600, seed=30)

    assert not np.isnan(r.ci_low) and not np.isnan(r.ci_high)
    assert r.ci_low <= r.alpha <= r.ci_high
    assert r.n_boot_usable == 600           # nothing degenerate to drop
    assert r.level == level


@pytest.mark.parametrize("level", LEVELS)
def test_bootstrap_is_deterministic_at_every_level(level):
    df = varied_items(n_items=25, seed=2)
    a = rater_agreement(df, level=level, n_boot=400, seed=31)
    b = rater_agreement(df, level=level, n_boot=400, seed=31)
    c = rater_agreement(df, level=level, n_boot=400, seed=32)
    assert (a.ci_low, a.ci_high) == (b.ci_low, b.ci_high)
    assert (a.ci_low, a.ci_high) != (c.ci_low, c.ci_high)


@pytest.mark.parametrize("level", LEVELS)
def test_bootstrap_matches_a_loop_written_from_the_definition(level):
    """The vectorised bootstrap against one resample at a time.

    Every shortcut the fast path takes has to survive this. The closed forms
    that replace the distance matrix for nominal and interval, the single
    bincount that builds the multiplicity matrix, and for ordinal the
    per-resample rebuild of the metric.
    """
    df = varied_items(n_items=12, seed=3)
    r = rater_agreement(df, level=level, n_boot=120, seed=33)
    lo, hi, usable = slow_bootstrap_ci(df, level, n_boot=120, seed=33)

    assert r.n_boot_usable == usable
    assert r.ci_low == pytest.approx(lo, abs=1e-9)
    assert r.ci_high == pytest.approx(hi, abs=1e-9)


def test_the_ordinal_metric_moves_between_resamples():
    """The reference test above only has teeth for ordinal if the distances
    genuinely differ from one resample to the next.

    If they happened to be constant, an implementation that computed them
    once from the full sample would pass and still be wrong on other data.
    Show they are not constant.
    """
    df = varied_items(n_items=12, seed=3)
    items = list(dict.fromkeys(df["item_id"]))
    blocks = {i: df[df["item_id"] == i] for i in items}
    idx = np.random.default_rng(33).integers(0, len(items), size=(6, len(items)))

    seen = []
    for row in idx:
        frame = pd.concat(
            [
                blocks[items[p]].assign(item_id=f"{items[p]}#copy{c}")
                for c, p in enumerate(row)
            ],
            ignore_index=True,
        )
        units = _slow_units(frame)
        coincidence, domain = _slow_coincidence(units)
        seen.append(np.asarray(_slow_distances(domain, coincidence.sum(axis=1), "ordinal")))

    full_units = _slow_units(df)
    full_coincidence, full_domain = _slow_coincidence(full_units)
    full = np.asarray(
        _slow_distances(full_domain, full_coincidence.sum(axis=1), "ordinal")
    )

    assert any(d.shape != full.shape or not np.allclose(d, full) for d in seen)
    assert any(
        seen[i].shape != seen[j].shape or not np.allclose(seen[i], seen[j])
        for i in range(len(seen))
        for j in range(i + 1, len(seen))
    )


@pytest.mark.parametrize("level", LEVELS)
def test_the_block_loop_does_not_change_the_answer(level):
    """The bootstrap runs in memory-bounded blocks. Blocks are an allocation
    detail and must not move a single bound, however small they get."""
    import evalaudit.agreement as agreement

    df = varied_items(n_items=20, seed=4)
    one_block = rater_agreement(df, level=level, n_boot=500, seed=34)

    original = agreement._BLOCK_BUDGET
    agreement._BLOCK_BUDGET = 50      # forces many small blocks
    try:
        many_blocks = rater_agreement(df, level=level, n_boot=500, seed=34)
    finally:
        agreement._BLOCK_BUDGET = original

    assert many_blocks.ci_low == pytest.approx(one_block.ci_low, abs=1e-12)
    assert many_blocks.ci_high == pytest.approx(one_block.ci_high, abs=1e-12)
    assert many_blocks.n_boot_usable == one_block.n_boot_usable


def test_bootstrap_coverage():
    """The 95% interval should cover the population alpha about 95% of the
    time when items are drawn from a fixed population.

    There is no closed form for the alpha of a generating process, so the
    target is alpha computed on one large fixed pool of items. Each trial
    draws a sample of items from that pool. The bounds are wider than the
    ones in test_compare.py because alpha's sampling distribution is skewed
    and the percentile bootstrap does not fully correct for that.

    Band arithmetic. examples/coverage_validation_study.py ran 2,000
    datasets of this design on seed 2412 and measured 0.9490, standard
    error 0.0049. So skew costs little here. The band is 0.9490 plus or
    minus 3.29 times sqrt(0.949 * 0.051 / 200 + 0.0049 ** 2) = 0.0537, so
    0.895 to 1.003, a false-alarm rate of 0.001. The high edge stays at the
    old 0.99. Seed 71 gives 0.955. With 200 datasets the power is low.
    Against a true coverage moved by 3 and 1.5 points down and 1.5 and 3
    up it is 0.09, 0.01, 0.01, 0.08. Only a large shortfall fails here.
    """
    rng = np.random.default_rng(71)
    pool_size = 6000
    n_raters = 3
    truth = rng.choice([1, 2, 3, 4, 5], size=pool_size)
    pool = np.empty((n_raters, pool_size))
    for i in range(n_raters):
        noise = rng.random(pool_size) < 0.3
        pool[i] = np.where(noise, rng.choice([1, 2, 3, 4, 5], size=pool_size), truth)

    population_alpha = kref.alpha(
        reliability_data=pool, level_of_measurement="nominal"
    )

    trials = 200
    n = 120
    covered = 0
    for _ in range(trials):
        take = rng.choice(pool_size, size=n, replace=False)
        df = to_long(pool[:, take])
        r = rater_agreement(df, n_boot=400, seed=int(rng.integers(1_000_000)))
        if r.ci_low <= population_alpha <= r.ci_high:
            covered += 1
    rate = covered / trials
    assert 0.895 <= rate <= 0.99, f"coverage was {rate:.3f}"


# --------------------------------------------------------------------------
# summary(), and refusing to read noise as signal
# --------------------------------------------------------------------------

def test_summary_refuses_when_nothing_was_graded_twice():
    rows = [(f"u{i}", "r0", float(i % 3)) for i in range(40)]
    rows += [(f"v{i}", "r1", float(i % 3)) for i in range(40)]
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    r = rater_agreement(df)

    assert r.n_overlapping_items == 0
    assert np.isnan(r.alpha)
    text = r.summary().lower()
    assert "never measurable" in text
    assert "graded" in text
    assert "alpha 0." not in text and "alpha of 0." not in text


def test_summary_lists_a_clear_outlier_first_and_does_not_name_it():
    """This test used to require the summary to name r3, a rater grading at
    random beside three who track the truth. The rule behind the name was
    withdrawn in 0.4.0, since it also named raters on noise. The summary
    lists alpha with each rater left out instead, and r3 heads that list,
    where a reader looking for a lead will find it."""
    rng = np.random.default_rng(73)
    truth = rng.choice([1, 2, 3, 4, 5], size=300)
    arr = np.empty((4, 300))
    for i in range(3):
        noise = rng.random(300) < 0.08
        arr[i] = np.where(noise, rng.choice([1, 2, 3, 4, 5], size=300), truth)
    arr[3] = rng.choice([1, 2, 3, 4, 5], size=300)
    df = to_long(arr)

    r = rater_agreement(df, n_boot=500, seed=8)
    assert r.dropout_is_distinguishable
    assert r.top_dropout_rater is None
    assert NAMES_A_RATER not in r.summary()
    top = r.rater_dropout.iloc[0]
    assert top["rater_id"] == "r3"
    assert (
        f"{LISTS_THE_DROPOUT}{top['alpha_without']:.3f} without r3 "
        f"({top['delta']:+.3f})"
    ) in r.summary()
    assert NO_DROPOUT_VERDICT in r.summary()


def test_summary_refuses_to_name_an_outlier_on_thin_data():
    """Six overlapping items cannot separate three raters, and a table that
    still ranks somebody first invites the reader to act on noise."""
    rng = np.random.default_rng(79)
    arr = rng.choice([1, 2, 3, 4, 5], size=(3, 6)).astype(float)
    df = to_long(arr)

    r = rater_agreement(df, n_boot=500, seed=9)
    assert not r.dropout_is_distinguishable
    assert r.top_dropout_rater is None
    assert NAMES_A_RATER not in r.summary()
    assert NO_DROPOUT_VERDICT in r.summary()


def test_the_naming_rule_is_the_shift_against_the_sampling_error():
    """The withdrawn rule, asserted directly on dropout_is_distinguishable.
    It holds when removing a rater shifts alpha by more than the sampling
    error on alpha. Before 0.4.0 the summary named a rater when it held.
    Since 0.4.0 the summary lists the leave-one-out alphas and names nobody,
    and the property still computes the rule for callers who read it.

    The obvious alternative, comparing the leave-one-out alpha to ci_high,
    fails on data that is nothing but noise. When alpha sits near zero the
    interval runs far below it and barely above, so ci_high is a low bar and
    a rater picked out of six random items clears it. The test above pins
    that case; this one pins the rule as the property computes it.
    """
    for seed, n_items, n_noisy in [(83, 300, 1), (89, 8, 1), (97, 40, 0)]:
        rng = np.random.default_rng(seed)
        truth = rng.choice([1, 2, 3, 4, 5], size=n_items)
        arr = np.empty((4, n_items))
        for i in range(4 - n_noisy):
            noise = rng.random(n_items) < 0.1
            arr[i] = np.where(
                noise, rng.choice([1, 2, 3, 4, 5], size=n_items), truth
            )
        for i in range(4 - n_noisy, 4):
            arr[i] = rng.choice([1, 2, 3, 4, 5], size=n_items)

        r = rater_agreement(to_long(arr), n_boot=500, seed=seed)
        shift = r.rater_dropout["delta"].max()
        sampling_error = (r.ci_high - r.ci_low) / 2
        expected = bool(np.isfinite(shift) and shift > sampling_error)
        assert r.dropout_is_distinguishable is expected

    # and the rule the implementation must not be using instead
    rng = np.random.default_rng(79)
    noise = rater_agreement(
        to_long(rng.choice([1, 2, 3, 4, 5], size=(3, 6)).astype(float)),
        n_boot=500,
        seed=9,
    )
    assert noise.rater_dropout["alpha_without"].max() > noise.ci_high
    assert not noise.dropout_is_distinguishable


def test_summary_will_not_name_anyone_without_an_interval():
    """No bootstrap means no way to tell signal from noise, so no name."""
    rng = np.random.default_rng(101)
    truth = rng.choice([1, 2, 3, 4, 5], size=300)
    arr = np.empty((4, 300))
    for i in range(3):
        arr[i] = truth
    arr[3] = rng.choice([1, 2, 3, 4, 5], size=300)
    r = rater_agreement(to_long(arr), bootstrap_ci=False)
    assert not r.dropout_is_distinguishable
    assert r.top_dropout_rater is None
    assert NAMES_A_RATER not in r.summary()
    assert NO_DROPOUT_VERDICT in r.summary()


def test_summary_will_not_name_anyone_with_only_two_raters():
    """Every leave-one-out alpha is undefined here, so there is nobody to
    name and no sentence that names one."""
    rng = np.random.default_rng(103)
    arr = rng.choice([1, 2, 3], size=(2, 50)).astype(float)
    r = rater_agreement(to_long(arr), n_boot=300, seed=10)
    assert r.top_dropout_rater is None
    assert NAMES_A_RATER not in r.summary()


def test_summary_reports_alpha_and_the_interval():
    rng = np.random.default_rng(107)
    df = to_long(random_matrix(rng, 4, 80, [1, 2, 3]))
    text = rater_agreement(df, n_boot=400, seed=11).summary()
    assert "95%" in text
    assert "alpha" in text.lower()


def test_summary_flags_alpha_below_the_conventional_floor():
    """Alpha under 0.667 is the line Krippendorff draws for data nobody
    should draw conclusions from, and the summary has to say it."""
    rng = np.random.default_rng(109)
    arr = rng.choice([1, 2, 3, 4, 5], size=(3, 200)).astype(float)
    r = rater_agreement(to_long(arr), n_boot=300, seed=12)
    assert r.alpha < 0.667
    assert "0.667" in r.summary()


def test_summary_mentions_how_many_items_carried_the_estimate():
    rows = [(f"u{i}", "r0", float(i % 3)) for i in range(100)]
    rows += [(f"u{i}", "r1", float(i % 3)) for i in range(10)]
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    r = rater_agreement(df, n_boot=300, seed=13)
    assert r.n_overlapping_items == 10
    assert "10 of 100 items" in r.summary()


def test_summary_is_a_string_in_every_branch():
    """Whatever the shape of the data, summary() returns prose."""
    frames = [
        pd.DataFrame(
            [("a", "r0", 1.0), ("a", "r1", 1.0)],
            columns=["item_id", "rater_id", "rating"],
        ),
        pd.DataFrame(
            [("a", "r0", 1.0), ("b", "r1", 2.0)],
            columns=["item_id", "rater_id", "rating"],
        ),
        to_long(np.random.default_rng(113).choice([1, 2], size=(3, 20)).astype(float)),
    ]
    for df in frames:
        text = rater_agreement(df, n_boot=200, seed=14).summary()
        assert isinstance(text, str) and len(text) > 20


def test_alpha_is_undefined_when_every_comparable_rating_is_identical():
    """No variation means no denominator. That is undefined, not perfect."""
    rows = [(f"u{i}", r, 1.0) for i in range(20) for r in ("r0", "r1")]
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    r = rater_agreement(df, bootstrap_ci=False)
    assert np.isnan(r.alpha)
    assert "undefined" in r.summary().lower()


# --------------------------------------------------------------------------
# Cohen's kappa, checked against statsmodels
# --------------------------------------------------------------------------

# Expected agreement is the two raters' marginals crossed, sum_c p1_c p2_c.
# When one rater used every category equally often their marginals are a
# constant vector, and crossing the two is then arithmetically the same as
# squaring either one. So a fixture with a uniform rater cannot tell the
# right expression from several wrong ones, including squaring rater 1's
# marginals instead of crossing them.
#
# Every fixture below except the last one is uniform in rater 1, so the
# last one is the only one doing this part of the job. The three before it
# were named for the shape of the *data*, and one of them was named for a
# lopsidedness it does not have.
KAPPA_CASES = [
    ([1, 1, 1, 0, 0, 0, 1, 0, 1, 0], [1, 0, 1, 1, 0, 0, 1, 1, 1, 0]),
    ([2, 1, 3, 2, 1, 3, 3, 2, 1, 1, 2, 3], [2, 2, 3, 2, 1, 1, 3, 2, 1, 2, 2, 3]),
    ([1] * 20 + [0] * 20, [1] * 15 + [0] * 5 + [1] * 5 + [0] * 15),
    ([1] * 30 + [0] * 10, [1] * 25 + [0] * 5 + [1] * 3 + [0] * 7),
]

KAPPA_IDS = [
    "binary-balanced",
    "three-way-balanced",
    # 20/20 against 20/20. Both margins are even. This was called "lopsided"
    # and it is the most balanced fixture here.
    "both-margins-even",
    # 30/10 against 28/12. The only fixture where the two raters' marginals
    # differ and neither is uniform.
    "unbalanced-margins",
]


@pytest.mark.parametrize("r1, r2", KAPPA_CASES, ids=KAPPA_IDS)
def test_cohens_kappa_matches_statsmodels(r1, r2):
    result = cohens_kappa(r1, r2)

    cats = sorted(set(r1) | set(r2))
    idx = {c: i for i, c in enumerate(cats)}
    table = np.zeros((len(cats), len(cats)))
    for a, b in zip(r1, r2):
        table[idx[a], idx[b]] += 1
    expected = sm_cohens_kappa(table).kappa

    assert result.kappa == pytest.approx(expected, abs=1e-9)
    assert result.n_items == len(r1)
    assert result.n_raters == 2
    assert result.method == "cohen"


def test_the_kappa_fixtures_include_an_unbalanced_rater():
    """Guard the guard.

    The cross-marginal check above is only a check on fixtures where the two
    raters' marginals differ and neither is uniform. Three of the four are
    uniform in rater 1, which is how a wrong expected-agreement term sat
    there undetected. This fails if the one fixture that does the work is
    removed or quietly balanced.
    """
    discriminating = []
    for r1, r2 in KAPPA_CASES:
        cats = sorted(set(r1) | set(r2))
        m1 = np.array([sum(1 for v in r1 if v == c) for c in cats], dtype=float)
        m2 = np.array([sum(1 for v in r2 if v == c) for c in cats], dtype=float)
        n = len(r1)
        crossed = float(m1 @ m2) / (n * n)
        squared = float(m1 @ m1) / (n * n)
        if abs(crossed - squared) > 1e-12:
            discriminating.append((list(m1), list(m2)))

    assert discriminating, (
        "every kappa fixture has a uniform rater-1 marginal, so crossing the "
        "two raters' marginals and squaring rater 1's give the same number "
        "on all of them. At least one fixture must tell those apart."
    )


def test_cohens_kappa_perfect_and_chance():
    perfect = cohens_kappa([1, 2, 3, 1, 2, 3], [1, 2, 3, 1, 2, 3])
    assert perfect.kappa == pytest.approx(1.0)
    assert perfect.p_observed == pytest.approx(1.0)

    rng = np.random.default_rng(127)
    a = rng.choice([0, 1], size=4000)
    b = rng.choice([0, 1], size=4000)
    assert abs(cohens_kappa(a, b).kappa) < 0.06


def test_cohens_kappa_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        cohens_kappa([1, 2, 3], [1, 2])


def _two_raters(both_zero, both_one, zero_one, one_zero):
    """Two raters on 0/1, built from the four cells of their 2x2 table."""
    r1 = [0] * both_zero + [1] * both_one + [0] * zero_one + [1] * one_zero
    r2 = [0] * both_zero + [1] * both_one + [1] * zero_one + [0] * one_zero
    return r1, r2


def _hand_kappa(both_zero, both_one, zero_one, one_zero):
    n = both_zero + both_one + zero_one + one_zero
    observed = (both_zero + both_one) / n
    r1_zero = (both_zero + zero_one) / n
    r2_zero = (both_zero + one_zero) / n
    expected = r1_zero * r2_zero + (1 - r1_zero) * (1 - r2_zero)
    return (observed - expected) / (1 - expected)


def _hand_alpha(both_zero, both_one, zero_one, one_zero):
    """Nominal alpha for two raters on 0/1, from the coincidence matrix.

    Each item is a unit of two values. A split item puts one count in each
    off-diagonal cell, so the off-diagonal total is twice the split items.
    """
    zeros = 2 * both_zero + zero_one + one_zero
    ones = 2 * both_one + zero_one + one_zero
    total = zeros + ones
    off_diagonal = 2 * (zero_one + one_zero)
    return 1 - (total - 1) * off_diagonal / (2 * zeros * ones)


def test_alpha_has_the_prevalence_problem_kappa_has():
    """Alpha and kappa fall together when the scale goes lopsided.

    KappaResult.summary() and the cohens_kappa docstring both said
    Krippendorff's alpha does not have kappa's prevalence problem. The two
    texts agreed with each other and both were wrong. At 90% raw agreement
    the statistics sit within 0.003 of each other on a balanced scale and
    on a 90/10 one, and both fall by about 0.35 between the two.

    The figures are worked by hand here, so the texts have to survive an
    outside computation rather than agree with each other.
    """
    balanced, lopsided = (45, 45, 5, 5), (85, 5, 5, 5)
    found = {}
    for name, cells in (("balanced", balanced), ("lopsided", lopsided)):
        r1, r2 = _two_raters(*cells)
        kappa = cohens_kappa(r1, r2)
        alpha = rater_agreement(
            to_long(np.array([r1, r2])), bootstrap_ci=False
        ).alpha
        assert kappa.p_observed == pytest.approx(0.90)
        assert kappa.kappa == pytest.approx(_hand_kappa(*cells), abs=1e-12)
        assert alpha == pytest.approx(_hand_alpha(*cells), abs=1e-12)
        found[name] = (kappa.kappa, alpha)

    (k_bal, a_bal), (k_lop, a_lop) = found["balanced"], found["lopsided"]
    assert (round(k_bal, 3), round(a_bal, 3)) == (0.800, 0.801)
    assert (round(k_lop, 3), round(a_lop, 3)) == (0.444, 0.447)

    # The relationship. Alpha falls as far as kappa does.
    assert k_bal - k_lop > 0.3
    assert a_bal - a_lop > 0.3
    assert abs((a_bal - a_lop) - (k_bal - k_lop)) < 0.01

    # The texts. Neither may say alpha escapes the problem, and the figures
    # the docstring quotes have to be the computed ones.
    summary = cohens_kappa(*_two_raters(*lopsided)).summary()
    doc = " ".join(cohens_kappa.__doc__.split())
    for text in (summary, doc):
        assert "does not have that problem" not in text
        assert "Alpha does not have" not in text
    assert "Krippendorff's alpha moves the same way" in summary
    assert f"kappa {k_bal:.3f} and alpha {a_bal:.3f}" in doc
    assert f"kappa {k_lop:.3f} and alpha {a_lop:.3f}" in doc


def test_cohens_kappa_rejects_empty():
    with pytest.raises(ValueError):
        cohens_kappa([], [])


# --------------------------------------------------------------------------
# Fleiss' kappa, checked against statsmodels
# --------------------------------------------------------------------------

@pytest.mark.parametrize("n_raters, n_items, values", [
    (3, 30, [1, 2, 3]),
    (5, 25, [0, 1]),
    (4, 40, [1, 2, 3, 4, 5]),
])
def test_fleiss_kappa_matches_statsmodels(n_raters, n_items, values):
    rng = np.random.default_rng(131)
    arr = rng.choice(values, size=(n_raters, n_items)).astype(float)
    df = to_long(arr)

    result = fleiss_kappa(df)

    cats = sorted(set(values))
    table = np.zeros((n_items, len(cats)))
    for j in range(n_items):
        for i in range(n_raters):
            table[j, cats.index(arr[i, j])] += 1
    expected = sm_fleiss_kappa(table)

    assert result.kappa == pytest.approx(expected, abs=1e-9)
    assert result.n_items == n_items
    assert result.n_raters == n_raters
    assert result.method == "fleiss"


def test_fleiss_kappa_needs_the_same_number_of_raters_per_item():
    """Fleiss is only defined on a fixed rater count. Refuse rather than
    quietly compute something else, and point at the function that does
    handle ragged data."""
    rows = [
        ("u0", "r0", 1.0), ("u0", "r1", 1.0), ("u0", "r2", 2.0),
        ("u1", "r0", 1.0), ("u1", "r1", 2.0),
    ]
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    with pytest.raises(ValueError, match="rater_agreement"):
        fleiss_kappa(df)


def test_fleiss_kappa_perfect_agreement():
    rng = np.random.default_rng(137)
    truth = rng.choice([1, 2, 3], size=30)
    arr = np.vstack([truth, truth, truth]).astype(float)
    assert fleiss_kappa(to_long(arr)).kappa == pytest.approx(1.0)


# --------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------

def test_rejects_missing_columns():
    df = pd.DataFrame({"item": ["a"], "rater_id": ["r0"], "rating": [1.0]})
    with pytest.raises(ValueError, match="item_id"):
        rater_agreement(df)


def test_rejects_empty_frame():
    df = pd.DataFrame(columns=["item_id", "rater_id", "rating"])
    with pytest.raises(ValueError):
        rater_agreement(df)


def test_rejects_unknown_level():
    rng = np.random.default_rng(139)
    df = to_long(random_matrix(rng, 3, 10, [1, 2, 3]))
    with pytest.raises(ValueError, match="level"):
        rater_agreement(df, level="ratio")


def test_rejects_duplicate_rater_item_pairs():
    """Two rows for the same rater on the same item double-count that
    rater's opinion and push alpha up. Refuse rather than inflate."""
    rows = [("u0", "r0", 1.0), ("u0", "r0", 2.0), ("u0", "r1", 1.0)]
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    with pytest.raises(ValueError, match="duplicate"):
        rater_agreement(df)


def test_drops_rows_with_a_missing_rating():
    """A blank rating is an ungraded item, not a rating of zero."""
    rows = [
        ("u0", "r0", 1.0), ("u0", "r1", 1.0),
        ("u1", "r0", 2.0), ("u1", "r1", np.nan),
    ]
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    r = rater_agreement(df, bootstrap_ci=False)
    assert r.n_overlapping_items == 1
    assert r.n_items == 2


def test_does_not_mutate_the_input_frame():
    rng = np.random.default_rng(149)
    df = to_long(random_matrix(rng, 3, 20, [1, 2, 3]))
    before = df.copy()
    rater_agreement(df, n_boot=200, seed=15)
    pd.testing.assert_frame_equal(df, before)


def test_column_order_does_not_matter():
    rng = np.random.default_rng(151)
    df = to_long(random_matrix(rng, 3, 20, [1, 2, 3]))
    shuffled = df[["rating", "rater_id", "item_id"]]
    assert rater_agreement(df, bootstrap_ci=False).alpha == pytest.approx(
        rater_agreement(shuffled, bootstrap_ci=False).alpha
    )


def test_string_rater_and_item_ids_survive():
    rows = [
        ("essay-01", "alice", 3.0), ("essay-01", "bob", 4.0),
        ("essay-02", "alice", 2.0), ("essay-02", "bob", 2.0),
    ]
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    r = rater_agreement(df, bootstrap_ci=False)
    assert set(r.rater_dropout["rater_id"]) == {"alice", "bob"}
    assert set(r.item_disagreement["item_id"]) == {"essay-01", "essay-02"}


def test_string_ratings_survive_at_nominal():
    """Labels, not numbers, in the rating column.

    The common shape for a categorical rubric. Graders tick "pass" or
    "fail" and nobody maps them to integers on the way in. Nominal is
    defined on unordered labels, so this has to work without the caller
    doing that mapping.

    Checked by relabelling rather than against a fixed number. Alpha does
    not care what the categories are called, only which ratings match, so
    the string version and the same data mapped to integers have to agree
    exactly, and both have to match the reference package on the integers.

    This was broken for the life of the module. _coded_values built the
    value domain from the row count and returned the unique labels where
    the per-row codes belonged, so a non-numeric rating column raised
    IndexError out of the coincidence matrix. It surfaced through
    judge_validation, where string labels are the normal case, and the
    regression belongs here where the code lives.
    """
    rng = np.random.default_rng(163)
    labels = np.array(["pass", "fail", "borderline"])
    codes = rng.integers(0, 3, size=(4, 30))

    lettered = to_long(codes.astype(float)).assign(
        rating=lambda d: labels[d["rating"].astype(int)]
    )
    numeric = to_long(codes.astype(float))

    from_labels = rater_agreement(lettered, bootstrap_ci=False).alpha
    from_numbers = rater_agreement(numeric, bootstrap_ci=False).alpha

    assert from_labels == pytest.approx(from_numbers, abs=1e-12)
    assert from_labels == pytest.approx(
        kref.alpha(reliability_data=codes, level_of_measurement="nominal"),
        abs=1e-9,
    )
    assert 0.0 < from_labels < 1.0, "the fixture stopped exercising the metric"


def test_string_ratings_are_refused_at_the_ordered_levels():
    """The other half. Ordinal and interval read the values as positions, so
    labels there are a question the data cannot answer.
    """
    rows = [
        ("i1", "alice", "pass"), ("i1", "bob", "fail"),
        ("i2", "alice", "fail"), ("i2", "bob", "fail"),
    ]
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])

    for level in ["ordinal", "interval"]:
        with pytest.raises(ValueError, match="numeric"):
            rater_agreement(df, level=level, bootstrap_ci=False)


# --------------------------------------------------------------------------
# Public surface
# --------------------------------------------------------------------------

def test_returns_a_frozen_agreement_result():
    rng = np.random.default_rng(157)
    df = to_long(random_matrix(rng, 3, 20, [1, 2, 3]))
    r = rater_agreement(df, bootstrap_ci=False)
    assert isinstance(r, AgreementResult)
    with pytest.raises(Exception):
        r.alpha = 0.5


def test_kappas_return_a_frozen_kappa_result():
    r = cohens_kappa([1, 0, 1], [1, 1, 1])
    assert isinstance(r, KappaResult)
    assert isinstance(r.summary(), str)
    with pytest.raises(Exception):
        r.kappa = 0.5


def test_result_records_the_level_it_used():
    rng = np.random.default_rng(163)
    df = to_long(random_matrix(rng, 3, 20, [1, 2, 3]))
    for level in LEVELS:
        assert rater_agreement(df, level=level, bootstrap_ci=False).level == level


def test_agreement_is_importable_from_the_package_root():
    import evalaudit

    assert hasattr(evalaudit, "rater_agreement")
    assert hasattr(evalaudit, "cohens_kappa")
    assert hasattr(evalaudit, "fleiss_kappa")
    assert hasattr(evalaudit, "AgreementResult")
    assert hasattr(evalaudit, "KappaResult")


# --------------------------------------------------------------------------
# The rater dropout verdict is withdrawn
#
# The summary named a rater when the largest leave-one-out shift beat half
# the width of the interval on alpha. That compares the shift with the
# sampling error on alpha, and the shift has a sampling error of its own
# that can be much larger. In 500 simulated evals where the third of three
# raters graded a fifth of the items, it named r1 or r2, who graded every
# item, in 32.0% of them. The summary now lists the leave-one-out alphas and
# names nobody.
# --------------------------------------------------------------------------

def _unequal_graders(seed):
    """Three raters who differ only by chance, each wrong 10% of the time.

    r1 and r2 grade all 60 items and r3 grades about a fifth of them. The
    draws come in the order the CHANGELOG simulation makes them, one for
    whether the rater graded the item and one for the rating.
    """
    rng = np.random.default_rng(10_000 + seed)
    rows = []
    for i in range(60):
        truth = int(rng.integers(0, 2))
        for rater in ("r1", "r2", "r3"):
            share = 0.2 if rater == "r3" else 1.0
            if rng.random() > share:
                continue
            value = truth if rng.random() > 0.1 else 1 - truth
            rows.append({"item_id": f"i{i}", "rater_id": rater, "rating": value})
    return pd.DataFrame(rows)


def test_the_unequal_grading_case_names_nobody():
    """The case the CHANGELOG quotes. Nothing separates these raters, and
    the withdrawn rule named r2, who graded every item, with "Dropping r2
    raises alpha to 0.878, a shift of 0.326 against a sampling error of
    0.200". The rule still fires on this data. The summary no longer acts
    on it."""
    data = _unequal_graders(1)
    assert data["rater_id"].value_counts().to_dict() == {
        "r1": 60, "r2": 60, "r3": 16,
    }
    r = rater_agreement(data, n_boot=500, seed=1)
    assert r.dropout_is_distinguishable
    assert r.top_dropout_rater is None
    text = r.summary()
    assert NAMES_A_RATER not in text
    assert (
        LISTS_THE_DROPOUT + "0.878 without r2 (+0.326), 0.524 without r3 "
        "(-0.028), and 0.483 without r1 (-0.069). " + NO_DROPOUT_VERDICT
    ) in text


def test_the_audit_carries_the_list_and_keeps_its_severity():
    """No audit finding took its severity from the dropout rule. On the
    unequal case the finding is a warning because the interval on alpha
    runs both sides of 0.667, before and after the rule was withdrawn."""
    from evalaudit import audit

    r = audit(ratings=_unequal_graders(1), config={"seed": 1, "n_boot": 500})
    f = [x for x in r.findings if x.check == "agreement"][0]
    assert f.severity == "warning"
    assert f.title == (
        "The data cannot show that rater agreement clears the working "
        "threshold"
    )
    assert NAMES_A_RATER not in f.detail
    assert NO_DROPOUT_VERDICT in f.detail


def test_an_undefined_leave_one_out_alpha_is_listed_as_undefined():
    """Dropping a leaves b and c with no item in common."""
    rows = [
        ("u0", "a", 1.0), ("u0", "b", 2.0),
        ("u1", "a", 2.0), ("u1", "b", 2.0),
        ("u2", "a", 1.0), ("u2", "c", 1.0),
        ("u3", "a", 2.0), ("u3", "c", 1.0),
    ]
    r = rater_agreement(
        pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"]),
        bootstrap_ci=False,
    )
    table = r.rater_dropout.set_index("rater_id")
    assert np.isnan(table.loc["a", "alpha_without"])
    assert np.isfinite(table.loc["b", "alpha_without"])
    assert ", and undefined without a. " + NO_DROPOUT_VERDICT in r.summary()


def test_the_dropout_list_stops_at_five_raters():
    rng = np.random.default_rng(113)
    truth = rng.choice([1, 2, 3], size=40)
    arr = np.empty((8, 40))
    for i in range(8):
        noise = rng.random(40) < 0.1
        arr[i] = np.where(noise, rng.choice([1, 2, 3], size=40), truth)
    r = rater_agreement(to_long(arr), n_boot=300, seed=12)
    assert len(r.rater_dropout) == 8
    text = r.summary()
    assert text.count(" without r") == 5
    assert ", with 3 more in rater_dropout." in text
    assert NO_DROPOUT_VERDICT in text


def test_the_withdrawn_rule_is_documented_with_its_figures():
    doc = " ".join(AgreementResult.dropout_is_distinguishable.__doc__.split())
    assert "Withdrawn from the summary and the audit in 0.4.0" in doc
    for figure in ("4.2%", "32.0%", "72.4%"):
        assert figure in doc
    top = " ".join(AgreementResult.top_dropout_rater.__doc__.split())
    assert "Always None" in top


# --------------------------------------------------------------------------
# Counts of one
#
# A count of one takes the singular noun, and a sentence that goes on about
# the thing counted takes the singular too. Each test builds the smallest
# input that reaches its sentence, asserts the counts that put it on that
# branch, and compares the whole summary.
# --------------------------------------------------------------------------

def test_cohens_kappa_counts_one_item_in_the_singular():
    """One item the two raters split on. It said "(1 items, ...)"."""
    r = cohens_kappa(["a"], ["b"])
    assert (r.n_items, r.n_raters, r.n_categories) == (1, 2, 2)
    # 0.7.0 (EA-028) added an interval to kappa. One item has none, and the
    # summary now says why between the chance sentence and the tail.
    assert r.summary() == (
        "Cohen's kappa 0.000 (1 item, 2 raters, 2 categories). Raters agreed "
        "on 0.0% of ratings, and 0.0% was expected by chance. There is no "
        "interval. One item resampled is the same item every time, so there "
        "is no spread to measure. Kappa moves "
        "with how often each category is used, so the same raters score lower "
        "on a lopsided scale than a balanced one. Krippendorff's alpha moves "
        "the same way, because it also corrects for chance using how often "
        "each category is used. Prefer rater_agreement for anything you "
        "report, since alpha handles missing ratings, more than two raters "
        "and ordered scales."
    )


def test_one_item_graded_twice_is_counted_in_the_singular():
    """One item graded by two raters. It said "1 of 1 items graded"."""
    ratings = pd.DataFrame({
        "item_id": ["u0", "u0"],
        "rater_id": ["r1", "r2"],
        "rating": [1, 2],
    })
    r = rater_agreement(ratings)
    assert (r.n_items, r.n_overlapping_items) == (1, 1)
    assert r.summary() == (
        "Krippendorff's alpha is undefined (nominal, 1 of 1 item graded more "
        "than once). One item cannot carry a reliability estimate, so there "
        "is no number to report and no interval around it. The arithmetic "
        "does return a value at this size, which is why it is withheld rather "
        "than shown. Grade a larger sample twice. Leaving one rater out needs "
        "at least three raters, since dropping one of two leaves nobody to "
        "compare."
    )


def two_items_one_unanimous():
    """Two items graded by two raters, who agree on u0 and split on u1.

    A resample that draws u0 twice is unanimous, so alpha is undefined on
    it. The seeds in the test below are ones where exactly one resample is.
    """
    return pd.DataFrame({
        "item_id": ["u0", "u0", "u1", "u1"],
        "rater_id": ["r1", "r2", "r1", "r2"],
        "rating": [1, 1, 1, 2],
    })


AGREEMENT_ONE_OF_ONE_UNDEFINED = (
    "Krippendorff's alpha 0.000 (nominal, 2 of 2 items graded more than "
    "once). There is no interval. 1 of 1 resample came back undefined, above "
    "the 10% this reports through. That resample is the unanimous one, so percentiles "
    "of the rest would understate the upper bound. Without an interval there "
    "is nothing to place rater agreement against the conventional lines at "
    "0.667 and 0.800, so the data cannot show that it clears either. That "
    "does not mean it falls short of them. Leaving one rater out needs at "
    "least three raters, since dropping one of two leaves nobody to compare."
)

AGREEMENT_ONE_OF_FIVE_UNDEFINED = (
    "Krippendorff's alpha 0.000 (nominal, 2 of 2 items graded more than "
    "once). There is no interval. 1 of 5 resamples came back undefined, "
    "above the 10% this reports through. That resample is the unanimous one, so percentiles "
    "of the rest would understate the upper bound. Without an interval there "
    "is nothing to place rater agreement against the conventional lines at "
    "0.667 and 0.800, so the data cannot show that it clears either. That "
    "does not mean it falls short of them. Leaving one rater out needs at "
    "least three raters, since dropping one of two leaves nobody to compare."
)


@pytest.mark.parametrize(
    "n_boot, seed, expected",
    [
        (1, 11, AGREEMENT_ONE_OF_ONE_UNDEFINED),
        (5, 7, AGREEMENT_ONE_OF_FIVE_UNDEFINED),
    ],
    ids=["one-of-one", "one-of-five"],
)
def test_one_undefined_resample_is_counted_in_the_singular(
    n_boot, seed, expected
):
    """With n_boot=1 the one resample is undefined, and with n_boot=5 one
    of the five is, which is still past the 10% line. It said "1 of 1
    resamples", and "Those resamples are the unanimous ones" after a count
    of one. The second case keeps the resample count plural, so the
    sentence after it has to follow the number that came back undefined."""
    r = rater_agreement(two_items_one_unanimous(), n_boot=n_boot, seed=seed)
    assert (r.n_boot, r.n_boot_usable) == (n_boot, n_boot - 1)
    assert not r.has_interval
    assert r.summary() == expected


# --------------------------------------------------------------------------
# 0.7.0 regression tests. Each block names the ledger issue it guards.
# --------------------------------------------------------------------------

def _two_rater_frame(r1, r2):
    """Two raters on the same items, in long format, labels kept as given."""
    n = len(r1)
    return pd.DataFrame({
        "item_id": [f"u{j}" for j in range(n)] * 2,
        "rater_id": ["a"] * n + ["b"] * n,
        "rating": np.array(list(r1) + list(r2), dtype=object),
    })


def _full_frame(n_raters=3, n_items=10, seed=419):
    """Every rater on every item, values 1 to 3."""
    rng = np.random.default_rng(seed)
    return to_long(rng.choice([1.0, 2.0, 3.0], size=(n_raters, n_items)))


# --------------------------------------------------------------------------
# EA-003. Nominal labels are compared as given
#
# At the nominal level a label is a name. "1" and "01" are two names, and so
# are " a" and "a". Before 0.7.0 the module tried float() on every rating
# first, so numeric-looking strings merged into one category at every level.
# --------------------------------------------------------------------------

def _sixty_percent_fixture(one, other_one, zero):
    """Ten items, two raters, six agreements and four splits.

    u0 to u2 both say ``one``. u3 to u5 both say ``zero``. u6 to u9 split
    ``one`` against ``other_one``. Raw agreement is 6 of 10.

    Alpha by hand from the coincidence matrix. Each item is a unit of two,
    so every ordered pair counts 1. The value totals are 10 for ``one``, 6
    for ``zero`` and 4 for ``other_one``. So n = 20, the sum of squared
    totals is 152, and the off-diagonal total is 8, two per split item.

        alpha = 1 - (n - 1) * 8 / (n**2 - 152) = 1 - 152 / 248 = 12 / 31

    Cohen's kappa by hand. Rater a used ``one`` 7 times and ``zero`` 3
    times. Rater b used ``one`` 3 times, ``zero`` 3 times and ``other_one``
    4 times. So p_o = 0.6, p_e = (7 * 3 + 3 * 3) / 100 = 0.3 and
    kappa = 0.3 / 0.7 = 3 / 7.

    Fleiss' kappa by hand, two ratings per item. P_i is 1 on the six
    agreeing items and 0 on the four split ones, so P = 0.6. The category
    shares are 0.5, 0.3 and 0.2, so P_e = 0.38 and kappa = 0.22 / 0.62 =
    11 / 31.

    Merge ``one`` with ``other_one`` and every item agrees. That is the
    alpha of 1.000 this fixture was built to expose.
    """
    r1 = [one] * 3 + [zero] * 3 + [one] * 4
    r2 = [one] * 3 + [zero] * 3 + [other_one] * 4
    return r1, r2, _two_rater_frame(r1, r2)


SIXTY_ALPHA = 12 / 31
SIXTY_KAPPA = 3 / 7
SIXTY_FLEISS = 11 / 31

DISTINCT_LABELS = [
    ("1", "01", "0"),
    ("0", "00", "1"),
    ("1", "1.0", "0"),
    ("1", "１", "0"),           # fullwidth one, which float() reads as 1
    ("a", " a", "b"),
    ("a", "a ", "b"),
    ("é", "é", "e"),     # composed and decomposed e-acute
    ("良", "良い", "悪い"),
]
DISTINCT_IDS = [
    "1-vs-01", "0-vs-00", "1-vs-1.0", "fullwidth-1", "leading-space",
    "trailing-space", "composed-vs-decomposed", "cjk",
]


def _factorised_reliability(r1, r2):
    """The two raters as a 2 x n code matrix for the krippendorff package.

    Coded here with pandas, not by the package under test.
    """
    codes, _ = pd.factorize(np.asarray(list(r1) + list(r2), dtype=object))
    return codes.reshape(2, len(r1)).astype(float)


def test_the_sixty_percent_fixture_is_worked_by_hand():
    """The exact reproduction. Before 0.7.0 this gave alpha 1.000 and kappa
    1.000 for raters who agree on 6 of 10 items."""
    r1, r2, frame = _sixty_percent_fixture("1", "01", "0")

    assert np.mean(np.array(r1, dtype=object) == np.array(r2, dtype=object)) == 0.6
    reference = kref.alpha(
        reliability_data=_factorised_reliability(r1, r2),
        level_of_measurement="nominal",
    )
    assert reference == pytest.approx(SIXTY_ALPHA, abs=1e-12)

    alpha = rater_agreement(frame, bootstrap_ci=False).alpha
    assert alpha == pytest.approx(SIXTY_ALPHA, abs=1e-12)

    kappa = cohens_kappa(r1, r2)
    assert kappa.n_categories == 3
    assert kappa.p_observed == pytest.approx(0.6)
    assert kappa.kappa == pytest.approx(SIXTY_KAPPA, abs=1e-12)

    fleiss = fleiss_kappa(frame)
    assert fleiss.p_observed == pytest.approx(0.6)
    assert fleiss.kappa == pytest.approx(SIXTY_FLEISS, abs=1e-12)


@pytest.mark.parametrize("one, other_one, zero", DISTINCT_LABELS, ids=DISTINCT_IDS)
def test_different_labels_stay_different_at_nominal(one, other_one, zero):
    """Strings are never read as numbers, trimmed or normalised."""
    r1, r2, frame = _sixty_percent_fixture(one, other_one, zero)
    reference = kref.alpha(
        reliability_data=_factorised_reliability(r1, r2),
        level_of_measurement="nominal",
    )
    assert reference == pytest.approx(SIXTY_ALPHA, abs=1e-12)

    assert rater_agreement(frame, bootstrap_ci=False).alpha == pytest.approx(
        SIXTY_ALPHA, abs=1e-12
    )

    kappa = cohens_kappa(r1, r2)
    assert kappa.n_categories == 3
    assert kappa.p_observed == pytest.approx(0.6)
    assert kappa.kappa == pytest.approx(SIXTY_KAPPA, abs=1e-12)

    position = {one: 0, other_one: 1, zero: 2}
    table = np.zeros((10, 3))
    for j, (a, b) in enumerate(zip(r1, r2)):
        table[j, position[a]] += 1
        table[j, position[b]] += 1
    fleiss = fleiss_kappa(frame)
    assert fleiss.kappa == pytest.approx(sm_fleiss_kappa(table), abs=1e-12)
    assert fleiss.kappa == pytest.approx(SIXTY_FLEISS, abs=1e-12)


def test_numbers_equal_in_value_are_one_category():
    """1, 1.0 and numpy's 1 are the same number, so they are one label."""
    r1 = [np.int64(1)] * 3 + [0] * 3 + [1] * 4
    r2 = [1.0] * 3 + [np.float64(0.0)] * 3 + [np.float32(1.0)] * 4
    frame = _two_rater_frame(r1, r2)
    assert frame["rating"].dtype == object

    as_float = frame.assign(rating=frame["rating"].astype(float))
    alpha = rater_agreement(frame, bootstrap_ci=False).alpha
    assert alpha == pytest.approx(1.0)
    assert alpha == rater_agreement(as_float, bootstrap_ci=False).alpha

    kappa = cohens_kappa(r1, r2)
    assert kappa.n_categories == 2
    assert kappa.kappa == pytest.approx(1.0)


def test_booleans_alone_are_two_labels():
    """Python and numpy booleans together, with nothing else in the column."""
    rng = np.random.default_rng(401)
    codes = rng.integers(0, 2, size=(3, 30))
    frame = to_long(codes.astype(float))
    flags = [bool(v) if i % 2 else np.bool_(v) for i, v in enumerate(frame["rating"])]
    frame = frame.assign(rating=np.array(flags, dtype=object))

    expected = kref.alpha(
        reliability_data=codes.astype(float), level_of_measurement="nominal"
    )
    assert rater_agreement(frame, bootstrap_ci=False).alpha == pytest.approx(
        expected, abs=1e-12
    )
    r1 = [bool(v) for v in codes[0]]
    r2 = [np.bool_(v) for v in codes[1]]
    table = np.zeros((2, 2))
    np.add.at(table, (codes[0], codes[1]), 1)
    assert cohens_kappa(r1, r2).kappa == pytest.approx(
        sm_cohens_kappa(table).kappa, abs=1e-12
    )


def _refusals(r1, r2):
    """The three entry points on the same two-rater data."""
    frame = _two_rater_frame(r1, r2)
    return [
        lambda: rater_agreement(frame, bootstrap_ci=False),
        lambda: fleiss_kappa(frame),
        lambda: cohens_kappa(r1, r2),
    ]


@pytest.mark.parametrize(
    "r1, r2, shown",
    [
        (["pass", "fail", "pass", "fail"], ["pass", 2, "pass", "fail"],
         ["'pass' (str)", "2 (int)"]),
        (["1", "0", "1", "0"], [1, "0", "1", "0"], ["'1' (str)", "1 (int)"]),
    ],
    ids=["label-and-number", "one-as-text-and-number"],
)
def test_strings_mixed_with_other_values_are_refused_at_nominal(r1, r2, shown):
    """"1" against 1 cannot be resolved without guessing, so it is refused
    with an example of each kind."""
    for call in _refusals(r1, r2):
        with pytest.raises(ValueError, match="strings") as caught:
            call()
        for text in shown:
            assert text in str(caught.value)


def test_booleans_mixed_with_numbers_are_refused_at_nominal():
    r1 = [True, False, True, False]
    r2 = [1, False, True, 0]
    for call in _refusals(r1, r2):
        with pytest.raises(ValueError, match="booleans") as caught:
            call()
        assert "True (bool)" in str(caught.value)
        assert "1 (int)" in str(caught.value)


def test_the_label_check_covers_items_graded_once():
    """A bad label on an item nobody else graded is still a bad label."""
    frame = _two_rater_frame(["a", "b", "a"], ["a", "b", "b"])
    solo = pd.DataFrame({
        "item_id": ["solo"], "rater_id": ["a"],
        "rating": np.array([3], dtype=object),
    })
    with pytest.raises(ValueError, match="strings"):
        rater_agreement(pd.concat([frame, solo], ignore_index=True),
                        bootstrap_ci=False)

    numeric = to_long(np.array([[1, 2, 3], [1, 3, 3]], dtype=float))
    worded = pd.DataFrame({
        "item_id": ["solo"], "rater_id": ["r0"],
        "rating": np.array(["pass"], dtype=object),
    })
    bad = pd.concat([numeric.astype({"rating": object}), worded],
                    ignore_index=True)
    for level in ("ordinal", "interval"):
        with pytest.raises(ValueError, match="numeric"):
            rater_agreement(bad, level=level, bootstrap_ci=False)


@pytest.mark.parametrize("level", LEVELS)
def test_an_empty_string_rating_is_refused(level):
    """An empty cell read as a string is a missing rating, not a label."""
    frame = _two_rater_frame(["1", "2", "1"], ["1", "", "2"])
    with pytest.raises(ValueError, match="None or NaN"):
        rater_agreement(frame, level=level, bootstrap_ci=False)
    if level == "nominal":
        for call in _refusals(["1", "2", "1"], ["1", "", "2"]):
            with pytest.raises(ValueError, match="None or NaN"):
                call()


def test_missing_labels_are_dropped_and_not_counted():
    """None, NaN and pd.NA in a label column all mean no rating."""
    r1 = ["a", "b", "a", "b", "a", "b"]
    r2 = ["a", "b", "b", "b", None, np.nan]
    r3 = [pd.NA, "a", "a", "b", "a", "b"]
    n = len(r1)
    frame = pd.DataFrame({
        "item_id": [f"u{j}" for j in range(n)] * 3,
        "rater_id": ["r1"] * n + ["r2"] * n + ["r3"] * n,
        "rating": np.array(r1 + r2 + r3, dtype=object),
    })
    code = {"a": 0.0, "b": 1.0}
    matrix = np.array(
        [[code.get(v, np.nan) if isinstance(v, str) else np.nan for v in row]
         for row in (r1, r2, r3)]
    )
    expected = kref.alpha(reliability_data=matrix, level_of_measurement="nominal")
    result = rater_agreement(frame, bootstrap_ci=False)
    assert result.alpha == pytest.approx(expected, abs=1e-12)
    assert result.n_items == n


@pytest.mark.parametrize(
    "level, expected", [("ordinal", 0.815), ("interval", 0.849)]
)
def test_numeric_strings_keep_their_values_at_the_ordered_levels(level, expected):
    """Ordinal and interval read numbers, so "01" is 1 there. Their results
    do not move in 0.7.0."""
    df = to_long(PUBLISHED_4_OBSERVER)
    as_float = rater_agreement(df, level=level, bootstrap_ci=False).alpha
    for written in (lambda v: f"{v:g}", lambda v: f"0{v:g}", lambda v: f"{v:.1f}"):
        frame = df.assign(rating=np.array([written(v) for v in df["rating"]],
                                          dtype=object))
        alpha = rater_agreement(frame, level=level, bootstrap_ci=False).alpha
        assert alpha == as_float
        assert alpha == pytest.approx(expected, abs=5e-4)


# --------------------------------------------------------------------------
# EA-011. Constant decimals at the interval level
#
# 30 items, 2 raters, every rating 0.1, gave alpha 1.0 at level='interval'.
# The interval closed form subtracted two nearly equal sums, so a variance of
# exactly zero came out as rounding noise. Whether alpha exists is now an
# exact count of distinct pairable values.
# --------------------------------------------------------------------------

CONSTANT_VALUES = [0.0, 0.1, 0.2, 0.3, 1.0, -2.7, 1e12, 1e-12]


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize(
    "value", CONSTANT_VALUES, ids=[repr(v) for v in CONSTANT_VALUES]
)
def test_constant_ratings_leave_alpha_undefined(value, level):
    rows = [(f"u{j:02d}", rater, value) for j in range(30) for rater in ("a", "b")]
    frame = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    # the definition, looped over pairs, has no denominator either
    assert np.isnan(slow_alpha(frame, level))

    r = rater_agreement(frame, level=level, n_boot=200, seed=5)
    assert np.isnan(r.alpha)
    assert not r.has_interval
    assert r.n_boot_usable == 0
    assert r.item_disagreement["vs_chance"].isna().all()
    text = r.summary()
    assert "undefined" in text
    assert "It is not perfect agreement." in text
    assert "1.000" not in text


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("value", [0.1, 0.3, -2.7, 1e12])
def test_constant_decimals_read_as_no_variance_in_the_dropout_table(value, level):
    """Three raters, all on one value, and a solo item on another value that
    nobody else graded. Only pairable values count."""
    rows = [(f"u{j:02d}", rater, value) for j in range(20) for rater in "abc"]
    rows.append(("solo", "a", value + 1.0))
    frame = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])

    r = rater_agreement(frame, level=level, bootstrap_ci=False)
    assert np.isnan(r.alpha)
    assert r.rater_dropout["alpha_without"].isna().all()
    assert (r.rater_dropout["note"] == NOTE_NO_VARIANCE).all()


NEAR_CONSTANT = [(0.1, 1e-9), (1.0, 1e-12), (-0.3, 1e-12), (1e12, 2.0 ** -10)]


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize(
    "base, step", NEAR_CONSTANT, ids=[f"{b!r}+{s!r}" for b, s in NEAR_CONSTANT]
)
def test_nearly_constant_ratings_match_the_references(base, step, level):
    """Genuinely different values, a hair apart. Alpha exists and equals
    both references. Alpha is scale free, so the tiny spread must not
    matter, and a closed form that cancels catastrophically fails here."""
    rng = np.random.default_rng(409)
    values = base + np.arange(3) * step
    arr = random_matrix(rng, 3, 30, values, missing=0.2)
    assert len(np.unique(arr[~np.isnan(arr)])) == 3
    df = to_long(arr)

    expected = kref.alpha(reliability_data=arr, level_of_measurement=level)
    result = rater_agreement(df, level=level, bootstrap_ci=False)
    assert np.isfinite(result.alpha)
    assert result.alpha == pytest.approx(expected, abs=1e-9)
    assert result.alpha == pytest.approx(slow_alpha(df, level), abs=1e-9)


def test_bootstrap_counts_unanimous_decimal_resamples_as_undefined():
    """mostly_unanimous with every rating scaled by 0.1. A resample of only
    unanimous items has no denominator, at 0.3 as much as at 3."""
    df = mostly_unanimous(n_items=40, n_split=4)
    df = df.assign(rating=df["rating"] * 0.1)
    r = rater_agreement(df, level="interval", n_boot=300, seed=22)
    lo, hi, usable = slow_bootstrap_ci(df, "interval", n_boot=300, seed=22)

    assert usable < 300
    assert r.n_boot_usable == usable
    assert r.ci_low == pytest.approx(lo, abs=1e-9)
    assert r.ci_high == pytest.approx(hi, abs=1e-9)


@pytest.mark.parametrize("level", LEVELS)
def test_bootstrap_on_nearly_constant_ratings_matches_the_loop(level):
    df = varied_items(n_items=12, seed=3)
    df = df.assign(rating=0.1 + (df["rating"] - 1.0) * 1e-9)
    r = rater_agreement(df, level=level, n_boot=120, seed=33)
    lo, hi, usable = slow_bootstrap_ci(df, level, n_boot=120, seed=33)

    assert r.n_boot_usable == usable == 120
    assert r.ci_low == pytest.approx(lo, abs=1e-9)
    assert r.ci_high == pytest.approx(hi, abs=1e-9)


# --------------------------------------------------------------------------
# EA-012. Rater and item ids
# --------------------------------------------------------------------------

@pytest.mark.parametrize("column", ["item_id", "rater_id"])
@pytest.mark.parametrize("hole", [None, np.nan, pd.NA], ids=["None", "NaN", "NA"])
def test_a_missing_id_is_refused_with_the_column_and_row_count(column, hole):
    df = _full_frame().astype({column: object})
    df.loc[[2, 7], column] = hole
    pattern = rf"{column} must not be missing, got 2 rows"
    with pytest.raises(ValueError, match=pattern):
        rater_agreement(df, bootstrap_ci=False)
    with pytest.raises(ValueError, match=pattern):
        fleiss_kappa(df)


@pytest.mark.parametrize("column", ["item_id", "rater_id"])
def test_an_empty_string_id_is_refused(column):
    df = _full_frame()
    df.loc[[4], column] = ""
    pattern = rf"{column} must not be an empty string, got '' in 1 row\b"
    with pytest.raises(ValueError, match=pattern):
        rater_agreement(df, bootstrap_ci=False)
    with pytest.raises(ValueError, match=pattern):
        fleiss_kappa(df)


@pytest.mark.parametrize("column", ["item_id", "rater_id"])
def test_ids_mixing_strings_and_other_types_are_refused(column):
    """Rater "1" and rater 1 would be two raters without a word."""
    df = _full_frame().astype({column: object})
    df.loc[0, column] = 7
    for call in (lambda: rater_agreement(df, bootstrap_ci=False),
                 lambda: fleiss_kappa(df)):
        with pytest.raises(ValueError, match=rf"{column} must not mix strings") as caught:
            call()
        assert "7 (int)" in str(caught.value)
        assert "(str)" in str(caught.value)


def test_a_missing_id_on_a_row_with_no_rating_is_dropped_with_the_row():
    """A blank row is not a rating, whatever its id cells hold."""
    df = _full_frame()
    blank = pd.DataFrame({"item_id": [None], "rater_id": [None], "rating": [np.nan]})
    padded = pd.concat([df, blank], ignore_index=True)
    assert rater_agreement(padded, bootstrap_ci=False).alpha == (
        rater_agreement(df, bootstrap_ci=False).alpha
    )


def test_duplicate_pairs_are_refused_by_fleiss_and_under_a_repeated_index():
    rows = [("u0", "r0", 1.0), ("u0", "r0", 2.0), ("u0", "r1", 1.0)]
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"],
                      index=[5, 5, 5])
    for call in (lambda: rater_agreement(df), lambda: fleiss_kappa(df)):
        with pytest.raises(ValueError, match="duplicate"):
            call()


def test_single_rater_data_is_never_measurable():
    rows = [(f"u{j}", "only", float(j % 3)) for j in range(12)]
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    r = rater_agreement(df, n_boot=100, seed=1)
    assert (r.n_raters, r.n_items, r.n_overlapping_items) == (1, 12, 0)
    assert np.isnan(r.alpha) and not r.has_interval
    assert r.rater_dropout.empty
    assert "never measurable" in r.summary()


def test_single_item_data_gives_no_alpha():
    rows = [("only", f"r{i}", float(i % 2)) for i in range(4)]
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    r = rater_agreement(df, n_boot=100, seed=1)
    assert (r.n_items, r.n_overlapping_items, r.n_raters) == (1, 1, 4)
    assert np.isnan(r.alpha) and not r.has_interval
    assert "One item cannot carry a reliability estimate" in r.summary()


def test_a_rater_with_no_pairable_ratings_changes_nothing():
    rng = np.random.default_rng(421)
    base = to_long(random_matrix(rng, 3, 30, [1, 2, 3], missing=0.2))
    loner = pd.DataFrame(
        [(f"solo{j}", "loner", 1.0) for j in range(5)],
        columns=["item_id", "rater_id", "rating"],
    )
    with_loner = pd.concat([base, loner], ignore_index=True)

    a = rater_agreement(base, n_boot=200, seed=3)
    b = rater_agreement(with_loner, n_boot=200, seed=3)
    assert b.alpha == a.alpha
    assert (b.ci_low, b.ci_high) == (a.ci_low, a.ci_high)
    assert b.n_raters == a.n_raters + 1
    assert b.n_items == a.n_items + 5
    row = b.rater_dropout.set_index("rater_id").loc["loner"]
    assert row["n_ratings"] == 5
    assert row["alpha_without"] == pytest.approx(b.alpha)
    assert row["delta"] == pytest.approx(0.0)


@pytest.mark.parametrize("level", LEVELS)
def test_a_repeated_frame_index_changes_nothing(level):
    df = to_long(random_matrix(np.random.default_rng(431), 4, 30, [1, 2, 3, 4]))
    repeated = df.set_axis([0] * len(df))
    a = rater_agreement(df, level=level, n_boot=150, seed=4)
    b = rater_agreement(repeated, level=level, n_boot=150, seed=4)
    assert b.alpha == a.alpha
    assert (b.ci_low, b.ci_high) == (a.ci_low, a.ci_high)
    pd.testing.assert_frame_equal(b.rater_dropout, a.rater_dropout)
    pd.testing.assert_frame_equal(b.item_disagreement, a.item_disagreement)

    full = _full_frame(n_raters=3, n_items=20)
    assert fleiss_kappa(full.set_axis([1] * len(full))).kappa == (
        fleiss_kappa(full).kappa
    )


@pytest.mark.parametrize("level", LEVELS)
def test_a_sparse_design_matches_the_reference(level):
    """Eight raters, each missing 80% of sixty items."""
    rng = np.random.default_rng(433)
    arr = random_matrix(rng, 8, 60, [1, 2, 3, 4, 5], missing=0.8)
    df = to_long(arr)
    expected = kref.alpha(reliability_data=arr, level_of_measurement=level)
    assert rater_agreement(df, level=level, bootstrap_ci=False).alpha == (
        pytest.approx(expected, abs=1e-9)
    )


# --------------------------------------------------------------------------
# EA-025. Missing ratings, the same policy in every function
# --------------------------------------------------------------------------

def test_cohens_kappa_drops_items_with_a_missing_rating():
    """NaN against NaN used to land on the diagonal as agreement."""
    r1 = [1, 2, np.nan, 1, None, 2, 1, pd.NA, 2, 1]
    r2 = [1, 2, np.nan, 2, 1, 2, None, 2, 1, 1]
    k = cohens_kappa(r1, r2)

    kept_1, kept_2 = [1, 2, 1, 2, 2, 1], [1, 2, 2, 2, 1, 1]
    table = np.zeros((2, 2))
    for a, b in zip(kept_1, kept_2):
        table[a - 1, b - 1] += 1
    assert k.n_categories == 2
    assert k.n_items == 6
    assert k.p_observed == pytest.approx(4 / 6)
    assert k.kappa == pytest.approx(sm_cohens_kappa(table).kappa, abs=1e-12)
    assert k.n_dropped == 4
    assert "4 items with a missing rating were left out" in k.summary()


def test_cohens_kappa_with_no_item_rated_by_both_is_refused():
    with pytest.raises(InsufficientDataError, match="r1 and r2"):
        cohens_kappa([1, np.nan], [np.nan, 2])


def test_fleiss_kappa_drops_missing_ratings_and_then_needs_a_fixed_count():
    df = to_long(np.array([[1, 2, 1, 2], [1, 1, 2, 2], [2, 1, 1, 2]], dtype=float))
    df.loc[0, "rating"] = np.nan
    with pytest.raises(ValueError, match="rater_agreement"):
        fleiss_kappa(df)


def test_every_function_documents_its_missing_data_policy():
    for function in (rater_agreement, cohens_kappa, fleiss_kappa):
        doc = " ".join(function.__doc__.split())
        assert "missing" in doc, function.__name__


# --------------------------------------------------------------------------
# EA-026. One n_boot check
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad, message",
    [
        (0, "n_boot must be at least 1, got 0"),
        (-5, "n_boot must be at least 1, got -5"),
        (2.5, "n_boot must be a whole number, got 2.5"),
        (True, "n_boot must be a whole number, got True"),
        ("100", "n_boot must be a whole number, got '100'"),
    ],
)
def test_n_boot_is_checked_the_same_way_everywhere(bad, message):
    df = _full_frame()
    calls = [
        lambda: rater_agreement(df, n_boot=bad),
        lambda: cohens_kappa([1, 2, 1, 2], [1, 2, 2, 2], n_boot=bad),
        lambda: fleiss_kappa(df, n_boot=bad),
    ]
    for call in calls:
        with pytest.raises(ValueError, match=re.escape(message)):
            call()


def test_n_boot_is_left_alone_when_the_interval_is_off():
    df = _full_frame()
    assert rater_agreement(df, bootstrap_ci=False, n_boot=0).n_boot == 0
    assert rater_agreement(df, n_boot=np.int64(50), seed=1).n_boot == 50


# --------------------------------------------------------------------------
# EA-028 (AUDIT 13). An item bootstrap interval on both kappas, added as
# trailing arguments and fields with defaults
# --------------------------------------------------------------------------

def slow_cohen_interval(r1, r2, n_boot, seed, confidence=0.95):
    """One resample at a time from the same index matrix, with statsmodels
    computing each kappa. A resample with every rating in one category has
    no kappa and is left out."""
    r1, r2 = list(r1), list(r2)
    n = len(r1)
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    kappas = []
    for row in idx:
        a = [r1[i] for i in row]
        b = [r2[i] for i in row]
        cats = sorted(set(a) | set(b))
        if len(cats) < 2:
            kappas.append(np.nan)
            continue
        pos = {c: k for k, c in enumerate(cats)}
        table = np.zeros((len(cats), len(cats)))
        for x, y in zip(a, b):
            table[pos[x], pos[y]] += 1
        # kappa only. The variance terms statsmodels adds by default warn on
        # lopsided tables and play no part here.
        kappas.append(float(sm_cohens_kappa(table, return_results=False)))
    kappas = np.array(kappas)
    good = kappas[np.isfinite(kappas)]
    tail = (1 - confidence) / 2
    return (
        float(np.percentile(good, 100 * tail)),
        float(np.percentile(good, 100 * (1 - tail))),
        int(good.size),
    )


def slow_fleiss_interval(df, n_boot, seed, confidence=0.95):
    """The same for Fleiss, items in order of first appearance."""
    items = list(dict.fromkeys(df["item_id"]))
    cats = sorted(set(df["rating"]))
    table = np.zeros((len(items), len(cats)))
    for item, rating in zip(df["item_id"], df["rating"]):
        table[items.index(item), cats.index(rating)] += 1
    idx = np.random.default_rng(seed).integers(
        0, len(items), size=(n_boot, len(items))
    )
    kappas = []
    for row in idx:
        sub = table[row]
        if (sub.sum(axis=0) > 0).sum() < 2:
            kappas.append(np.nan)
            continue
        kappas.append(sm_fleiss_kappa(sub))
    kappas = np.array(kappas)
    good = kappas[np.isfinite(kappas)]
    tail = (1 - confidence) / 2
    return (
        float(np.percentile(good, 100 * tail)),
        float(np.percentile(good, 100 * (1 - tail))),
        int(good.size),
    )


def _noisy_pair(rng, n, categories=(0, 1, 2), keep=0.7):
    r1 = rng.choice(categories, size=n)
    r2 = np.where(rng.random(n) < keep, r1, rng.choice(categories, size=n))
    return r1, r2


def test_cohens_interval_matches_a_loop_over_the_same_index_matrix():
    r1, r2 = _noisy_pair(np.random.default_rng(433), 60)
    k = cohens_kappa(r1, r2, n_boot=300, seed=7)
    lo, hi, usable = slow_cohen_interval(r1, r2, 300, 7)
    assert (k.n_boot, k.n_boot_usable) == (300, usable)
    assert usable == 300
    assert k.ci_low == pytest.approx(lo, abs=1e-12)
    assert k.ci_high == pytest.approx(hi, abs=1e-12)
    assert k.ci_low <= k.kappa <= k.ci_high
    assert k.confidence == 0.95


def test_fleiss_interval_matches_a_loop_over_the_same_index_matrix():
    rng = np.random.default_rng(439)
    truth = rng.choice([1, 2, 3], size=50)
    arr = np.vstack([
        np.where(rng.random(50) < 0.7, truth, rng.choice([1, 2, 3], size=50))
        for _ in range(4)
    ]).astype(float)
    df = to_long(arr)
    k = fleiss_kappa(df, n_boot=300, seed=8)
    lo, hi, usable = slow_fleiss_interval(df, 300, 8)
    assert (k.n_boot, k.n_boot_usable) == (300, usable)
    assert k.ci_low == pytest.approx(lo, abs=1e-12)
    assert k.ci_high == pytest.approx(hi, abs=1e-12)
    assert k.ci_low <= k.kappa <= k.ci_high


def test_the_block_loop_does_not_move_a_kappa_bound():
    import evalaudit.agreement as agreement

    r1, r2 = _noisy_pair(np.random.default_rng(441), 80)
    df = _full_frame(n_raters=3, n_items=40, seed=442)
    one_block = (cohens_kappa(r1, r2, n_boot=300, seed=9),
                 fleiss_kappa(df, n_boot=300, seed=9))
    original = agreement._BLOCK_BUDGET
    agreement._BLOCK_BUDGET = 50
    try:
        many = (cohens_kappa(r1, r2, n_boot=300, seed=9),
                fleiss_kappa(df, n_boot=300, seed=9))
    finally:
        agreement._BLOCK_BUDGET = original
    # Same draws, so the same kappas. Matrix products over different block
    # shapes can round the last bit differently, hence the 1e-12, the same
    # allowance the alpha block test uses.
    for a, b in zip(one_block, many):
        assert a.n_boot_usable == b.n_boot_usable
        assert a.ci_low == pytest.approx(b.ci_low, abs=1e-12)
        assert a.ci_high == pytest.approx(b.ci_high, abs=1e-12)


# Two raters, three categories. Rows are rater 1, columns rater 2. The two
# raters' marginals differ, so the crossed expected agreement is exercised.
COHEN_JOINT = np.array([
    [0.30, 0.05, 0.02],
    [0.06, 0.25, 0.04],
    [0.03, 0.05, 0.20],
])


def _population_kappa(joint):
    observed = np.trace(joint)
    expected = joint.sum(axis=1) @ joint.sum(axis=0)
    return (observed - expected) / (1 - expected)


def _draw_pair(rng, n, joint=COHEN_JOINT):
    cells = rng.choice(joint.size, size=n, p=joint.ravel())
    return cells // joint.shape[1], cells % joint.shape[1]


def test_cohens_interval_agrees_with_the_asymptotic_one_on_a_large_sample():
    """At n = 3000 the percentile bootstrap and the large-sample interval
    statsmodels prints should land on nearly the same bounds.

    The tolerance is 0.25 of the asymptotic standard error. The Monte Carlo
    error of a 2.5% percentile from B = 4000 draws of a near-normal
    statistic is sqrt(0.025 * 0.975 / 4000) / phi(1.96), about 0.042
    standard errors, so 0.25 is about six of those. That leaves room for the
    two methods' own difference, which shrinks like 1 / sqrt(n) because
    kappa's sampling distribution is slightly skewed and the asymptotic
    interval is symmetric.
    """
    rng = np.random.default_rng(443)
    r1, r2 = _draw_pair(rng, 3000)
    table = np.zeros((3, 3))
    np.add.at(table, (r1, r2), 1)
    reference = sm_cohens_kappa(table)

    k = cohens_kappa(r1, r2, n_boot=4000, seed=11)
    tolerance = 0.25 * reference.std_kappa
    assert k.kappa == pytest.approx(reference.kappa, abs=1e-12)
    assert k.ci_low == pytest.approx(reference.kappa_low, abs=tolerance)
    assert k.ci_high == pytest.approx(reference.kappa_upp, abs=tolerance)


def _binomial_band(trials, rate, outside=0.001):
    """Counts a correct interval lands outside of with probability 0.001,
    as rates. Derived from the binomial, not picked."""
    low = stats.binom.ppf(outside / 2, trials, rate) / trials
    high = stats.binom.isf(outside / 2, trials, rate) / trials
    return low, high


def test_cohens_interval_coverage():
    """300 samples of 120 items from a known joint distribution. The
    population kappa is in closed form, so the target is exact.

    Band arithmetic. The band is the binomial 0.001 band at 0.95 and 300
    draws, 0.903 to 0.987. examples/coverage_validation_study.py ran 3,000
    datasets on seed 2414 and measured 0.9410, standard error 0.0043. A
    band built around that estimate, 0.9410 plus or minus 3.29 times
    sqrt(0.941 * 0.059 / 300 + 0.0043 ** 2) = 0.0469, is 0.894 to 0.988.
    That is wider than the one in use, so nothing is tightened. On a fresh
    seed the low edge fails a correct implementation about 0.4% of the
    time. Seed 449 gives 0.933. Power against a true coverage moved by 3
    and 1.5 points down and 1.5 and 3 up: 0.28, 0.06, 0.00, 0.02. At 300
    datasets this test catches a large shortfall and little else.
    """
    rng = np.random.default_rng(449)
    target = _population_kappa(COHEN_JOINT)
    trials = 300
    covered = 0
    for _ in range(trials):
        r1, r2 = _draw_pair(rng, 120)
        k = cohens_kappa(r1, r2, n_boot=500, seed=int(rng.integers(2 ** 32)))
        covered += k.ci_low <= target <= k.ci_high
    low, high = _binomial_band(trials, 0.95)
    assert low <= covered / trials <= high, f"coverage {covered / trials:.3f}"


def test_fleiss_interval_coverage():
    """300 samples of 100 items from a fixed pool of 20000. The target is
    Fleiss' kappa on the whole pool, computed by statsmodels.

    Band arithmetic. The band is the binomial 0.001 band at 0.95 and 300
    draws, 0.903 to 0.987. examples/coverage_validation_study.py ran 3,000
    datasets on seed 2415 and measured 0.9477, standard error 0.0041. A
    band built around that, 0.9477 plus or minus 3.29 times sqrt(0.9477 *
    0.0523 / 300 + 0.0041 ** 2) = 0.0444, is 0.903 to 0.992. Its low edge
    matches the one in use and its high edge is looser, so nothing is
    tightened. Seed 457 gives 0.940. Power against a true coverage moved
    by 3 and 1.5 points down and 1.5 and 3 up: 0.16, 0.02, 0.00, 0.10.
    """
    rng = np.random.default_rng(457)
    pool_size, per_item = 20000, 3
    truth = rng.choice(3, size=pool_size, p=[0.5, 0.3, 0.2])
    noisy = rng.random((pool_size, per_item)) < 0.35
    pool = np.where(noisy, rng.choice(3, size=(pool_size, per_item)), truth[:, None])
    target = sm_fleiss_kappa(
        np.stack([(pool == c).sum(axis=1) for c in range(3)], axis=1)
    )

    trials = 300
    covered = 0
    for _ in range(trials):
        take = pool[rng.choice(pool_size, size=100, replace=False)]
        df = to_long(take.T.astype(float))
        k = fleiss_kappa(df, n_boot=400, seed=int(rng.integers(2 ** 32)))
        covered += k.ci_low <= target <= k.ci_high
    low, high = _binomial_band(trials, 0.95)
    assert low <= covered / trials <= high, f"coverage {covered / trials:.3f}"


def _lopsided_pair(n_items, n_split):
    """Items both raters put in "a", plus a few they split over."""
    r1 = ["a"] * n_items
    r2 = ["a"] * (n_items - n_split) + ["b"] * n_split
    return r1, r2


def test_kappa_interval_drops_a_thin_share_of_one_category_resamples():
    """Four split items in forty. About 1.5% of resamples draw none of them,
    so every rating in them is "a" and kappa has no value there."""
    r1, r2 = _lopsided_pair(40, 4)
    k = cohens_kappa(r1, r2, n_boot=1000, seed=22)
    lo, hi, usable = slow_cohen_interval(r1, r2, 1000, 22)
    assert 900 <= usable < 1000
    assert k.n_boot_usable == usable
    assert k.ci_low == pytest.approx(lo, abs=1e-12)
    assert k.ci_high == pytest.approx(hi, abs=1e-12)


def test_kappa_interval_is_refused_past_the_undefined_floor():
    r1, r2 = _lopsided_pair(6, 1)
    k = cohens_kappa(r1, r2, n_boot=1000, seed=23)
    assert k.kappa == pytest.approx(0.0)
    assert k.n_boot_usable < 900
    assert not k.has_interval
    text = k.summary()
    dropped = 1000 - k.n_boot_usable
    assert f"There is no interval, because {dropped} of 1000 resamples came back undefined." in text

    rows = [(f"u{j}", f"r{i}", "a") for j in range(5) for i in range(3)]
    rows += [("u5", "r0", "a"), ("u5", "r1", "b"), ("u5", "r2", "b")]
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    f = fleiss_kappa(df, n_boot=1000, seed=23)
    assert not np.isnan(f.kappa)
    assert f.n_boot_usable < 900 and not f.has_interval
    assert "came back undefined" in f.summary()


def test_the_kappa_floor_is_the_one_alpha_uses():
    seen = []
    for n_items, n_split in [(40, 4), (40, 3), (40, 2), (6, 1), (30, 5)]:
        k = cohens_kappa(*_lopsided_pair(n_items, n_split), n_boot=1000, seed=24)
        assert k.has_interval is (k.n_boot_usable >= 900), (n_items, n_split)
        seen.append(k.has_interval)
    assert True in seen and False in seen


def test_kappa_has_no_interval_on_one_item_or_on_identical_items():
    one = cohens_kappa(["a"], ["b"], n_boot=200, seed=1)
    assert not one.has_interval
    assert "One item resampled is the same item every time" in one.summary()

    same = cohens_kappa(["a"] * 5, ["b"] * 5, n_boot=200, seed=1)
    assert same.kappa == pytest.approx(0.0)
    assert not same.has_interval
    assert "Every item carries the same ratings" in same.summary()

    rows = [(f"u{j}", r, v) for j in range(5) for r, v in (("x", "a"), ("y", "b"))]
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    f = fleiss_kappa(df, n_boot=200, seed=1)
    assert f.kappa == pytest.approx(-1.0)
    assert not f.has_interval
    assert "Every item carries the same ratings" in f.summary()


def test_kappa_summary_reports_the_interval():
    r1, r2 = _noisy_pair(np.random.default_rng(461), 80)
    k = cohens_kappa(r1, r2, confidence=0.9, n_boot=400, seed=3)
    assert k.has_interval
    assert f"(90% CI: {k.ci_low:.3f} to {k.ci_high:.3f}, 80 items" in k.summary()

    f = fleiss_kappa(_full_frame(n_raters=3, n_items=40), n_boot=400, seed=3)
    assert f"(95% CI: {f.ci_low:.3f} to {f.ci_high:.3f}, 40 items" in f.summary()


@pytest.mark.parametrize("bad", [0, 1, 1.5, -0.1])
def test_kappa_confidence_is_checked(bad):
    df = _full_frame()
    message = re.escape(f"confidence must be in (0, 1), got {bad}")
    for call in (lambda: cohens_kappa([1, 2], [1, 2], confidence=bad),
                 lambda: fleiss_kappa(df, confidence=bad)):
        with pytest.raises(ValueError, match=message):
            call()


def test_kappa_interval_is_deterministic_under_a_seed():
    r1, r2 = _noisy_pair(np.random.default_rng(463), 50)
    a = cohens_kappa(r1, r2, n_boot=300, seed=1)
    b = cohens_kappa(r1, r2, n_boot=300, seed=1)
    c = cohens_kappa(r1, r2, n_boot=300, seed=2)
    assert (a.ci_low, a.ci_high) == (b.ci_low, b.ci_high)
    assert (a.ci_low, a.ci_high) != (c.ci_low, c.ci_high)


def test_a_kappa_result_built_the_old_way_still_works():
    r = KappaResult(
        kappa=0.5, p_observed=0.75, p_expected=0.5, n_items=10, n_raters=2,
        n_categories=2, method="cohen",
    )
    assert np.isnan(r.ci_low) and np.isnan(r.ci_high)
    assert (r.n_boot, r.n_boot_usable, r.n_dropped) == (0, 0, 0)
    assert "No interval was computed." in r.summary()


# --------------------------------------------------------------------------
# NEW-05. Fleiss' rater count against ratings per item
# --------------------------------------------------------------------------

def test_fleiss_reports_ratings_per_item_apart_from_the_rater_count():
    """Three ratings per item drawn from six raters. The statistic uses the
    three, so the summary must not call them six raters."""
    rng = np.random.default_rng(467)
    rows = []
    for j in range(20):
        for rater in rng.choice(6, size=3, replace=False):
            rows.append((f"u{j:02d}", f"r{rater}", float(rng.integers(1, 4))))
    df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])

    k = fleiss_kappa(df, seed=0)
    assert k.n_raters == df["rater_id"].nunique() == 6
    assert k.n_ratings_per_item == 3
    text = k.summary()
    assert "3 ratings per item from 6 raters" in text
    assert ", 6 raters," not in text

    table = np.zeros((20, 3))
    for item, rating in zip(df["item_id"], df["rating"]):
        table[int(item[1:]), int(rating) - 1] += 1
    assert k.kappa == pytest.approx(sm_fleiss_kappa(table), abs=1e-12)


# --------------------------------------------------------------------------
# EA-029. Results do not alias their input or each other
# --------------------------------------------------------------------------

def test_results_do_not_share_frames_with_the_input_or_each_other():
    df = to_long(random_matrix(np.random.default_rng(479), 3, 25, [1, 2, 3]))
    before = df.copy(deep=True)
    first = rater_agreement(df, n_boot=100, seed=2)
    second = rater_agreement(df, n_boot=100, seed=2)
    pd.testing.assert_frame_equal(df, before)

    for table in (first.item_disagreement, first.rater_dropout,
                  second.item_disagreement):
        for column in table.columns:
            for source in df.columns:
                assert not np.shares_memory(
                    table[column].to_numpy(), df[source].to_numpy()
                )

    first.item_disagreement.loc[0, "disagreement"] = 99.0
    first.rater_dropout.loc[0, "alpha_without"] = 99.0
    assert second.item_disagreement.loc[0, "disagreement"] != 99.0
    assert second.rater_dropout.loc[0, "alpha_without"] != 99.0

    third = rater_agreement(df, n_boot=100, seed=2)
    pd.testing.assert_frame_equal(third.item_disagreement, second.item_disagreement)
    pd.testing.assert_frame_equal(third.rater_dropout, second.rater_dropout)

    df.loc[:, "item_id"] = "changed"
    assert "changed" not in set(second.item_disagreement["item_id"])


def test_the_kappas_leave_their_input_alone():
    r1 = np.array([1.0, 2.0, np.nan, 1.0])
    r2 = [1, 2, 2, None]
    kept1, kept2 = r1.copy(), list(r2)
    cohens_kappa(r1, r2, seed=0)
    np.testing.assert_array_equal(r1, kept1)
    assert r2 == kept2

    df = _full_frame()
    before = df.copy(deep=True)
    fleiss_kappa(df, seed=0)
    pd.testing.assert_frame_equal(df, before)


def test_the_result_says_it_is_frozen_at_the_top_level_only():
    doc = " ".join(AgreementResult.__doc__.split())
    assert "top level" in doc


# --------------------------------------------------------------------------
# NEW-16. Four undefined-dropout notes
# --------------------------------------------------------------------------

def test_all_four_undefined_notes_are_distinct_and_reachable():
    import evalaudit.agreement as agreement

    notes = {NOTE_SINGLE_RATER, NOTE_NO_OVERLAP, NOTE_NO_VARIANCE, NOTE_ONE_ITEM}
    assert len(notes) == 4 and "" not in notes
    in_code = {v for k, v in vars(agreement).items() if k.startswith("_NOTE_")}
    assert in_code == notes

    frames = [
        [("u0", "a", 1.0), ("u0", "b", 2.0), ("u1", "a", 2.0), ("u1", "b", 1.0)],
        [("u0", "hub", 1.0), ("u0", "a", 1.0), ("u1", "hub", 2.0), ("u1", "b", 2.0)],
        [("u0", "a", 1.0), ("u0", "b", 2.0), ("u1", "a", 2.0), ("u1", "c", 1.0),
         ("u2", "b", 1.0), ("u2", "c", 3.0)],
    ]
    reached = set()
    for rows in frames:
        df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
        reached |= set(rater_agreement(df, bootstrap_ci=False).rater_dropout["note"])
    assert notes <= reached


# --------------------------------------------------------------------------
# EA-034. The 0.667 and 0.800 lines are conventions
# --------------------------------------------------------------------------

def test_the_lines_are_described_as_conventions():
    from evalaudit._types import _band_verdict

    doc = " ".join(AgreementResult.__doc__.split())
    assert "0.667" in doc and "0.800" in doc
    assert "convention" in doc
    assert "convention" in " ".join(_band_verdict.__doc__.split())

    truth = np.random.default_rng(487).choice([1, 2, 3, 4], size=200)
    arr = np.vstack([truth, truth, truth]).astype(float)
    arr[0, :10] = 1.0
    r = rater_agreement(to_long(arr), n_boot=300, seed=5)
    assert r.has_interval and r.ci_low > 0.8
    assert "conventional" in r.summary()


# --------------------------------------------------------------------------
# NEW-15. The block budget counts items as well as values
# --------------------------------------------------------------------------

# Four floats for each item, value and rating column, against a budget of
# four million. The block is the most resamples that fit, worked out by hand.
@pytest.mark.parametrize(
    "n_units, n_values, n_cells, block",
    [
        (100_000, 5, 0, 9),          # 4,000,000 / 400,020
        (500, 50, 1000, 645),        # 4,000,000 / 6,200
        (20, 3, 0, 1000),            # everything fits, so no more than asked
        (10, 2000, 2000, 249),       # 4,000,000 / 16,040
        (5000, 10_000, 10_000, 40),  # exactly 4,000,000 / 100,000
        (3_000_000, 2, 0, 1),        # one resample is over the budget alone
    ],
)
def test_the_block_budget_counts_items_as_well_as_values(
    n_units, n_values, n_cells, block
):
    import evalaudit.agreement as agreement

    assert agreement._BLOCK_BUDGET == 4_000_000
    assert agreement._block_size(1000, n_units, n_values, n_cells) == block


# --------------------------------------------------------------------------
# 0.7.0 wave 2. An item bootstrap on alpha with nothing to resample
#
# Alpha reads an item only through its value counts. When every item graded
# more than once has the same counts, every resample is the same multiset of
# items, so every resample has the same alpha and the percentile interval is
# one point. It used to print as "CI: -0.917 to -0.917". Kappa already
# withheld its interval in this case. The slow loop below confirms the point
# mass without going through the package.
# --------------------------------------------------------------------------

from decimal import Decimal  # noqa: E402


def same_pattern(pattern, n_items=12, swap_every_other=False):
    """Every item carries the ratings in ``pattern``, one per rater.

    With ``swap_every_other`` the raters give the ratings in reverse order on
    odd items. Who gave which rating then differs between items, and the
    multiset of ratings, which is all alpha reads, does not.
    """
    rows = []
    for j in range(n_items):
        ratings = list(pattern)
        if swap_every_other and j % 2:
            ratings = ratings[::-1]
        for i, v in enumerate(ratings):
            rows.append((f"u{j:02d}", f"r{i}", float(v)))
    return pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])


NO_SPREAD_SENTENCE = (
    " There is no interval. Every item graded more than once carries the "
    "same ratings, so every resample is the same data and there is no "
    "spread to measure."
)


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize(
    "pattern, swap",
    [((1, 2), False), ((1, 2), True), ((1, 1, 2), False), ((2, 5, 3), True)],
    ids=["two-raters", "two-raters-swapped", "three-raters", "three-values-swapped"],
)
def test_alpha_interval_is_withheld_when_every_item_carries_the_same_ratings(
    level, pattern, swap
):
    df = same_pattern(pattern, swap_every_other=swap)
    expected = slow_alpha(df, level)
    # The slow loop gives the same alpha on every resample it draws, so the
    # resampling distribution is one point. A confidence this close to 1
    # puts the two percentiles at the smallest and largest draw.
    lo, hi, usable = slow_bootstrap_ci(df, level, n_boot=40, seed=1,
                                       confidence=0.999999)
    assert usable == 40
    assert lo == pytest.approx(expected, abs=1e-12)
    assert hi == pytest.approx(expected, abs=1e-12)

    r = rater_agreement(df, level=level, n_boot=500, seed=2)
    assert r.alpha == pytest.approx(expected, abs=1e-12)
    assert np.isnan(r.ci_low) and np.isnan(r.ci_high)
    assert not r.has_interval
    assert r.identical_items is True
    assert (r.n_boot, r.n_boot_usable) == (500, 0)
    text = r.summary()
    assert NO_SPREAD_SENTENCE in text
    assert "CI" not in text
    assert "came back undefined" not in text


def test_the_withheld_interval_matches_the_kappa_rule():
    """Cohen's kappa on the same two raters already withheld its interval
    on identical items. Alpha now agrees with it."""
    df = same_pattern((1, 2))
    r = rater_agreement(df, n_boot=300, seed=4)
    k = cohens_kappa([1] * 12, [2] * 12, n_boot=300, seed=4)
    assert not r.has_interval and not k.has_interval
    assert k.resampled is False and r.identical_items is True


def test_alpha_interval_is_drawn_once_one_item_differs():
    """Guard. One item with a different pattern is enough to make resamples
    differ, so the interval is drawn and matches the slow loop."""
    df = same_pattern((1, 2))
    extra = pd.DataFrame(
        [("u99", "r0", 1.0), ("u99", "r1", 1.0)],
        columns=["item_id", "rater_id", "rating"],
    )
    df = pd.concat([df, extra], ignore_index=True)
    r = rater_agreement(df, n_boot=120, seed=33)
    lo, hi, usable = slow_bootstrap_ci(df, "nominal", n_boot=120, seed=33)
    assert r.identical_items is False
    assert r.has_interval
    assert r.n_boot_usable == usable
    assert r.ci_low == pytest.approx(lo, abs=1e-9)
    assert r.ci_high == pytest.approx(hi, abs=1e-9)
    assert NO_SPREAD_SENTENCE not in r.summary()


def test_identical_items_are_reported_even_without_an_interval_requested():
    """identical_items describes the data. With the interval off, the
    summary still says it was not requested."""
    r = rater_agreement(same_pattern((1, 2)), bootstrap_ci=False)
    assert r.identical_items is True
    assert r.n_boot == 0
    assert "An interval was not requested." in r.summary()
    assert NO_SPREAD_SENTENCE not in r.summary()


def test_a_result_built_without_the_new_field_reads_as_before():
    """identical_items was added in 0.7.0 at the end with a default of
    False, so a result built by hand keeps its old refusal sentence."""
    r = AgreementResult(
        alpha=0.5,
        ci_low=float("nan"),
        ci_high=float("nan"),
        n_items=10,
        n_raters=2,
        n_overlapping_items=10,
        level="nominal",
        item_disagreement=pd.DataFrame(),
        rater_dropout=pd.DataFrame(),
        n_boot=1000,
        n_boot_usable=500,
    )
    assert r.identical_items is False
    text = r.summary()
    assert "500 of 1000 resamples came back undefined" in text
    assert NO_SPREAD_SENTENCE not in text


# --------------------------------------------------------------------------
# 0.7.0 wave 2. Non-finite ratings at the ordered levels
#
# inf at the ordinal level used to rank as the top category, and at the
# interval level it turned alpha and both bounds into NaN with a string of
# RuntimeWarnings. The string "nan" passed the missing-rating filter, since
# it is a string, and then converted to NaN.
# --------------------------------------------------------------------------

from contextlib import contextmanager  # noqa: E402
import warnings  # noqa: E402


@contextmanager
def no_runtime_warnings_here():
    """A RuntimeWarning fails the test, so a refusal that comes after a NaN
    has already been computed does not pass."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


# Decimal("NaN") is not here because pandas reads it as missing, so it is
# dropped with the other missing ratings before any check runs.
NON_FINITE_RATINGS = [np.inf, -np.inf, "inf", "-Infinity", "nan", Decimal("Infinity")]
NON_FINITE_IDS = ["inf", "minus-inf", "string-inf", "string-minus-infinity",
                  "string-nan", "decimal-infinity"]


@pytest.mark.parametrize("level", ["ordinal", "interval"])
@pytest.mark.parametrize("bad", NON_FINITE_RATINGS, ids=NON_FINITE_IDS)
def test_non_finite_ratings_are_refused_at_the_ordered_levels(level, bad):
    df = varied_items(n_items=10, seed=4)
    df["rating"] = df["rating"].astype(object)
    df.loc[3, "rating"] = bad
    with no_runtime_warnings_here(), pytest.raises(ValueError) as refused:
        rater_agreement(df, level=level, seed=0)
    message = str(refused.value)
    assert message.startswith(
        f"rating must be finite numbers at level={level!r}, got 1 rating "
        f"that reads as infinite or NaN, the first "
    )
    assert "Fix or drop those rows." in message
    assert not isinstance(refused.value, InsufficientDataError)


def test_the_non_finite_refusal_in_full():
    df = varied_items(n_items=10, seed=4)
    df.loc[[2, 5], "rating"] = [np.inf, -np.inf]
    with pytest.raises(ValueError) as refused:
        rater_agreement(df, level="interval", seed=0)
    assert str(refused.value) == (
        "rating must be finite numbers at level='interval', got 2 ratings "
        "that read as infinite or NaN, the first inf (float64). An infinite "
        "or NaN value is not a point on any rating scale. Fix or drop those "
        "rows. Use None or NaN for a missing rating, and it will be left out."
    )


def test_a_non_finite_rating_on_an_item_graded_once_is_refused_too():
    """Every rated row is checked, solo items included, the same as labels."""
    df = with_solo_items(varied_items(n_items=10, seed=4), 3)
    df.loc[df.index[-1], "rating"] = np.inf
    with pytest.raises(ValueError, match="must be finite numbers"):
        rater_agreement(df, level="interval", seed=0)


def test_an_infinite_label_is_still_a_label_at_nominal():
    """Guard. At the nominal level values are labels and inf is one more
    label, matched only with itself."""
    df = varied_items(n_items=10, seed=4)
    df.loc[3, "rating"] = np.inf
    r = rater_agreement(df, level="nominal", n_boot=100, seed=0)
    assert r.alpha == pytest.approx(slow_alpha(df, "nominal"), abs=1e-12)


def test_float_nan_ratings_are_still_dropped_as_missing():
    """Guard. A float NaN is a missing rating and is dropped before the
    finite check, as the docstring says."""
    df = varied_items(n_items=10, seed=4)
    kept = df.drop(index=3).reset_index(drop=True)
    df.loc[3, "rating"] = np.nan
    a = rater_agreement(df, level="interval", n_boot=100, seed=0)
    b = rater_agreement(kept, level="interval", n_boot=100, seed=0)
    assert a.alpha == b.alpha


# --------------------------------------------------------------------------
# Wave 3 item 5. An interval with no width says so.
#
# Perfect agreement on items that differ gives every resample alpha 1.000.
# The interval is then 1.000 to 1.000, and the summary used to read it as
# "The whole interval sits above 0.800", as if sampling error had been
# measured and found small. The numbers stay, since
# test_bootstrap_resamples_items_not_ratings pins them. The words change.
# --------------------------------------------------------------------------

PERFECT_EVERY_RESAMPLE = (
    "Every resample gave alpha 1.000, so the interval has no width and does "
    "not measure sampling error."
)
PERFECT_ABOVE_THE_BAR = (
    "The point estimate sits above 0.800, the conventional bar for treating "
    "coded data as reliable. This interval cannot show how far below 1.000 "
    "agreement could fall on more items."
)


def _perfect(truth, n_boot=300, seed=6):
    arr = np.vstack([truth, truth]).astype(float)
    return rater_agreement(to_long(arr), n_boot=n_boot, seed=seed)


def test_perfect_agreement_says_its_interval_has_no_width():
    truth = np.random.default_rng(67).choice([1, 2, 3, 4, 5], size=50)
    r = _perfect(truth)
    assert (r.ci_low, r.ci_high) == (1.0, 1.0)
    assert r.n_boot_usable == r.n_boot
    assert r.summary() == (
        "Krippendorff's alpha 1.000 (95% CI: 1.000 to 1.000, nominal, 50 of "
        "50 items graded more than once). " + PERFECT_EVERY_RESAMPLE + " A "
        "perfect record on 50 items graded more than once is still "
        "consistent with some disagreement on items like these. "
        + PERFECT_ABOVE_THE_BAR + " Leaving one rater out needs at least "
        "three raters, since dropping one of two leaves nobody to compare."
    )
    assert "The whole interval sits above" not in r.summary()


def test_perfect_agreement_with_some_undefined_resamples_counts_the_rest():
    """17 items carry label 1 and 3 carry label 2. A resample that draws
    only label-1 items has no expected disagreement, so it comes back
    undefined. That happens to about 4% of resamples, under the 10% this
    reports through."""
    truth = np.array([1] * 17 + [2] * 3)
    r = _perfect(truth, n_boot=1000, seed=3)
    assert r.has_interval and r.ci_low == r.ci_high == 1.0
    assert 0 < r.n_boot - r.n_boot_usable <= 100
    text = r.summary()
    assert (
        f"Every one of the {r.n_boot_usable} resamples that came back "
        f"defined, out of 1000, gave alpha 1.000, so the interval has no "
        f"width and does not measure sampling error."
    ) in text
    assert (
        "A perfect record on 20 items graded more than once is still "
        "consistent with some disagreement on items like these."
    ) in text


def test_an_interval_with_no_width_below_one_says_so():
    """Not reachable from rater_agreement on ordinary data, so built by
    hand. The band sentence still follows, since the point and the
    interval agree on where it sits."""
    r = AgreementResult(
        alpha=0.9, ci_low=0.85, ci_high=0.85, n_items=40, n_raters=2,
        n_overlapping_items=40, level="nominal",
        item_disagreement=pd.DataFrame(), rater_dropout=pd.DataFrame(),
        n_boot=500, n_boot_usable=500,
    )
    assert r.summary() == (
        "Krippendorff's alpha 0.900 (95% CI: 0.850 to 0.850, nominal, 40 of "
        "40 items graded more than once). The interval has no width, "
        "because the resamples at both of its ends gave alpha 0.850. An "
        "interval with no width does not measure sampling error. The whole "
        "interval sits above 0.800, the conventional bar for treating coded "
        "data as reliable."
    )


def test_an_interval_with_width_keeps_its_band_sentence():
    """Guard. One disagreement gives the interval width, and the summary
    reads it as before."""
    truth = np.random.default_rng(67).choice([1, 2, 3, 4, 5], size=50)
    other = truth.copy()
    other[0] = 6 - other[0] if other[0] != 3 else 1
    r = rater_agreement(
        to_long(np.vstack([truth, other]).astype(float)), n_boot=300, seed=6
    )
    assert r.ci_low < r.ci_high
    assert "no width" not in r.summary()
    assert "perfect record" not in r.summary()


import math  # noqa: E402


# --------------------------------------------------------------------------
# 0.7.0 wave 3b, E2E-08. Raters who share no label at all.
#
# One rater writes '0' and '1', the other writes the same grades as '00'
# and '01'. The nominal level compares labels as given and keeps them
# apart, which is right, and alpha comes out negative. The advice used to
# blame the rubric. Two sides
# with no label in common is an encoding signal the module can see.
# --------------------------------------------------------------------------

NO_LABEL_IN_COMMON = (
    "No two raters used a label in common, so no item could get two matching "
    "ratings. That usually means the raters wrote the same grade in "
    "different ways, such as '1' and '01'."
)
CHECK_THE_ENCODING = (
    "Check how each rater wrote the labels before changing the rubric or "
    "reading anything into the scores it produced."
)
TWO_RATERS_NO_DROPOUT = (
    "Leaving one rater out needs at least three raters, since dropping one "
    "of two leaves nobody to compare."
)


def _encoded_two_ways(n_items=30):
    """E2E-08. ana writes '0' and '1', raj writes '00' and '01'."""
    return pd.DataFrame({
        "item_id": [f"i{i}" for i in range(n_items) for _ in range(2)],
        "rater_id": ["ana", "raj"] * n_items,
        "rating": [x for i in range(n_items) for x in (str(i % 2), "0" + str(i % 2))],
    })


def test_raters_with_no_label_in_common_are_pointed_at_the_encoding():
    r = rater_agreement(_encoded_two_ways(), seed=0)
    assert r.n_shared_labels == 0
    assert r.summary() == (
        "Krippendorff's alpha -0.311 (95% CI: -0.385 to -0.311, nominal, 30 "
        "of 30 items graded more than once). " + NO_LABEL_IN_COMMON + " The "
        "whole interval sits below 0.667, the conventional floor for drawing "
        "any conclusion from coded data. " + CHECK_THE_ENCODING + " "
        + TWO_RATERS_NO_DROPOUT
    )
    assert "Fix the rubric" not in r.summary()


def test_the_encoding_sentence_comes_before_any_rubric_wording():
    text = rater_agreement(_encoded_two_ways(), seed=0).summary()
    assert text.index("wrote the same grade") < text.index("rubric")


def test_no_label_in_common_is_said_without_an_interval_too():
    r = rater_agreement(_encoded_two_ways(), bootstrap_ci=False)
    assert NO_LABEL_IN_COMMON in r.summary()


def test_three_raters_with_no_label_in_common_get_the_sentence():
    rows = []
    for i in range(20):
        g = i % 2
        rows += [(f"i{i}", "a", str(g)), (f"i{i}", "b", f"0{g}"),
                 (f"i{i}", "c", f"g{g}")]
    r = rater_agreement(
        pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"]), seed=0
    )
    assert r.n_shared_labels == 0
    assert NO_LABEL_IN_COMMON in r.summary()


def test_a_label_two_raters_share_turns_the_sentence_off():
    """Raters a and b write '0' and '1' alike. c writes its own spelling.
    Some ratings of an item can match, so this is a disagreement about
    grades and the rubric advice stands."""
    rows = []
    for i in range(20):
        g = i % 2
        rows += [(f"i{i}", "a", str(g)), (f"i{i}", "b", str(1 - g if i < 4 else g)),
                 (f"i{i}", "c", f"0{g}")]
    r = rater_agreement(
        pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"]), seed=0
    )
    assert r.n_shared_labels == 2
    assert "label in common" not in r.summary()


def test_the_same_spellings_read_as_numbers_share_their_labels():
    """At the ordinal level '1' and '01' are both 1, so the raters agree
    everywhere and nothing about encoding is said."""
    r = rater_agreement(_encoded_two_ways(), level="ordinal", seed=0)
    assert r.n_shared_labels == 2
    assert "label in common" not in r.summary()


def test_ordinary_agreement_has_shared_labels_and_no_sentence():
    rng = np.random.default_rng(17)
    truth = rng.integers(1, 4, 60)
    other = np.where(rng.random(60) < 0.2, rng.integers(1, 4, 60), truth)
    r = rater_agreement(to_long(np.vstack([truth, other])), seed=0)
    assert r.n_shared_labels == 3
    assert "label in common" not in r.summary()


def test_a_hand_built_result_does_not_claim_a_label_count():
    r = rater_agreement(_encoded_two_ways(), seed=0)
    built = AgreementResult(
        alpha=r.alpha, ci_low=r.ci_low, ci_high=r.ci_high, n_items=r.n_items,
        n_raters=r.n_raters, n_overlapping_items=r.n_overlapping_items,
        level=r.level, item_disagreement=r.item_disagreement,
        rater_dropout=r.rater_dropout, confidence=r.confidence,
        n_boot=r.n_boot, n_boot_usable=r.n_boot_usable,
    )
    assert built.n_shared_labels is None
    assert "label in common" not in built.summary()
    assert "Fix the rubric" in built.summary()


# --------------------------------------------------------------------------
# 0.7.0 wave 3b, E2E-12 (c). A two-rater design has no leave-one-out alpha
# by construction, and the summary says why.
# --------------------------------------------------------------------------

def test_two_raters_are_told_leave_one_out_needs_three():
    rng = np.random.default_rng(103)
    arr = rng.choice([1, 2, 3], size=(2, 50)).astype(float)
    text = rater_agreement(to_long(arr), n_boot=300, seed=10).summary()
    assert text.endswith(" " + TWO_RATERS_NO_DROPOUT)
    assert "Every leave-one-out alpha is undefined" not in text


def test_three_raters_whose_leave_one_out_alphas_are_all_undefined_keep_the_old_sentence():
    """Three raters, each pair overlapping on its own items. Dropping any
    one leaves two raters who never graded the same item."""
    rows = [
        ("x", "r0", 1.0), ("x", "r1", 2.0),
        ("y", "r1", 1.0), ("y", "r2", 1.0),
        ("z", "r0", 2.0), ("z", "r2", 1.0),
    ]
    r = rater_agreement(
        pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"]),
        bootstrap_ci=False,
    )
    assert r.rater_dropout["alpha_without"].isna().all()
    assert REFUSES_A_RATER_ALL_UNDEFINED in r.summary()
    assert TWO_RATERS_NO_DROPOUT not in r.summary()


# --------------------------------------------------------------------------
# 0.7.0 wave 3b, E2E-12 (b). A leave-one-out shift that is floating-point
# noise prints as no change.
#
# 30 items, three raters, every rating 0.1 at the interval level except one
# rating of 0.1 + 1e-12 from r1. Without r2 or without r3 the exact alpha is
# the same 0 as with everyone, since the one deviant rating is still paired
# with one 0.1 in the same proportions. The floats came out 2.2e-16 apart,
# and the summary printed "0.00000000000000022 without r2
# (+0.00000000000000022)".
# --------------------------------------------------------------------------

def _near_constant():
    frame = pd.DataFrame({
        "item_id": [f"i{i}" for i in range(30) for _ in range(3)],
        "rater_id": ["r1", "r2", "r3"] * 30,
        "rating": [0.1] * 90,
    })
    frame.loc[0, "rating"] = 0.1 + 1e-12
    return frame


def test_a_leave_one_out_shift_of_rounding_noise_prints_as_no_change():
    r = rater_agreement(_near_constant(), level="interval", seed=0)
    assert r.alpha == 0.0
    table = r.rater_dropout.set_index("rater_id")
    # The noise is there in the table, and it is no more than one ulp of 1.
    shifted = table.loc[["r2", "r3"], "delta"].abs()
    assert (shifted <= math.ulp(1.0)).all()
    text = r.summary()
    assert (
        "Leaving one rater out at a time gives alpha of 0.000 without r2 (no "
        "change), 0.000 without r3 (no change), and undefined without r1."
    ) in text
    assert "0000000000" not in text.split("Leaving one rater out")[1]


def _hand_built(alpha, without):
    dropout = pd.DataFrame({
        "rater_id": ["r1", "r2", "r3"],
        "n_ratings": [10, 10, 10],
        "alpha_without": [without, 0.4, float("nan")],
        "delta": [without - alpha, 0.4 - alpha, float("nan")],
        "note": ["", "", "only one rater left, nothing to compare"],
    })
    return AgreementResult(
        alpha=alpha, ci_low=alpha - 0.1, ci_high=min(alpha + 0.1, 1.0),
        n_items=10, n_raters=3, n_overlapping_items=10, level="interval",
        item_disagreement=pd.DataFrame(), rater_dropout=dropout,
        n_boot=100, n_boot_usable=100,
    )


def test_an_exactly_equal_leave_one_out_alpha_prints_as_no_change():
    text = _hand_built(0.5, 0.5).summary()
    assert "0.500 without r1 (no change)" in text
    assert "0.400 without r2 (-0.100)" in text


def test_a_rater_who_shares_no_item_prints_as_no_change():
    """r4 grades five items nobody else graded, so dropping r4 leaves alpha
    exactly as it was. 0.6.0 printed "0.601 without r4 (+0.000)"."""
    rng = np.random.default_rng(5)
    truth = rng.integers(1, 4, size=20)
    rows = []
    for rater in ("r1", "r2", "r3"):
        noisy = np.where(rng.random(20) < 0.8, truth, rng.integers(1, 4, size=20))
        rows += [(f"i{i}", rater, int(g)) for i, g in enumerate(noisy)]
    rows += [
        (f"solo{i}", "r4", int(g))
        for i, g in enumerate(rng.integers(1, 4, size=5))
    ]
    r = rater_agreement(
        pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"]), seed=0
    )
    solo = r.rater_dropout.set_index("rater_id").loc["r4"]
    assert solo["delta"] == 0.0
    assert (
        "Leaving one rater out at a time gives alpha of 0.694 without r1 "
        "(+0.093), 0.610 without r3 (+0.009), 0.601 without r4 (no change), "
        "and 0.495 without r2 (-0.106)."
    ) in r.summary()


def test_a_shift_a_few_ulps_of_one_wide_prints_as_no_change():
    step = math.ulp(1.0)
    text = _hand_built(0.5, 0.5 + 4 * step).summary()
    assert "0.500 without r1 (no change)" in text
    text = _hand_built(0.5, 0.5 - 4 * step).summary()
    assert "0.500 without r1 (no change)" in text


def test_a_small_real_shift_still_prints_its_figures():
    text = _hand_built(0.5, 0.500001).summary()
    assert "0.500 without r1 (+0.000001)" in text
    step = math.ulp(1.0)
    text = _hand_built(0.5, 0.5 + 64 * step).summary()
    assert "(no change)" not in text.split("without r1")[1][:14]


# --------------------------------------------------------------------------
# 0.7.0 wave 3b, E2E-12 (h). A frame whose ratings are all missing says so.
# --------------------------------------------------------------------------

def _all_missing():
    return pd.DataFrame({
        "item_id": ["a", "a", "b", "b"],
        "rater_id": ["r1", "r2", "r1", "r2"],
        "rating": [None, np.nan, pd.NA, None],
    })


ALL_MISSING = (
    "ratings must hold at least one rating, got 4 rows and every rating is "
    "missing (None, NaN or pd.NA). Rows with a missing rating are dropped "
    "before anything is counted, so nothing is left to measure. Check that "
    "the rating column holds the grades."
)


def test_a_frame_whose_ratings_are_all_missing_says_every_rating_is_missing():
    with pytest.raises(ValueError) as refused:
        rater_agreement(_all_missing())
    assert str(refused.value) == ALL_MISSING
    # Rows that are all valid but carry no rating are too little data, so
    # audit can report the check as unanswered. Empty input stays a plain
    # ValueError.
    assert isinstance(refused.value, InsufficientDataError)


def test_fleiss_kappa_says_every_rating_is_missing_too():
    with pytest.raises(ValueError) as refused:
        fleiss_kappa(_all_missing())
    assert str(refused.value) == ALL_MISSING


def test_a_frame_with_no_rows_is_still_empty():
    with pytest.raises(ValueError) as refused:
        rater_agreement(pd.DataFrame(columns=["item_id", "rater_id", "rating"]))
    assert str(refused.value) == "ratings must not be empty"


def test_one_missing_row_out_of_one_is_counted_in_the_singular():
    frame = pd.DataFrame({"item_id": ["a"], "rater_id": ["r1"], "rating": [None]})
    with pytest.raises(ValueError, match=r"got 1 row and every rating is missing"):
        rater_agreement(frame)


# --------------------------------------------------------------------------
# 0.7.0 wave 3b. A kappa interval with no width says so, the way alpha's
# does since wave 3 (wave3-X item 5 limitation).
# --------------------------------------------------------------------------

KAPPA_PERFECT = (
    "Every resample gave kappa 1.000, so the interval has no width and does "
    "not measure sampling error."
)


def test_perfect_cohens_kappa_says_its_interval_has_no_width():
    r = cohens_kappa([1, 0] * 10, [1, 0] * 10, seed=0)
    assert (r.kappa, r.ci_low, r.ci_high) == (1.0, 1.0, 1.0)
    assert r.n_boot_usable == r.n_boot
    assert r.summary() == (
        "Cohen's kappa 1.000 (95% CI: 1.000 to 1.000, 20 items, 2 raters, 2 "
        "categories). Raters agreed on 100.0% of ratings, and 50.0% was "
        "expected by chance. " + KAPPA_PERFECT + " A perfect record on 20 "
        "items is still consistent with some disagreement on items like "
        "these. Kappa moves with how often each category is used, so the "
        "same raters score lower on a lopsided scale than a balanced one. "
        "Krippendorff's alpha moves the same way, because it also corrects "
        "for chance using how often each category is used. Prefer "
        "rater_agreement for anything you report, since alpha handles "
        "missing ratings, more than two raters and ordered scales."
    )


def test_perfect_fleiss_kappa_says_its_interval_has_no_width():
    truth = np.random.default_rng(137).choice([1, 2, 3], size=30)
    r = fleiss_kappa(to_long(np.vstack([truth, truth, truth]).astype(float)), seed=0)
    assert (r.ci_low, r.ci_high) == (1.0, 1.0)
    text = r.summary()
    assert KAPPA_PERFECT in text
    assert (
        "A perfect record on 30 items is still consistent with some "
        "disagreement on items like these."
    ) in text


def test_perfect_kappa_with_some_undefined_resamples_counts_the_rest():
    """17 items labelled 1 and 3 labelled 2 by both raters. A resample of
    only label-1 items has no kappa. That is about 4% of them."""
    labels = [1] * 17 + [2] * 3
    r = cohens_kappa(labels, labels, n_boot=1000, seed=3)
    assert r.ci_low == r.ci_high == 1.0
    assert 0 < r.n_boot - r.n_boot_usable <= 100
    assert (
        f"Every one of the {r.n_boot_usable} resamples that came back "
        f"defined, out of 1000, gave kappa 1.000, so the interval has no "
        f"width and does not measure sampling error."
    ) in r.summary()


def test_a_hand_built_kappa_interval_with_no_width_below_one_says_so():
    r = KappaResult(
        kappa=0.6, p_observed=0.8, p_expected=0.5, n_items=40, n_raters=2,
        n_categories=2, method="cohen", ci_low=0.6, ci_high=0.6,
        n_boot=100, n_boot_usable=100, resampled=True,
    )
    assert (
        "The interval has no width, because the resamples at both of its "
        "ends gave kappa 0.600. An interval with no width does not measure "
        "sampling error."
    ) in r.summary()


def test_a_kappa_interval_with_width_has_no_disclosure():
    rng = np.random.default_rng(5)
    truth = rng.integers(0, 3, 80)
    other = np.where(rng.random(80) < 0.3, rng.integers(0, 3, 80), truth)
    r = cohens_kappa(truth, other, seed=0)
    assert r.ci_low < r.ci_high
    assert "no width" not in r.summary()
    assert "perfect record" not in r.summary()


# --------------------------------------------------------------------------
# 0.7.0 wave 5. Ordered ratings a rounding error apart are one value
# (STATS-03). Two raters gave 0.3 on 40 items, three of them computed as
# 0.1 + 0.2. Interval alpha came out -0.039 with "Fix the rubric", where the
# same frame with an exact 0.3 is undefined. The rule is the one score_ci
# uses, 4 units in the last place of the largest value.
# --------------------------------------------------------------------------

def _rounding_frame(other=lambda i: 0.1 + 0.2 if i % 13 == 0 else 0.3):
    rows = [(i, "r1", 0.3) for i in range(40)]
    rows += [(i, "r2", other(i)) for i in range(40)]
    return pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])


@pytest.mark.parametrize("level", ["ordinal", "interval"])
def test_ordered_ratings_a_rounding_error_apart_are_one_value(level):
    assert 0.1 + 0.2 != 0.3
    noisy = rater_agreement(_rounding_frame(), level=level, seed=0)
    exact = rater_agreement(_rounding_frame(lambda i: 0.3), level=level, seed=0)
    assert np.isnan(noisy.alpha) and np.isnan(exact.alpha)
    assert noisy.summary() == exact.summary()
    assert noisy.n_shared_labels == exact.n_shared_labels == 1


def test_nominal_labels_a_rounding_error_apart_stay_two_labels():
    """Nominal labels are compared as given, so 0.1 + 0.2 and 0.3 are two
    labels there, and alpha is what the krippendorff package gives."""
    frame = _rounding_frame()
    r = rater_agreement(frame, level="nominal", bootstrap_ci=False)
    matrix = frame.pivot(index="rater_id", columns="item_id", values="rating")
    reference = kref.alpha(
        reliability_data=matrix.to_numpy(), level_of_measurement="nominal",
        value_domain=sorted(set(frame["rating"])),
    )
    assert r.alpha == pytest.approx(reference, abs=1e-12)
    assert r.alpha < 0


@pytest.mark.parametrize("level", ["ordinal", "interval"])
def test_the_rounding_rule_stops_at_four_ulps(level):
    """At 1.0 one ulp is 2 ** -52. A gap of 4 ulps is rounding and a gap of
    5 is a value of its own, as in score_ci."""
    step = math.ulp(1.0)
    for ulps, defined in ((4, False), (5, True)):
        frame = _rounding_frame(lambda i: 1.0)
        frame.loc[frame["rater_id"] == "r1", "rating"] = 1.0
        frame.loc[0, "rating"] = 1.0 + ulps * step
        r = rater_agreement(frame, level=level, bootstrap_ci=False)
        assert bool(np.isfinite(r.alpha)) is defined, ulps


@pytest.mark.parametrize("level", ["ordinal", "interval"])
def test_a_real_spread_far_above_rounding_is_still_read(level):
    rng = np.random.default_rng(3)
    base = rng.choice([1.0, 2.0, 3.0], size=(2, 30))
    matrix = 1e12 + base * 2.0 ** -10
    r = rater_agreement(to_long(matrix), level=level, bootstrap_ci=False)
    reference = kref.alpha(reliability_data=base, level_of_measurement=level)
    assert r.alpha == pytest.approx(reference, abs=1e-9)


# --------------------------------------------------------------------------
# 0.7.0. Ratings given as float32 or float16 are read as stored, the way
# score_ci reads scores. Two equal stored values of one type are one
# rating and two different ones are two. A narrow rating and a wider number
# are one rating when the wider number stored in the narrow type gives the
# narrow rating, so float32 0.7 and a float64 0.7 are one rating. Then the
# float64 rule applies.
# --------------------------------------------------------------------------

_NARROW_RATINGS = {
    "float32 column": (np.float32, lambda s: s.astype(np.float32)),
    "float16 column": (np.float16, lambda s: s.astype(np.float16)),
    "Float32 column": (np.float32, lambda s: s.astype("Float32")),
    "float32 categories": (
        np.float32, lambda s: s.astype(np.float32).astype("category"),
    ),
    "list of float32": (
        np.float32,
        lambda s: pd.Series([np.float32(v) for v in s], dtype=object),
    ),
    "0-d float32 arrays": (
        np.float32,
        lambda s: pd.Series([np.array(np.float32(v)) for v in s], dtype=object),
    ),
}


@pytest.mark.parametrize("level", ["ordinal", "interval"])
@pytest.mark.parametrize("stored", list(_NARROW_RATINGS))
def test_narrow_ratings_a_few_ulps_apart_are_two_ratings(stored, level):
    """1 + 4 and 1 + 5 ulps of the narrow type are stored values different
    from 1, so each is a different rating from 1, as it is in float64, and
    alpha is defined. It is the alpha of the stored values given as
    float64 numbers, and Krippendorff's. A rule of 4 ulps of the narrow
    type read 1 + 4 ulps as 1, and alpha as undefined."""
    dtype, store = _NARROW_RATINGS[stored]
    step = float(np.spacing(dtype(1.0)))
    for ulps in (4, 5):
        frame = _rounding_frame(lambda i: 1.0)
        frame.loc[frame["rater_id"] == "r1", "rating"] = 1.0
        frame.loc[0, "rating"] = 1.0 + ulps * step
        narrow = frame.assign(rating=store(frame["rating"]))
        assert float(dtype(frame["rating"].iloc[0])) == 1.0 + ulps * step
        r = rater_agreement(narrow, level=level, bootstrap_ci=False)
        assert np.isfinite(r.alpha), ulps
        wide = rater_agreement(frame, level=level, bootstrap_ci=False)
        assert r.alpha == wide.alpha, ulps
        matrix = frame.pivot(index="rater_id", columns="item_id",
                             values="rating").to_numpy()
        reference = kref.alpha(reliability_data=matrix,
                               level_of_measurement=level)
        assert r.alpha == pytest.approx(reference, abs=1e-9), ulps


@pytest.mark.parametrize("level", ["ordinal", "interval"])
def test_float32_ratings_the_type_holds_exactly_keep_the_float64_rule(level):
    """2 ** 24 and 2 ** 24 + 2 are whole numbers float32 holds exactly, one
    float32 ulp apart. They are two ratings, as they are in float64. Read
    at 4 float32 ulps of the largest rating they would be one."""
    frame = _rounding_frame(lambda i: 2.0**24)
    frame.loc[frame["rater_id"] == "r1", "rating"] = 2.0**24
    frame.loc[0, "rating"] = 2.0**24 + 2
    narrow = frame.assign(rating=frame["rating"].astype(np.float32))
    assert np.array_equal(narrow["rating"].to_numpy().astype(float),
                          frame["rating"].to_numpy())
    matrix = frame.pivot(index="rater_id", columns="item_id",
                         values="rating").to_numpy()
    reference = kref.alpha(reliability_data=matrix, level_of_measurement=level)
    r = rater_agreement(narrow, level=level, bootstrap_ci=False)
    assert r.alpha == pytest.approx(reference, abs=1e-12)


def _tenths_near_seventy():
    """60 items whose true grade is 70.0 to 71.0 in tenths, and two raters
    who each give it or a tenth either side."""
    rng = np.random.default_rng(5)
    n = 60
    truth = np.round(70 + rng.integers(0, 11, n) / 10, 1)
    r1 = np.round(truth + rng.choice([-0.1, 0, 0.1], n), 1)
    r2 = np.round(truth + rng.choice([-0.1, 0, 0.1], n), 1)
    return r1, r2


@pytest.mark.parametrize("level", ["ordinal", "interval"])
@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_tenths_on_a_scale_to_100_in_a_narrow_type_keep_their_alpha(dtype, level):
    """Near 70 float16 steps by 0.0625, so 70.1 is held as 70.125. Each
    tenth is a different float16 value, so each is a different rating, and
    every distinct rating is kept. The ratings are read as stored, so
    alpha is Krippendorff's on the stored values. That is 0.944 at the
    ordinal level, as on the tenths, and at the interval level it is what
    0.6.0 gave, 0.931 in float16. A rule of 4 float16 ulps, 0.25 there,
    merged neighbouring tenths, and the ordinal alpha fell to 0.897."""
    r1, r2 = _tenths_near_seventy()
    n = r1.size
    stored = np.concatenate([r1, r2]).astype(dtype)
    assert len(np.unique(stored)) == len(np.unique(np.concatenate([r1, r2])))
    frame = pd.DataFrame({
        "item_id": list(range(n)) * 2, "rater_id": ["x"] * n + ["y"] * n,
        "rating": stored,
    })
    as_stored = np.vstack([r1.astype(dtype), r2.astype(dtype)]).astype(float)
    reference = kref.alpha(reliability_data=as_stored,
                           level_of_measurement=level)
    r = rater_agreement(frame, level=level, seed=0, n_boot=200)
    assert r.alpha == pytest.approx(reference, abs=1e-12)
    wide = rater_agreement(frame.assign(rating=stored.astype(float)),
                           level=level, seed=0, n_boot=200)
    assert (r.alpha, r.ci_low, r.ci_high) == (wide.alpha, wide.ci_low,
                                              wide.ci_high)
    if level == "ordinal":
        assert round(r.alpha, 3) == 0.944
    elif dtype is np.float16:
        assert round(r.alpha, 3) == 0.931


@pytest.mark.parametrize("level", ["nominal", "ordinal", "interval"])
@pytest.mark.parametrize("held", ["scalar", "0-d array"])
@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_narrow_tenths_beside_float64_tenths_are_the_same_ratings(
    dtype, held, level
):
    """One rater's tenths come as numpy float32 or float16 values and the
    other's as plain floats, in one column. A plain float tenth stored in
    the narrow type gives the narrow tenth, so the two are one rating and
    the two raters agree wherever the tenths agree. At the nominal and
    ordinal levels the result is the one two float64 raters give. At the
    interval level distances are read between stored values, so it is the
    one two raters give with both columns in the narrow type."""
    rng = np.random.default_rng(3)
    r1 = rng.integers(1, 8, 30) / 10
    r2 = np.where(rng.random(30) < 0.8, r1, rng.integers(1, 8, 30) / 10)
    wide = pd.DataFrame({
        "item_id": list(range(30)) * 2, "rater_id": ["a"] * 30 + ["b"] * 30,
        "rating": np.concatenate([r1, r2]),
    })
    first = [dtype(v) if held == "scalar" else np.array(dtype(v)) for v in r1]
    assert sum(float(dtype(v)) != v for v in r1) > 20
    column = np.empty(60, dtype=object)
    for position, value in enumerate(first + list(r2)):
        column[position] = value
    mixed = wide.assign(rating=pd.Series(column, dtype=object))
    if level == "interval":
        assert set(r2.tolist()) <= set(r1.tolist())
        wide = wide.assign(rating=np.concatenate([r1, r2]).astype(dtype)
                           .astype(float))
    matrix = wide.pivot(index="rater_id", columns="item_id",
                        values="rating").to_numpy()
    reference = kref.alpha(reliability_data=matrix, level_of_measurement=level)
    r = rater_agreement(mixed, level=level, seed=0, n_boot=200)
    assert r.alpha == pytest.approx(reference, abs=1e-12)
    expected = rater_agreement(wide, level=level, seed=0, n_boot=200)
    assert (r.alpha, r.ci_low, r.ci_high, r.n_shared_labels) == (
        expected.alpha, expected.ci_low, expected.ci_high,
        expected.n_shared_labels,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_cohens_kappa_reads_narrow_tenths_as_the_tenths(dtype):
    """cohens_kappa reads labels the way judge_validation does. A float64
    0.7 stored in the narrow type gives the narrow 0.7, so the two are one
    label, from an array, a Series or a list of numpy scalars."""
    rng = np.random.default_rng(4)
    r1 = rng.integers(1, 5, 40) / 10
    r2 = np.where(rng.random(40) < 0.7, r1, rng.integers(1, 5, 40) / 10)
    expected = cohens_kappa(r1, r2, seed=0)
    for first in (r1.astype(dtype), pd.Series(r1.astype(dtype)),
                  list(r1.astype(dtype))):
        r = cohens_kappa(first, r2, seed=0)
        assert (r.kappa, r.ci_low, r.ci_high, r.n_categories) == (
            expected.kappa, expected.ci_low, expected.ci_high,
            expected.n_categories,
        )


# --------------------------------------------------------------------------
# 0.7.0 wave 5. Interval alpha does not depend on the unit (INP-16). Below
# about 1e-160 the squared distances underflowed and the summary said every
# rating was identical. Above about 1e154 they overflowed and it said one
# item cannot carry an estimate, with 5 items graded twice.
# --------------------------------------------------------------------------

SCALE_FRAME = pd.DataFrame({
    "item_id": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
    "rater_id": ["a", "b"] * 5,
    "rating": [1.0, 1.0, 2.0, 2.0, 3.0, 2.0, 1.0, 1.0, 3.0, 3.0],
})


@pytest.mark.parametrize("scale", [1e-300, 1e-200, 1e-170, 1e-150, 1e150,
                                   1e154, 1e200, 1e300])
def test_interval_alpha_is_the_same_in_any_unit(scale):
    matrix = SCALE_FRAME.pivot(index="rater_id", columns="item_id",
                               values="rating").to_numpy()
    reference = kref.alpha(reliability_data=matrix,
                           level_of_measurement="interval")
    assert reference == pytest.approx(20 / 23)
    frame = SCALE_FRAME.assign(rating=SCALE_FRAME["rating"] * scale)
    with no_runtime_warnings_here():
        r = rater_agreement(frame, level="interval", n_boot=500, seed=3)
        base = rater_agreement(SCALE_FRAME, level="interval", n_boot=500,
                               seed=3)
    assert r.alpha == pytest.approx(reference, rel=1e-9)
    assert r.ci_low == pytest.approx(base.ci_low, rel=1e-9)
    assert r.ci_high == pytest.approx(base.ci_high, rel=1e-9)
    np.testing.assert_allclose(
        r.item_disagreement["vs_chance"], base.item_disagreement["vs_chance"],
        rtol=1e-9,
    )
    assert r.summary().split("Leaving")[0] == base.summary().split("Leaving")[0]


def test_the_item_table_keeps_the_caller_unit():
    frame = SCALE_FRAME.assign(rating=SCALE_FRAME["rating"] * 1e3)
    r = rater_agreement(frame, level="interval", bootstrap_ci=False)
    base = rater_agreement(SCALE_FRAME, level="interval", bootstrap_ci=False)
    np.testing.assert_allclose(
        r.item_disagreement["disagreement"],
        base.item_disagreement["disagreement"] * 1e6, rtol=1e-12,
    )


# --------------------------------------------------------------------------
# 0.7.0 wave 5. Ratings that are all missing are too little data, so audit
# can report agreement as unanswered and keep the rest of the report (API-6).
# --------------------------------------------------------------------------

@pytest.mark.parametrize("call", [rater_agreement, fleiss_kappa],
                         ids=["alpha", "fleiss"])
def test_every_rating_missing_is_insufficient_data(call):
    with pytest.raises(InsufficientDataError) as refused:
        call(_all_missing())
    assert str(refused.value) == ALL_MISSING


def test_audit_keeps_its_other_findings_when_every_rating_is_missing():
    from evalaudit import audit

    scores = {"new": [1, 0, 1, 1, 0, 1, 1, 1] * 5,
              "old": [0, 0, 1, 0, 0, 1, 0, 1] * 5}
    r = audit(scores=scores, ratings=_all_missing(),
              config={"seed": 0, "paired": True})
    assert "agreement" in r.unanswered
    assert "compare" in [f.check for f in r.findings]


# --------------------------------------------------------------------------
# 0.7.0 wave 5. cohens_kappa reads one label per item, the way
# judge_validation does (INP-02, INP-06, INP-12). Two dicts that disagree on
# every item scored kappa 1.0 from their keys, a bare string was split into
# characters, and a 2-D array was flattened.
# --------------------------------------------------------------------------

KAPPA_ONE_LABEL = "must be one-dimensional, one label per item, got"


@pytest.mark.parametrize("r1, message", [
    ({"q1": "pass", "q2": "fail"},
     "a dict. Python reads a mapping as its keys, which are not the labels. "
     "Pass the labels in item order, as a list or as pd.Series(mapping)"),
    (pd.DataFrame({"a": ["pass", "fail"]}),
     "a DataFrame of shape (2, 1). Pass the one column that holds the "
     "labels, such as df['label']"),
    ({"pass", "fail"},
     "a set. A set has no order, so it cannot say which item each label "
     "belongs to. Pass a list in item order"),
    ("ab",
     "a single value of type str. Pass a list or array with one label for "
     "each item"),
    (np.array(1),
     "a single value of type ndarray. Pass a list or array with one label "
     "for each item"),
    (np.array([[1, 2], [2, 1]]),
     "an array of shape (2, 2). Nothing here can tell which axis holds the "
     "items, so pass one label per item"),
], ids=["dict", "frame", "set", "string", "0-d", "2-d"])
def test_kappa_labels_that_are_not_one_per_item_are_refused(r1, message):
    with pytest.raises(ValueError) as refused:
        cohens_kappa(r1, ["pass", "fail"], n_boot=10, seed=0)
    assert str(refused.value) == f"r1 {KAPPA_ONE_LABEL} {message}"


def test_kappa_from_two_series_of_a_dict_scores_the_disagreement():
    human = {"q1": "pass", "q2": "fail", "q3": "pass", "q4": "fail"}
    judge = {k: ("fail" if v == "pass" else "pass") for k, v in human.items()}
    r = cohens_kappa(pd.Series(human), pd.Series(judge), n_boot=10, seed=0)
    assert r.kappa == pytest.approx(-1.0)


def test_kappa_reads_tuple_labels_as_one_label_each():
    rng = np.random.default_rng(8)
    a = rng.integers(0, 3, 50)
    b = np.where(rng.random(50) < 0.3, rng.integers(0, 3, 50), a)
    as_tuples = cohens_kappa([(int(v), "x") for v in a],
                             [(int(v), "x") for v in b], n_boot=10, seed=0)
    table = np.zeros((3, 3))
    np.add.at(table, (a, b), 1)
    assert as_tuples.n_items == 50
    assert as_tuples.kappa == pytest.approx(sm_cohens_kappa(table).kappa,
                                            abs=1e-12)


def test_kappa_reads_generators_once():
    a = [1, 0, 1, 1, 0, 0, 1, 0]
    b = [1, 0, 0, 1, 0, 1, 1, 0]
    from_lists = cohens_kappa(a, b, n_boot=50, seed=1)
    from_generators = cohens_kappa((x for x in a), (x for x in b), n_boot=50,
                                   seed=1)
    assert from_generators.kappa == from_lists.kappa
    assert from_generators.ci_low == from_lists.ci_low


# --------------------------------------------------------------------------
# 0.7.0 wave 5. Numeric labels with nothing in common get advice that fits
# numbers (DOCS-3).
# --------------------------------------------------------------------------

def _offset_scales():
    return pd.DataFrame({
        "item_id": [f"i{i}" for i in range(30) for _ in range(2)],
        "rater_id": ["lenient", "strict"] * 30,
        "rating": [v for i in range(30) for v in (4 + i % 2, 1 + i % 2)],
    })


def test_numeric_ratings_with_nothing_shared_point_at_the_scale():
    r = rater_agreement(_offset_scales(), seed=0)
    assert r.n_shared_labels == 0
    text = r.summary()
    assert "'01'" not in text
    assert (
        " No two raters used a label in common, so no item could get two "
        "matching ratings. The labels are numbers, so the raters used "
        "different parts of the scale, such as 1 and 2 against 4 and 5. If "
        "the scale is ordered, level='ordinal' reads how far apart they were."
    ) in text
    assert "Fix the rubric before reading anything" in text


def test_text_ratings_with_nothing_shared_still_point_at_the_spelling():
    frame = _offset_scales()
    frame["rating"] = np.where(frame["rater_id"] == "lenient",
                               frame["rating"].astype(str),
                               "0" + (frame["rating"] + 3).astype(str))
    r = rater_agreement(frame, seed=0)
    assert r.n_shared_labels == 0
    assert "such as '1' and '01'" in r.summary()
    assert "Check how each rater wrote the labels" in r.summary()


# --------------------------------------------------------------------------
# 0.7.0 wave 5. The kappa interval rule is described as the code applies it,
# and the one-item difference from alpha is explained (STATS-07).
# --------------------------------------------------------------------------

def test_the_kappa_interval_rule_is_described_as_distinct_rating_patterns():
    r = cohens_kappa(["a"] * 10, ["b"] * 10, seed=0)
    assert not r.resampled and not r.has_interval
    notes = " ".join(cohens_kappa.__doc__.split())
    assert "two distinct rating patterns" in notes
    assert "items with different ratings" not in notes
    doc = " ".join(KappaResult.__doc__.split())
    assert "two distinct rating patterns" in doc


def test_the_one_item_kappa_is_documented_against_alpha():
    for function in (cohens_kappa, fleiss_kappa):
        notes = " ".join(function.__doc__.split())
        assert "One item" in notes and "rater_agreement withholds" in notes


# --------------------------------------------------------------------------
# 0.7.0 wave 5. A summary says when the interval's tails hold fewer than one
# resample each (AUD-C8, INP-07 module side). 2 / (1 - confidence) is 40 at
# 95% and 20 at 90%.
# --------------------------------------------------------------------------

def _tails(n_boot, conf):
    return (
        f" {n_boot} resamples leave fewer than one in each tail of a {conf} "
        f"interval"
    )


@pytest.mark.parametrize("confidence, conf, short, enough", [
    (0.95, "95%", 39, 40),
    (0.9, "90%", 19, 20),
])
def test_agreement_summaries_say_when_the_tails_are_empty(
    confidence, conf, short, enough
):
    frame = _full_frame(n_raters=3, n_items=20)
    calls = {
        "alpha": lambda n: rater_agreement(frame, confidence=confidence,
                                           n_boot=n, seed=2),
        "fleiss": lambda n: fleiss_kappa(frame, confidence=confidence,
                                         n_boot=n, seed=2),
        "cohen": lambda n: cohens_kappa(
            [1, 0, 1, 1, 0, 2] * 4, [1, 0, 0, 1, 0, 2] * 4,
            confidence=confidence, n_boot=n, seed=2,
        ),
    }
    for name, call in calls.items():
        thin, full = call(short), call(enough)
        assert thin.has_interval and full.has_interval, name
        assert _tails(short, conf) in thin.summary(), name
        assert "fewer than one in each tail" not in full.summary(), name


def test_no_tail_sentence_without_an_interval():
    frame = varied_items(n_items=20, seed=4)
    r = rater_agreement(frame, bootstrap_ci=False)
    assert "each tail" not in r.summary()


# --------------------------------------------------------------------------
# 0.7.0 wave 5. Level checks on the alpha and Fleiss intervals that do not
# depend on a coverage band (TESTS-1). The coverage tests pass a 99%
# interval often enough that they cannot tell 95% from 99%. Here each
# bootstrap interval on a large sample is held against a normal interval
# whose standard error comes from a jackknife over items, with the
# statistic written out from its definition in this file. A 99% interval
# sits 0.62 standard errors outside each normal bound and a 90% one 0.32
# inside, so either fails a tolerance of 0.25. The Monte Carlo error of a
# 2.5% percentile from 4,000 resamples is about 0.04 standard errors.
# --------------------------------------------------------------------------

def two_rater_alpha_jackknife(a, b):
    """Nominal alpha for two raters who graded every item, and its jackknife
    standard error.

    With two ratings per item, an item whose ratings differ adds 1 to two
    cells of the coincidence matrix off the diagonal, so the observed
    disagreement is twice the number of such items. The expected
    disagreement is n squared minus the sum of each label's count squared,
    over the n = 2N ratings.
    """
    a, b = np.asarray(a), np.asarray(b)
    labels = np.union1d(a, b)
    first = (a[:, None] == labels).astype(float)
    second = (b[:, None] == labels).astype(float)
    differ = (a != b).astype(float)

    def alpha(n_values, counts, n_differ):
        expected = n_values ** 2 - (counts ** 2).sum(axis=-1)
        return 1 - (n_values - 1) * 2 * n_differ / expected

    n = a.size
    counts = (first + second).sum(axis=0)
    full = alpha(2 * n, counts, differ.sum())
    left_out = alpha(2 * (n - 1), counts[None, :] - first - second,
                     differ.sum() - differ)
    se = math.sqrt((n - 1) / n * ((left_out - left_out.mean()) ** 2).sum())
    return full, se


def fleiss_jackknife(table):
    """Fleiss' kappa from an (items x categories) count table with m ratings
    per item, and its jackknife standard error."""
    n, m = table.shape[0], int(table.sum(axis=1)[0])
    per_item = ((table ** 2).sum(axis=1) - m) / (m * (m - 1))

    def kappa(observed, column_totals, n_items):
        expected = ((column_totals / (n_items * m)) ** 2).sum(axis=-1)
        return (observed - expected) / (1 - expected)

    full = kappa(per_item.mean(), table.sum(axis=0), n)
    left_out = kappa((per_item.sum() - per_item) / (n - 1),
                     table.sum(axis=0)[None, :] - table, n - 1)
    se = math.sqrt((n - 1) / n * ((left_out - left_out.mean()) ** 2).sum())
    return full, se


def _assert_normal_bounds(result_low, result_high, estimate, se):
    z = stats.norm.ppf(0.975)
    assert result_low == pytest.approx(estimate - z * se, abs=0.25 * se)
    assert result_high == pytest.approx(estimate + z * se, abs=0.25 * se)


def test_alpha_interval_matches_the_jackknife_one_on_a_large_sample():
    rng = np.random.default_rng(461)
    a, b = _draw_pair(rng, 3000)
    estimate, se = two_rater_alpha_jackknife(a, b)
    reference = kref.alpha(reliability_data=np.vstack([a, b]).astype(float),
                           level_of_measurement="nominal")
    assert estimate == pytest.approx(reference, abs=1e-12)

    r = rater_agreement(_two_rater_frame(a, b), n_boot=4000, seed=13)
    assert r.alpha == pytest.approx(estimate, abs=1e-12)
    _assert_normal_bounds(r.ci_low, r.ci_high, estimate, se)


def test_fleiss_interval_matches_the_jackknife_one_on_a_large_sample():
    rng = np.random.default_rng(463)
    truth = rng.choice(3, size=3000, p=[0.5, 0.3, 0.2])
    noisy = rng.random((3000, 3)) < 0.35
    ratings = np.where(noisy, rng.choice(3, size=(3000, 3)), truth[:, None])
    table = np.stack([(ratings == c).sum(axis=1) for c in range(3)], axis=1)
    estimate, se = fleiss_jackknife(table.astype(float))
    assert estimate == pytest.approx(sm_fleiss_kappa(table), abs=1e-12)

    k = fleiss_kappa(to_long(ratings.T.astype(float)), n_boot=4000, seed=17)
    assert k.kappa == pytest.approx(estimate, abs=1e-12)
    _assert_normal_bounds(k.ci_low, k.ci_high, estimate, se)


# --------------------------------------------------------------------------
# 0.7.0. cohens_kappa pairs the two raters by position, so it refuses two
# Series whose indexes hold a shared label at different positions, with the
# check compare_paired uses (INP-05, DOCS-1). Paired by position, two raters
# who agree on every item scored kappa 0.0 once one Series was sorted.
# --------------------------------------------------------------------------

def _rated_items():
    ids = [f"q{i}" for i in range(12)]
    labels = ["pass", "pass", "fail", "pass", "fail", "fail", "pass", "fail",
              "pass", "pass", "fail", "fail"]
    return pd.Series(labels, index=ids)


def test_cohens_kappa_refuses_ratings_in_another_order():
    r1 = _rated_items()
    r2 = r1.sort_index()
    with pytest.raises(ValueError) as refused:
        cohens_kappa(r1, r2, n_boot=200, seed=0)
    message = str(refused.value)
    assert message.startswith(
        "r1 and r2 must list the items in the same order, got two pandas "
        "Series whose indexes hold the same labels in a different order."
    )
    assert "r2.reindex(r1.index)" in message
    aligned = cohens_kappa(r1, r2.reindex(r1.index), n_boot=200, seed=0)
    table = pd.crosstab(r1, r2.reindex(r1.index)).to_numpy()
    assert aligned.kappa == pytest.approx(sm_cohens_kappa(table).kappa)
    assert aligned.kappa == pytest.approx(1.0)


def test_cohens_kappa_pairs_a_nullable_index_with_a_numpy_one():
    r1 = pd.Series([1, 0, 1, 1, 0, 1, 0, 0], index=pd.Index(range(8), dtype="Int64"))
    r2 = pd.Series([1, 0, 1, 0, 0, 1, 0, 1], index=pd.Index(range(8)))
    assert cohens_kappa(r1, r2, n_boot=50, seed=1).summary() == cohens_kappa(
        list(r1), list(r2), n_boot=50, seed=1
    ).summary()


# --------------------------------------------------------------------------
# 0.7.0 wave 6. An alpha no resample can move sits where it sits
#
# Two raters who disagree on every item carry the same two ratings on each,
# so every resample is the same data and no interval is drawn. The summary
# said the data could not show that agreement clears the lines, and that
# this "does not mean it falls short of them", beside an alpha of -0.975.
# A value that cannot move and sits below a line sits below it, which is
# how audit reads it. The perfect-agreement wording is pinned elsewhere and
# stays as it was.
# --------------------------------------------------------------------------

def _raters_who_never_agree(n=40):
    rows = []
    for i in range(n):
        rows += [(i, "r1", i % 2), (i, "r2", 1 - i % 2)]
    return pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])


FIXED_BELOW_THE_FLOOR = (
    " The alpha itself sits below 0.667, the conventional floor for drawing "
    "any conclusion from coded data. Fix the rubric before reading anything "
    "into the scores it produced."
)
ONE_OF_TWO_RATERS = (
    " Leaving one rater out needs at least three raters, since dropping one "
    "of two leaves nobody to compare."
)
FALLS_SHORT = "does not mean it falls short"


def test_raters_who_never_agree_sit_below_the_floor():
    df = _raters_who_never_agree()
    r = rater_agreement(df, n_boot=200, seed=0)
    # Every pair inside an item disagrees, so observed disagreement is 1.
    # Pooled, 40 zeros and 40 ones give expected disagreement
    # 2 * 40 * 40 / (80 * 79), so alpha is 1 - 79 / 40 = -0.975.
    assert r.alpha == pytest.approx(1 - 79 / 40, abs=1e-12)
    assert r.alpha == pytest.approx(slow_alpha(df, "nominal"), abs=1e-12)
    assert r.identical_items is True
    assert not r.has_interval
    assert r.summary() == (
        "Krippendorff's alpha -0.975 (nominal, 40 of 40 items graded more "
        "than once)." + NO_SPREAD_SENTENCE + FIXED_BELOW_THE_FLOOR
        + ONE_OF_TWO_RATERS
    )
    assert FALLS_SHORT not in r.summary()


def test_without_an_interval_requested_the_summary_says_why_alpha_cannot_move():
    r = rater_agreement(_raters_who_never_agree(), bootstrap_ci=False)
    assert r.identical_items is True
    assert r.n_boot == 0
    assert r.summary() == (
        "Krippendorff's alpha -0.975 (nominal, 40 of 40 items graded more "
        "than once). An interval was not requested. Every item graded more "
        "than once carries the same ratings, so every resample would be the "
        "same data." + FIXED_BELOW_THE_FLOOR + ONE_OF_TWO_RATERS
    )


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("pattern", [(1, 2), (1, 2, 2), (1, 3, 5)])
def test_identical_items_never_say_they_may_not_fall_short(level, pattern):
    df = same_pattern(pattern, swap_every_other=True)
    expected = slow_alpha(df, level)
    assert expected < 0.667
    r = rater_agreement(df, level=level, n_boot=100, seed=3)
    assert r.alpha == pytest.approx(expected, abs=1e-12)
    assert r.identical_items is True
    text = r.summary()
    assert FALLS_SHORT not in text
    assert (
        " The alpha itself sits below 0.667, the conventional floor for "
        "drawing any conclusion from coded data."
    ) in text


def _built_identical(alpha):
    """A result built by hand with identical items and the given alpha.

    rater_agreement never returns one at or above 0.667, since items that
    all carry the same ratings give a negative alpha whenever it is
    defined. These cover the rest of the rule.
    """
    return AgreementResult(
        alpha=alpha,
        ci_low=float("nan"),
        ci_high=float("nan"),
        n_items=10,
        n_raters=2,
        n_overlapping_items=10,
        level="nominal",
        item_disagreement=pd.DataFrame(),
        rater_dropout=pd.DataFrame(),
        n_boot=1000,
        n_boot_usable=0,
        identical_items=True,
    )


def test_an_alpha_that_cannot_move_between_the_lines_sits_below_the_bar():
    assert _built_identical(0.7).summary() == (
        "Krippendorff's alpha 0.700 (nominal, 10 of 10 items graded more "
        "than once)." + NO_SPREAD_SENTENCE + " The alpha itself sits below "
        "0.800, the conventional bar for treating coded data as reliable. "
        "With no spread to measure, the data cannot show that rater "
        "agreement clears 0.667."
    )


def test_an_alpha_that_cannot_move_above_the_bar_shows_nothing_cleared():
    """Above both lines a value that cannot move still measures no sampling
    error, so the summary keeps the sentence for no interval."""
    text = _built_identical(0.9).summary()
    assert text.endswith(
        " Without an interval there is nothing to place rater agreement "
        "against the conventional lines at 0.667 and 0.800, so the data "
        "cannot show that it clears either. That does not mean it falls "
        "short of them."
    )


# --------------------------------------------------------------------------
# 0.7.0. A frame with a required column twice, and ids that cannot be keys,
# are refused in words (INP-10)
#
# A second 'rating' column raised "Buffer has wrong number of dimensions
# (expected 1, got 2)" from inside pandas, and list ids raised "TypeError:
# unhashable type: 'list'".
# --------------------------------------------------------------------------

def _three_items():
    return pd.DataFrame({
        "item_id": ["a", "a", "b", "b", "c", "c"],
        "rater_id": ["r1", "r2"] * 3,
        "rating": [1, 1, 0, 1, 0, 0],
    })


@pytest.mark.parametrize("column", ["item_id", "rater_id", "rating"])
def test_a_required_column_given_twice_is_refused(column):
    frame = _three_items()
    frame.insert(3, "extra", frame[column])
    frame.columns = [*frame.columns[:3], column]
    for call in (lambda: rater_agreement(frame, bootstrap_ci=False),
                 lambda: fleiss_kappa(frame, n_boot=50, seed=0)):
        with pytest.raises(ValueError) as refused:
            call()
        assert str(refused.value) == (
            f"ratings has 2 columns named {column!r}. Each required column "
            f"must appear once, since nothing here can tell which copy to "
            f"read. Drop or rename the extra one"
        )


def test_a_column_given_twice_that_is_not_required_is_left_alone():
    frame = _three_items()
    frame.insert(3, "note", "x")
    frame.insert(4, "note2", "y")
    frame.columns = ["item_id", "rater_id", "rating", "note", "note"]
    assert rater_agreement(frame, bootstrap_ci=False).alpha == (
        rater_agreement(_three_items(), bootstrap_ci=False).alpha
    )


@pytest.mark.parametrize("column", ["item_id", "rater_id"])
def test_ids_that_cannot_be_keys_are_refused(column):
    frame = _three_items()
    frame[column] = [[v] for v in frame[column]]
    for call in (lambda: rater_agreement(frame, bootstrap_ci=False),
                 lambda: fleiss_kappa(frame, n_boot=50, seed=0)):
        with pytest.raises(ValueError) as refused:
            call()
        assert str(refused.value) == (
            f"{column} must hold ids that can be compared and counted, such "
            f"as strings or numbers, got a list in 6 of 6 rows, the first "
            f"{frame[column][0]!r}. Convert each id to a string or a tuple "
            f"first."
        )


def test_ids_of_two_types_quote_a_long_id_briefly():
    """Answer texts passed as item_id beside int ids put a whole answer of
    3,028 characters into the refusal. It is cut to 40 characters."""
    long_id = "Answer 0 from the ward log. " + "more text " * 300
    frame = _three_items()
    frame["item_id"] = pd.Series([long_id, long_id, 1, 1, 2, 2], dtype=object)
    with pytest.raises(ValueError) as refused:
        rater_agreement(frame, bootstrap_ci=False)
    assert str(refused.value) == (
        "item_id must not mix strings with other types, got 'Answer 0 from "
        "the ward log. more text...' (str) and 1 (int). Convert the column "
        "to one type, so that the same id cannot end up as two different "
        "ones."
    )


def test_ids_of_two_types_quote_a_long_tuple_or_bytes_id_briefly():
    """A tuple of 300 numbers as an item id prints as about 1,400
    characters, and a rater id of 3,600 bytes as more. Beside text ids each
    is cut to 40 characters as it prints, the last three of them dots."""
    long_tuple = tuple(range(300))
    frame = _three_items()
    frame["item_id"] = pd.Series(
        ["a", "a", long_tuple, long_tuple, "c", "c"], dtype=object)
    for call in (lambda: rater_agreement(frame, bootstrap_ci=False),
                 lambda: fleiss_kappa(frame, n_boot=50, seed=0)):
        with pytest.raises(ValueError) as refused:
            call()
        message = str(refused.value)
        assert message == (
            "item_id must not mix strings with other types, got 'a' (str) "
            "and (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11... (tuple). Convert "
            "the column to one type, so that the same id cannot end up as two "
            "different ones."
        )
        assert len(message) < 250

    long_bytes = b"rater " * 600
    frame = _three_items()
    frame["rater_id"] = pd.Series(
        [long_bytes, "r2"] * 3, dtype=object)
    with pytest.raises(ValueError) as refused:
        rater_agreement(frame, bootstrap_ci=False)
    message = str(refused.value)
    assert message == (
        "rater_id must not mix strings with other types, got 'r2' (str) and "
        "b'rater rater rater rater rater rater... (bytes). Convert the "
        "column to one type, so that the same id cannot end up as two "
        "different ones."
    )
    assert len(message) < 250


@pytest.mark.parametrize("column, noun", [("rating", "rating"),
                                          ("item_id", "id")])
def test_a_cut_value_in_a_key_refusal_ends_without_a_fourth_dot(column, noun):
    """A list of 30 numbers is cut to 37 characters and three dots. The
    sentence then added its own full stop, so it read '11.... Convert'. The
    dots of the cut now end the sentence."""
    frame = pd.DataFrame({
        "item_id": [0, 0, 1, 1], "rater_id": ["x", "y", "x", "y"],
        "rating": [1, 1, 0, 0],
    })
    frame[column] = pd.Series([list(range(30))] * 2 + [[2]] * 2, dtype=object)
    for call in (lambda: rater_agreement(frame, bootstrap_ci=False),
                 lambda: fleiss_kappa(frame, n_boot=50, seed=0)):
        with pytest.raises(ValueError) as refused:
            call()
        message = str(refused.value)
        assert "...." not in message
        assert message == (
            f"{column} must hold {noun}s that can be compared and counted, "
            f"such as strings or numbers, got a list in 4 of 4 rows, the "
            f"first [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11... Convert each "
            f"{noun} to a string or a tuple first."
        )


def test_a_tuple_holding_a_list_cannot_be_an_id_either():
    frame = _three_items()
    frame["item_id"] = [("a", [1])] * 2 + ["b", "b", "c", "c"]
    with pytest.raises(ValueError, match=re.escape(
        "item_id must hold ids that can be compared and counted, such as "
        "strings or numbers, got a tuple in 2 of 6 rows, the first "
        "('a', [1])."
    )):
        rater_agreement(frame, bootstrap_ci=False)


def test_tuple_ids_still_name_one_item_each():
    frame = _three_items()
    as_tuples = frame.assign(item_id=[(v, 1) for v in frame["item_id"]])
    assert rater_agreement(as_tuples, bootstrap_ci=False).alpha == (
        rater_agreement(frame, bootstrap_ci=False).alpha
    )


def test_a_rater_named_twice_on_an_item_prints_plain_ids():
    """Integer ids come out of the frame as numpy scalars, and the message
    printed 'item np.int64(1) rated twice by np.int64(8)'."""
    frame = pd.DataFrame({
        "item_id": [0, 0, 1, 1, 1],
        "rater_id": [7, 8, 7, 8, 8],
        "rating": [1, 0, 1, 1, 0],
    })
    with pytest.raises(ValueError) as refused:
        rater_agreement(frame, bootstrap_ci=False)
    assert str(refused.value).startswith(
        "ratings has duplicate rater/item pairs, starting with item 1 rated "
        "twice by 8. "
    )


# --------------------------------------------------------------------------
# 0.7.0 wave 7. cohens_kappa reads a rating held in a 0-d array as the value
# it holds, and a masked entry of a numpy masked array as a missing rating.
# Both raised "TypeError: len() of unsized object". On 0.6.0 a masked entry
# was read as the value under the mask, which gave kappa 0.630 over a
# phantom third category on the data below.
# --------------------------------------------------------------------------

R1_TEN = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1]
R2_TEN = [1, 0, 0, 1, 0, 1, 0, 1, 1, 1]


def _sm_kappa(r1, r2) -> float:
    return sm_cohens_kappa(pd.crosstab(pd.Series(r1), pd.Series(r2)).to_numpy()).kappa


def test_kappa_reads_zero_dimensional_arrays_as_the_values_they_hold():
    r = cohens_kappa([np.array(v) for v in R1_TEN], R2_TEN, n_boot=200, seed=0)
    assert r.kappa == pytest.approx(_sm_kappa(R1_TEN, R2_TEN))
    assert r.kappa == pytest.approx(0.583, abs=5e-4)
    assert r.n_items == 10
    assert r == cohens_kappa(R1_TEN, R2_TEN, n_boot=200, seed=0)
    words = cohens_kappa(
        [np.array(v) for v in "abba"], ["a", "b", "a", "a"], n_boot=10, seed=0
    )
    assert words.kappa == pytest.approx(_sm_kappa(list("abba"), list("abaa")))


@pytest.mark.parametrize("hidden", [0, 1, 2])
def test_kappa_sets_a_masked_rating_aside_as_missing(hidden):
    values = list(R1_TEN)
    values[2] = hidden
    r = cohens_kappa(
        np.ma.array(values, mask=[0, 0, 1] + [0] * 7), R2_TEN, n_boot=200,
        seed=0,
    )
    kept_1, kept_2 = R1_TEN[:2] + R1_TEN[3:], R2_TEN[:2] + R2_TEN[3:]
    assert r.n_dropped == 1
    assert r.n_items == 9
    assert r.n_categories == 2
    assert r.kappa == pytest.approx(_sm_kappa(kept_1, kept_2))
    assert r.kappa == pytest.approx(0.769, abs=5e-4)
    with_none = cohens_kappa(
        [None if k == 2 else v for k, v in enumerate(R1_TEN)], R2_TEN,
        n_boot=200, seed=0,
    )
    assert r == with_none


def test_kappa_reads_a_masked_element_in_a_list_as_missing():
    r = cohens_kappa(R1_TEN, R2_TEN[:9] + [np.ma.masked], n_boot=10, seed=0)
    assert r.n_dropped == 1
    assert r.kappa == pytest.approx(_sm_kappa(R1_TEN[:9], R2_TEN[:9]))


def test_kappa_refuses_a_list_inside_a_zero_dimensional_array_by_name():
    inner = np.empty((), dtype=object)
    inner[()] = {"q": 1}
    with pytest.raises(ValueError) as refused:
        cohens_kappa(R1_TEN, R2_TEN[:4] + [inner] + R2_TEN[5:], n_boot=10, seed=0)
    assert str(refused.value) == (
        f"r2 {KAPPA_ONE_LABEL} a dict of length 1 at position 4. Give each "
        f"item one label"
    )


@pytest.mark.parametrize("kind", [bytes, bytearray, memoryview])
def test_kappa_reads_a_byte_string_of_any_kind_as_one_value(kind):
    """bytearray(b'abcabcabca') beside bytearray(b'abdabcabca') was read as
    ten byte values and gave kappa 0.855 over 4 categories."""
    with pytest.raises(ValueError) as refused:
        cohens_kappa(kind(b"abcabcabca"), kind(b"abdabcabca"), n_boot=10, seed=0)
    assert str(refused.value) == (
        f"r1 {KAPPA_ONE_LABEL} a single value of type {kind.__name__}. Pass a "
        f"list or array with one label for each item"
    )


def test_the_kappa_docstring_says_ratings_pair_by_position():
    text = " ".join(cohens_kappa.__doc__.split())
    assert "pair by position" in text
    assert "A pandas index is never used to align them" in text
    assert "a shared label at different positions" in text
    assert "r2.reindex(r1.index)" in text


def test_kappa_reads_a_reversed_multiindex_holding_nan_as_the_same_labels():
    index = pd.MultiIndex.from_arrays([[np.nan, 1, 2, 3, 4, 5, 6, 7], [0] * 8])
    r1 = pd.Series([1, 0, 1, 1, 0, 1, 1, 0], index=index)
    r2 = pd.Series([0, 0, 1, 0, 0, 1, 1, 1], index=index[::-1])
    with pytest.raises(ValueError) as refused:
        cohens_kappa(r1, r2, n_boot=10, seed=0)
    message = str(refused.value)
    assert message.startswith(
        "r1 and r2 must list the items in the same order, got two pandas "
        "Series whose indexes hold the same labels in a different order."
    )
    assert "r2.reindex(r1.index)" in message


# --------------------------------------------------------------------------
# 0.7.0. A numpy record, one value with named fields, is not one label. A
# record held in a 0-d array raised "TypeError: Iterator operand 1 dtype
# could not be cast" in cohens_kappa, and a masked array of records raised
# "IndexError: arrays used as indices must be of integer (or boolean)
# type". Both crashed on 0.6.0 too.
# --------------------------------------------------------------------------

KAPPA_RECORD = np.dtype([("a", int), ("b", float)])
KAPPA_R1 = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1]
KAPPA_R2 = [1, 0, 0, 1, 0, 1, 0, 1, 1, 1]


@pytest.mark.parametrize("make", [
    lambda: np.zeros((), dtype=KAPPA_RECORD),
    lambda: np.zeros(1, dtype=KAPPA_RECORD)[0],
    lambda: np.ma.array(np.zeros((), dtype=KAPPA_RECORD), mask=(True, False)),
], ids=["0-d record array", "record scalar", "masked 0-d record"])
def test_kappa_refuses_a_record_label_by_name(make):
    with pytest.raises(ValueError) as refused:
        cohens_kappa(KAPPA_R1, [make()] + KAPPA_R2[1:], n_boot=10, seed=0)
    assert str(refused.value) == (
        f"r2 {KAPPA_ONE_LABEL} a numpy record with fields 'a' and 'b' at "
        f"position 0. Give each item one label"
    )


@pytest.mark.parametrize("masked", [True, False])
def test_kappa_refuses_an_array_of_records_by_name(masked):
    records = np.zeros(10, dtype=KAPPA_RECORD)
    if masked:
        records = np.ma.array(records, mask=[(0, 0), (1, 0)] + [(0, 0)] * 8)
    with pytest.raises(ValueError) as refused:
        cohens_kappa(records, KAPPA_R2, n_boot=10, seed=0)
    assert str(refused.value) == (
        f"r1 {KAPPA_ONE_LABEL} an array of records with fields 'a' and 'b'. "
        f"Pass the one field that holds the labels, such as r1['a']"
    )


def test_a_record_with_three_fields_lists_them_all():
    three = np.dtype([("x", int), ("y", int), ("z", int)])
    with pytest.raises(ValueError, match=re.escape(
        "a numpy record with fields 'x', 'y', and 'z' at position 3."
    )):
        cohens_kappa(KAPPA_R1, KAPPA_R2[:3] + [np.zeros((), dtype=three)]
                     + KAPPA_R2[4:], n_boot=10, seed=0)


# --------------------------------------------------------------------------
# 0.7.0. A refusal that names a type puts "an" before a name that opens
# with a vowel sound, so an OrderedDict is "an OrderedDict".
# --------------------------------------------------------------------------

def test_kappa_names_an_ordered_dict_with_its_article():
    from collections import OrderedDict

    with pytest.raises(ValueError) as refused:
        cohens_kappa(OrderedDict(q1="pass", q2="fail"), ["pass", "fail"],
                     n_boot=10, seed=0)
    assert str(refused.value) == (
        f"r1 {KAPPA_ONE_LABEL} an OrderedDict. Python reads a mapping as its "
        f"keys, which are not the labels. Pass the labels in item order, as a "
        f"list or as pd.Series(mapping)"
    )


def test_ids_held_in_ordered_dicts_are_named_with_their_article():
    from collections import OrderedDict

    frame = _three_items()
    frame["item_id"] = [OrderedDict(id=v) for v in frame["item_id"]]
    with pytest.raises(ValueError, match=re.escape(
        "item_id must hold ids that can be compared and counted, such as "
        "strings or numbers, got an OrderedDict in 6 of 6 rows,"
    )):
        rater_agreement(frame, bootstrap_ci=False)


# --------------------------------------------------------------------------
# 0.7.0. numpy's ndarray is said "en-dee-array", so it takes "an". The
# refusals printed "got a ndarray".
# --------------------------------------------------------------------------

def test_kappa_names_an_array_inside_the_labels_with_its_article():
    with pytest.raises(ValueError) as refused:
        cohens_kappa([np.array([1, 2])] + KAPPA_R1[1:], KAPPA_R2,
                     n_boot=10, seed=0)
    assert str(refused.value) == (
        f"r1 {KAPPA_ONE_LABEL} an ndarray of length 2 at position 0. Give "
        f"each item one label"
    )


def test_ids_held_in_arrays_are_named_with_their_article():
    frame = _three_items()
    frame["item_id"] = [np.array([v]) for v in frame["item_id"]]
    with pytest.raises(ValueError, match=re.escape(
        "item_id must hold ids that can be compared and counted, such as "
        "strings or numbers, got an ndarray in 6 of 6 rows,"
    )):
        rater_agreement(frame, bootstrap_ci=False)


# --------------------------------------------------------------------------
# 0.7.0. A record type with no fields raised a raw "IndexError: list index
# out of range" in cohens_kappa, and a record with one field was said to
# have "fields".
# --------------------------------------------------------------------------

@pytest.mark.parametrize("masked", [True, False])
def test_kappa_refuses_an_array_of_records_with_no_fields_by_name(masked):
    records = np.zeros(10, dtype=np.dtype([]))
    if masked:
        records = np.ma.array(records)
    with pytest.raises(ValueError) as refused:
        cohens_kappa(KAPPA_R1, records, n_boot=10, seed=0)
    assert str(refused.value) == (
        f"r2 {KAPPA_ONE_LABEL} an array of records with no fields. It holds "
        f"no labels, so pass a list or array with one label for each item"
    )


def test_kappa_refuses_a_record_with_no_fields_by_name():
    with pytest.raises(ValueError) as refused:
        cohens_kappa([np.zeros((), dtype=np.dtype([]))] + KAPPA_R1[1:],
                     KAPPA_R2, n_boot=10, seed=0)
    assert str(refused.value) == (
        f"r1 {KAPPA_ONE_LABEL} a numpy record with no fields at position 0. "
        f"Give each item one label"
    )


def test_kappa_names_the_one_field_of_a_record():
    with pytest.raises(ValueError) as refused:
        cohens_kappa(np.zeros(10, dtype=[("a", int)]), KAPPA_R2,
                     n_boot=10, seed=0)
    assert str(refused.value) == (
        f"r1 {KAPPA_ONE_LABEL} an array of records with the field 'a'. Pass "
        f"the labels in that field, r1['a']"
    )


# --------------------------------------------------------------------------
# 0.7.0. A pandas Index given as labels holds the labels themselves, which
# say nothing about which item sits where, so it pairs by position as a
# list does. Read as an index, the labels 0 and 1 would sit at other
# positions than a default index puts them, and the call would be refused.
# --------------------------------------------------------------------------

def test_kappa_pairs_labels_given_as_a_pandas_index_by_position():
    by_list = cohens_kappa(KAPPA_R1, KAPPA_R2, n_boot=100, seed=0).summary()
    assert cohens_kappa(
        pd.Index(KAPPA_R1), pd.Series(KAPPA_R2), n_boot=100, seed=0
    ).summary() == by_list
    assert cohens_kappa(
        pd.Series(KAPPA_R1), pd.Index(KAPPA_R2), n_boot=100, seed=0
    ).summary() == by_list


# --------------------------------------------------------------------------
# 0.7.0. A label held in a 0-d object array is the value it holds. Two
# such arrays that hold each other hold no label, and reading one never
# came back.
# --------------------------------------------------------------------------

def test_kappa_refuses_two_object_arrays_that_hold_each_other():
    first = np.empty((), dtype=object)
    second = np.empty((), dtype=object)
    first[()] = second
    second[()] = first
    with pytest.raises(ValueError) as refused:
        cohens_kappa(KAPPA_R1[:9] + [first], KAPPA_R2, n_boot=10, seed=0)
    assert str(refused.value) == (
        f"r1 {KAPPA_ONE_LABEL} an ndarray of length 1 at position 9. Give "
        f"each item one label"
    )


# --------------------------------------------------------------------------
# 0.7.0. Memory does not grow with items times distinct grades
#
# Ordinal agreement on decimal grades held an array of items by grades by
# grades. At 1,500 items that is 101 GiB, and the whole audit stopped with a
# raw numpy MemoryError. The interval level held several arrays of items by
# grades and needed 1.2 GiB at 4,000 items.
# --------------------------------------------------------------------------

def _decimal_grades(n_items, seed=0):
    """Two raters on a 0 to 100 scale with decimals, so nearly every grade
    is a value of its own. Returns the frame and the two columns."""
    rng = np.random.default_rng(seed)
    truth = rng.normal(50, 15, n_items)
    first = truth + rng.normal(0, 5, n_items)
    second = truth + rng.normal(0, 5, n_items)
    frame = pd.DataFrame({
        "item_id": np.r_[np.arange(n_items), np.arange(n_items)],
        "rater_id": ["a"] * n_items + ["b"] * n_items,
        "rating": np.r_[first, second],
    })
    return frame, first, second


def _two_rater_alpha(first, second, level):
    """Alpha for two raters who graded every item, in closed form.

    With two ratings an item the observed disagreement is the mean squared
    gap and the expected one is twice the pooled sample variance. At the
    ordinal level the same holds on the ranks of the pooled grades, with
    tied grades sharing their average rank, which scipy works out.
    """
    pooled = np.r_[first, second]
    if level == "ordinal":
        pooled = stats.rankdata(pooled)
    half = len(first)
    gap = pooled[:half] - pooled[half:]
    return 1.0 - np.mean(gap ** 2) / (2 * np.var(pooled, ddof=1))


def _peak_mib(call):
    import tracemalloc

    tracemalloc.start()
    try:
        result = call()
        return result, tracemalloc.get_traced_memory()[1] / 2 ** 20
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("level, n_items", [
    ("ordinal", 1500), ("interval", 4000), ("nominal", 4000),
])
def test_decimal_grades_run_in_bounded_memory(level, n_items):
    frame, first, second = _decimal_grades(n_items)
    if level == "nominal":
        # Text labels, nearly all different, with some shared.
        frame["rating"] = [f"answer {int(v * 20)}" for v in frame["rating"]]
    r, peak = _peak_mib(
        lambda: rater_agreement(frame, level=level, seed=0)
    )
    assert r.has_interval
    assert r.n_boot_usable == 1000
    if level != "nominal":
        assert r.alpha == pytest.approx(
            _two_rater_alpha(first, second, level), abs=1e-12
        )
    assert r.ci_low < r.alpha < r.ci_high
    assert peak < 300


def test_memory_grows_with_the_grades_and_not_with_items_times_grades():
    """Four times the items took sixteen times the memory."""
    sizes = {}
    for n_items in (1000, 4000):
        frame, _, _ = _decimal_grades(n_items)
        _, sizes[n_items] = _peak_mib(
            lambda: rater_agreement(frame, level="interval", n_boot=10, seed=0)
        )
    assert sizes[4000] < 6 * sizes[1000]


def test_the_kappas_run_in_bounded_memory_on_many_labels():
    """The kappas held a table of items by labels. 3,000 items with about
    3,600 labels took 82 MiB for each rater before anything was drawn."""
    n = 3000
    rng = np.random.default_rng(2)
    r1 = rng.integers(0, 50 * n, n)
    r2 = np.where(rng.random(n) < 0.8, r1, rng.integers(0, 50 * n, n))
    frame = pd.DataFrame({
        "item_id": np.r_[np.arange(n), np.arange(n)],
        "rater_id": ["a"] * n + ["b"] * n, "rating": np.r_[r1, r2],
    })
    cohen, cohen_peak = _peak_mib(lambda: cohens_kappa(r1, r2, seed=0))
    fleiss, fleiss_peak = _peak_mib(lambda: fleiss_kappa(frame, seed=0))
    agree = float((r1 == r2).mean())
    for k in (cohen, fleiss):
        assert k.has_interval
        # Chance agreement is near zero with this many labels.
        assert k.kappa == pytest.approx(agree, abs=1e-3)
        assert k.ci_low < k.kappa < k.ci_high
    assert cohen_peak < 200
    assert fleiss_peak < 200


def test_an_audit_of_decimal_grades_at_the_ordinal_level_returns_a_report():
    from evalaudit import audit

    frame, _, _ = _decimal_grades(1500)
    rng = np.random.default_rng(1)
    report = audit(
        scores={"a": rng.integers(0, 2, 200), "b": rng.integers(0, 2, 200)},
        ratings=frame, config=dict(seed=0, level="ordinal", paired=True),
    )
    agreement = [f for f in report.findings if f.check == "agreement"]
    assert len(agreement) == 1
    assert agreement[0].answered
    assert any(f.check == "compare" and f.answered for f in report.findings)


@pytest.mark.parametrize("level", ["ordinal", "interval"])
@pytest.mark.parametrize("decimals", [None, 0])
def test_every_resample_matches_the_closed_form_on_many_grades(level, decimals):
    """Each resample is ranked again by scipy, because an ordinal distance
    depends on the grades that were drawn. Whole-number grades put many
    ties in the ranks."""
    _, first, second = _decimal_grades(120, seed=3)
    if decimals is not None:
        first, second = np.round(first, decimals), np.round(second, decimals)
    frame = to_long(np.vstack([first, second]))
    draws = np.random.default_rng(8).integers(0, 120, size=(200, 120))
    alphas = [_two_rater_alpha(first[d], second[d], level) for d in draws]
    low, high = np.percentile(alphas, [2.5, 97.5])
    r = rater_agreement(frame, level=level, n_boot=200, seed=8)
    assert r.alpha == pytest.approx(
        _two_rater_alpha(first, second, level), abs=1e-12
    )
    assert r.ci_low == pytest.approx(low, abs=1e-12)
    assert r.ci_high == pytest.approx(high, abs=1e-12)


@pytest.mark.parametrize("level", LEVELS)
def test_ragged_repeated_and_decimal_grades_match_the_slow_bootstrap(level):
    """Two to five ratings an item, decimals on some and the same grade
    given twice or more on others, against the loop written from the
    definition."""
    rng = np.random.default_rng(21)
    rows = []
    for j in range(9):
        size = int(rng.integers(2, 6))
        grades = rng.choice([1.0, 2.0, 2.5, 3.0, 4.75, 9.0], size=size)
        if j % 3 == 0:
            grades = np.round(rng.uniform(1, 9, size), 3)
        rows += [(f"u{j:02d}", f"r{i}", float(g)) for i, g in enumerate(grades)]
    rows.append(("u99", "r0", 5.0))
    frame = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    low, high, usable = slow_bootstrap_ci(frame, level, n_boot=60, seed=2)
    r = rater_agreement(frame, level=level, n_boot=60, seed=2)
    assert r.alpha == pytest.approx(slow_alpha(frame, level), abs=1e-12)
    assert (r.ci_low, r.ci_high) == pytest.approx((low, high), abs=1e-12)
    assert r.n_boot_usable == usable == 60
    slow_items = slow_item_disagreement(frame, level)
    table = r.item_disagreement.set_index("item_id")["disagreement"]
    assert table.to_dict() == pytest.approx(slow_items, abs=1e-9)


@pytest.mark.parametrize("level", ["ordinal", "interval"])
def test_a_large_offset_leaves_the_interval_where_it_was(level):
    """Every grade plus 1e12, in steps of 2 ** -10. Squaring before
    subtracting would leave nothing of the spread."""
    grades = np.random.default_rng(5).integers(0, 40, size=(3, 30)).astype(float)
    plain = rater_agreement(to_long(grades), level=level, n_boot=300, seed=4)
    moved = rater_agreement(
        to_long(1e12 + grades * 2.0 ** -10), level=level, n_boot=300, seed=4
    )
    assert moved.alpha == pytest.approx(plain.alpha, abs=1e-12)
    assert moved.ci_low == pytest.approx(plain.ci_low, abs=1e-12)
    assert moved.ci_high == pytest.approx(plain.ci_high, abs=1e-12)


# --------------------------------------------------------------------------
# 0.7.0. A rating held in a 0-d array is the value it holds
#
# The nominal level and fleiss_kappa raised "TypeError: unhashable type:
# 'numpy.ndarray'" where 0.6.0 read the value, as cohens_kappa still did.
# --------------------------------------------------------------------------

ZERO_D_RATINGS = [1, 0, 1, 0, 1, 1, 1, 0]


def _held_frame(cells):
    half = len(cells) // 2
    return pd.DataFrame({
        "item_id": list(range(half)) * 2,
        "rater_id": ["a"] * half + ["b"] * half,
        "rating": pd.Series(list(cells), dtype=object),
    })


@pytest.mark.parametrize("cells", [
    [np.array(v) for v in ZERO_D_RATINGS],
    [np.array(v, dtype=object) for v in ZERO_D_RATINGS],
    [np.array(v) if k % 2 else v for k, v in enumerate(ZERO_D_RATINGS)],
], ids=["all", "object", "some"])
def test_a_rating_in_a_0d_array_is_the_value_it_holds(cells):
    frame, plain = _held_frame(cells), _held_frame(ZERO_D_RATINGS)
    for level in LEVELS:
        held = rater_agreement(frame, level=level, n_boot=100, seed=0)
        assert held.alpha == pytest.approx(8 / 15, abs=1e-12)
        want = rater_agreement(plain, level=level, n_boot=100, seed=0)
        assert held.summary() == want.summary()
    assert fleiss_kappa(frame, n_boot=100, seed=0).kappa == pytest.approx(7 / 15)


def test_text_and_missing_ratings_in_0d_arrays_read_as_what_they_hold():
    words = ["x", "y", "x", "y", "x", "x", "x", "y"]
    held = [np.array(w) for w in words]
    assert rater_agreement(_held_frame(held), seed=0).alpha == pytest.approx(8 / 15)
    # A NaN or a masked entry in a 0-d array is a missing rating.
    held[0] = np.array(float("nan"))
    held[1] = np.ma.masked
    assert rater_agreement(_held_frame(held), seed=0).n_overlapping_items == 2


@pytest.mark.parametrize("call", [
    lambda f: rater_agreement(f, seed=0), lambda f: fleiss_kappa(f, seed=0),
], ids=["alpha", "fleiss"])
def test_a_rating_that_cannot_be_a_label_is_refused_by_name(call):
    """A list in a cell raised "TypeError: unhashable type: 'list'"."""
    frame = _held_frame([[v] for v in ZERO_D_RATINGS])
    with pytest.raises(ValueError) as refused:
        call(frame)
    assert str(refused.value) == (
        "rating must hold ratings that can be compared and counted, such as "
        "strings or numbers, got a list in 8 of 8 rows, the first [1]. "
        "Convert each rating to a string or a tuple first."
    )


def test_a_long_list_rating_is_quoted_briefly():
    """A list of 30 numbers in each cell. The refusal quotes the first cut
    to 40 characters, the last three of them dots. Changed in round four.
    The dots of the cut end the sentence, where a full stop after them made
    four in a row."""
    frame = _held_frame([list(range(30)) for _ in ZERO_D_RATINGS])
    with pytest.raises(ValueError) as refused:
        rater_agreement(frame, seed=0)
    assert str(refused.value) == (
        "rating must hold ratings that can be compared and counted, such as "
        "strings or numbers, got a list in 8 of 8 rows, the first "
        "[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11... Convert each rating to a "
        "string or a tuple first."
    )


# --------------------------------------------------------------------------
# 0.7.0. Items that disagree by exactly the same amount stay in the order
# they came in
# --------------------------------------------------------------------------

def _exact_ordinal_order(frame):
    """Item ids by disagreement, worst first, ties in order of appearance.
    Whole-number and fraction arithmetic, so equal amounts compare equal."""
    from fractions import Fraction

    counts = frame["rating"].value_counts()
    position, below = {}, 0
    for grade in sorted(counts.index):
        position[grade] = Fraction(2 * below + int(counts[grade]), 2)
        below += int(counts[grade])
    amounts = {}
    for item in dict.fromkeys(frame["item_id"]):
        grades = [position[g] for g in frame["rating"][frame["item_id"] == item]]
        m = len(grades)
        amounts[item] = sum(
            (a - b) ** 2 for a in grades for b in grades
        ) / (m * (m - 1))
    return sorted(amounts, key=lambda item: -amounts[item])


@pytest.mark.parametrize("n_raters", [2, 3, 5, 6])
def test_tied_items_keep_their_order_at_the_ordinal_level(n_raters):
    """Grades from 1 to 5 laid out so that each grade is used equally often,
    which makes many different sets of grades disagree by the same amount."""
    rng = np.random.default_rng(n_raters)
    grades = np.repeat([1.0, 2.0, 3.0, 4.0, 5.0], 12 * n_raters)
    frame = to_long(rng.permutation(grades).reshape(n_raters, 60))
    r = rater_agreement(frame, level="ordinal", bootstrap_ci=False)
    order = _exact_ordinal_order(frame)
    assert len(set(r.item_disagreement["disagreement"])) < 60
    assert list(r.item_disagreement["item_id"]) == order


def _exact_interval_order(frame):
    """Item ids by disagreement, worst first, ties in order of appearance,
    in fraction arithmetic on the grades themselves."""
    from fractions import Fraction

    amounts = {}
    for item in dict.fromkeys(frame["item_id"]):
        grades = [Fraction(g) for g in frame["rating"][frame["item_id"] == item]]
        m = len(grades)
        amounts[item] = sum(
            (a - b) ** 2 for a in grades for b in grades
        ) / (m * (m - 1))
    return sorted(amounts, key=lambda item: -amounts[item])


def _exact_nominal_order(frame):
    """Item ids by the share of ordered pairs of ratings that differ, worst
    first, ties in order of appearance, in fraction arithmetic."""
    from fractions import Fraction

    amounts = {}
    for item in dict.fromkeys(frame["item_id"]):
        grades = list(frame["rating"][frame["item_id"] == item])
        m = len(grades)
        amounts[item] = Fraction(
            sum(a != b for a in grades for b in grades), m * (m - 1)
        )
    return sorted(amounts, key=lambda item: -amounts[item])


@pytest.mark.parametrize("level", LEVELS)
def test_tied_items_keep_their_order_when_items_carry_different_counts(level):
    """Whole grades from 1 to 5 (1 to 3 at nominal), two to eleven raters,
    a third of the grades missing. Items graded three times and four times
    can disagree by the same amount, and the table must still see the two
    amounts as equal."""
    exact = {
        "nominal": _exact_nominal_order,
        "ordinal": _exact_ordinal_order,
        "interval": _exact_interval_order,
    }
    top = 4 if level == "nominal" else 6
    out_of_order = []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        n_raters, n_items = int(rng.integers(2, 12)), int(rng.choice([20, 60]))
        grades = rng.integers(1, top, (n_raters, n_items)).astype(float)
        grades[rng.random((n_raters, n_items)) < 0.3] = np.nan
        frame = to_long(grades)
        frame = frame[frame.groupby("item_id")["rating"].transform("size") >= 2]
        r = rater_agreement(frame, level=level, bootstrap_ci=False)
        if list(r.item_disagreement["item_id"]) != exact[level](frame):
            out_of_order.append(seed)
    assert out_of_order == []


@pytest.mark.parametrize("level", LEVELS)
def test_data_with_no_item_graded_twice_is_never_measurable_at_every_level(level):
    one_rater = [(f"u{j}", "only", float(j % 3)) for j in range(12)]
    no_shared_item = [(f"u{j}", f"r{j % 2}", float(j % 3)) for j in range(12)]
    for rows in (one_rater, no_shared_item):
        df = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
        r = rater_agreement(df, level=level, n_boot=100, seed=1)
        assert r.n_overlapping_items == 0
        assert np.isnan(r.alpha) and not r.has_interval
        assert r.item_disagreement.empty
        assert "never measurable" in r.summary()


# --------------------------------------------------------------------------
# 0.7.0. Alpha is one minus a ratio, and a ratio that is one in exact
# arithmetic can come out an ulp off. An alpha within 64 units in the last
# place of 1 of zero is zero, so the summary does not print a long
# negative number for a level of agreement no better than chance.
# --------------------------------------------------------------------------

def _one_rating_off(value):
    rows = [(i, r, 0.7) for i in range(40) for r in ("r1", "r2")]
    rows[0] = (0, "r1", value)
    return pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])


@pytest.mark.parametrize("level", ["nominal", "ordinal", "interval"])
def test_an_alpha_of_zero_up_to_rounding_is_zero(level):
    """79 ratings of 0.7 and one of 0.70000005. One rating differs, so the
    disagreement observed equals the disagreement expected by chance and
    Krippendorff's alpha is 0. At the interval level the arithmetic gave
    -2.2e-16, which printed as -0.00000000000000022."""
    frame = _one_rating_off(0.70000005)
    matrix = frame.pivot(index="rater_id", columns="item_id",
                         values="rating").to_numpy()
    reference = kref.alpha(reliability_data=matrix, level_of_measurement=level)
    assert reference == pytest.approx(0.0, abs=1e-12)
    r = rater_agreement(frame, level=level, seed=0, n_boot=200)
    assert r.alpha == 0.0
    assert "-0.0" not in r.summary()
    assert "0.00000000000000022" not in r.summary()
    stored = rater_agreement(
        frame.assign(rating=frame["rating"].astype(np.float32)), level=level,
        seed=0, n_boot=200,
    )
    assert stored.alpha == 0.0


def test_a_resampled_alpha_of_zero_up_to_rounding_is_zero():
    """Every resample of the data above that keeps item 0 has alpha 0 in
    exact arithmetic. Each one is zero, so the interval ends are numbers a
    reader can quote and none prints as a long negative number."""
    r = rater_agreement(_one_rating_off(0.70000005), level="interval", seed=0,
                        n_boot=500)
    for end in (r.ci_low, r.ci_high):
        assert np.isnan(end) or end == 0.0 or abs(end) > 1e-12


# --------------------------------------------------------------------------
# 0.7.0 round 6. The refusal for labels that mix strings with other values
# printed a string held in a 0-d array as np.str_('a') (str_). It prints the
# plain Python value and type, as it does for a plain string. A numpy
# string, bytes, bool or integer prints as plain Python too. A numpy float
# keeps its own type name, since a float32 and a float64 are read apart.
# --------------------------------------------------------------------------

_MIXED_SHOWN = {
    "0-d string": ([np.array("a"), "b", "a", "b"], [0.1, 0.2, 0.1, 0.2],
                   "'a' (str) and 0.1 (float)"),
    "numpy string": ([np.str_("a"), "b", "a", "b"], [0.1, 0.2, 0.1, 0.2],
                     "'a' (str) and 0.1 (float)"),
    "numpy int": (["a", "b", "a", "b"], [np.int64(1), 2, 1, 2],
                  "'a' (str) and 1 (int)"),
    "numpy bytes": (["a", "b", "a", "b"], [np.bytes_(b"x"), b"y", b"x", b"y"],
                    "'a' (str) and b'x' (bytes)"),
    "0-d bytes": (["a", "b", "a", "b"], [np.array(b"x"), b"y", b"x", b"y"],
                  "'a' (str) and b'x' (bytes)"),
    "float32": (["a", "b", "a", "b"], [np.float32(0.1), 0.2, 0.1, 0.2],
                "'a' (str) and 0.1 (float32)"),
}


@pytest.mark.parametrize("case", list(_MIXED_SHOWN))
def test_mixed_label_refusals_print_plain_values(case):
    r1, r2, shown = _MIXED_SHOWN[case]
    for name, call in zip(("rating", "rating", "r1 and r2"), _refusals(r1, r2)):
        with pytest.raises(ValueError) as refused:
            call()
        assert str(refused.value) == (
            f"{name} must not mix strings with other values at "
            f"level='nominal', got {shown}. Convert them to one type first, "
            f"because a string and a number that look alike cannot be "
            f"matched without guessing."
        )
        assert "np." not in str(refused.value)


def test_booleans_beside_numpy_integers_print_plain_values():
    for call in _refusals([True, False, True, False], [np.int64(1), 0, 1, 0]):
        with pytest.raises(ValueError, match="booleans") as refused:
            call()
        assert "got True (bool) and 1 (int)." in str(refused.value)


@pytest.mark.parametrize("column", ["item_id", "rater_id"])
def test_mixed_id_refusals_print_plain_values(column):
    """Ids read from numpy strings and numpy integers, kept as objects."""
    frame = pd.DataFrame({
        "item_id": [1, 1, 2, 2], "rater_id": ["a", "b", "a", "b"],
        "rating": [1, 2, 1, 1],
    })
    frame[column] = pd.Series(
        [np.str_("u0"), np.str_("u0"), np.int64(1), np.int64(1)], dtype=object
    )
    for call in (lambda: rater_agreement(frame, bootstrap_ci=False),
                 lambda: fleiss_kappa(frame)):
        with pytest.raises(ValueError) as refused:
            call()
        assert str(refused.value) == (
            f"{column} must not mix strings with other types, got 'u0' (str) "
            f"and 1 (int). Convert the column to one type, so that the same id "
            f"cannot end up as two different ones."
        )


# --------------------------------------------------------------------------
# 0.7.0 round 6. A wider number is the same label as a float32 label when it
# stored as float32 gives that label. So two float64 labels that both store
# as one float32 label are one label when that float32 label is among the
# labels compared, and two labels when it is not. rater_agreement looks for
# it among the ratings alpha reads, those on items graded more than once.
# The expected figures come from krippendorff and statsmodels on labels
# merged by hand.
# --------------------------------------------------------------------------

_CAST = float(np.float32(0.1))  # 0.10000000149011612, a float64


def _anchor_labels(extra):
    first = [_CAST, 0.2, 0.3, 0.2, 0.3, 0.2]
    second = [0.1, 0.2, 0.3, 0.3, 0.3, 0.2]
    if extra is not None:
        first.append(extra[0])
        second.append(extra[1])
    return first, second


# The labels as compared. A float32 0.1 among them makes _CAST, 0.1 and the
# float32 0.1 one label, here 0.1. Without one, _CAST stays apart.
_ANCHOR_CASES = {
    "no float32": (None, [_CAST, 0.2, 0.3, 0.2, 0.3, 0.2],
                   [0.1, 0.2, 0.3, 0.3, 0.3, 0.2]),
    "float32 0.1": ((np.float32(0.1), 0.1), [0.1, 0.2, 0.3, 0.2, 0.3, 0.2, 0.1],
                    [0.1, 0.2, 0.3, 0.3, 0.3, 0.2, 0.1]),
    "float64 0.1": ((0.1, 0.1), [_CAST, 0.2, 0.3, 0.2, 0.3, 0.2, 0.1],
                    [0.1, 0.2, 0.3, 0.3, 0.3, 0.2, 0.1]),
}


def _kappa_by_hand(first, second):
    labels = sorted(set(first) | set(second))
    table = np.zeros((len(labels), len(labels)))
    for x, y in zip(first, second):
        table[labels.index(x), labels.index(y)] += 1
    return sm_cohens_kappa(table).kappa


@pytest.mark.parametrize("level", ["nominal", "ordinal"])
@pytest.mark.parametrize("case", list(_ANCHOR_CASES))
def test_two_float64_labels_are_one_beside_a_float32_label_they_store_as(
    case, level
):
    extra, merged_first, merged_second = _ANCHOR_CASES[case]
    first, second = _anchor_labels(extra)
    n = len(first)
    frame = pd.DataFrame({
        "item_id": list(range(n)) * 2, "rater_id": ["a"] * n + ["b"] * n,
        "rating": pd.Series(first + second, dtype=object),
    })
    reference = kref.alpha(
        reliability_data=np.array([merged_first, merged_second], dtype=float),
        level_of_measurement=level,
    )
    r = rater_agreement(frame, level=level, bootstrap_ci=False)
    assert r.alpha == pytest.approx(reference, abs=1e-12)
    if level == "nominal":
        kappa = cohens_kappa(first, second, seed=0, n_boot=50).kappa
        assert kappa == pytest.approx(
            _kappa_by_hand(merged_first, merged_second), abs=1e-12
        )
    expected = {"no float32": 0.5217, "float32 0.1": 0.8, "float64 0.1": 0.6176}
    if level == "nominal":
        assert round(reference, 4) == expected[case]


def test_a_float32_rating_on_an_item_graded_once_merges_nothing():
    """The float32 0.1 sits on an item only one rater graded, which alpha
    does not read. So _CAST and 0.1 stay two ratings. On an item graded
    twice the same float32 0.1 makes them one."""
    first, second = _anchor_labels(None)
    rows = (
        [(f"i{i}", "a", v) for i, v in enumerate(first)]
        + [(f"i{i}", "b", v) for i, v in enumerate(second)]
    )
    solo = rows + [("solo", "a", np.float32(0.1))]
    paired = rows + [("pair", "a", np.float32(0.1)), ("pair", "b", 0.5)]

    def frame(given):
        return pd.DataFrame({
            "item_id": pd.Series([r[0] for r in given], dtype=object),
            "rater_id": [r[1] for r in given],
            "rating": pd.Series([r[2] for r in given], dtype=object),
        })

    apart = kref.alpha(reliability_data=np.array([first, second]),
                       level_of_measurement="nominal")
    assert rater_agreement(frame(solo), bootstrap_ci=False).alpha == (
        pytest.approx(apart, abs=1e-12)
    )
    together = kref.alpha(
        reliability_data=np.array([[0.1, 0.2, 0.3, 0.2, 0.3, 0.2, 0.1],
                                   [0.1, 0.2, 0.3, 0.3, 0.3, 0.2, 0.5]]),
        level_of_measurement="nominal",
    )
    assert rater_agreement(frame(paired), bootstrap_ci=False).alpha == (
        pytest.approx(together, abs=1e-12)
    )
    assert apart != pytest.approx(together)


def test_the_docstrings_state_the_cross_type_label_rule():
    from evalaudit._types import _same_score_values

    for function in (rater_agreement, _same_score_values):
        doc = " ".join(function.__doc__.split())
        assert "0.10000000149011612 beside a float32 0.1" in doc, function
    doc = " ".join(rater_agreement.__doc__.split())
    assert "in one column are one rating at every level" not in doc
    assert "items graded more than once" in doc
    assert "dtype=object" in doc


def test_a_column_built_from_a_mixed_list_is_float64_and_reads_apart():
    """What the rater_agreement docstring says about such a column. pandas
    widens the float32 values, so float32 0.7 becomes 0.699999988 and is a
    rating apart from 0.7. The object column keeps the float32 value."""
    built = pd.DataFrame({"rating": [np.float32(0.7), 0.7]})["rating"]
    assert built.dtype == np.float64
    assert built.tolist() == [float(np.float32(0.7)), 0.7]
    rng = np.random.default_rng(3)
    r1 = rng.integers(1, 8, 30) / 10
    r2 = np.where(rng.random(30) < 0.8, r1, rng.integers(1, 8, 30) / 10)
    given = [np.float32(v) for v in r1] + list(r2)
    frame = pd.DataFrame({
        "item_id": list(range(30)) * 2, "rater_id": ["a"] * 30 + ["b"] * 30,
        "rating": given,
    })
    as_objects = frame.assign(rating=pd.Series(given, dtype=object))
    wide = np.vstack([r1, r2])
    widened = np.vstack([r1.astype(np.float32).astype(float), r2])
    for kept, matrix in ((as_objects, wide), (frame, widened)):
        reference = kref.alpha(reliability_data=matrix,
                               level_of_measurement="nominal")
        r = rater_agreement(kept, bootstrap_ci=False)
        assert r.alpha == pytest.approx(reference, abs=1e-12)
    assert rater_agreement(frame, bootstrap_ci=False).alpha < 0.5 < (
        rater_agreement(as_objects, bootstrap_ci=False).alpha
    )


# --------------------------------------------------------------------------
# 0.7.0. Python counts True and 1 as equal, and False and 0, so two raters
# or two items named that way were read as one. Labels already refused the
# mix. Ids now refuse it in the same style.
# --------------------------------------------------------------------------

def _named_frame(column, ids):
    """Twelve items, each graded by two raters, with one id column renamed.

    ``ids`` replaces the first ids of that column in order, and ids from 2
    up fill the rest, so no two names were meant to be the same."""
    names = list(ids) + list(range(2, 14 - len(ids)))
    if column == "rater_id":
        # Raters ids[0] and ids[1] take turns beside rater 2.
        rows = [(i, who, (i * k) % 3 % 2)
                for k, pair in ((1, names[:2]), (2, names[2:3] * 2))
                for i in range(12) for who in (pair[i % 2],)]
    else:
        # The two items that could merge are graded by different raters, so
        # nothing else about the frame is wrong.
        rows = [(name, who, (i * k) % 3 % 2) for i, name in enumerate(names)
                for k, who in ((1, f"a{i == 1}"), (2, f"b{i == 1}"))]
    frame = pd.DataFrame(rows, columns=["item_id", "rater_id", "rating"])
    for position, held in enumerate(("item_id", "rater_id")):
        cells = np.empty(len(rows), dtype=object)
        for row, values in enumerate(rows):
            cells[row] = values[position]
        frame[held] = pd.Series(cells, dtype=object)
    return frame


@pytest.mark.parametrize("flag, number, shown", [
    (True, 1, "True (bool) and 1 (int)"),
    (1, True, "True (bool) and 1 (int)"),
    (False, 0, "False (bool) and 0 (int)"),
    (np.True_, np.int64(1), "True (bool) and 1 (int)"),
    (True, 1.0, "True (bool) and 1.0 (float)"),
    (("day 1", True), ("day 1", 1),
     "('day 1', True) (tuple) and ('day 1', 1) (tuple)"),
    (("day 1", 1), ("day 1", True),
     "('day 1', True) (tuple) and ('day 1', 1) (tuple)"),
    (("day 1", np.False_), ("day 1", 0),
     "('day 1', False) (tuple) and ('day 1', 0) (tuple)"),
], ids=["true-one", "one-first", "false-zero", "numpy", "float", "tuple",
        "tuple-one-first", "tuple-numpy"])
@pytest.mark.parametrize("column", ["item_id", "rater_id"])
def test_ids_that_mix_booleans_and_numbers_are_refused(
    column, flag, number, shown
):
    frame = _named_frame(column, [flag, number])
    expected = (
        f"{column} must not mix booleans with numbers, got {shown}. Convert "
        f"the column to one type, because True and 1 are equal in Python, "
        f"and so are False and 0, so two different ids could be read as one."
    )
    for call in (lambda: rater_agreement(frame, bootstrap_ci=False),
                 lambda: fleiss_kappa(frame, n_boot=1)):
        with pytest.raises(ValueError) as refused:
            call()
        assert str(refused.value) == expected


@pytest.mark.parametrize("column", ["item_id", "rater_id"])
def test_ids_of_one_kind_beside_booleans_of_their_own_still_run(column):
    """Booleans alone are two ids. Tuples that hold a boolean in one and a
    number in another are apart when anything else in them differs."""
    pairs = [("a", True), ("b", 1)]
    count = "n_items" if column == "item_id" else "n_raters"
    size = 12 if column == "item_id" else 3
    assert getattr(rater_agreement(
        _named_frame(column, pairs), bootstrap_ci=False), count) == size
    # An int and the float equal to it are still one id inside a tuple.
    merged = _named_frame("rater_id", [("a", 1), ("a", 1.0)])
    assert rater_agreement(merged, bootstrap_ci=False).n_raters == 2
    frame = pd.DataFrame({
        "item_id": [0, 0, 1, 1, 2, 2], "rater_id": ["x", "y"] * 3,
        "rating": [1, 1, 0, 0, 1, 0],
    })
    flags = [True, False] * 3 if column == "rater_id" else None
    if flags is not None:
        r = rater_agreement(frame.assign(rater_id=flags), bootstrap_ci=False)
        assert r.n_raters == 2


def test_tuple_labels_that_differ_only_in_true_and_one_are_refused():
    """The nominal label rule, for a boolean inside a tuple label."""
    r1 = [("pass", True), ("fail", 0)] * 5
    r2 = [("pass", 1), ("fail", 0)] * 5
    with pytest.raises(ValueError, match=re.escape(
        "r1 and r2 must not mix booleans with numbers at level='nominal', "
        "got ('pass', True) (tuple) and ('pass', 1) (tuple)."
    )):
        cohens_kappa(r1, r2, n_boot=1)
    # The same tuples with the boolean in both are one label.
    assert cohens_kappa(r1, r1, n_boot=1).n_categories == 2


def test_the_docstring_says_ids_refuse_booleans_beside_numbers():
    doc = " ".join(rater_agreement.__doc__.split())
    assert "one that mixes booleans with numbers" in doc


# --------------------------------------------------------------------------
# 0.7.0. The kappa bootstrap counts pairs of labels in place of items, and
# reads the full table when there are few labels. Every count is a whole
# number, so the bounds are the same floats a count by item gives.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("n_items, n_labels, n_boot", [
    (12, 2, 400), (60, 3, 1000), (150, 16, 300), (150, 17, 300), (90, 80, 200),
])
def test_cohens_bounds_are_the_floats_a_count_by_item_gives(
    n_items, n_labels, n_boot, monkeypatch
):
    rng = np.random.default_rng([31, n_items, n_labels])
    first = rng.integers(0, n_labels, n_items)
    second = np.where(rng.random(n_items) < 0.6, first,
                      rng.integers(0, n_labels, n_items))

    # Each resample scored on its own from the counts, in whole numbers.
    draws = []
    for row in np.random.default_rng(9).integers(
        0, n_items, size=(n_boot, n_items)
    ):
        a, b = first[row].tolist(), second[row].tolist()
        if len(set(a) | set(b)) < 2:
            continue
        alike = sum(x == y for x, y in zip(a, b))
        chance = sum(a.count(v) * b.count(v) for v in set(a))
        observed, expected = alike / n_items, chance / (n_items * n_items)
        draws.append((observed - expected) / (1 - expected))
    # The tail share as a float, since 2.5 is not quite 100 * (1 - 0.95) / 2.
    tail = (1 - 0.95) / 2
    low = np.percentile(draws, 100 * tail)
    high = np.percentile(draws, 100 * (1 - tail))

    import evalaudit.agreement as agreement
    for budget in (4_000_000, 1):
        # One block that holds every resample, and one block for each.
        monkeypatch.setattr(agreement, "_BLOCK_BUDGET", budget)
        r = cohens_kappa(first, second, n_boot=n_boot, seed=9)
        assert (r.ci_low, r.ci_high) == (low, high)
        assert r.n_boot_usable == len(draws)


# Nine labels and more are where the order of the table in memory changes how
# a sum over labels rounds.
@pytest.mark.parametrize("n_labels, n_items", [
    (2, 400), (5, 400), (9, 40), (16, 40), (16, 400),
])
def test_the_full_table_and_the_sparse_one_give_the_same_floats(
    n_labels, n_items, monkeypatch
):
    import evalaudit.agreement as agreement

    rng = np.random.default_rng([5, n_labels, n_items])
    truth = rng.integers(0, n_labels, n_items)
    arr = np.where(rng.random((3, n_items)) < 0.7, truth,
                   rng.integers(0, n_labels, (3, n_items))) / 10
    frame = to_long(arr)

    def figures():
        yield fleiss_kappa(frame, n_boot=200, seed=4)
        for level in LEVELS:
            r = rater_agreement(frame, level=level, n_boot=200, seed=4)
            yield r.alpha, r.ci_low, r.ci_high, r.n_boot_usable

    assert agreement._FEW_VALUES == 16
    full = list(figures())
    monkeypatch.setattr(agreement, "_FEW_VALUES", 0)
    assert list(figures()) == full


def test_the_full_table_is_built_only_when_it_fits_the_block_budget(
    monkeypatch
):
    import evalaudit.agreement as agreement

    built = []
    table = agreement._Units.counts.func
    monkeypatch.setattr(agreement._Units, "counts", property(
        lambda units: built.append(units.n_units) or table(units)
    ))
    frame = _full_frame(n_raters=3, n_items=40)
    n_values = frame["rating"].nunique()
    monkeypatch.setattr(agreement, "_BLOCK_BUDGET", 40 * n_values)
    fits = fleiss_kappa(frame, n_boot=5, seed=1)
    assert built and set(built) == {40}
    built.clear()
    monkeypatch.setattr(agreement, "_BLOCK_BUDGET", 40 * n_values - 1)
    assert fleiss_kappa(frame, n_boot=5, seed=1) == fits
    assert not built


@pytest.mark.parametrize("kappa", [cohens_kappa, fleiss_kappa])
def test_the_kappa_docstrings_say_what_the_interval_costs(kappa):
    doc = " ".join(kappa.__doc__.split())
    assert "grows with the number of items times ``n_boot``" in doc
    assert "At the default of 1,000 resamples, 100,000 items " in doc
    assert "``n_boot=100`` took about" in doc
    assert "The interval cannot be switched off" in doc


# --------------------------------------------------------------------------
# 0.7.0. A frozenset is one id, as a tuple is, and frozenset({True}) equals
# frozenset({1}). Two raters named that way were read as one.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("flag, number, shown", [
    (frozenset({True}), frozenset({1}),
     "frozenset({True}) (frozenset) and frozenset({1}) (frozenset)"),
    (frozenset({1}), frozenset({True}),
     "frozenset({True}) (frozenset) and frozenset({1}) (frozenset)"),
    (("day 1", frozenset({np.False_})), ("day 1", frozenset({0})), None),
    (frozenset({("a", True), "x"}), frozenset({"x", ("a", 1)}), None),
], ids=["set", "set-one-first", "set-in-a-tuple", "tuple-in-a-set"])
@pytest.mark.parametrize("column", ["item_id", "rater_id"])
def test_set_ids_that_differ_only_in_true_and_one_are_refused(
    column, flag, number, shown
):
    assert flag == number and len({flag, number}) == 1
    frame = _named_frame(column, [flag, number])
    with pytest.raises(ValueError) as refused:
        rater_agreement(frame, bootstrap_ci=False)
    text = str(refused.value)
    assert text.startswith(f"{column} must not mix booleans with numbers, got ")
    if shown is not None:
        assert f"got {shown}. Convert the column to one type" in text


def test_set_ids_that_are_apart_or_alike_still_run():
    """Sets that are not equal never merge. Equal ones that hold a boolean
    in the same place are one id, however they were built."""
    apart = _named_frame("rater_id", [frozenset({"a", True}),
                                      frozenset({"b", 1})])
    assert rater_agreement(apart, bootstrap_ci=False).n_raters == 3
    alike = _named_frame("rater_id", [frozenset({True, "a", 2}),
                                      frozenset({2, "a", True})])
    assert rater_agreement(alike, bootstrap_ci=False).n_raters == 2
    # 1 and 9 share a slot, so these two list their members in the order they
    # were added. Read side by side, True would stand against 9.
    one, two = frozenset([True, 9]), frozenset([9, True])
    assert one == two and list(one) != list(two)
    crossed = _named_frame("rater_id", [one, two])
    assert rater_agreement(crossed, bootstrap_ci=False).n_raters == 2
    whole = _named_frame("rater_id", [frozenset({1, "a"}),
                                      frozenset({"a", 1.0})])
    assert rater_agreement(whole, bootstrap_ci=False).n_raters == 2


def test_set_ratings_that_differ_only_in_true_and_one_are_refused():
    """The nominal label rule, for a boolean inside a set."""
    def graded(first, second):
        cells = np.empty(20, dtype=object)
        for row in range(20):
            cells[row] = (first, second)[row % 2] if row < 10 else "x"
        return pd.DataFrame({
            "item_id": np.repeat(range(10), 2), "rater_id": ["a", "b"] * 10,
            "rating": [frozenset({0}) if c == "x" else c for c in cells],
        })
    yes, one = frozenset({"pass", True}), frozenset({"pass", 1})
    with pytest.raises(ValueError, match=re.escape(
        "rating must not mix booleans with numbers at level='nominal', got "
    )):
        rater_agreement(graded(yes, one), bootstrap_ci=False)
    assert rater_agreement(graded(yes, yes), bootstrap_ci=False).alpha == 1.0
