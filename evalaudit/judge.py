"""Is the LLM judge standing in for your humans, or only where it is easy?

Three checks, and the first one is the reason the module exists. A judge
scored against human labels almost always posts a respectable headline
number, because most items in most evals are not close calls. The judge
tracks humans on those and comes apart on the ones that decide the result.
So the per-slice table is the finding and the headline is the setup.

The other two are the failure modes that do not show up as disagreement at
all. A judge that prefers whichever answer it reads first, and a judge that
prefers whichever answer is longer, can both agree with humans often enough
to pass a validation and still rank two systems wrongly.
"""

from __future__ import annotations

import numbers
import os
import re
from typing import NamedTuple, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import special as _special
from scipy import stats as _stats

from ._types import (
    _FIT_COMPLETE_SEPARATION,
    _FIT_FITTED,
    _FIT_NO_OUTCOME_VARIATION,
    _FIT_NO_PREDICTOR_VARIATION,
    _FIT_NOT_CONVERGED,
    _FIT_NOT_RUN,
    _FIT_QUASI_SEPARATION,
    _FIT_TOO_FEW_PAIRS,
    _MIN_USABLE_SHARE,
    _NOTE_SLICE_IDENTICAL,
    _NOTE_SLICE_NO_VARIANCE,
    _NOTE_SLICE_ONE_ITEM,
    InsufficientDataError,
    JudgeValidation,
    LengthBias,
    PositionBias,
    _a_kind,
    _as_labels,
    _check_confidence,
    _check_n_boot,
    _check_seed,
    _check_unique_columns,
    _complement,
    _plain_label,
    _plural,
    _rejects,
)
from .agreement import (
    _BLOCK_BUDGET,
    _LEVELS,
    _LONGEST_QUOTE,
    _Units,
    _bool_and_number,
    _bootstrap,
    _closed,
    _codes,
    _expected_batch,
    _has_text,
    _multiplicities,
    _quoted,
    _rating_column,
    _refuse_mixed_ids,
    _refuse_true_beside_one,
    _without_0d_arrays,
)
from .pairwise import _TIE, _is_tie, _plain_columns
from .scores import _wilson
from ._types import _check_same_order, _same_scores, _typed_column, _with_fields

__all__ = ["judge_validation", "position_bias", "length_bias"]

_COMPARISON_COLUMNS = ("pair_id", "option_a", "option_b", "winner")
_BASELINE_COLUMNS = ("item_id", "cluster_id", "rater_id", "rating")
_TIE_CODINGS = ("category", "drop")

# Why each id has to be there, for the refusal when one is missing.
_WHY_AN_ID = {
    "item_id": (
        "Every row needs one, since item_id is how a rating finds the judge's "
        "label and the other humans on its item."
    ),
    "cluster_id": (
        "Every row needs one, since the interval resamples whole clusters."
    ),
    "rater_id": (
        "Every row needs one, since without it one rater counted twice on an "
        "item cannot be caught."
    ),
}
_WHY_AN_ID_IN_ITEM_IDS = (
    "Every position needs one, since the judge's label on a baseline item is "
    "found by its id."
)
_WHY_A_SLICE = (
    "Every item needs one. Give the item a slice, or leave it out of human, "
    "judge and slices together."
)
_WHY_A_COMPARISON_ID = {
    "pair_id": (
        "Every row needs one, since pair_id is how the two orders of one "
        "pair are found."
    ),
    "option_a": (
        "Every row needs both outputs, since a judgement is a choice "
        "between the two."
    ),
    "option_b": (
        "Every row needs both outputs, since a judgement is a choice "
        "between the two."
    ),
}

# A pair counts as run in both orders when two of its rows are exact
# reverses. The design is read as both-orders when at least this share of
# pairs qualify, so a handful of stray duplicates cannot flip the analysis.
_BOTH_ORDERS_SHARE = 0.5

# Why a logistic fit returns no coefficient. Each is a different thing to go
# and fix, so each gets its own sentence rather than a shared failure.
_NOTE_ONE_OUTCOME = "the outcome never varied, so there is nothing to model"
_NOTE_NO_LENGTH_VARIATION = (
    "every pair had the same length difference, so the predictor is constant"
)
_NOTE_TOO_FEW_PAIRS = (
    "a slope and an intercept cannot both be estimated from fewer than three "
    "pairs"
)
_NOTE_SEPARATED = (
    "length difference splits the outcome perfectly, so the coefficient is unbounded"
)
_NOTE_QUASI_SEPARATED = (
    "length difference splits the outcome perfectly except for ties at the "
    "cut, so the coefficient is unbounded"
)
_NOTE_NO_CONVERGENCE = "the fit did not converge"

# A finite slope needs the two outcomes to overlap along the predictor, and
# that takes three points. Two points that differ in both are always split
# perfectly, so their split says nothing about length.
_MIN_PAIRS_TO_FIT = 3

# The searches run on the predictor in SD units, so this step tolerance
# means the same thing whatever unit the lengths came in.
_MAX_IRLS_STEPS = 200
_IRLS_TOLERANCE = 1e-10


class _Fit(NamedTuple):
    """One logistic fit as LengthBias stores it."""

    slope: float
    low: float
    high: float
    p_value: float
    note: str
    status: str
    direction: int


# --------------------------------------------------------------------------
# judge_validation
# --------------------------------------------------------------------------

def judge_validation(
    human: Sequence,
    judge: Sequence,
    slices: Optional[Sequence] = None,
    level: str = "nominal",
    confidence: float = 0.95,
    n_boot: int = 1000,
    seed: Optional[int] = None,
    item_ids: Optional[Sequence] = None,
    human_baseline: Optional[pd.DataFrame] = None,
    ties: Optional[str] = None,
) -> JudgeValidation:
    """Agreement between an LLM judge's labels and human labels.

    Parameters
    ----------
    human, judge
        Labels for the same items, aligned position by position. Items where
        either side has no label are set aside and counted, since an item the
        judge could not label is not a disagreement. Each is a list, tuple,
        1-D array, Series or other ordered iterable with one label per item,
        and an iterator is read once. A single value is refused, a string
        included, since "xyxy" would otherwise be read as four labels. Bytes,
        a bytearray and a memoryview count as one value too. A dict, a
        DataFrame, a set and an array with more than one dimension are
        refused too, since each would be read as something other than one
        label per item. A tuple inside the list is one label, and a label
        held in a 0-d array is the value it holds.

        Labels pair by position. The first label of human goes with the
        first label of judge and with the first slice label, and so on. A
        pandas index is never used to align them. It is only checked. When
        two of human, judge and slices are pandas objects whose indexes hold
        a shared label at different positions, the call is refused, since
        pairing them by position would match different items. That covers
        the same labels in a different order, and indexes that share some
        labels, such as one with an item dropped. The check runs on every
        pair. That is human with judge, human with slices, and judge with
        slices, and with a human baseline, item_ids with each of human,
        judge and slices. So a list among them does not stop it. Sort them
        the same way first, or reindex one on the other, such as
        ``judge.reindex(human.index)``. Labels are compared by value, and
        two missing labels count as the same label. Indexes that match, or
        share no label, pair by position as lists do. A pandas Index given
        as human, judge or slices holds the labels themselves, which say
        nothing about which item sits where, so it pairs by position as a
        list does.
    slices
        One label per item saying which group it belongs to. Difficulty band,
        task type, language, whatever the eval is cut by. This is the
        argument worth supplying. A judge that agrees with humans at 0.85
        overall and at 0.20 on the close calls is not a judge you can rank
        two systems with, and only the breakdown shows it. Slice labels pair
        with the items by position, as described above. Every item needs a
        slice label, and a missing one (None, NaN, pd.NA or a masked entry)
        is refused.
        Labels are compared as given, so an empty string is a slice of its
        own. Labels that mix text with other values, or booleans with
        numbers, are refused, because '1' and 1 print alike and True and 1
        are one key in Python. Cut the items into a few slices of 30 or more.
        A thinner slice is never named as the worst, only called
        provisional, and the more slices there are, the more often one is
        named by chance. ``JudgeValidation.slice_is_distinguishable`` gives
        the rule and the rates.
    level
        ``"nominal"``, ``"ordinal"`` or ``"interval"``, read exactly as
        ``rater_agreement`` reads them. A 1-5 quality rubric is ordinal, and
        calling it nominal throws away the fact that 4 and 5 are nearly the
        same judgement.
    confidence
        Nominal coverage of the bootstrap interval, default 0.95.
    n_boot
        Bootstrap resamples over items. Set 0 to skip the interval. Then
        nothing in the result will name a slice, because there is no
        sampling error to judge one against. A negative or fractional count
        is refused.
    seed
        Seeds the bootstrap. Set it in anything you publish. It takes
        None, a non-negative whole number, or a numpy SeedSequence or
        Generator. Anything else is refused, whether or not a bootstrap
        runs.
    item_ids
        The id of the item at each position of ``human`` and ``judge``. It
        goes with ``human_baseline`` and is refused without one, because it
        is how the judge's label on each baseline item is found. Each id
        appears once, and none is missing. Every item in the baseline has to
        be named here, including items the judge never graded, which go in
        with no judge label. The ids pair with the labels by position, and
        a pandas index on item_ids is only checked, as described under
        human and judge. item_ids given as a pandas Index, such as the index
        of the frame the labels came from, holds the ids as its labels, so
        its values are compared with the index of each label input that is
        a pandas Series, unless that index is the one pandas gives a Series
        built without one, a RangeIndex from 0 in steps of 1 with no name.
        That index numbers the positions and names no item, so it is not
        compared, and the ids pair by position as a list of them does. An
        unnamed integer index equal to it, such as the one sort_index
        leaves, is read the same way. Row numbers in another order, as a
        sorted or filtered frame holds, cannot be told from integer ids, so
        where they share labels with the ids the call is refused. Pass the
        ids as a list there, with list(item_ids).
    human_baseline
        A frame with ``item_id``, ``cluster_id``, ``rater_id`` and
        ``rating``, one row per human rating. Supplying it answers the
        question a headline alpha cannot, which is whether the judge agrees
        with a human as often as a second human does. The result then
        carries judge-human and human-human alpha on the same items, and an
        interval on their difference. ``cluster_id`` groups items that are
        not independent of each other, such as comparisons that share a
        prompt, and the interval resamples whole clusters. Give every item
        its own cluster when there is no such grouping. Every row needs an
        ``item_id``, a ``cluster_id`` and a ``rater_id``, whether or not it
        carries a rating. A column that mixes text ids with ids of another
        type is refused, as ``rater_agreement`` refuses one, and so is
        ``item_ids``. Rater 7 and rater '7' would be two raters, and that
        rater would agree with itself. A mix of booleans and numbers is
        refused too, within a column, within ``item_ids`` or between
        ``item_ids`` and ``item_id``, since True and 1 are equal in Python
        and would be read as one id. Every row for an item has to carry
        the same ``cluster_id``, and the frame has to have at least one row.
        A row with a missing rating is no label. Nominal labels only for
        now.
    ties
        ``"category"`` or ``"drop"``, and required with ``human_baseline``.
        ``"category"`` keeps a tie as a label of its own, and ``"drop"`` sets
        it aside as no label. The two give different alphas, which is why
        there is no default. The coding applies to every figure in the
        result, the headline included, and under ``"drop"`` a headline item
        with a tie on either side is set aside and counted apart from the
        items with no label. A tie is a label that reads "tie" once case and
        surrounding spaces are ignored, as ``bradley_terry`` reads one. A
        missing label is never a tie here, where ``bradley_terry`` would
        count it as one.

    Returns
    -------
    JudgeValidation

    Notes
    -----
    The overall agreement is Krippendorff's alpha between the two label
    series, which is the same statistic and the same scale as
    ``rater_agreement``. A judge is a rater. The interval runs narrow on
    small samples. In ``examples/small_n_agreement_coverage_study.py``, two
    categories and a population alpha of 0.61, the 95% interval held the
    population alpha in 93% of samples at 40 items and 81.5% at 20,
    counting a sample with no interval as a miss. At 20 items 9% of samples
    had no interval and the population alpha sat under the lower bound in
    5.7% of them, where 2.5% is the target. So a lower bound from fewer
    than about 40 items reads as more reassuring than the data support.

    Labels are read the way ``rater_agreement`` reads them. At the nominal
    level they are compared as given, so "1" and "01" are two labels, and 1
    and 1.0 are one. At the ordinal and interval levels they are read as
    numbers, and ``accuracy`` compares those numbers, so it counts the same
    matches alpha does. A float32 or float16 label is read as stored. A
    wider number counts as that label when storing it in the label's type
    gives the label, so a float32 0.7 and a float64 0.7 are one label at
    every level. Two float64 labels that both give one float32 label that
    way are one label too, such as 0.1 and 0.10000000149011612 beside a
    float32 0.1, and without that float32 label they are two. Each figure
    looks for it among the labels it reads, so a slice's alpha and
    accuracy look for it within the slice.

    Missing data. A missing label (None, a NaN of any float width, pd.NA, or
    a masked entry of a numpy masked array, whatever value sits under the
    mask) on either side sets the item aside, and ``n_dropped`` counts it.
    When that leaves no item, InsufficientDataError is raised, a ValueError
    that audit reports as a check it could not answer. A missing slice label is
    refused. Without a human baseline, a label that reads "tie" is a label
    like any other. With one, ``ties`` decides what a tie is, as described
    above, and a missing label is still never a tie. ``position_bias`` and
    ``bradley_terry`` differ here. They read a missing winner as a tie.

    Per-slice alpha is computed on that slice alone, so the value domain is
    the one the slice used. That is the right definition for how well the
    judge did there, and it means two slices can carry alphas that are not on
    quite the same footing when they used different label sets.

    With a human baseline, three rules set baseline items aside before
    anything is computed, and they run in this order. An item with no judge
    label goes first. An item with fewer than two human labels goes next,
    and under ``ties="drop"`` only decisive labels count toward the two.
    Last, under ``ties="drop"``, an item whose judge label is a tie goes.
    Each item is counted under the first rule it fails. Human-human is alpha
    over the human labels on the items that remain, as ``rater_agreement``
    computes it. Judge-human pairs every one of those human labels with the
    judge's label on its item. Both alphas use the same items and the same
    human labels, so the two figures differ only in what those labels are
    compared with.

    Under ``ties="drop"`` the judge's own ties decide which items it is
    scored on. A judge that ties on the hard items is scored on the easy
    ones, and the summary says so whenever that rule set anything aside.

    The interval on the difference resamples clusters. Clusters are numbered
    in order of first appearance among the rows that remain, one index
    matrix is drawn, and both alphas are computed on every draw from it, so
    the part of their sampling error they share cancels. The matrix is drawn
    a block of rows at a time, so memory stays bounded however many clusters
    there are, and the draws are the ones a single call would give. A draw where either
    alpha is undefined is left out. Those are the draws where every human
    label was the same, so leaving them out leans the interval toward the
    judge, and when fewer than 90% of draws are usable there is no interval
    and no verdict. The verdict reads the interval on the difference and
    nothing else, and it is called provisional when the clusters that remain
    number fewer than 30.
    """
    if level not in _LEVELS:
        raise ValueError(f"level must be one of {sorted(_LEVELS)}, got {level!r}")
    confidence = _check_confidence(confidence)
    n_boot = _check_n_boot(n_boot, allow_zero=True)
    _check_seed(seed)
    _check_baseline_arguments(level, item_ids, human_baseline, ties)

    # One reading of a label argument for the whole package. It refuses a
    # mapping, a frame, a set, a single value and a 2-D array, and reads an
    # iterator once.
    human_raw = _as_labels(human, "human")
    judge_raw = _as_labels(judge, "judge")
    if human_raw.shape != judge_raw.shape:
        raise ValueError(
            f"human and judge must be the same length, got "
            f"{human_raw.size} and {judge_raw.size}"
        )
    if human_raw.size == 0:
        raise ValueError("human and judge must not be empty")
    # Labels pair by position, so two Series holding the same items in
    # different orders are refused here, as compare_paired refuses them.
    _check_same_order(human, judge, "human", "judge")

    # Every check on the baseline runs here, so a bad frame is refused
    # before anything is resampled.
    if human_baseline is not None:
        baseline_rows, baseline_ids = _checked_baseline(
            human_baseline, item_ids, judge_raw.size
        )
        # item_ids names the item at each position of the labels, so it is
        # compared with each label input, as they are with each other. Given
        # as a pandas Index, it holds the ids as its labels, and a label
        # input with the default index has no ids to compare them with.
        _check_same_order(human, item_ids, "human", "item_ids", b_is_ids=True)
        _check_same_order(judge, item_ids, "judge", "item_ids", b_is_ids=True)

    if slices is None:
        slice_raw = None
    else:
        slice_raw = _as_labels(slices, "slices")
        if slice_raw.shape != human_raw.shape:
            raise ValueError(
                f"slices must be the same length as human and judge, got "
                f"{slice_raw.size} and {human_raw.size}"
            )
        # Every pair is compared, so a list beside two pandas inputs does
        # not stop the check between those two.
        _check_same_order(human, slices, "human", "slices")
        _check_same_order(judge, slices, "judge", "slices")
        if human_baseline is not None:
            _check_same_order(
                slices, item_ids, "slices", "item_ids", b_is_ids=True
            )
        _check_slice_labels(slice_raw)

    if ties is not None:
        human_raw = _one_tie_spelling(human_raw)
        judge_raw = _one_tie_spelling(judge_raw)

    keep = _present(human_raw) & _present(judge_raw)
    n_dropped = int((~keep).sum())
    # An item with no label on one side is counted above, whatever the other
    # side said, so only items with two labels can count as tied.
    tied = keep & (_ties_in(human_raw) | _ties_in(judge_raw)) & (ties == "drop")
    n_dropped_ties = int(tied.sum())
    keep = keep & ~tied
    human_kept = human_raw[keep]
    judge_kept = judge_raw[keep]
    slice_kept = None if slice_raw is None else slice_raw[keep]

    if human_kept.size == 0:
        # Valid labels with too little in them, so audit can report the
        # check as unanswered and keep the rest of the report.
        raise InsufficientDataError("no item carries a label from both sides")

    # The labels reach alpha through the long frame rater_agreement reads,
    # whose refusals name its 'rating' column. Coding each side first lets a
    # refusal name the argument the caller passed, and coding the two
    # together catches a mix that neither side holds alone.
    _codes(human_kept, level, "human", noun="label", place="label")
    _codes(judge_kept, level, "judge", noun="label", place="label")
    _, both = _codes(
        np.concatenate([human_kept, judge_kept]), level, "human and judge",
        noun="label", place="label",
    )
    # Labels both sides used, compared the way alpha compares them.
    n_shared_labels = int(
        np.intersect1d(both[:human_kept.size], both[human_kept.size:]).size
    )

    units = _Units.build(_long_frame(human_kept, judge_kept), level)
    agreement = units.alpha()
    ci_low, ci_high, drawn, usable = _bootstrap(
        units, confidence, n_boot > 0, n_boot, seed
    )

    baseline = {}
    if human_baseline is not None:
        baseline = _baseline(
            baseline_rows, baseline_ids, judge_raw, ties, confidence, n_boot,
            seed,
        )

    return JudgeValidation(
        agreement=agreement,
        ci_low=ci_low,
        ci_high=ci_high,
        accuracy=_accuracy(human_kept, judge_kept, level),
        n_items=int(human_kept.size),
        n_dropped=n_dropped,
        level=level,
        by_slice=_slice_table(
            human_kept, judge_kept, slice_kept, level, confidence, n_boot, seed
        ),
        confidence=confidence,
        n_boot=drawn,
        n_boot_usable=usable,
        n_dropped_ties=n_dropped_ties,
        ties=ties,
        identical_items=units.identical_items,
        n_shared_labels=n_shared_labels,
        text_labels=_has_text(np.concatenate([human_kept, judge_kept])),
        **baseline,
    )


def _check_baseline_arguments(level, item_ids, human_baseline, ties) -> None:
    """The baseline arguments come as a set. Each refusal names the part that
    is missing or does not belong."""
    if human_baseline is None:
        if ties is not None:
            raise ValueError(
                f"ties applies only with a human_baseline, got ties={ties!r} "
                f"and no human_baseline."
            )
        if item_ids is not None:
            raise ValueError(
                "item_ids applies only with a human_baseline, got item_ids "
                "and no human_baseline."
            )
        return

    if ties not in _TIE_CODINGS:
        raise ValueError(
            f"ties must be 'category' or 'drop' when human_baseline is given, "
            f"got {ties!r}. The two codings give different alphas, so the "
            f"choice has to be made and stated."
        )
    if level != "nominal":
        raise ValueError(
            f"human_baseline supports level='nominal' only, got "
            f"level={level!r}. Ordinal and interval baselines are not "
            f"implemented yet."
        )
    if item_ids is None:
        raise ValueError(
            "item_ids is required with a human_baseline. It names the item at "
            "each position of human and judge, which is how the judge's label "
            "on each baseline item is found."
        )


def _check_slice_labels(slices: np.ndarray) -> None:
    """Refuse slice labels that would put an item in the wrong row.

    A missing label made a slice of its own with no items in it, because a
    missing value never equals itself. Text mixed with other values is
    refused the way nominal labels are, since '1' and 1 print alike in the
    summary. Booleans mixed with numbers are refused because True and 1 are
    one key in Python and would merge without a word.
    """
    missing = np.asarray(pd.isna(slices), dtype=bool)
    if missing.any():
        first = int(np.flatnonzero(missing)[0])
        raise ValueError(_no_id(
            "slices has no label", missing, "position",
            f"position {first} counting from 0", _WHY_A_SLICE,
        ))

    first_of = {}
    for label in slices:
        first_of.setdefault(_label_kind(label), _plain_label(label))
    if "text" in first_of and len(first_of) > 1:
        other = next(v for k, v in first_of.items() if k != "text")
        raise ValueError(
            f"slices must be all text or all non-text labels, got "
            f"{first_of['text']!r} and {other!r}. Give every slice label as "
            f"text."
        )
    mixed = _bool_and_number(slices)
    if mixed is not None:
        raise ValueError(
            f"slices must not mix booleans and numbers, got "
            f"{_plain_label(mixed[0])!r} and {_plain_label(mixed[1])!r}. Give "
            f"every slice label as text."
        )


def _label_kind(label) -> str:
    """Which family a label belongs to, for the mixing check."""
    if isinstance(label, str):
        return "text"
    if isinstance(label, (bool, np.bool_)):
        return "bool"
    if isinstance(label, numbers.Number):
        return "number"
    return "other"


def _accuracy(human: np.ndarray, judge: np.ndarray, level: str) -> float:
    """The share of items where the two labels match, read the way alpha
    reads them.

    Nominal labels are compared as given. Ordinal and interval labels are
    read as numbers, so "01" and "1" are the same rating there, as they are
    to alpha, and two numbers a rounding error apart are one rating, as
    they are to alpha. At every level a float32 or float16 label and a
    wider number are one label when the wider number stored in the narrow
    type gives that label, as they are to alpha. See ``_same_scores``.
    """
    if level == "nominal":
        both = _same_scores(np.concatenate([human, judge]))
        return float(np.mean(both[:human.size] == both[human.size:]))
    _, codes = _codes(np.concatenate([human, judge]), level, "human and judge",
                      noun="label", place="label")
    return float(np.mean(codes[:human.size] == codes[human.size:]))


def _ties_in(labels: np.ndarray) -> np.ndarray:
    """True where a label is a tie, read the way bradley_terry reads one.

    A missing label is never a tie here, and that is where the two differ.
    In bradley_terry a comparison with no winner is a tie, because that is
    what the empty cell records. Here a missing label means nobody gave one.
    """
    series = pd.Series(labels, dtype=object)
    return (_is_tie(series) & series.notna()).to_numpy()


def _one_tie_spelling(labels: np.ndarray) -> np.ndarray:
    """Every tie spelled "tie", so "Tie" and " tie " count as the same
    label."""
    out = labels.copy()
    out[_ties_in(labels)] = _TIE
    return out


def _checked_baseline(frame, item_ids, n_positions):
    """Every check on the baseline and item_ids, before anything is
    resampled.

    Returns the four baseline columns and item_ids as an index, for
    _baseline. ``n_positions`` is the length of human and judge.
    """
    data = _clean_baseline(frame)
    ids = pd.Index(_as_labels(item_ids, "item_ids"))
    if ids.size != n_positions:
        raise ValueError(
            f"item_ids must be the same length as human and judge, got "
            f"{ids.size} and {n_positions}"
        )
    # Before the repeat check, which would call two missing ids one id
    # named twice.
    missing = ids.isna()
    if missing.any():
        first = int(np.flatnonzero(missing)[0])
        raise ValueError(_no_id(
            "item_ids has no id", missing, "position",
            f"position {first} counting from 0", _WHY_AN_ID_IN_ITEM_IDS,
        ))
    _refuse_mixed_ids(ids.to_numpy(), "item_ids", "the ids")
    # Each side can hold one kind and still find the other side's items.
    _refuse_true_beside_one(
        np.concatenate([
            ids.to_numpy(dtype=object), data["item_id"].to_numpy(dtype=object),
        ]),
        "item_ids and human_baseline item_id", "both", "id",
    )
    repeated = ids.duplicated()
    if repeated.any():
        raise ValueError(
            f"item_ids must name each item once, got "
            f"{_plain_label(ids[repeated].tolist()[0])!r} more than once. The "
            f"judge's label on a baseline item is found by its id."
        )

    position = ids.get_indexer(data["item_id"])
    if (position < 0).any():
        unnamed = _plain_label(data["item_id"][position < 0].tolist()[0])
        raise ValueError(
            f"human_baseline names item {unnamed!r}, and item_ids does not. "
            f"The usual cause is ids of different types, such as 5 in one "
            f"and '5' in the other. An item the judge never graded still goes "
            f"in item_ids, with no judge label."
        )

    rated = data[data["rating"].notna()]
    repeat = rated.duplicated(subset=["item_id", "rater_id"])
    if repeat.any():
        first = rated[repeat].iloc[0]
        raise ValueError(
            f"human_baseline has duplicate rater/item pairs, starting with "
            f"item {_plain_label(first['item_id'])!r} rated twice by "
            f"{_plain_label(first['rater_id'])!r}. Two rows for one rater on "
            f"one item count that rater twice. Keep one row per rater and "
            f"item."
        )
    return data, ids


def _no_id(opening, missing, noun, where, why) -> str:
    """The refusal for missing ids. It says how many are missing, out of how
    many, and where the first one is."""
    k, n = int(missing.sum()), missing.size
    first = "at" if k == 1 else "the first at"
    return f"{opening} in {k} of {n} {_plural(noun, n)}, {first} {where}. {why}"


def _baseline(data, ids, judge, ties, confidence, n_boot, seed) -> dict:
    """Judge-human and human-human alpha on the same items, and an interval
    on their difference that resamples clusters.

    Returns the baseline fields of JudgeValidation. ``data`` and ``ids``
    come from _checked_baseline. ``judge`` is the judge's labels by
    position, with ties already spelled one way.
    """
    position = ids.get_indexer(data["item_id"])
    # Read as the judge's labels are read, as stored and each in its own
    # type, so alpha can tell that a float32 0.7 here is the judge's 0.7.
    rating = pd.Series(_typed_column(data["rating"]), index=data.index,
                       dtype=object)
    present = rating.notna().to_numpy()
    tie = _ties_in(rating.to_numpy())
    rating = rating.where(~tie, _TIE)

    # The three rules, by item and in order. Each item counts under the
    # first one it fails, so each later rule only sees what the earlier
    # ones kept.
    item_codes, items = pd.factorize(data["item_id"], sort=False)
    item_judge = judge[ids.get_indexer(items)]
    labelled = present & ~(tie & (ties == "drop"))
    n_labels = np.bincount(item_codes, weights=labelled, minlength=len(items))

    no_judge_label = ~_present(item_judge)
    too_few_humans = ~no_judge_label & (n_labels < 2)
    judge_tie = (
        ~no_judge_label & ~too_few_humans & _ties_in(item_judge)
        & (ties == "drop")
    )
    kept_item = ~(no_judge_label | too_few_humans | judge_tie)

    rows = labelled & kept_item[item_codes]
    kept = pd.DataFrame({
        "item_id": data["item_id"][rows].to_numpy(),
        "rater_id": data["rater_id"][rows].to_numpy(),
        "rating": rating[rows].to_numpy(),
    })
    judge_on_row = judge[position[rows]]

    human_human = _Units.build(kept, "nominal")
    judge_human = _Units.build(
        _long_frame(kept["rating"].to_numpy(), judge_on_row), "nominal"
    )
    difference = judge_human.alpha() - human_human.alpha()

    # An item moves with its cluster. Every row of an item carries the same
    # one, which _clean_baseline checked, so its first row that remains says
    # which.
    kept_codes, kept_items = pd.factorize(kept["item_id"], sort=False)
    cluster_codes, clusters = pd.factorize(
        data["cluster_id"][rows].to_numpy(), sort=False
    )
    item_cluster = cluster_codes[np.unique(kept_codes, return_index=True)[1]]
    n_clusters = len(clusters)

    ci_low = ci_high = float("nan")
    usable = 0
    if n_boot > 0 and n_clusters >= 2:
        ci_low, ci_high, usable = _baseline_interval(
            judge_human,
            item_cluster[kept_codes[judge_human.item_ids.astype(int)]],
            human_human,
            item_cluster[kept_items.get_indexer(human_human.item_ids)],
            n_clusters, confidence, n_boot, seed,
        )

    return {
        "baseline_judge_human": judge_human.alpha(),
        "baseline_human_human": human_human.alpha(),
        "baseline_difference": difference,
        "baseline_ci_low": ci_low,
        "baseline_ci_high": ci_high,
        "baseline_n_items": len(kept_items),
        "baseline_n_clusters": n_clusters,
        "baseline_n_no_judge_label": int(no_judge_label.sum()),
        "baseline_n_too_few_humans": int(too_few_humans.sum()),
        "baseline_n_judge_ties": int(judge_tie.sum()),
        "baseline_n_boot_usable": usable,
    }


def _clean_baseline(frame) -> pd.DataFrame:
    """Validate and copy the four baseline columns.

    Every check here is a data-entry mistake. The first three are worded the
    way bradley_terry words the same three.
    """
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("human_baseline must be a pandas DataFrame")

    missing = [c for c in _BASELINE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(
            f"human_baseline is missing required column(s): "
            f"{', '.join(missing)}. Expected {', '.join(_BASELINE_COLUMNS)}, "
            f"where cluster_id groups items that are not independent of each "
            f"other."
        )
    _check_unique_columns(frame, _BASELINE_COLUMNS, "human_baseline")

    data = frame.loc[:, list(_BASELINE_COLUMNS)].copy()
    if data.empty:
        raise ValueError("human_baseline must not be empty")
    # A rating held in a 0-d array is read as the value it holds, as
    # rater_agreement reads one, and a float32 rating keeps its type.
    data["rating"] = _rating_column(_without_0d_arrays(data["rating"]))

    # groupby skips a missing id and factorize codes it -1, so past here one
    # would be let through without a word or crash np.bincount. Every row is
    # checked, rated or not, and the message gives the frame's own index
    # label, which is what the caller sees when they print it.
    for column in ("item_id", "cluster_id", "rater_id"):
        missing = data[column].isna().to_numpy()
        if missing.any():
            label = _plain_label(data.index[missing].tolist()[0])
            raise ValueError(_no_id(
                f"human_baseline has no {column}", missing, "row",
                f"index {label!r}", _WHY_AN_ID[column],
            ))
    # Rater 7 entered as 7 in one file and '7' in another is two raters to
    # every check here, and that rater then agrees with itself.
    for column in ("item_id", "cluster_id", "rater_id"):
        _refuse_mixed_ids(data[column].to_numpy(), f"human_baseline {column}")

    # The interval moves an item with its cluster, and an item in two
    # clusters has no one cluster to move with.
    clusters = data.groupby("item_id", sort=False)["cluster_id"].nunique()
    split = clusters.index[clusters.to_numpy() > 1]
    if len(split):
        raise ValueError(
            f"human_baseline puts item {_plain_label(split.tolist()[0])!r} in "
            f"more than one cluster. The interval resamples whole clusters, so "
            f"every row for an item needs the same cluster_id."
        )
    return data.reset_index(drop=True)


def _baseline_interval(judge_human, judge_cluster, human_human, human_cluster,
                       n_clusters, confidence, n_boot, seed):
    """Percentile interval on judge-human minus human-human, over resampled
    clusters.

    One index matrix, and both alphas on every draw from it. It is drawn in
    blocks, so the arrays stay inside _BLOCK_BUDGET however many clusters
    there are. A draw where either alpha is undefined is left out.
    Human-human is undefined exactly when every human label in a draw is the
    same, and judge-human can only be undefined then too, so the draws left
    out all lean the same way. Past the usable share the interval is refused
    rather than reported.
    """
    judge_sums = _cluster_sums(judge_human, judge_cluster, n_clusters)
    human_sums = _cluster_sums(human_human, human_cluster, n_clusters)

    # A draw costs about four floats for each cluster, as in agreement's
    # _multiplicities, and a few rows of values for each of the two alphas.
    per_draw = 4 * (
        n_clusters + judge_human.counts.shape[1] + human_human.counts.shape[1]
    )
    block = max(1, _BLOCK_BUDGET // per_draw)

    # The generator fills a matrix row by row, so drawing it in blocks gives
    # the rows one call would.
    rng = np.random.default_rng(seed)
    judge_alphas, human_alphas = np.empty(n_boot), np.empty(n_boot)
    for start in range(0, n_boot, block):
        size = min(block, n_boot - start)
        idx = rng.integers(0, n_clusters, size=(size, n_clusters))
        times = _multiplicities(idx, n_clusters)
        judge_alphas[start:start + size] = _alphas_per_draw(
            judge_human, judge_sums, times
        )
        human_alphas[start:start + size] = _alphas_per_draw(
            human_human, human_sums, times
        )
    usable = np.isfinite(judge_alphas) & np.isfinite(human_alphas)
    n_usable = int(usable.sum())
    if n_usable < _MIN_USABLE_SHARE * n_boot:
        return float("nan"), float("nan"), n_usable

    tail = (1 - confidence) / 2
    low, high = np.percentile(
        (judge_alphas - human_alphas)[usable], [100 * tail, 100 * (1 - tail)]
    )
    return float(low), float(high), n_usable


def _cluster_sums(units, cluster_of_unit, n_clusters):
    """Each cluster's summed disagreement and summed value counts."""
    observed = np.bincount(
        cluster_of_unit, weights=units.numerators(), minlength=n_clusters
    )
    counts = np.zeros((n_clusters, units.counts.shape[1]))
    np.add.at(counts, cluster_of_unit, units.counts)
    return observed, counts


def _alphas_per_draw(units, cluster_sums, times) -> np.ndarray:
    """Nominal alpha on every draw, from the sums within each cluster.

    Alpha reads a set of units only through their summed disagreement and
    their summed value counts, and both add over units. So each draw is its
    cluster multiplicities times the per-cluster sums, one matrix product
    for all of them.
    """
    observed, counts = cluster_sums
    marginals = times @ counts
    totals = marginals.sum(axis=1)
    expected = _expected_batch(units, marginals, totals)
    with np.errstate(divide="ignore", invalid="ignore"):
        alphas = 1.0 - (totals - 1) * (times @ observed) / expected
    return np.where(expected > 0, alphas, np.nan)


def _present(labels: np.ndarray) -> np.ndarray:
    """True where a label is there, False where it is missing.

    pd.isna reads None, pd.NA, pd.NaT and a NaN of any float width as
    missing. A check for Python floats alone took a float32 or float16 NaN
    from numpy for a label.
    """
    return ~np.asarray(pd.isna(labels), dtype=bool)


def _long_frame(human: np.ndarray, judge: np.ndarray) -> pd.DataFrame:
    """The two label series as the long ratings frame agreement.py expects.

    Item ids are positions, so the same item is the same row in both series
    and every item ends up with exactly two ratings.
    """
    n = human.size
    positions = np.arange(n)
    return pd.DataFrame({
        "item_id": np.concatenate([positions, positions]),
        "rater_id": np.array(["human"] * n + ["judge"] * n, dtype=object),
        "rating": np.concatenate([human, judge]),
    })


def _slice_table(human, judge, slices, level, confidence, n_boot, seed):
    """Agreement and accuracy within each slice, worst first, with intervals.

    Sorted ascending because the reader looks at the top row, and undefined
    slices sorted last because a slice where both sides used one label is not
    a failure and must not be presented as the worst one in the eval.

    Each slice gets its own bootstrap interval, and the naming rule needs it.
    A slice is a fraction of the data, so its sampling error is wider than
    the one on the overall figure, often several times wider. Comparing a
    slice's point estimate to the overall interval ignores that and names a
    slice on data that is nothing but noise. Cut three hundred homogeneous
    items into five slices of sixty and the lowest one lands below the
    overall lower bound most of the time.

    A slice whose items all carry the same two labels has no interval because
    its alpha cannot move. The note _NOTE_SLICE_IDENTICAL marks it, and the
    naming rule reads that note to tell it from a slice whose resamples were
    mostly undefined.
    """
    columns = ["slice", "n_items", "agreement", "ci_low", "ci_high",
               "accuracy", "note"]
    if slices is None:
        return pd.DataFrame(columns=columns)

    rng = np.random.default_rng(seed)
    rows = []
    # Codes rather than slices == name, which numpy reads as an elementwise
    # comparison with each part of a tuple label.
    slice_codes, names = pd.factorize(slices, sort=False)
    for code, name in enumerate(names):
        mask = slice_codes == code
        h, j = human[mask], judge[mask]
        units = _Units.build(_long_frame(h, j), level)

        if units.n_units < 2:
            # The item count is checked before the variance, unlike the
            # dropout table in agreement.py. There, a rater whose removal
            # leaves everyone agreeing is the finding. Here one item is too
            # small to measure whatever else happens to be true of it.
            note = _NOTE_SLICE_ONE_ITEM
        elif units.is_degenerate:
            note = _NOTE_SLICE_NO_VARIANCE
        elif units.identical_items:
            # Alpha exists and _bootstrap draws nothing, so the bounds are
            # NaN. The note says why, since NaN bounds alone could be any
            # refusal.
            note = _NOTE_SLICE_IDENTICAL
        else:
            note = ""

        lo, hi, _, _ = _bootstrap(
            units, confidence, n_boot > 0, n_boot,
            int(rng.integers(2 ** 32)) if n_boot > 0 else None,
        )

        rows.append({
            "slice": name,
            "n_items": int(h.size),
            "agreement": units.alpha(),
            "ci_low": lo,
            "ci_high": hi,
            "accuracy": _accuracy(h, j, level),
            "note": note,
        })

    table = pd.DataFrame(rows, columns=columns)
    return (
        table.sort_values(
            "agreement", ascending=True, na_position="last", kind="mergesort"
        )
        .reset_index(drop=True)
    )


# --------------------------------------------------------------------------
# position_bias
# --------------------------------------------------------------------------

def position_bias(
    comparisons: pd.DataFrame,
    seed: Optional[int] = None,
    confidence: float = 0.95,
) -> PositionBias:
    """Does the judge favour whichever output it sees first?

    Parameters
    ----------
    comparisons
        A frame with ``pair_id``, ``option_a``, ``option_b`` and ``winner``.
        One row per judgement. ``pair_id`` stands for one pair of outputs.
        With three systems on one prompt there are three pairs, so each
        needs an id of its own, such as the prompt id joined to the two
        system names. ``option_a`` is the output that was shown
        first and ``option_b`` the one shown second, so the two columns carry
        the presentation order rather than a fixed system label. ``winner``
        names the output the judge picked, so it has to match one of the two.
        Leave it missing to record a tie.
    seed
        Has no effect. Every figure here is exact, so nothing is resampled
        and nothing is random. The argument is kept so that calls written
        for earlier versions still run, and any valid seed gives the same
        result. It is checked the way every other function checks a seed.
        It must be None, a non-negative whole number or a numpy seed
        object, so a negative, float, bool or list seed is refused.
    confidence
        Level of both intervals, default 0.95. The rate tested against a
        half gets the Clopper-Pearson interval, which inverts the exact
        binomial test whose p-value is printed beside it, so the two cannot
        disagree about a half at 1 - ``confidence``. The consistency rate
        has no test beside it and gets a Wilson interval, which beats the
        bootstrap near the boundaries, where consistency rates live.

    Returns
    -------
    PositionBias

    Notes
    -----
    Missing data. A row with no ``pair_id``, ``option_a`` or ``option_b``
    (None, NaN or pd.NA) is refused, since it cannot be placed in a pair.
    An empty string is an id like any other. A missing ``winner`` is a tie,
    as it is in ``bradley_terry``, and ties are counted and left out of the
    rates. The word "tie" as a winner is refused, because it names neither
    output. ``judge_validation`` reads the word "tie" as a tie when it has a
    human baseline, and never reads a missing label as one.

    Ids. A ``pair_id`` whose rows hold two or more different pairs of
    outputs is refused by name. Its rows would be read as repeats of one
    pair, so most of the judgements would go unused. A ``pair_id`` column
    that mixes strings with other types is refused, since 7 in one file and
    "7" in another would be two pairs. So is a mix across ``option_a`` and
    ``option_b``, which are read together. A mix of booleans and numbers is
    refused too, in ``pair_id`` and across the options and ``winner``, since
    True and 1 are equal in Python and would be read as one.

    Repeats. Judging one pair again does not give a second independent
    judgement, so each pair counts once. In the randomised design that is
    the first judgement on which the judge picked a side. The pair's ties
    are set aside before that, as they are in the both-orders design, so a
    pair is a tie only when every judgement of it is one. The decisive
    judgements left over are counted in ``n_repeats``, and the summary gives
    the count. Counting them would raise the false alarm rate. On 12 pairs
    and a judge with no position effect, counting each judgement eight times
    reported an effect in 151 of 400 simulated frames, 38%. Counting each
    pair once reported one in 21 of the same 400, where the binomial
    distribution gives 3.9%.

    The design is read off the data rather than asked for. A pair counts as
    run in both orders when two of its rows are exact reverses of each other,
    and the whole frame is analysed as a both-orders study when at least half
    the pairs qualify. Otherwise it is analysed as a randomised study.

    A mixed frame is analysed entirely under whichever branch wins that
    threshold, not split between the two. Rows the winning branch cannot use
    are set aside rather than analysed the other way, so a both-orders frame
    with a tail of singly judged pairs reports the consistency rate on the
    pairs that have both orderings and says how many pairs that was. Mixing
    the two rates into one number would average quantities with different
    denominators and different meanings.

    In the both-orders design each pair is scored on its first two decisive
    judgements that are reverses of each other. A pair's ties are set aside
    before that couple is looked for, so a pair judged more than once in an
    order is scored on a later couple when an earlier one held a tie. The
    pair's other decisive judgements are repeats, left out and counted. A
    pair judged once in each order is scored on those two judgements, or not
    at all when either is a tie.

    The randomised branch cannot tell whether the order really was
    randomised. If the same system sat in position A every time, a position-A
    win rate above a half is exactly what a better system produces, and the
    summary says so.

    Some frames leave nothing to score. In the randomised design that is a
    frame where every judgement is a tie. In the both-orders design it is a
    frame where, in every pair run both ways, the judge called a tie every
    time in at least one of the two orders. The rates, intervals and p-value
    are then NaN, and the summary says there is no rate to report. It gives
    no verdict and does not count the ties.
    """
    confidence = _check_confidence(confidence)
    _check_seed(seed)
    data = _clean_comparisons(comparisons)
    design, n_both_orders = _detect_design(data)

    if design == "both_orders":
        return _both_orders_result(data, n_both_orders, confidence)
    return _randomised_result(data, n_both_orders, confidence)


def _clean_comparisons(comparisons: pd.DataFrame) -> pd.DataFrame:
    """Validate and copy. Every check here is a data-entry mistake."""
    if not isinstance(comparisons, pd.DataFrame):
        raise ValueError("comparisons must be a pandas DataFrame")

    missing = [c for c in _COMPARISON_COLUMNS if c not in comparisons.columns]
    if missing:
        raise ValueError(
            f"comparisons is missing required column(s): {', '.join(missing)}. "
            f"Expected {', '.join(_COMPARISON_COLUMNS)}, where option_a is the "
            f"output shown first and winner names the one the judge picked."
        )
    _check_unique_columns(comparisons, _COMPARISON_COLUMNS, "comparisons")

    # Categorical and nullable columns are read as plain values, the way
    # bradley_terry reads them, so a categorical frame does not refuse its
    # own comparisons.
    data = _plain_columns(comparisons.loc[:, list(_COMPARISON_COLUMNS)])
    if data.empty:
        raise ValueError("comparisons must not be empty")

    # groupby drops a missing pair_id, so the row was counted as a
    # judgement and left out of every pair. Refused here, before any of it.
    for column, why in _WHY_A_COMPARISON_ID.items():
        missing = data[column].isna().to_numpy()
        if missing.any():
            label = _plain_label(data.index[missing].tolist()[0])
            raise ValueError(_no_id(
                f"comparisons has no {column}", missing, "row",
                f"index {label!r}", why,
            ))

    _refuse_mixed_ids(data["pair_id"].to_numpy(), "pair_id", "the column")
    options = pd.concat([
        data[column].astype(object) for column in ("option_a", "option_b")
    ])
    _refuse_mixed_ids(
        options.to_numpy(), "option_a and option_b",
        "both columns and the winner column", noun="output",
    )
    # The winner names one of the two, so True would find the output 1.
    winners = data["winner"].astype(object)
    _refuse_true_beside_one(
        pd.concat([options, winners[winners.notna()]]).to_numpy(),
        "option_a, option_b and winner", "the three columns", "output",
    )

    same = data["option_a"] == data["option_b"]
    if same.any():
        first = data[same].iloc[0]
        raise ValueError(
            f"comparisons pits an output against itself on pair "
            f"{_quoted(first['pair_id'])}, where both sides are the "
            f"same output. There is no position to measure on a pair like "
            f"that."
        )
    _check_one_pair_per_id(data, options)

    decided = data["winner"].notna()
    valid = (data["winner"] == data["option_a"]) | (
        data["winner"] == data["option_b"]
    )
    bad = decided & ~valid
    if bad.any():
        first = data[bad].iloc[0]
        # The options can be whole answers, so each is quoted cut short. A
        # winner that is a near copy of one is shown where the two differ.
        # A cut that ends the sentence ends it with its own dots.
        winner, option_a, option_b = _quoted_apart(
            [first["winner"], first["option_a"], first["option_b"]]
        )
        raise ValueError(
            f"comparisons has a winner that was not on offer: pair "
            f"{_quoted(first['pair_id'])} names {winner}, which is "
            f"neither {option_a} nor {_closed(option_b)} Leave winner empty "
            f"to record a tie."
        )
    return data


def _check_one_pair_per_id(data: pd.DataFrame, options: pd.Series) -> None:
    """Refuse a pair_id that stands for two or more pairs of outputs.

    A prompt id over three pairings used to be read as one pair judged six
    times, so most of the judgements went unused and the summary could say
    the judge never flipped. ``options`` is option_a followed by option_b.
    The order the two were shown in does not make a different pair.
    """
    codes = pd.factorize(options)[0].reshape(2, -1)
    ids, names = pd.factorize(data["pair_id"])
    outputs = np.sort(codes, axis=0)
    first_row = np.unique(ids, return_index=True)[1]
    other = (outputs != outputs[:, first_row[ids]]).any(axis=0)
    if not other.any():
        return
    n_bad = int(np.unique(ids[other]).size)
    row = int(np.flatnonzero(other)[0])
    # The options can be whole answers, so each is quoted cut short, and
    # two that read the same once cut are shown where they differ.
    shown = _quoted_apart([
        data[column].iloc[i]
        for i in (int(first_row[ids[row]]), row)
        for column in ("option_a", "option_b")
    ])
    pairs = [f"{shown[0]} against {shown[1]}", f"{shown[2]} against {shown[3]}"]
    raise ValueError(
        f"pair_id must stand for one pair of outputs, and {n_bad} of "
        f"{len(names)} {_plural('id', len(names))} "
        f"{'covers' if n_bad == 1 else 'cover'} more than one. Pair "
        f"{_quoted(data['pair_id'].iloc[row])} holds {pairs[0]} and "
        f"{_closed(pairs[1])} Rows that share a pair_id are read as repeats "
        f"of one pair. Give each pairing its own id, such as the prompt id "
        f"joined to the two option names."
    )


def _detect_design(data: pd.DataFrame):
    """Which study this is, and how many pairs were run both ways.

    Returns the design name and the count, because the count belongs in the
    summary either way. Under the randomised branch it says how many stray
    reversals were ignored, and under the both-orders branch it says how much
    of the frame the rate rests on.
    """
    n_both = 0
    for _, rows in data.groupby("pair_id", sort=False):
        if _has_both_orders(rows):
            n_both += 1

    n_pairs = int(data["pair_id"].nunique())
    if n_both and n_both >= _BOTH_ORDERS_SHARE * n_pairs:
        return "both_orders", n_both
    return "randomised", n_both


def _has_both_orders(rows: pd.DataFrame) -> bool:
    """True when two of these rows are exact reverses of each other.

    The same pair judged twice with the same output in front is a repeat
    measurement and says nothing about position, so it does not count.
    """
    seen = set()
    for a, b in zip(rows["option_a"], rows["option_b"]):
        if (b, a) in seen:
            return True
        seen.add((a, b))
    return False


def _reversed_couple(rows: pd.DataFrame):
    """The first two rows of a pair that are reverses, or None.

    The search stops at the first row whose reverse has already appeared and
    pairs it with the earliest row of that reverse, so later rows are not
    used. The both-orders branch passes only the decisive rows.
    """
    seen = {}
    for position, (a, b) in enumerate(zip(rows["option_a"], rows["option_b"])):
        if (b, a) in seen:
            return rows.iloc[[seen[(b, a)], position]]
        seen.setdefault((a, b), position)
    return None


def _pair_is_consistent(rows: pd.DataFrame) -> bool:
    """True when the judge named the same output under both orderings.

    The same output, not the same position. On a pair the judge flipped, the
    two are opposite answers, and counting positions here would score a judge
    that always grabs whatever is in front of it as perfectly consistent.
    """
    return bool(rows["winner"].nunique() == 1)


def _randomised_result(
    data: pd.DataFrame, n_both_orders: int, confidence: float
) -> PositionBias:
    """The position-A win rate over one judgement from each pair.

    Repeats of one pair are not independent, so only the first decisive
    judgement of a pair counts. Ties are set aside before that, as the
    both-orders branch does, so a tie cannot hide a later decisive one.
    """
    decisive = data[data["winner"].notna()]
    decided = decisive.drop_duplicates("pair_id")
    n_decisive = int(len(decided))
    n_repeats = int(len(decisive) - n_decisive)
    n_a_wins = int((decided["winner"] == decided["option_a"]).sum())
    rate, lo, hi, p = _proportion(n_a_wins, n_decisive, confidence)

    return PositionBias(
        design="randomised",
        estimate=rate,
        ci_low=lo,
        ci_high=hi,
        p_value=p,
        position_a_rate=rate,
        n_a_wins=n_a_wins,
        n_decisive=n_decisive,
        consistency_rate=float("nan"),
        n_pairs=int(data["pair_id"].nunique()),
        n_pairs_scored=n_decisive,
        n_judgements=int(len(data) - n_repeats),
        n_both_orders=n_both_orders,
        n_ties=int(len(data) - len(decisive)),
        confidence=confidence,
        position_a_ci_low=lo,
        position_a_ci_high=hi,
        n_repeats=n_repeats,
    )


def _both_orders_result(
    data: pd.DataFrame, n_both_orders: int, confidence: float
) -> PositionBias:
    """Consistency over the pairs run both ways, and where the flips went.

    A flip has a direction. If the judge picked whatever was in front of it
    in both presentations, that is position. If the flips split evenly across
    the two positions, the judge is unsteady and that is a different fault.

    Each pair is scored on its first two decisive judgements that are
    reverses. Its ties are set aside before that couple is looked for, so a
    pair judged more than once in an order is not dropped for a tie in its
    first couple when a later couple has none. A pair judged once in each
    order is scored on those two judgements, or not at all if either is a
    tie.
    """
    n_consistent = 0
    n_scored = 0
    n_flipped = 0
    n_first = 0
    n_repeats = 0

    for _, rows in data.groupby("pair_id", sort=False):
        # Ties go before the couple is formed, so a tied early couple cannot
        # hide a decisive later one.
        decisive = rows[rows["winner"].notna()]
        couple = _reversed_couple(decisive)
        if couple is None:
            continue

        n_scored += 1
        n_repeats += len(decisive) - len(couple)
        if _pair_is_consistent(couple):
            n_consistent += 1
            continue

        n_flipped += 1
        # `all` and `any` return the same thing here, and no test can tell
        # them apart, so leave this as it is rather than reaching for the
        # shorter one. The couple is two reversed presentations of one pair
        # and the branch only runs when the winners differ, which leaves two
        # cases. The judge named the first-shown output both times, and both
        # rows have winner == option_a. Or it named the second-shown output
        # both times, and neither does. There is no couple where the rows
        # disagree, so the two functions cannot diverge on reachable input.
        # `all` is kept because it states the intent, which is that the
        # position has to hold across both presentations.
        if bool((couple["winner"] == couple["option_a"]).all()):
            n_first += 1

    consistency, c_lo, c_hi = _consistency(n_consistent, n_scored, confidence)
    rate, rate_lo, rate_hi, p = _proportion(n_first, n_flipped, confidence)

    return PositionBias(
        design="both_orders",
        estimate=consistency,
        ci_low=c_lo,
        ci_high=c_hi,
        p_value=p,
        position_a_rate=rate,
        n_a_wins=n_first,
        n_decisive=n_flipped,
        consistency_rate=consistency,
        n_pairs=int(data["pair_id"].nunique()),
        n_pairs_scored=n_scored,
        n_judgements=int(len(data) - n_repeats),
        n_both_orders=n_both_orders,
        n_ties=int(data["winner"].isna().sum()),
        confidence=confidence,
        position_a_ci_low=rate_lo,
        position_a_ci_high=rate_hi,
        n_repeats=n_repeats,
    )


def _proportion(k: int, n: int, confidence: float):
    """Rate, Clopper-Pearson interval, and the exact binomial p-value
    against a half.

    The interval inverts that test, so it excludes a half exactly when the
    p-value is below 1 - ``confidence``. Wilson is shorter and sits on the
    permissive side of the test near the line, so a Wilson verdict could
    contradict the p-value printed beside it.
    """
    if n == 0:
        nan = float("nan")
        return nan, nan, nan, nan
    lo, hi = _exact_interval(k, n, confidence)
    p = float(_stats.binomtest(k, n, 0.5).pvalue)
    return k / n, lo, hi, p


def _exact_interval(k: int, n: int, confidence: float):
    """Clopper-Pearson interval on k of n, from beta quantiles.

    Each bound is the rate at which the exact binomial test would just
    reject on its own side, so each side gets half the leftover probability.
    """
    tail = (1 - confidence) / 2
    lo = 0.0 if k == 0 else float(_stats.beta.ppf(tail, k, n - k + 1))
    hi = 1.0 if k == n else float(_stats.beta.isf(tail, k + 1, n - k))
    return lo, hi


def _consistency(k: int, n: int, confidence: float):
    """Rate and Wilson interval for the consistency rate.

    Nothing is tested against the consistency rate, so no p-value sits
    beside it, and Wilson, which beats the bootstrap near one, stays.
    """
    if n == 0:
        nan = float("nan")
        return nan, nan, nan
    lo, hi = _wilson(k, n, confidence)
    return k / n, lo, hi


# --------------------------------------------------------------------------
# length_bias
# --------------------------------------------------------------------------

def length_bias(
    preferences: Sequence,
    lengths,
    human_preferences: Optional[Sequence] = None,
    confidence: float = 0.95,
) -> LengthBias:
    """Does the judge go for the longer answer?

    Parameters
    ----------
    preferences
        Which option the judge picked, one per pair. Either 0 and 1, True
        and False, or the strings ``"A"`` and ``"B"``, where 1, True and
        ``"A"`` mean the first option. The letters are read in either case
        and with spaces around them ignored, so ``"a"`` and ``" A"`` are
        ``"A"``. Booleans can be Python, numpy or pandas nullable ones. It
        is read as one pick per pair, the way ``judge_validation`` reads
        labels, so a string, a dict, a set and a 2-D array are refused.
    lengths
        An (n, 2) array or two-column frame of the two options' lengths in
        characters. The summary reads them as characters and reports the
        effect over one standard deviation of the observed differences. The
        fits read only the differences, so lengths in another unit, such as
        tokens, give the right coefficients and intervals, and the summary
        still calls the unit characters. Every length has to be a finite
        number of zero or more. A length given as a string is refused,
        '11111' included, since strings are never read as lengths. That
        holds for numpy strings and for a string column of a frame too. A
        length given as bytes is refused, b'11111' included, since bytes are
        never read as numbers. So is a numpy void that holds bytes, such as
        np.void(b'11111'). A memoryview of numbers is refused, and so are an
        array.array and a ctypes value. Python reads each of them through
        its raw bytes, so a memoryview of the int32 875770417 would read as
        1234. Pass each length as a plain number.
    human_preferences
        The humans' choices on the same pairs, same encoding. Supplying these
        adds the second model, which is the sharper of the two.
    confidence
        Level of both intervals, default 0.95. Each is the profile
        likelihood interval on the slope, which is the likelihood ratio test
        inverted. So it leaves out zero exactly when the p-value printed
        beside it is below 1 - ``confidence``.

    Returns
    -------
    LengthBias

    Notes
    -----
    Missing data. A missing pick (None, NaN, pd.NA or a masked entry of a
    numpy masked array) in ``preferences`` or ``human_preferences`` is
    refused. So is a length that is missing, infinite or negative. A
    missing length is None, NaN or pd.NA, or a masked entry of a numpy
    masked array. The mask is read when the masked array is the whole of
    ``lengths``, one row in a list, a tuple, a deque or another sequence of
    rows, or one cell, such as ``np.ma.masked``. The refusal names the
    first bad row. Drop those pairs from every argument before calling
    this. A numpy record among the lengths, masked or not, is refused as
    not a number.

    The three inputs pair by position. Row i of ``lengths`` and entry i of
    ``human_preferences`` belong to the pair at position i of
    ``preferences``. A pandas index is never used to align them. It is only
    checked. When two of preferences, lengths and human_preferences are
    pandas objects whose indexes hold a shared label at different
    positions, the call is refused, since pairing them by position would
    match different pairs. The check runs on every pair. That is
    preferences with lengths, preferences with human_preferences, and
    lengths with human_preferences, so a list among the three does not stop
    it. Sort them the same way first, or reindex one on the other, such as
    ``lengths.reindex(preferences.index)``. Labels are compared by value,
    and two missing labels count as the same label. Indexes that match, or
    share no label, pair by position as lists and arrays do.

    Two fits on the same length difference, and they answer different
    questions.

    The first regresses judge preference on the signed length difference. A
    positive coefficient says the judge picks the longer answer. That is not
    bias on its own. Longer answers may be better, and on most corpora they
    somewhat are.

    The second regresses judge-human disagreement on the same difference,
    oriented by what the humans picked, so the predictor is the length they
    passed over minus the length they chose. A positive coefficient says the
    judge breaks with the humans on the pairs where the humans went short,
    which is what a length-biased judge does.

    Holding the human verdict fixed removes the part of the length-quality
    link the human labels capture. It does not remove the rest. A binary
    label is a coarse measure of quality and the length difference still
    carries quality information the label missed, so on a corpus where length
    tracks quality closely the second coefficient stays positive for a judge
    with no length preference at all. It is smaller than the first, it is the
    better of the two numbers, and it is not a clean separation. The summary
    says so rather than selling it as one.

    Orienting the second model by the judge's own choice looks equivalent and
    is not. Every disagreement is by definition a pair where the judge took
    what the humans rejected, so the predictor becomes a consequence of the
    outcome and the coefficient comes out negative whether or not the judge
    is biased.

    Either fit can end without a finite slope, and the result says which
    way it ended. Fewer than three pairs cannot carry a slope and an
    intercept. An outcome or a predictor that never varies leaves nothing
    to fit. When one cut in the length difference puts every outcome of one
    kind on one side and every outcome of the other kind on the other, with
    at most a tie at the cut, the likelihood keeps rising as the slope grows
    and no finite slope exists. That is checked directly before any fit,
    and it is reported as the strongest association the data can show, with
    its direction. Its p-value is the exact chance that a judge ignoring
    length splits the pairs that cleanly.

    When the outcomes overlap, the slope is the maximum likelihood slope,
    with the intercept fitted afresh at each slope. The interval is the
    profile likelihood interval. Each bound is the slope at which twice the
    fall in the log likelihood from its peak reaches the chi-squared
    quantile for ``confidence`` on 1 degree of freedom. The p-value is the
    likelihood ratio test of a slope of zero on the same scale, so the
    interval and the p-value agree about zero at every level. Both bounds
    are finite whenever the outcomes overlap. The searches run on the
    difference measured from a point where the outcomes overlap and divided
    by its spread, and the slope and its bounds are reported back in the
    original units. So lengths near a billion or near a billionth fit the
    same way.

    Until 0.7.0 the interval and the p-value were Wald figures. Near a
    clean split the Wald standard error grows faster than the slope (Hauck
    and Donner, 1977), so the Wald test loses power as the association gets
    stronger. Take 40 pairs with gaps of 10 to 200 characters either way,
    where the judge picked the longer answer on all but the pair with a gap
    of 20. The Wald p-value was 0.121 and its interval took in an odds
    ratio of 1. The likelihood ratio p-value is 1.1e-12.

    ``examples/length_bias_study.py`` measured the 95% interval on 10,000
    datasets at each size, with normal lengths and a slope of about 1 on
    the log-odds scale per SD of the difference. It covered the slope on
    95.1% of the fitted datasets at 10 pairs, 93.3% at 20, 94.2% at 40,
    94.9% at 100 and 95.2% at 200. At 10 pairs 8.6% of the datasets split
    cleanly and had no interval.

    The likelihood ratio test runs liberal on few pairs. A judge that
    ignores length was reported as associated with it on 9.1% of datasets
    at 10 pairs, 6.9% at 20, 5.8% at 40, and 5.2% at 100 and at 200, where
    5% is the target. At 10 pairs 1.6 points of that came from clean
    splits, whose exact test holds its level, and the rest from the fit.
    Over every pick pattern on one set of 8 gaps, 24 of the 256 are
    reported as an association, 9.4%. On so few pairs one pair out of order
    can also read as stronger evidence than none. With 7 pairs, 3 picks of
    A and distinct gaps, a clean split has an exact chance of 0.057 and
    does not count at 95%. The same picks with the two pairs at the cut
    swapped give a likelihood ratio p-value of 0.032, which does.

    The fit reads the size of the gap. A judge that picks the longer answer
    at the same rate whatever the gap gives it little to read, and the fit
    can miss one. In the study a judge that picked the longer answer on 75%
    of 100 pairs at any gap was missed on 1.4% of 4,000 datasets when the
    gaps were normal, 8.8% when they were log-normal with a log SD of 1,
    and 44.4% with a log SD of 2. A sign test on the count of longer picks
    missed it on 0.1% in each case. The summary always gives the share of
    pairs on which the judge picked the longer answer, and that share is
    the figure to read for a judge like that.

    Every reading here is an association. It does not show that length
    caused the judge's choice.
    """
    confidence = _check_confidence(confidence)
    chose_a = _as_choice(preferences, "preferences")
    len_a, len_b = _as_lengths(lengths, chose_a.size)
    # Each pair is read by position, so pandas inputs holding the same pairs
    # in different orders are refused, as compare_paired refuses them.
    _check_same_order(preferences, lengths, "preferences", "lengths")

    if human_preferences is None:
        human_chose_a = None
    else:
        human_chose_a = _as_choice(human_preferences, "human_preferences")
        if human_chose_a.size != chose_a.size:
            raise ValueError(
                f"human_preferences must be the same length as preferences, "
                f"got {human_chose_a.size} and {chose_a.size}"
            )
        _check_same_order(
            preferences, human_preferences, "preferences", "human_preferences"
        )
        # Every pair is compared, so picks given as a list do not stop the
        # check between the other two.
        _check_same_order(
            lengths, human_preferences, "lengths", "human_preferences"
        )

    difference = _length_difference(len_a, len_b)
    fit = _fit_logistic(difference, chose_a.astype(float), confidence)

    picked = np.where(chose_a, len_a, len_b)
    passed = np.where(chose_a, len_b, len_a)
    longer_rate = float(np.mean(picked > passed))

    if human_chose_a is None:
        oriented = np.zeros(0)
        n_disagreements = 0
        nan = float("nan")
        d_fit = _Fit(nan, nan, nan, nan, "", _FIT_NOT_RUN, 0)
        d_split = nan
    else:
        oriented = _oriented_length_difference(human_chose_a, len_a, len_b)
        disagrees = (chose_a != human_chose_a).astype(float)
        n_disagreements = int(disagrees.sum())
        d_fit = _fit_logistic(oriented, disagrees, confidence)
        d_split = _split_chance(d_fit, oriented, disagrees)

    return LengthBias(
        coefficient=fit.slope,
        ci_low=fit.low,
        ci_high=fit.high,
        p_value=fit.p_value,
        sd_difference=_sd(difference),
        note=fit.note,
        disagreement_coefficient=d_fit.slope,
        disagreement_ci_low=d_fit.low,
        disagreement_ci_high=d_fit.high,
        disagreement_p_value=d_fit.p_value,
        disagreement_sd_difference=_sd(oriented),
        disagreement_note=d_fit.note,
        n=int(chose_a.size),
        n_disagreements=n_disagreements,
        longer_rate=longer_rate,
        has_human=human_chose_a is not None,
        confidence=confidence,
        status=fit.status,
        separation_direction=fit.direction,
        disagreement_status=d_fit.status,
        disagreement_separation_direction=d_fit.direction,
        separation_p_value=_split_chance(
            fit, difference, chose_a.astype(float)
        ),
        disagreement_separation_p_value=d_split,
    )


def _length_difference(len_a: np.ndarray, len_b: np.ndarray) -> np.ndarray:
    """The predictor in the preference model, signed.

    Signed rather than absolute, because a judge that favours long answers
    and one that favours short answers are opposite findings and an unsigned
    predictor cannot tell them apart.
    """
    return len_a - len_b


def _oriented_length_difference(
    human_chose_a: np.ndarray, len_a: np.ndarray, len_b: np.ndarray
) -> np.ndarray:
    """The predictor in the disagreement model.

    Length the humans passed over, minus the length they picked, so positive
    means the humans went for the shorter answer on that pair.
    """
    picked = np.where(human_chose_a, len_a, len_b)
    passed = np.where(human_chose_a, len_b, len_a)
    return passed - picked


def _as_choice(values: Sequence, name: str) -> np.ndarray:
    """Preferences as a boolean, True where the first option was picked.

    True and False read as 1 and 0, whether they come as Python, numpy or
    pandas nullable booleans. "A" and "B" are read in either case, with
    spaces around them ignored.
    """
    array = _as_labels(values, name)
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    missing = np.asarray(pd.isna(array), dtype=bool)
    if missing.any():
        raise ValueError(
            f"{name} must name a pick for every pair, got a missing value "
            f"{_rows_where(missing)}. Drop the pairs with no pick from every "
            f"argument before calling this."
        )

    distinct = set(array.tolist())
    letters = {str(v).strip().upper() for v in distinct}
    if letters <= {"A", "B"}:
        return np.array([str(v).strip().upper() == "A" for v in array])

    # numpy's bool_ is not one of its number types, so it is named here.
    numeric = {
        float(v) for v in distinct
        if isinstance(v, (int, float, np.number, np.bool_))
    }
    if len(numeric) == len(distinct) and numeric <= {0.0, 1.0}:
        return np.array([float(v) == 1.0 for v in array])

    raise ValueError(
        f"{name} must take exactly two values, either 0 and 1, True and "
        f"False, or 'A' and 'B', where 1, True and 'A' mean the first option. "
        f"Got {_closed(_some_of(array))}"
    )


# Values a refusal quotes side by side that read the same once cut are shown
# again from this many characters before the first one where they differ.
# A new part starts at most this many characters, plus the three a gap may
# hold without turning into dots, before that character. That is less than
# the length of a part, so each part shows where two of the values differ.
_BEFORE_DIFFERENCE = 17


def _quoted_apart(values) -> list:
    """Values a refusal quotes side by side, each cut as _quoted cuts it.

    An answer and a near copy of it can read the same once cut. Values that
    would read the same are shown again from _BEFORE_DIFFERENCE characters
    before the first character where they differ, after dots for what is
    left out. The new part is as long as the first. Any of them that still
    read the same are shown again in the same way from where they differ.
    Each round splits a group that read the same, so the loop ends, and
    different values never read the same. Equal values are always quoted
    the same way.
    """
    keys = [_quote_key(value) for value in values]
    shown = {key: _quoted(value) for key, value in zip(keys, values)}
    width = _LONGEST_QUOTE - 3
    waiting = [([(0, width)], group) for group in _read_alike(shown)]
    while waiting:
        parts, group = waiting.pop()
        end = parts[-1][1]
        differ = len(os.path.commonprefix([text for _, text in group]))
        start = max(differ - _BEFORE_DIFFERENCE, end)
        if start - end <= 3:
            # Dots would take as much room as the text they stand for.
            start = end
        parts = parts + [(start, start + width)]
        for key in group:
            shown[key] = _in_parts(key, parts)
        waiting += [
            (parts, alike)
            for alike in _read_alike({key: shown[key] for key in group})
        ]
    return [shown[key] for key in keys]


def _quote_key(value):
    """A value as text, and whether it is a string, which gets quote marks."""
    value = _plain_label(value)
    if isinstance(value, str):
        return True, value
    return False, repr(value)


def _read_alike(shown: dict) -> list:
    """The groups of two or more values of one kind that are shown alike."""
    groups = {}
    for key, text in shown.items():
        groups.setdefault((key[0], text), []).append(key)
    return [group for group in groups.values() if len(group) > 1]


def _in_parts(key, parts) -> str:
    """A value shown only at the (start, stop) parts of its text, with dots
    wherever some of it is left out."""
    is_string, text = key
    shown, end = "", 0
    for start, stop in parts:
        shown += ("..." if start > end else "") + text[start:stop]
        end = stop
    if len(text) > end:
        shown += "..."
    return repr(shown) if is_string else shown


def _some_of(values: np.ndarray) -> str:
    """How many distinct values there are, and at most three of them."""
    distinct = list(dict.fromkeys(values.tolist()))
    n, shown = len(distinct), _quoted_apart(distinct[:3])
    listed = (
        shown[0] if len(shown) == 1
        else f"{', '.join(shown[:-1])} and {shown[-1]}"
    )
    such_as = "such as " if n > len(shown) else ""
    return f"{n:,} distinct {_plural('value', n)}, {such_as}{listed}"


def _as_lengths(lengths, n: int):
    """The two length columns, validated.

    A NaN length used to reach Newton and come back as "the fit did not
    converge", which names the wrong cause. A negative one is not a length.
    Both are refused here with the row they sit in. A masked entry of a
    numpy masked array is a missing length, refused as NaN is, since
    np.asarray drops the mask and the value under it would be fitted. That
    holds for the whole of lengths as one masked array, for a row given as
    a masked array in a list, a tuple, a deque or another sequence of rows
    that numpy stacks row by row, and for a cell given as np.ma.masked or
    another masked array that holds one value. A numpy record, one value
    with named fields, is not a length. It is refused as the whole of
    lengths, as a row and as a cell, masked or not, since its mask is a
    record too. A cell that is an array of records, or an object array of
    one element holding a record, is refused the same way.
    """
    as_numbers = (
        "Pass the two lengths of each pair as plain numbers, in an (n, 2) "
        "array or a two-column frame."
    )
    if isinstance(lengths, np.ndarray) and lengths.dtype.names is not None:
        raise ValueError(
            f"lengths must be numbers, got an array of records "
            f"{_with_fields(lengths.dtype)}. {as_numbers}"
        )
    if isinstance(lengths, pd.DataFrame):
        cells = lengths.to_numpy(dtype=object)
    elif isinstance(lengths, np.ma.MaskedArray):
        cells = _masked_as_none(lengths)
    else:
        cells = np.asarray(lengths, dtype=object)
        if (
            cells.ndim > 0 and not hasattr(lengths, "__array__")
            and not isinstance(lengths, memoryview)
        ):
            # numpy stacked the rows of a list, a tuple, a deque or another
            # sequence, and dropped the mask of each row as it went. So the
            # rows are read again here, a masked row with None in each
            # masked cell. A Series or another array-like keeps numpy's
            # reading. So does a memoryview, which numpy reads as the array
            # it views. One of two dimensions cannot list its rows, and
            # holds no mask.
            rows = list(lengths)
            for position, row in enumerate(rows):
                if (
                    isinstance(row, np.ndarray) and row.ndim > 0
                    and row.dtype.names is not None
                ):
                    raise ValueError(
                        f"lengths must be numbers, got an array of records "
                        f"{_with_fields(row.dtype)} as row {position} "
                        f"counting from 0. {as_numbers}"
                    )
            if any(
                isinstance(row, np.ma.MaskedArray) and row.ndim > 0
                for row in rows
            ):
                cells = np.asarray([
                    _masked_as_none(row)
                    if isinstance(row, np.ma.MaskedArray) and row.ndim > 0
                    else row
                    for row in rows
                ], dtype=object)

    if cells.ndim == 0 and not isinstance(lengths, np.ndarray):
        # numpy reads a generator, a zip or a dict as one value, so the
        # shape would say nothing about what was passed.
        raise ValueError(
            f"lengths must have two columns, one per option, got "
            f"{_a_kind(type(lengths).__name__)}. Pass a list with the two "
            f"lengths of each pair, or an (n, 2) array."
        )
    if cells.ndim != 2 or cells.shape[1] != 2:
        raise ValueError(
            f"lengths must have two columns, one per option, got shape "
            f"{cells.shape}"
        )
    if cells.shape[0] != n:
        raise ValueError(
            f"preferences and lengths must be the same length, got {n} and "
            f"{cells.shape[0]}"
        )

    if any(
        issubclass(t, (np.void, np.ndarray))
        for t in set(map(type, cells.ravel()))
    ):
        # A record is refused before any mask is read, since a record's
        # mask is a record too. numpy would turn a masked record into NaN
        # with a warning, and the refusal would then blame a missing length.
        held = [_record_held(cell) for cell in cells.ravel()]
        records = np.array(
            [dtype is not None for dtype in held], dtype=bool
        ).reshape(cells.shape)
        if records.any():
            raise ValueError(
                f"lengths must be numbers, got a numpy record "
                f"{_with_fields(next(d for d in held if d is not None))} "
                f"{_rows_where(records.any(axis=1))}. Count the characters "
                f"in each answer and pass the counts."
            )
        # np.ma.masked inside a list is a 0-d masked array, so it is missing
        # too, as is a masked array of one value with that value masked.
        # Reading them here also keeps numpy from warning as it turns them
        # into NaN.
        hidden = np.array([
            any(
                isinstance(part, np.ma.MaskedArray) and part.size == 1
                and bool(np.ma.getmaskarray(part).any())
                for part in (cell, _opened(cell))
            )
            for cell in cells.ravel()
        ]).reshape(cells.shape)
        if hidden.any():
            cells = cells.copy()
            cells[hidden] = None
        # numpy's cast to float follows an array that holds itself until the
        # process runs out of stack, so it is refused before the cast.
        endless = np.array([
            _one_object(_opened(cell)) for cell in cells.ravel()
        ]).reshape(cells.shape)
        if endless.any():
            raise ValueError(
                f"lengths must be numbers, got an array that holds itself "
                f"{_rows_where(endless.any(axis=1))}. Count the characters "
                f"in each answer and pass the counts."
            )

    _refuse_bytes(cells)
    _refuse_strings(cells)
    _refuse_buffers(cells)

    # Missing cells become NaN first, so pd.NA is refused as missing below
    # rather than as text.
    cells = np.where(np.asarray(pd.isna(cells), dtype=bool), np.nan, cells)
    try:
        array = cells.astype(float)
    except OverflowError:
        # An int or a Fraction past the largest float. It is refused as an
        # infinite length is, where it raised OverflowError.
        raise ValueError(
            f"lengths must be finite, got a number too large for a float"
            f"{_too_large(cells)}. Drop each such pair from every argument, "
            f"or give its length."
        ) from None
    except (TypeError, ValueError):
        unreadable = _unreadable(cells)
        first = None
        if unreadable.any():
            first = cells.ravel()[np.flatnonzero(unreadable)[0]]
        if _named_by_type(first) or _named_by_type(_opened(first)):
            message = _by_type(_opened(first), cells, unreadable)
        else:
            message = (
                f"lengths must be numbers, got {_closed(_quoted(first))} "
                f"Count the characters in each answer and pass the counts."
            )
        raise ValueError(message) from None

    bad = ~np.isfinite(array)
    if bad.any():
        raise ValueError(
            f"lengths must be finite, got {_first_value(array, bad)} "
            f"{_rows_where(bad.any(axis=1))}. Drop each such pair from every "
            f"argument, or give its length."
        )
    negative = array < 0
    if negative.any():
        raise ValueError(
            f"lengths must not be negative, got "
            f"{_first_value(array, negative)} "
            f"{_rows_where(negative.any(axis=1))}. A length counts the "
            f"characters in one answer, so check that a difference was not "
            f"passed in place of a length."
        )
    return array[:, 0], array[:, 1]


def _one_object(cell) -> bool:
    """Whether a cell is an object array of one element."""
    return (
        isinstance(cell, np.ndarray) and cell.dtype == object
        and cell.size == 1
    )


def _opened(cell):
    """What a cell holds once object arrays of one element are opened.

    Arrays already opened are remembered, so an object array that holds
    itself, directly or through another, is opened once and comes back as
    an object array.
    """
    opened = set()
    while _one_object(cell) and id(cell) not in opened:
        opened.add(id(cell))
        cell = np.asarray(cell).ravel()[0]
    return cell


def _record_held(cell):
    """The record type a cell of lengths holds, or None when it holds none.

    A cell holds a record when it is one, when it is an array of records of
    any shape, masked or not, or when it is an object array of one element
    that holds a record.
    """
    cell = _opened(cell)
    if isinstance(cell, (np.void, np.ndarray)) and cell.dtype.names is not None:
        return cell.dtype
    return None


def _masked_as_none(array: np.ndarray) -> np.ndarray:
    """A masked array as a new object array, with None in each masked cell.

    A record array never reaches here. _as_lengths refuses it first, since
    a record's mask is a record too and cannot pick out cells.
    """
    cells = np.asarray(array).astype(object)
    cells[np.ma.getmaskarray(array)] = None
    return cells


def _rows_where(rows: np.ndarray) -> str:
    """Where the bad rows are, for a refusal. The first one, and how many
    there are when there is more than one."""
    first = int(np.flatnonzero(rows)[0])
    k, n = int(rows.sum()), rows.size
    if k == 1:
        return f"in row {first} counting from 0"
    return f"in {k} of {n} rows, the first in row {first} counting from 0"


def _first_value(array: np.ndarray, mask: np.ndarray) -> float:
    """The first value the mask picks out, reading row by row."""
    return float(array[mask][0])


def _float_error(cell):
    """The error float() raises on a cell, or None when it reads."""
    try:
        float(cell)
    except (TypeError, ValueError, OverflowError) as error:
        return type(error)
    return None


def _unreadable(cells: np.ndarray) -> np.ndarray:
    """Which cells do not read as a number, in the shape of cells. A number
    too large for a float reads as a number here."""
    return np.array([
        _float_error(cell) in (TypeError, ValueError) for cell in cells.ravel()
    ], dtype=bool).reshape(cells.shape)


def _too_large(cells: np.ndarray) -> str:
    """Where the numbers too large for a float are, for a refusal. numpy's
    cast reads each cell as float() does, so one is always found. Were
    none found, no row is named."""
    found = np.array([
        _float_error(cell) is OverflowError for cell in cells.ravel()
    ], dtype=bool).reshape(cells.shape)
    return f" {_rows_where(found.any(axis=1))}" if found.any() else ""


def _cells_where(found: np.ndarray) -> str:
    """Where the bad cells of lengths are, for a refusal. The first row
    that holds one, its columns, and how many rows hold one when there is
    more than one."""
    rows = found.any(axis=1)
    first = int(np.flatnonzero(rows)[0])
    columns = np.flatnonzero(found[first]).tolist()
    column = (
        f"column {columns[0]}" if len(columns) == 1
        else f"columns {columns[0]} and {columns[1]}"
    )
    k, n = int(rows.sum()), rows.size
    if k == 1:
        return f"in row {first}, {column}, counting from 0"
    return (
        f"in {k} of {n} rows, the first in row {first}, {column}, counting "
        f"from 0"
    )


def _refuse_strings(cells: np.ndarray) -> None:
    """Refuse lengths given as strings, with the rows and columns they sit in.

    numpy read '11111' and np.str_('11111') as the number 11111, as 0.6.0
    did. score_ci never reads a string as a score, and lengths now follow
    it, so a string is refused whatever it spells. A cell holds a string
    when it is one, numpy's included, when it is a numpy array of strings,
    or when it is an object array of one element that holds one of them.
    """
    if not any(
        issubclass(kind, (str, np.ndarray))
        for kind in set(map(type, cells.ravel()))
    ):
        return
    held = [_string_in(cell) for cell in cells.ravel()]
    found = np.array(
        [text is not None for text in held], dtype=bool
    ).reshape(cells.shape)
    if not found.any():
        return
    first = next(text for text in held if text is not None)
    raise ValueError(
        f"lengths must be numbers, got the string {_quoted(first)} "
        f"{_cells_where(found)}. Strings are never read as lengths, '1' "
        f"included. Pass the counts as numbers."
    )


def _string_in(cell):
    """The string a cell of lengths holds, or None. An array of strings
    gives its first one. numpy's fixed-width strings have kind "U" and its
    variable-width ones, StringDType, have kind "T"."""
    cell = _opened(cell)
    if isinstance(cell, str):
        return str(cell)
    if (
        isinstance(cell, np.ndarray) and cell.dtype.kind in ("U", "T")
        and cell.size
    ):
        return str(np.asarray(cell).ravel()[0])
    return None


def _refuse_buffers(cells: np.ndarray) -> None:
    """Refuse a length that float() would read through its raw bytes.

    float() reads a value that has no __float__ and exposes a buffer, such
    as a memoryview, an array.array or a ctypes value, as the text its raw
    bytes spell. numpy's cast does the same. So a memoryview of the int32
    875770417, whose four bytes spell '1234', was read as 1234. A buffer
    that holds bytes is refused as bytes before this. The rest are named by
    their type, with the rows they sit in.
    """
    if all(
        issubclass(kind, _PLAIN_CELLS)
        for kind in set(map(type, cells.ravel()))
    ):
        return
    opened = [_opened(cell) for cell in cells.ravel()]
    found = np.array(
        [_buffer_of(cell) is not None for cell in opened], dtype=bool
    ).reshape(cells.shape)
    if found.any():
        first = opened[int(np.flatnonzero(found)[0])]
        raise ValueError(_by_type(first, cells, found))


def _buffer_of(cell):
    """A memoryview of a cell that float() would read through its raw
    bytes, or None. A string, bytes and anything with __float__ or
    __index__, numpy's arrays and numbers included, give None."""
    if isinstance(cell, memoryview):
        return cell
    if isinstance(cell, (str, bytes, bytearray)):
        return None
    if hasattr(type(cell), "__float__") or hasattr(type(cell), "__index__"):
        return None
    try:
        return memoryview(cell)
    except TypeError:
        return None


def _named_by_type(value) -> bool:
    """Whether a refusal names a value by its type in place of quoting it.

    A repr that holds a memory address, as object's own repr and a
    memoryview's do, tells the caller nothing, and one that runs over
    several lines breaks the message. A repr in angle brackets, such as
    <class 'int'> or <built-in function len>, is Python's default for a
    value with no written form, and says no more than the type does. A
    repr that fails gives nothing to quote.
    """
    if value is None:
        return False
    try:
        shown = repr(_plain_label(value))
    except Exception:
        return True
    return (
        shown.startswith("<") or "\n" in shown
        or _ADDRESS.search(shown) is not None
    )


# A memory address as a repr prints it, such as 0x000001F335F1AD40.
_ADDRESS = re.compile(r"0x[0-9A-Fa-f]{4,}")


def _by_type(value, cells: np.ndarray, found: np.ndarray) -> str:
    """The refusal of a length named by its type. It gives the rows of the
    cells found that hold a value of the same type, as opened."""
    kind = type(value)
    same = found & np.array(
        [type(_opened(cell)) is kind for cell in cells.ravel()], dtype=bool
    ).reshape(cells.shape)
    if not same.any():
        same = found
    return (
        f"lengths must be numbers, got a value of type {kind.__name__} "
        f"{_rows_where(same.any(axis=1))}. Count the characters in each "
        f"answer and pass the counts."
    )


# The buffer formats that hold bytes, as the label readers read them. They
# are matched after any byte order, so ctypes' "<c" is one of them.
_BYTE_FORMATS = ("B", "b", "c")

# The struct codes, after any byte order and count, of a memoryview of a
# numpy array of bytes ("5s") or of voids ("5x").
_BYTE_STRING_CODES = ("s", "x")

# Cell types read as numbers with no closer look. Lengths made only of them
# are not read cell by cell, so lengths of plain numbers pay nothing for
# the checks on bytes and buffers.
_PLAIN_CELLS = (numbers.Number, np.bool_, type(None), type(pd.NA))


def _refuse_bytes(cells: np.ndarray) -> None:
    """Refuse lengths given as bytes, with the rows they sit in.

    numpy read b'11111' as the number 11111, as 0.6.0 did, and it reads a
    numpy void holding those bytes the same way. score_ci never reads bytes
    or a void as a score, and lengths now follow it. A cell holds bytes
    when it is bytes, a bytearray, a numpy bytes value, a numpy void
    without fields, a memoryview of bytes, a memoryview of a numpy array of
    bytes or of voids, another buffer of bytes such as array.array('B'), a
    numpy array of bytes or of voids without fields, or an object array of
    one element that holds one of them.
    """
    if all(
        issubclass(kind, _PLAIN_CELLS)
        for kind in set(map(type, cells.ravel()))
    ):
        return
    held = [_bytes_in(cell) for cell in cells.ravel()]
    found = np.array(
        [value is not None for value in held], dtype=bool
    ).reshape(cells.shape)
    if not found.any():
        return
    first = next(value for value in held if value is not None)
    raise ValueError(
        f"lengths must be numbers, got the bytes {_quoted(first)} "
        f"{_rows_where(found.any(axis=1))}. Bytes are never read as numbers. "
        f"Count the characters in each answer and pass the counts."
    )


def _bytes_in(cell):
    """The bytes a cell of lengths holds, as a refusal quotes them, or None.

    An array of bytes or of voids with one element gives that element's
    bytes. A longer one is quoted whole. A memoryview, or another value
    that float() reads through its buffer, gives the bytes it holds when
    its format is one of bytes. A record, a void with fields, never reaches
    here, since _as_lengths refuses it first.
    """
    cell = _opened(cell)
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    view = _buffer_of(cell)
    if view is not None:
        code = view.format.lstrip("@=<>!").lstrip("0123456789")
        if code in _BYTE_FORMATS or code in _BYTE_STRING_CODES:
            return view.tobytes()
        return None
    # A void without fields gives its bytes from item(), as a bytes value
    # does.
    if isinstance(cell, np.void) and cell.dtype.names is None:
        return cell.item()
    if (
        isinstance(cell, np.ndarray) and cell.dtype.kind in ("S", "V")
        and cell.dtype.names is None
    ):
        return cell.ravel()[0].item() if cell.size == 1 else cell
    return None


def _sd(x: np.ndarray) -> float:
    """Standard deviation of the predictor, for reading the coefficient."""
    if x.size < 2:
        return float("nan")
    return float(np.std(x, ddof=1))


def _fit_logistic(x: np.ndarray, y: np.ndarray, confidence: float) -> _Fit:
    """Logistic regression of 0/1 outcome y on x with an intercept.

    Returns the slope in the units of x, its profile likelihood interval at
    ``confidence``, its likelihood ratio p-value, a note, a status code and,
    for a separated outcome, the direction the slope runs off in. Each way the
    fit can end without a slope is a different thing to go and fix, so each
    gets its own note and code. They are checked in this order. An outcome
    or a predictor that never varies says what is wrong with the data at
    any size, so those come first. Then too few pairs, since two pairs that
    vary are always separated and their separation means nothing. Then
    separation.
    """
    nan = float("nan")

    def without_slope(note, status, direction=0):
        return _Fit(nan, nan, nan, nan, note, status, direction)

    if np.unique(y).size < 2:
        return without_slope(_NOTE_ONE_OUTCOME, _FIT_NO_OUTCOME_VARIATION)
    if np.ptp(x) == 0:
        return without_slope(_NOTE_NO_LENGTH_VARIATION, _FIT_NO_PREDICTOR_VARIATION)
    if y.size < _MIN_PAIRS_TO_FIT:
        return without_slope(_NOTE_TOO_FEW_PAIRS, _FIT_TOO_FEW_PAIRS)
    separated = _separation(x, y)
    if separated is not None:
        # The maximum likelihood slope is infinite here. The search would
        # return whatever it reached when its steps fell under tolerance, and
        # printing that number would report the stopping rule as a finding.
        status, direction = separated
        note = (
            _NOTE_SEPARATED if status == _FIT_COMPLETE_SEPARATION
            else _NOTE_QUASI_SEPARATED
        )
        return without_slope(note, status, direction)

    # The predictor in SD units, measured from a point where the outcomes
    # overlap, so two nearly equal differences there keep their gap. Halving
    # first and dividing by the largest magnitude keep every step finite for
    # any finite x. The slope and its bounds scale back together, and the
    # likelihood ratio does not change.
    overlap = max(x[y == 0].min(), x[y == 1].min())
    shifted = x / 2 - overlap / 2
    magnitude = float(np.max(np.abs(shifted)))
    scaled = shifted / magnitude
    spread = float(np.std(scaled))
    try:
        in_sds = _likelihood_ratio_fit(
            _SlopeProfile(scaled / spread, y), confidence
        )
    except _NotConverged:
        return without_slope(_NOTE_NO_CONVERGENCE, _FIT_NOT_CONVERGED)
    slope, low, high = (b / spread / magnitude / 2 for b in in_sds[:3])
    return _Fit(slope, low, high, in_sds[3], "", _FIT_FITTED, 0)


class _NotConverged(Exception):
    """A root search ran out of steps."""


class _SlopeProfile:
    """The log likelihood of a logistic fit as a function of its slope.

    At each slope the intercept is the one that fits best there, so one
    concave function of one number is left. The fit, its interval and its
    p-value are all read off it.
    """

    def __init__(self, u: np.ndarray, y: np.ndarray):
        self.u = u
        self.sign = np.where(y == 1, 1.0, -1.0)
        # The best intercept at a slope of zero.
        self.level = float(_special.logit(y.mean()))
        self.intercept = self.level

    def _miss(self, eta: np.ndarray):
        """Outcome less fitted chance, and the weight, for each pair. The
        miss is taken from the small tail, so it keeps its digits where the
        chance is close to 1."""
        miss = _special.expit(-self.sign * eta)
        return self.sign * miss, miss * _special.expit(self.sign * eta)

    def at(self, slope: float):
        """Log likelihood, its derivative and its information at a slope."""
        tilt = slope * self.u

        def surplus(intercept):
            # Expected ones less observed ones. The best intercept is where
            # they are equal, and it lies between the two limits below.
            miss, weights = self._miss(intercept + tilt)
            return -float(miss.sum()), float(weights.sum())

        low, high = self.level - tilt.max(), self.level - tilt.min()
        self.intercept = self.level if low == high else _rising_root(
            surplus, min(max(self.intercept, low), high), low, high
        )
        eta = self.intercept + tilt
        miss, weights = self._miss(eta)
        total = float(weights.sum())
        centre = float(weights @ self.u) / total if total > 0 else 0.0
        return (
            -float(np.sum(np.logaddexp(0.0, -self.sign * eta))),
            float(self.u @ miss),
            float(weights @ (self.u - centre) ** 2),
        )


def _likelihood_ratio_fit(profile: _SlopeProfile, confidence: float):
    """The slope, its profile likelihood bounds and its p-value.

    The p-value reads twice the fall in the log likelihood from the fitted
    slope to a slope of zero against chi-squared on 1 degree of freedom.
    Each bound is the slope at which that fall equals the quantile for
    ``confidence``, so the interval is the test inverted. The test settles
    which side of zero the near bound is looked for on, so the two cannot
    part over rounding. A finite fit has a fall that grows without limit
    both ways, so both bounds are finite.
    """
    def descent(slope):
        _, score, information = profile.at(slope)
        return -score, information

    slope = _rising_root(descent, 0.0, -np.inf, np.inf)
    top, _, information = profile.at(slope)
    at_zero = max(0.0, 2 * (top - profile.at(0.0)[0]))
    p_value = float(_stats.chi2.sf(at_zero, 1))
    rejects = _rejects(p_value, confidence)
    limit = float(_stats.chi2.isf(_complement(confidence), 1))
    # How far off a bound would be if the log likelihood were a parabola.
    # It only starts the search.
    reach = float(np.sqrt(limit / information)) if information > 0 else np.inf

    def bound(side):
        # Distance along one side, so the fall rises with it.
        def excess(distance):
            value, score, _ = profile.at(side * distance)
            return 2 * (top - value) - limit, -2 * side * score

        low, high = side * slope, np.inf
        if low < 0:
            low, high = (low, 0.0) if rejects else (0.0, np.inf)
        return side * _rising_root(excess, side * slope + reach, low, high)

    return slope, bound(-1.0), bound(1.0), p_value


def _rising_root(f, start: float, low: float, high: float) -> float:
    """Where a function that rises from below zero to above it crosses zero.

    ``f`` returns its value and its derivative. Each step is Newton's when
    that lands between the points already known to lie either side of the
    crossing and is at most half the step before it. Otherwise the search
    goes halfway between them, or twice as far out when one side is still
    open. So a flat stretch or a steep one cannot throw it off or hold it
    up, as both do to Newton on its own with a few very large length
    differences.
    """
    def inside(x):
        if low < x < high:
            return x
        if np.isinf(high):
            return low + max(1.0, abs(low))
        if np.isinf(low):
            return high - max(1.0, abs(high))
        return low + (high - low) / 2

    x, last = inside(start), np.inf
    for _ in range(_MAX_IRLS_STEPS):
        value, derivative = f(x)
        if value == 0:
            return x
        if value < 0:
            low = x
        else:
            high = x
        step = -value / derivative if derivative > 0 else np.inf
        new = inside(x + step if abs(step) <= last / 2 else np.inf)
        last = abs(new - x)
        if last <= _IRLS_TOLERANCE + 1e-13 * abs(x):
            return new
        x = new
    raise _NotConverged


def _separation(x: np.ndarray, y: np.ndarray):
    """Whether one cut in x puts every 0 on one side and every 1 on the
    other, and which way.

    With one predictor and an intercept, the maximum likelihood estimate is
    finite exactly when the two outcomes overlap along x. Every x with
    outcome 0 at or below every x with outcome 1 means no overlap, and the
    slope runs to plus infinity. The mirror runs to minus infinity. When the
    two groups meet at one value the separation is quasi-complete, and when
    they do not meet it is complete. Returns the status code and the
    direction, 1 or -1, or None when the outcomes overlap. The caller has
    already checked that x and y both vary, so the two cases cannot both
    hold.
    """
    zeros, ones = x[y == 0], x[y == 1]
    if zeros.max() <= ones.min():
        complete = zeros.max() < ones.min()
        direction = 1
    elif ones.max() <= zeros.min():
        complete = ones.max() < zeros.min()
        direction = -1
    else:
        return None
    status = _FIT_COMPLETE_SEPARATION if complete else _FIT_QUASI_SEPARATION
    return status, direction


def _separation_p_value(x: np.ndarray, y: np.ndarray) -> float:
    """The exact chance that outcomes placed without regard to x separate.

    Hold the number of 1s, k, fixed and put them on any k of the n places
    with equal chance, as an outcome that does not depend on x would. This
    counts the placements that _separation calls separated, complete or
    quasi, either way round, and divides by C(n, k). With distinct x there
    is one placement each way, so the chance is 2 / C(n, k).

    With ties, sort x into blocks of equal values. The 1s sit on top when
    every block above some block j is all 1s, block j holds the rest of
    them, at least one, and nothing below j holds any. That is
    C(g_j, k - above_j) placements for each block j that has room. The 1s
    at the bottom count the same way from the other end. Both cannot hold
    at once when x varies, so the two counts add. The sums run over blocks,
    and Python integers keep them exact.
    """
    k = int(y.sum())
    sizes = [int(g) for g in np.unique(x, return_counts=True)[1]]

    def from_the_end(blocks):
        count, beyond = 0, 0
        for g in blocks:
            rest = k - beyond
            if 1 <= rest <= g:
                count += _special.comb(g, rest, exact=True)
            beyond += g
        return count

    split = from_the_end(reversed(sizes)) + from_the_end(sizes)
    return split / _special.comb(int(y.size), k, exact=True)


def _split_chance(fit: _Fit, x: np.ndarray, y: np.ndarray) -> float:
    """_separation_p_value for a separated fit, NaN for any other."""
    if fit.status not in (_FIT_COMPLETE_SEPARATION, _FIT_QUASI_SEPARATION):
        return float("nan")
    return _separation_p_value(x, y)
